"""Subprocess-isolated benchmark case runner ensuring zero gold leakage into the Agent runtime."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from chatbi.contracts import Status, Table
from chatbi.engine.database import Database
from chatbi.engine.storage import Store, dumps
from chatbi_eval.judge import compare
from chatbi_eval.reference import reference_sql
from chatbi_eval.tasks import Simulator, agent_view


def evaluate_case(task: dict, version: str, arm: dict, database: str, output: Path, expected: Table | None = None) -> dict:
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sid = f"{task['id']}-{version}-{arm['name']}"
    state_db = output / "state.sqlite"
    if state_db.exists():
        raise ValueError(f"Case output already exists: {state_db}")

    simulator = Simulator(task if version == "amb" else {**task, "ambiguities": []})
    record: dict = {
        "id": task["id"],
        "type": task["type"],
        "difficulty": task["difficulty"],
        "version": version,
        "arm": arm["name"],
        "passed": False,
        "status": "not_started",
    }
    request: dict = {"session_id": sid, "message": agent_view(task, version)["question"]}

    try:
        state = {}
        for turn_idx in range(5):
            cmd = [
                sys.executable, "-m", "chatbi.cli", "worker",
                "--database", database,
                "--state-db", str(state_db),
                "--runner", arm.get("runner", "agent"),
                "--semantic-mode", arm.get("semantic_mode", "checked"),
                "--context-mode", arm.get("context_mode", "hybrid"),
                "--execution-policy", arm.get("policy", "planned"),
            ]
            if not arm.get("enforce_output", True):
                cmd.append("--no-output-contracts")
            if not arm.get("ambiguity_gate", True):
                cmd.append("--no-ambiguity-gate")

            child = subprocess.run(cmd, input=dumps(request), capture_output=True, text=True, timeout=210)
            if child.returncode != 0:
                raise RuntimeError(child.stderr[-1500:])
            state = json.loads(child.stdout)
            if state["status"] != Status.WAITING or turn_idx == 4:
                break
            request = {
                "session_id": sid,
                "message": simulator.answer(state["pending"]),
                "clarification_id": state["pending"]["id"],
            }

        record.update(
            status=state["status"],
            steps=state["steps"],
            tokens=state["tokens"],
            cache_hits=state.get("cache_hits", 0),
            unknown_usage_calls=state["unknown_usage_calls"],
            runtime_s=round(state["elapsed"], 3),
        )
        if state["status"] == Status.COMPLETED:
            stored = Store(state_db).get(sid, state["final"]["artifact"])
            actual = Table.model_validate(stored["table"])
            if expected is None:
                db = Database(database)
                expected = db.execute(reference_sql(task["sql"], db.dialect))
            record.update(compare(actual, expected, task.get("order", False), column_mode="names" if version == "clear" else "values"))
            record["result_columns"] = actual.columns
            record["result_rows"] = len(actual.rows)
        else:
            record["reason"] = state.get("error") or state["status"]
    except Exception as exc:
        record.update(status="execution_error", error=f"{type(exc).__name__}: {str(exc)[:1200]}")

    record.update(simulator.metrics())
    record["wall_s"] = round(time.monotonic() - started, 3)
    (output / "result.json").write_text(dumps(record) + "\n", encoding="utf-8")
    return record
