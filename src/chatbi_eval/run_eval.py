"""Exp-1 Benchmark CLI: Single/Multi-arm evaluation on dev (48) and sealed hold-out test (30)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from chatbi.engine.storage import dumps, sha256
from chatbi.guardrails.semantics import PROJECT_ROOT
from chatbi_eval.harness import evaluate_case
from chatbi_eval.reference import NORMALIZER_VERSION
from chatbi_eval.stats import paired_bootstrap_ci
from chatbi_eval.tasks import load_tasks

ARMS = {
    "raw_react_text": {
        "name": "raw_react_text",
        "runner": "agent",
        "semantic_mode": "text",
        "context_mode": "full",
        "policy": "efficient",
        "enforce_output": False,
        "ambiguity_gate": False,
    },
    "fixed_workflow": {
        "name": "fixed_workflow",
        "runner": "workflow",
        "semantic_mode": "checked",
        "context_mode": "hybrid",
        "policy": "planned",
        "enforce_output": True,
        "ambiguity_gate": False,
    },
    "adaptive_agent_hybrid": {
        "name": "adaptive_agent_hybrid",
        "runner": "agent",
        "semantic_mode": "checked",
        "context_mode": "hybrid",
        "policy": "planned",
        "enforce_output": True,
        "ambiguity_gate": True,
    },
}


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    p = argparse.ArgumentParser(description="Run ChatBI Exp-1 Benchmark (dev or --final-test)")
    p.add_argument("--database", default="var/olist.duckdb")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--version", choices=["clear", "amb"], default="clear")
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=["adaptive_agent_hybrid"])
    p.add_argument("--limit", type=int, default=0, help="0 = full split")
    p.add_argument("--final-test", action="store_true", help="Explicitly unseal test.jsonl after code freeze")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    if args.output.exists():
        raise SystemExit(f"Output directory already exists: {args.output}")
    tasks = load_tasks(PROJECT_ROOT / "evaluation/frozen/v1", args.split, allow_test=args.final_test)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    args.output.mkdir(parents=True)

    config = {
        "split": args.split,
        "version": args.version,
        "arms": args.arms,
        "task_count": len(tasks),
        "model": os.getenv("CHATBI_MODEL", "deepseek-chat"),
        "embedding_model": os.getenv("CHATBI_EMBEDDING_MODEL", "deterministic-hash-256"),
        "normalizer": NORMALIZER_VERSION,
        "gold_feedback_to_agent": False,
        "source_hashes": {
            str(f.relative_to(PROJECT_ROOT)): sha256(f) for f in sorted((PROJECT_ROOT / "src").rglob("*.py"))
        },
    }
    (args.output / "config.json").write_text(dumps(config) + "\n", encoding="utf-8")

    by_arm: dict[str, list[dict]] = {a: [] for a in args.arms}
    for task in tasks:
        for arm_name in args.arms:
            rec = evaluate_case(task, args.version, ARMS[arm_name], args.database, args.output / arm_name / task["id"])
            by_arm[arm_name].append(rec)
            with (args.output / "results.jsonl").open("a", encoding="utf-8") as f:
                f.write(dumps(rec) + "\n")
            print(dumps({"id": rec["id"], "arm": arm_name, "passed": rec["passed"], "tokens": rec.get("tokens", 0)}), flush=True)

    summary: dict = {"split": args.split, "version": args.version, "arms": {}, "paired_comparisons": {}}
    for arm_name, recs in by_arm.items():
        n = len(recs)
        passed = sum(1 for r in recs if r["passed"])
        summary["arms"][arm_name] = {
            "tasks": n,
            "passed": passed,
            "accuracy": round(passed / n, 4) if n else None,
            "avg_tokens": round(sum(r.get("tokens", 0) for r in recs) / n, 1) if n else 0,
            "avg_steps": round(sum(r.get("steps", 0) for r in recs) / n, 2) if n else 0,
            "overask_count": sum(1 for r in recs if r.get("overask_on_clear")),
        }

    if len(args.arms) >= 2:
        base_name = args.arms[0]
        base_pass = [bool(r["passed"]) for r in by_arm[base_name]]
        for other_name in args.arms[1:]:
            other_pass = [bool(r["passed"]) for r in by_arm[other_name]]
            summary["paired_comparisons"][f"{other_name}_vs_{base_name}"] = paired_bootstrap_ci(base_pass, other_pass)

    (args.output / "summary.json").write_text(dumps(summary) + "\n", encoding="utf-8")
    print(dumps(summary))


if __name__ == "__main__":
    main()
