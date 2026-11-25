"""Exp-2 (D6) 3-Arm Root-Cause Investigation Benchmark CLI:
Compares QuerySummarize vs FixedDrilldown vs AutonomousInvestigation on frozen investigation tasks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from chatbi.context.embeddings import HTTPEmbedder
from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import AnalysisGoal, TenantScope
from chatbi.engine.database import Database
from chatbi.engine.storage import Store, dumps, sha256
from chatbi.guardrails.semantics import ASSETS_ROOT, PROJECT_ROOT, Catalog
from chatbi.models import HTTPModel
from chatbi.orchestration.investigation import FixedDrilldownRunner, InvestigationRuntime, QuerySummarizeRunner
from chatbi.orchestration.tools import Tools


def load_investigation_tasks(split: str = "dev", allow_holdout: bool = False) -> list[dict]:
    if split == "holdout" and not allow_holdout:
        raise ValueError("调查保留集 holdout.jsonl 需在冻结后显式指定 --final-holdout")
    root = PROJECT_ROOT / "evaluation/investigation/v2"
    proto = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    fname = f"{split}.jsonl"
    path = root / fname
    if sha256(path) != proto["files"][fname]["sha256"]:
        raise ValueError(f"冻结调查评测集哈希不匹配: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    p = argparse.ArgumentParser(description="Run D6 3-Arm Root-Cause Investigation Benchmark")
    p.add_argument("--database", default="var/olist.duckdb")
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--arms", nargs="+", choices=["query_summarize", "fixed_drilldown", "autonomous"], default=["query_summarize", "fixed_drilldown", "autonomous"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--final-holdout", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    if args.output.exists():
        raise SystemExit(f"Output directory exists: {args.output}")
    tasks = load_investigation_tasks(args.split, allow_holdout=args.final_holdout)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    args.output.mkdir(parents=True)

    cat = Catalog()
    summary: dict = {"split": args.split, "model": os.getenv("CHATBI_MODEL", "deepseek-chat"), "arms": {}}
    records_by_arm: dict[str, list[dict]] = {a: [] for a in args.arms}

    for task in tasks:
        goal = AnalysisGoal.model_validate(task["goal"])
        raw_scope = task.get("scope") or {}
        scope = (
            TenantScope(
                principal="eval_scoped",
                department="eval",
                dimension=raw_scope.get("scope_dimension", "buyer_state"),
                allowed_values=raw_scope.get("scope_values", []),
            )
            if raw_scope.get("scope_values")
            else TenantScope()
        )
        for arm in args.arms:
            case_dir = args.output / arm / task["id"]
            case_dir.mkdir(parents=True, exist_ok=True)
            store = Store(case_dir / "state.sqlite")
            db = Database(args.database, tenant_scope=scope, rls_policies=cat.rls_policies)
            retriever = HybridRetriever(cat, knowledge_dir=ASSETS_ROOT / "knowledge", embedder=HTTPEmbedder.from_env(), store=store)
            tools = Tools(db, cat, store, knowledge_dir=ASSETS_ROOT / "knowledge", retriever=retriever, enable_cache=False)
            model = HTTPModel.from_env()
            sid = f"{task['id']}-{arm}"
            prompt = task.get("question", "请分析指标变化原因。")

            if arm == "query_summarize":
                state = QuerySummarizeRunner(model, tools, store, goal).run(sid, prompt)
            elif arm == "fixed_drilldown":
                state = FixedDrilldownRunner(model, tools, store, goal).run(sid, prompt)
            else:
                state = InvestigationRuntime(model, tools, store, goal).turn(sid, prompt)

            rep = (state.final or {}).get("report") or {}
            dims = rep.get("dimension_breakdowns", [])
            rec = {
                "id": task["id"],
                "family": task.get("family"),
                "arm": arm,
                "status": state.status.value,
                "expected_status": task.get("expected_status"),
                "status_matched": state.status.value == task.get("expected_status", state.status.value),
                "db_queries": rep.get("database_executions", 0),
                "dimensions_explored": len(dims),
                "max_depth": max((d.get("depth", 1) for d in dims), default=0),
                "hypotheses_tested": sum(1 for h in rep.get("hypotheses", []) if h.get("status") in {"supported", "rejected"}),
                "tokens": state.tokens,
                "steps": state.steps,
            }
            records_by_arm[arm].append(rec)
            with (args.output / "results.jsonl").open("a", encoding="utf-8") as f:
                f.write(dumps(rec) + "\n")
            print(dumps(rec), flush=True)

    for arm, recs in records_by_arm.items():
        n = len(recs) or 1
        summary["arms"][arm] = {
            "cases": len(recs),
            "avg_db_queries": round(sum(r["db_queries"] for r in recs) / n, 2),
            "avg_max_depth": round(sum(r["max_depth"] for r in recs) / n, 2),
            "subgroup_drilldown_cases": sum(1 for r in recs if r["max_depth"] >= 2),
            "avg_hypotheses_tested": round(sum(r["hypotheses_tested"] for r in recs) / n, 2),
            "avg_tokens": round(sum(r["tokens"] for r in recs) / n, 1),
        }
    (args.output / "summary.json").write_text(dumps(summary) + "\n", encoding="utf-8")
    print(dumps(summary))


if __name__ == "__main__":
    main()
