"""Cross-Model & Tiered ModelRouter Pareto Benchmark on Alibaba Bailian (dev-clear subset).

Compares:
  1. qwen-flash (pure fast/cheap tier)
  2. qwen-plus  (balanced mid tier)
  3. qwen-max   (pure strong/flagship tier)
  4. routed(qwen-flash -> qwen-max) via chatbi.model_router.RoutedModel

Evaluates strict table accuracy (via chatbi_eval.judge), latency, token usage, escalation rate,
and estimated API cost on Olist dev-clear tasks (never touches sealed test.jsonl).
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import Status, Table
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import ASSETS_ROOT, PROJECT_ROOT, Catalog
from chatbi.model_router import RoutedModel
from chatbi.models import HTTPModel
from chatbi.orchestration.runtime import Limits, Runtime
from chatbi.orchestration.tools import Tools
from chatbi_eval.judge import compare
from chatbi_eval.reference import reference_sql
from chatbi_eval.tasks import load_tasks

# Approximate Alibaba Bailian RMB per 1M tokens (blended reference for relative cost comparison)
COST_RMB_PER_1M = {
    "qwen-flash": (0.15, 1.50),
    "qwen-plus": (0.80, 2.00),
    "qwen-max": (2.40, 9.60),
}


def _estimate_cost_rmb(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_p, out_p = COST_RMB_PER_1M.get(model_name, (1.0, 3.0))
    return (prompt_tokens * in_p + completion_tokens * out_p) / 1_000_000.0


def _build_arm_model(arm: str, base: str, key: str):
    if arm == "routed_flash_to_max":
        return RoutedModel(
            fast_model=HTTPModel(base_url=base, key=key, model="qwen-flash"),
            strong_model=HTTPModel(base_url=base, key=key, model="qwen-max"),
            fallback_models=[HTTPModel(base_url=base, key=key, model="qwen-plus")],
            fast_name="qwen-flash",
            strong_name="qwen-max",
            escalate_after_steps=3,
        )
    return HTTPModel(base_url=base, key=key, model=arm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-model & ModelRouter Pareto evaluation on dev-clear.")
    parser.add_argument("--database", default="var/olist_full.duckdb")
    parser.add_argument("--limit", type=int, default=0, help="Max tasks per arm (0 = all matching).")
    parser.add_argument("--difficulty", default="", help="Optional difficulty filter: easy, medium, hard.")
    parser.add_argument("--output", default="model-routing-pareto-summary.json", help="Output JSON filename under evaluation/results/.")
    parser.add_argument(
        "--arms",
        default="qwen-flash,qwen-plus,qwen-max,routed_flash_to_max",
        help="Comma-separated model arms to evaluate.",
    )
    args = parser.parse_args()

    load_dotenv(override=True)
    base = os.getenv("CHATBI_API_BASE")
    key = os.getenv("CHATBI_API_KEY")
    if not (base and key):
        raise SystemExit("CHATBI_API_BASE / CHATBI_API_KEY not configured in .env")

    db_path = Path(args.database)
    if not db_path.exists():
        db_path = Path("var/olist.duckdb")
    if not db_path.exists():
        raise SystemExit(f"Database not found: {args.database}")

    tasks = load_tasks(PROJECT_ROOT / "evaluation" / "frozen" / "v1", split="dev")
    if args.difficulty:
        tasks = [t for t in tasks if t.get("difficulty") == args.difficulty]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    cat = Catalog()
    ref_db = Database(str(db_path))
    retriever = HybridRetriever(cat, knowledge_dir=ASSETS_ROOT / "knowledge")

    # Pre-execute gold SQLs once via reference DB
    expected_tables: dict[str, Table] = {}
    for t in tasks:
        expected_tables[t["id"]] = ref_db.execute(reference_sql(t["sql"]))

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_summaries = []

    for arm in arms:
        passed = 0
        total_tokens = 0
        total_latency = 0.0
        total_steps = 0
        total_cost = 0.0
        escalations = 0
        routing_calls = 0
        task_details = []

        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / f"{arm}.sqlite")
            db = Database(str(db_path))
            tools = Tools(db, cat, store, knowledge_dir=ASSETS_ROOT / "knowledge", retriever=retriever, policy="cached_planned")

            for t in tasks:
                model = _build_arm_model(arm, base, key)
                rt = Runtime(
                    model,
                    tools,
                    store,
                    limits=Limits(steps=12, tokens=45_000, seconds=90.0),
                    context_mode="hybrid",
                    ambiguity_gate=False,
                )
                t0 = time.monotonic()
                st = rt.turn(f"{arm}_{t['id']}", t["clear"])
                dt = time.monotonic() - t0
                ok = False
                reason = str(st.status)
                if st.status == Status.COMPLETED and st.final and st.final.get("artifact"):
                    art = store.get(st.session_id, st.final["artifact"])
                    actual_tbl = Table.model_validate(art["table"])
                    cmp = compare(actual_tbl, expected_tables[t["id"]], ordered=bool(t.get("ordered", False)), column_mode="names")
                    ok = bool(cmp["passed"])
                    reason = cmp["reason"]

                # Aggregate token/cost from model events
                events = store.events(st.session_id)
                task_cost = 0.0
                model_events = [e for e in events if e.get("type") == "model"]
                for idx, ev in enumerate(model_events):
                    u = ev.get("usage") or {}
                    pt = int(u.get("prompt_tokens", ev.get("tokens", 0)))
                    ct = int(u.get("completion_tokens", 0))
                    if arm == "routed_flash_to_max" and isinstance(model, RoutedModel) and idx < len(model.routing_log):
                        used_model = model.routing_log[idx]["selected"]
                    else:
                        used_model = arm
                    task_cost += _estimate_cost_rmb(used_model, pt, ct)

                if isinstance(model, RoutedModel):
                    routing_calls += len(model.routing_log)
                    escalations += sum(1 for r in model.routing_log if r["escalated"])

                if ok:
                    passed += 1
                total_tokens += st.tokens
                total_latency += dt
                total_steps += st.steps
                total_cost += task_cost
                task_details.append({"id": t["id"], "passed": ok, "reason": reason, "steps": st.steps, "tokens": st.tokens, "latency_s": round(dt, 2)})

        n = len(tasks)
        arm_summaries.append(
            {
                "arm": arm,
                "passed": passed,
                "total": n,
                "accuracy": round(passed / max(1, n), 4),
                "avg_steps": round(total_steps / max(1, n), 2),
                "avg_tokens": round(total_tokens / max(1, n), 1),
                "avg_latency_s": round(total_latency / max(1, n), 2),
                "est_cost_rmb": round(total_cost, 5),
                "escalation_rate": round(escalations / max(1, routing_calls), 4) if routing_calls else None,
                "details": task_details,
            }
        )
        print(
            f"[{arm:20s}] acc={passed}/{n} ({passed/n*100:.1f}%) | avg_steps={total_steps/n:.2f} "
            f"| avg_tok={total_tokens/n:,.0f} | avg_lat={total_latency/n:.2f}s | est_cost=¥{total_cost:.5f}"
        )

    out_path = PROJECT_ROOT / "evaluation" / "results" / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "benchmark": f"olist_dev_clear_{args.difficulty or 'all'}",
                "difficulty": args.difficulty or "all",
                "limit": len(tasks),
                "arms": arm_summaries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
