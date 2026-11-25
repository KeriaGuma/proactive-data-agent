"""Exp-2 (D6) 3-Arm Root-Cause Investigation Benchmark CLI with independent DuckDB numeric verification."""
from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path

import duckdb
from dotenv import load_dotenv
from sqlglot import exp

from chatbi.context.embeddings import HTTPEmbedder
from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import AnalysisGoal, Status, TenantScope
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


def _ref_query(db_path: str, goal: AnalysisGoal, period, scope_states: list[str] | None = None, dimension: str | None = None, filters: dict | None = None):
    amount = {
        "item_sales": "SUM(i.price)",
        "gmv": "SUM(i.price + i.freight_value)",
        "orders": "COUNT(DISTINCT o.order_id)",
        "aov": "SUM(i.price + i.freight_value) / NULLIF(COUNT(DISTINCT o.order_id), 0)",
        "buyers": "COUNT(DISTINCT c.customer_unique_id)",
        "paid_amount": "SUM(pay.payment_value)",
    }[goal.metric]
    fields = {"buyer_state": "c.customer_state", "seller_state": "s.seller_state", "category": "p.product_category_name"}
    eff_filters = goal.filters if filters is None else filters
    clauses = [
        "o.order_status NOT IN ('canceled', 'unavailable')",
        "EXISTS (SELECT 1 FROM order_items ii WHERE ii.order_id = o.order_id)",
        f"o.order_purchase_timestamp >= {exp.Literal.string(period.start).sql()}",
        f"o.order_purchase_timestamp < {exp.Literal.string(period.end).sql()}",
    ]
    for k, v in eff_filters.items():
        clauses.append(f"{fields[k]} = {exp.Literal.string(v).sql()}")
    if scope_states:
        in_list = ", ".join(exp.Literal.string(v).sql() for v in scope_states)
        clauses.append(f"c.customer_state IN ({in_list})")
    joins = "orders o JOIN customers c USING (customer_id)"
    if goal.metric in {"item_sales", "gmv", "aov"} or dimension in {"category", "seller_state"} or (set(eff_filters) & {"category", "seller_state"}):
        joins += " JOIN order_items i USING (order_id) LEFT JOIN products p USING (product_id) JOIN sellers s USING (seller_id)"
    if goal.metric == "paid_amount":
        joins += " JOIN order_payments pay USING (order_id)"
    select = (f"{fields[dimension]} AS dim, " if dimension else "") + f"{amount} AS val"
    sql = f"SELECT {select} FROM {joins} WHERE " + " AND ".join(clauses) + (" GROUP BY 1" if dimension else "")
    with Database(db_path).connect() as c:
        return c.execute(sql).fetchall()


def _num_eq(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(Decimal(str(a)) - Decimal(str(b))) <= Decimal("0.000001")


def verify_investigation_outcome(task: dict, state, store: Store, sid: str, db_path: str, scope_states: list[str] | None) -> bool:
    expected_outcome = task["expected_outcome"]
    if expected_outcome == "waiting":
        return state.status == Status.WAITING and state.steps == 0
    rep = (state.final or {}).get("report") or {}
    if expected_outcome == "not_answerable":
        return state.status == Status.COMPLETED and rep.get("stop_reason") in {"not_answerable", "not_ready"} and rep.get("database_executions", 0) == 0
    if state.status != Status.COMPLETED or not rep.get("overview_rows"):
        return False
    goal = AnalysisGoal.model_validate(task["input"]["goal"])
    periods = [goal.after] if goal.before is None else [goal.before, goal.after]
    exp_vals = [_ref_query(db_path, goal, p, scope_states)[0][0] for p in periods]
    ov_rows = rep["overview_rows"]
    if len(ov_rows) != len(exp_vals) or not all(_num_eq(r[3], w) for r, w in zip(ov_rows, exp_vals)):
        return False
    for dim_entry in rep.get("dimension_breakdowns", []):
        art = store.get(sid, dim_entry["artifact"])
        dim = dim_entry["dimension"]
        flt = dim_entry.get("filters", {})
        old_map = dict(_ref_query(db_path, goal, goal.before, scope_states, dim, flt))
        new_map = dict(_ref_query(db_path, goal, goal.after, scope_states, dim, flt))
        actual_map = {r[0]: r[1:4] for r in art["table"]["rows"]}
        keys = set(old_map) | set(new_map)
        if set(actual_map) != keys:
            return False
        for k in keys:
            lv = old_map.get(k) or Decimal(0)
            rv = new_map.get(k) or Decimal(0)
            row_vals = actual_map[k]
            if not (_num_eq(row_vals[0], lv) and _num_eq(row_vals[1], rv) and _num_eq(row_vals[2], rv - lv)):
                return False
    return True


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    p = argparse.ArgumentParser(description="Run D6 3-Arm Root-Cause Investigation Benchmark")
    p.add_argument("--database", default="var/olist.duckdb")
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--arms", nargs="+", choices=["query_summarize", "fixed_drilldown", "autonomous"], default=["query_summarize", "fixed_drilldown", "autonomous"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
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
    jobs = [(task, arm) for task in tasks for arm in args.arms]
    results_map: dict[tuple[str, str], dict] = {}
    write_lock = threading.Lock()

    def run_one(job):
        task, arm = job
        inp = task["input"]
        goal = AnalysisGoal.model_validate(inp["goal"])
        dep = task.get("department")
        scope_states = [dep.upper()] if dep else None
        scope = (
            TenantScope(principal=f"eval_{dep}", department=dep, dimension="buyer_state", allowed_values=scope_states)
            if scope_states
            else TenantScope()
        )
        case_dir = args.output / arm / task["id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        store = Store(case_dir / "state.sqlite")
        db = Database(args.database, tenant_scope=scope, rls_policies=cat.rls_policies)
        retriever = HybridRetriever(cat, knowledge_dir=ASSETS_ROOT / "knowledge", embedder=HTTPEmbedder.from_env(), store=store)
        tools = Tools(db, cat, store, knowledge_dir=ASSETS_ROOT / "knowledge", retriever=retriever, enable_cache=False)
        model = HTTPModel.from_env()
        sid = f"{task['id']}-{arm}"
        prompt = inp["message"]

        try:
            if arm == "query_summarize":
                state = QuerySummarizeRunner(model, tools, store, goal).run(sid, prompt)
            elif arm == "fixed_drilldown":
                state = FixedDrilldownRunner(model, tools, store, goal).run(sid, prompt)
            else:
                state = InvestigationRuntime(model, tools, store, goal).turn(sid, prompt)
            verified = verify_investigation_outcome(task, state, store, sid, args.database, scope_states)
            rep = (state.final or {}).get("report") or {}
            dims = rep.get("dimension_breakdowns", [])
            rec = {
                "id": task["id"],
                "family": task["family"],
                "expected_outcome": task["expected_outcome"],
                "arm": arm,
                "status": state.status.value,
                "verified": verified,
                "db_queries": rep.get("database_executions", 0),
                "dimensions_explored": len(dims),
                "max_depth": max((d.get("depth", 1) for d in dims), default=0),
                "hypotheses_tested": sum(1 for h in rep.get("hypotheses", []) if h.get("status") in {"supported", "rejected"}),
                "tokens": state.tokens,
                "steps": state.steps,
                "error": state.error,
            }
        except Exception as exc:
            rec = {
                "id": task["id"],
                "family": task["family"],
                "expected_outcome": task["expected_outcome"],
                "arm": arm,
                "status": "execution_error",
                "verified": False,
                "db_queries": 0,
                "dimensions_explored": 0,
                "max_depth": 0,
                "hypotheses_tested": 0,
                "tokens": 0,
                "steps": 0,
                "error": f"{type(exc).__name__}: {str(exc)[:600]}",
            }
        with write_lock:
            with (args.output / "results.jsonl").open("a", encoding="utf-8") as f:
                f.write(dumps(rec) + "\n")
            print(dumps({k: rec[k] for k in ("id", "arm", "verified", "db_queries", "max_depth", "hypotheses_tested", "tokens")}), flush=True)
        return (arm, task["id"]), rec

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run_one, j) for j in jobs]
        for fut in as_completed(futures):
            k, rec = fut.result()
            results_map[k] = rec

    summary: dict = {"split": args.split, "model": os.getenv("CHATBI_MODEL", "deepseek-chat"), "arms": {}}
    for arm in args.arms:
        recs = [results_map[(arm, t["id"])] for t in tasks]
        n = len(recs) or 1
        inv_recs = [r for r in recs if r["expected_outcome"] == "numeric" and r["family"] != "quick"]
        n_inv = len(inv_recs) or 1
        summary["arms"][arm] = {
            "cases": len(recs),
            "verified_passed": sum(1 for r in recs if r["verified"]),
            "verified_rate": round(sum(1 for r in recs if r["verified"]) / n, 4),
            "investigation_cases": len(inv_recs),
            "avg_db_queries_on_inv": round(sum(r["db_queries"] for r in inv_recs) / n_inv, 2),
            "avg_dimensions_on_inv": round(sum(r["dimensions_explored"] for r in inv_recs) / n_inv, 2),
            "subgroup_depth2_cases": sum(1 for r in inv_recs if r["max_depth"] >= 2),
            "hypothesis_tested_cases": sum(1 for r in inv_recs if r["hypotheses_tested"] >= 1),
            "avg_tokens": round(sum(r["tokens"] for r in recs) / n, 1),
        }
    (args.output / "summary.json").write_text(dumps(summary) + "\n", encoding="utf-8")
    print(dumps(summary), flush=True)


if __name__ == "__main__":
    main()
