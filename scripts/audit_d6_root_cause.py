"""Post-hoc objective Root-Cause Hit@1 evaluation over frozen Exp-2 (D6) trajectories.

Computes ground-truth 1st-order and 2nd-order orthogonal root-cause contributors directly
from DuckDB without modifying or re-running any frozen model trajectories.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from decimal import Decimal
from pathlib import Path

from chatbi.contracts import AnalysisGoal
from chatbi.engine.storage import dumps
from chatbi.guardrails.semantics import PROJECT_ROOT
from chatbi_eval.run_d6 import _ref_query, load_investigation_tasks

CANDIDATE_DIMS = ("buyer_state", "seller_state", "category")


def _top_contributor_for_dim(
    db_path: str,
    goal: AnalysisGoal,
    scope_states: list[str] | None,
    dim: str,
    filters: dict[str, str],
) -> tuple[str | None, Decimal]:
    old_map = {k: Decimal(str(v or 0)) for k, v in _ref_query(db_path, goal, goal.before, scope_states, dim, filters) if k is not None}
    new_map = {k: Decimal(str(v or 0)) for k, v in _ref_query(db_path, goal, goal.after, scope_states, dim, filters) if k is not None}
    keys = set(old_map) | set(new_map)
    if not keys:
        return None, Decimal(0)
    best_key = max(keys, key=lambda k: (abs(new_map.get(k, Decimal(0)) - old_map.get(k, Decimal(0))), str(k)))
    best_delta = new_map.get(best_key, Decimal(0)) - old_map.get(best_key, Decimal(0))
    return str(best_key), best_delta


def oracle_root_causes(db_path: str, task: dict) -> dict:
    """Compute ground-truth 1st-order and 2nd-order orthogonal drivers for a two-period task."""
    goal = AnalysisGoal.model_validate(task["input"]["goal"])
    dep = task.get("department")
    scope_states = [dep.upper()] if dep else None
    base_filters = dict(goal.filters or {})

    # Available dimensions not already pinned to a single value by goal.filters or single-state tenant scope
    avail_dims = [
        d
        for d in CANDIDATE_DIMS
        if d not in base_filters and not (d == "buyer_state" and scope_states and len(scope_states) == 1)
    ]

    d1_tops: dict[str, dict] = {}
    for d1 in avail_dims:
        k1, delta1 = _top_contributor_for_dim(db_path, goal, scope_states, d1, base_filters)
        if k1 is not None and delta1 != 0:
            d1_tops[d1] = {"key": k1, "delta": str(delta1), "abs_delta": abs(delta1)}

    # Global #1 1st-order contributor across all open dimensions
    global_d1 = max(d1_tops.items(), key=lambda kv: kv[1]["abs_delta"])[0] if d1_tops else None

    # Valid 2nd-order orthogonal root-cause pairs: drilling into a #1 d1 contributor along any orthogonal d2
    d2_pairs: set[tuple[str, str, str, str]] = set()
    for d1, info1 in d1_tops.items():
        k1 = info1["key"]
        sub_filters = {**base_filters, d1: k1}
        for d2 in avail_dims:
            if d2 == d1:
                continue
            k2, delta2 = _top_contributor_for_dim(db_path, goal, scope_states, d2, sub_filters)
            if k2 is not None and delta2 != 0:
                d2_pairs.add((d1, k1, d2, k2))

    return {
        "d1_tops": {k: {"key": v["key"], "delta": v["delta"]} for k, v in d1_tops.items()},
        "global_top_d1": (global_d1, d1_tops[global_d1]["key"]) if global_d1 else None,
        "valid_d2_tuples": sorted(d2_pairs),
    }


def evaluate_report_root_cause(report: dict, base_filters: dict[str, str], oracle: dict) -> dict[str, bool]:
    breakdowns = report.get("dimension_breakdowns") or []
    d1_tops = oracle["d1_tops"]
    valid_d2 = {tuple(x) for x in oracle["valid_d2_tuples"]}

    hit_d1 = False
    hit_d2 = False

    for bd in breakdowns:
        dim = bd.get("dimension")
        depth = bd.get("depth", 1)
        flt = bd.get("filters") or {}
        top_rows = bd.get("top_rows") or []
        surfaced_keys = {str(r[0]) for r in top_rows[:3] if r and r[0] is not None}

        if depth == 1 and dim in d1_tops and d1_tops[dim]["key"] in surfaced_keys:
            hit_d1 = True
        if depth >= 2:
            added = {k: str(v) for k, v in flt.items() if k not in base_filters}
            if len(added) == 1:
                d1, k1 = next(iter(added.items()))
                for k2 in surfaced_keys:
                    if (d1, k1, dim, k2) in valid_d2:
                        hit_d2 = True
                        break

    return {"hit_1st_order": hit_d1, "hit_2nd_order": hit_d2}


def audit_split(run_dir: Path, tasks: list[dict], db_path: str) -> dict:
    arms = ("query_summarize", "fixed_drilldown", "autonomous")
    inv_tasks = [t for t in tasks if t["expected_outcome"] == "numeric" and t["family"] != "quick"]
    non_sparse_tasks = [t for t in inv_tasks if t["family"] != "sparse"]

    oracles = {t["id"]: oracle_root_causes(db_path, t) for t in inv_tasks}
    summary_raw = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    enriched_arms: dict[str, dict] = {}
    for arm in arms:
        d1_hits = 0
        d2_hits = 0
        for t in inv_tasks:
            state_db = run_dir / arm / t["id"] / "state.sqlite"
            con = sqlite3.connect(state_db)
            row = con.execute("SELECT state FROM sessions LIMIT 1").fetchone()
            con.close()
            st = json.loads(row[0]) if row else {}
            rep = (st.get("final") or {}).get("report") or {}
            base_filters = dict((t["input"]["goal"].get("filters")) or {})
            score = evaluate_report_root_cause(rep, base_filters, oracles[t["id"]])
            if score["hit_1st_order"]:
                d1_hits += 1
            if t["family"] != "sparse" and score["hit_2nd_order"]:
                d2_hits += 1

        n_inv = len(inv_tasks) or 1
        n_non_sparse = len(non_sparse_tasks) or 1
        orig = summary_raw["arms"][arm]
        enriched_arms[arm] = {
            **orig,
            "non_sparse_investigation_cases": len(non_sparse_tasks),
            "root_cause_1st_order_hits": d1_hits,
            "root_cause_1st_order_recall": round(d1_hits / n_inv, 4),
            "root_cause_2nd_order_hits": d2_hits,
            "root_cause_2nd_order_recall_non_sparse": round(d2_hits / n_non_sparse, 4),
        }

    return {
        "split": summary_raw["split"],
        "model": summary_raw["model"],
        "evaluation_note": "Post-hoc deterministic DuckDB Oracle root-cause recall over frozen trajectories (0 new LLM calls).",
        "arms": enriched_arms,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audit frozen Exp-2 D6 trajectories with Oracle Root-Cause Recall")
    p.add_argument("--database", required=True, help="Path to frozen olist.duckdb")
    p.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "var/runs")
    p.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "evaluation/results")
    args = p.parse_args()
    import sys
    import duckdb
    with duckdb.connect(args.database, read_only=True) as _chk:
        _ord_cnt = _chk.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    if _ord_cnt < 10_000:
        print(
            f"[WARNING] Database {args.database!r} has only {_ord_cnt} orders (synthetic demo DB). "
            "Frozen Exp-2 trajectories were recorded on full Olist (~99,441 orders); Oracle recall will differ.",
            file=sys.stderr,
        )

    dev_tasks = load_investigation_tasks("dev")
    holdout_tasks = load_investigation_tasks("holdout", allow_holdout=True)

    dev_enriched = audit_split(args.runs_root / "exp2-d6-dev", dev_tasks, args.database)
    holdout_enriched = audit_split(args.runs_root / "exp2-d6-holdout", holdout_tasks, args.database)

    (args.results_dir / "exp2-d6-dev-root-cause.json").write_text(dumps(dev_enriched) + "\n", encoding="utf-8")
    (args.results_dir / "exp2-d6-holdout-root-cause.json").write_text(dumps(holdout_enriched) + "\n", encoding="utf-8")
    print("DEV ROOT-CAUSE AUDIT:\n", dumps(dev_enriched))
    print("HOLDOUT ROOT-CAUSE AUDIT:\n", dumps(holdout_enriched))


if __name__ == "__main__":
    main()
