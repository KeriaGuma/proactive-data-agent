"""Post-hoc Enterprise RCA Audit over frozen D6 trajectories (0 new LLM calls).

Evaluates trajectories across 3 industry-aligned Data-Agent RCA pillars:
1. Root-Cause Localization: Hit@1, Hit@3, Recall@3, MRR, Same-Sign Hit@3, Adtributor Top-3 Hit
   (1st-order and 2nd-order orthogonal subgroups, computed deterministically from DuckDB).
2. Groundedness & Faithfulness (Red-Line Gate):
   - Structured numeric verification rate
   - Narrative number grounding rate & zero numeric hallucination rate (tracing every report figure to SQLite artifacts)
   - Zero extrinsic causal fabrication rate (detecting ungrounded claims of ads/promos/competitors)
   - Boundary / OOD refusal accuracy & overall Faithfulness Pass Rate
3. Efficiency & Cost:
   - Avg DB queries & steps
   - P50 / P95 end-to-end latency & SLA pass rates (quick <= 5s, RCA <= 30s)
   - Token consumption & estimated per-case USD/CNY cost
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import duckdb

from chatbi.engine.storage import dumps
from chatbi.guardrails.semantics import PROJECT_ROOT
from chatbi_eval.rca_metrics import (
    compute_rca_oracle,
    evaluate_faithfulness,
    evaluate_root_cause_localization,
    summarize_efficiency_and_cost,
)
from chatbi_eval.run_d6 import load_investigation_tasks

# Backward-compatible aliases
oracle_root_causes = compute_rca_oracle
evaluate_report_root_cause = evaluate_root_cause_localization


def _load_session_and_artifacts(state_db: Path) -> tuple[dict, list[dict]]:
    con = sqlite3.connect(state_db)
    try:
        row = con.execute("SELECT state FROM sessions LIMIT 1").fetchone()
        st = json.loads(row[0]) if row else {}
        art_rows = con.execute(
            "SELECT payload FROM artifacts WHERE kind = 'analysis_evidence'"
        ).fetchall()
        artifacts = [json.loads(r[0]) for r in art_rows]
    finally:
        con.close()
    return st, artifacts


def audit_split(run_dir: Path, tasks: list[dict], db_path: str) -> dict:
    summary_raw = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    arms = tuple(summary_raw["arms"].keys())
    model_name = summary_raw.get("model", "deepseek-chat")

    # Map per-case verified flag from results.jsonl if available
    verified_map: dict[tuple[str, str], bool] = {}
    results_jsonl = run_dir / "results.jsonl"
    if results_jsonl.exists():
        for line in results_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                verified_map[(r["arm"], r["id"])] = bool(r.get("verified", False))

    inv_tasks = [t for t in tasks if t["expected_outcome"] == "numeric" and t["family"] != "quick"]
    non_sparse_tasks = [t for t in inv_tasks if t["family"] != "sparse"]
    numeric_tasks = [t for t in tasks if t["expected_outcome"] == "numeric"]
    boundary_tasks = [t for t in tasks if t["expected_outcome"] in {"waiting", "not_answerable"}]

    oracles = {t["id"]: compute_rca_oracle(db_path, t, top_k=3) for t in inv_tasks}

    enriched_arms: dict[str, dict] = {}
    for arm in arms:
        d1_legacy_hits = 0
        d1_hit1 = 0
        d1_hit3 = 0
        d1_rec3_sum = 0.0
        d1_mrr_sum = 0.0

        d2_legacy_hits = 0
        d2_hit1 = 0
        d2_hit3 = 0
        d2_same_sign_hit3 = 0
        d2_adt_hit3 = 0
        d2_rec3_sum = 0.0
        d2_mrr_sum = 0.0

        tot_nar_nums = 0
        tot_nar_ok = 0
        zero_num_hal_cases = 0
        zero_fab_cases = 0
        boundary_ok_cases = 0
        faithfulness_pass_cases = 0
        faithfulness_diagnostics: list[dict] = []

        eff_records: list[dict] = []

        for t in tasks:
            state_db = run_dir / arm / t["id"] / "state.sqlite"
            st, artifacts = _load_session_and_artifacts(state_db)
            rep = (st.get("final") or {}).get("report") or {}
            verified = verified_map.get((arm, t["id"]), True)

            # Pillar 2: Faithfulness
            faith = evaluate_faithfulness(t, rep, verified, artifacts=artifacts)
            if t["expected_outcome"] == "numeric":
                tot_nar_nums += faith["narrative_numbers_total"]
                tot_nar_ok += faith["narrative_numbers_grounded"]
                if faith["zero_numeric_hallucination"]:
                    zero_num_hal_cases += 1
                if faith["zero_extrinsic_fabrication"]:
                    zero_fab_cases += 1
                if not faith["faithfulness_pass"]:
                    faithfulness_diagnostics.append(
                        {
                            "id": t["id"],
                            "ungrounded_numbers": faith["ungrounded_numbers"],
                            "fabrication_violations": faith["fabrication_violations"],
                        }
                    )
            else:
                if faith["boundary_refusal_correct"]:
                    boundary_ok_cases += 1
            if faith["faithfulness_pass"]:
                faithfulness_pass_cases += 1

            # Pillar 3: Efficiency & Cost record
            eff_records.append(
                {
                    "id": t["id"],
                    "family": t["family"],
                    "expected_outcome": t["expected_outcome"],
                    "db_queries": rep.get("database_executions", 0),
                    "steps": int(st.get("steps", 0) or 0),
                    "tokens": int(st.get("tokens", 0) or 0),
                    "elapsed_s": float(st.get("elapsed", 0.0) or 0.0),
                }
            )

            # Pillar 1: Localization (on two-period investigation tasks)
            if t["id"] in oracles:
                base_filters = dict((t["input"]["goal"].get("filters")) or {})
                score = evaluate_root_cause_localization(rep, base_filters, oracles[t["id"]], k=3)
                if score["hit_1st_order"]:
                    d1_legacy_hits += 1
                if score["hit_1st_at_1"]:
                    d1_hit1 += 1
                if score["hit_1st_at_3"]:
                    d1_hit3 += 1
                d1_rec3_sum += score["recall_1st_at_3"]
                d1_mrr_sum += score["mrr_1st"]

                if t["family"] != "sparse":
                    if score["hit_2nd_order"]:
                        d2_legacy_hits += 1
                    if score["hit_2nd_at_1"]:
                        d2_hit1 += 1
                    if score["hit_2nd_at_3"]:
                        d2_hit3 += 1
                    if score["hit_2nd_same_sign_at_3"]:
                        d2_same_sign_hit3 += 1
                    if score["hit_2nd_adtributor_at_3"]:
                        d2_adt_hit3 += 1
                    d2_rec3_sum += score["recall_2nd_at_3"]
                    d2_mrr_sum += score["mrr_2nd"]

        n_all = len(tasks) or 1
        n_inv = len(inv_tasks) or 1
        n_ns = len(non_sparse_tasks) or 1
        n_num = len(numeric_tasks) or 1
        n_bnd = len(boundary_tasks) or 1

        orig = summary_raw["arms"][arm]
        enriched_arms[arm] = {
            **orig,
            # Legacy v2 fields preserved for backward compatibility
            "non_sparse_investigation_cases": len(non_sparse_tasks),
            "root_cause_1st_order_hits": d1_legacy_hits,
            "root_cause_1st_order_recall": round(d1_legacy_hits / n_inv, 4),
            "root_cause_2nd_order_hits": d2_legacy_hits,
            "root_cause_2nd_order_recall_non_sparse": round(d2_legacy_hits / n_ns, 4),
            # Enterprise Pillar 1: Localization
            "localization": {
                "d1_cases": len(inv_tasks),
                "d1_hit_at_1": round(d1_hit1 / n_inv, 4),
                "d1_hit_at_3": round(d1_hit3 / n_inv, 4),
                "d1_recall_at_3": round(d1_rec3_sum / n_inv, 4),
                "d1_mrr": round(d1_mrr_sum / n_inv, 4),
                "d2_non_sparse_cases": len(non_sparse_tasks),
                "d2_strict_v2_hits": d2_legacy_hits,
                "d2_strict_v2_hit_rate": round(d2_legacy_hits / n_ns, 4),
                "d2_hit_at_1": round(d2_hit1 / n_ns, 4),
                "d2_hit_at_3": round(d2_hit3 / n_ns, 4),
                "d2_same_sign_hit_at_3": round(d2_same_sign_hit3 / n_ns, 4),
                "d2_adtributor_hit_at_3": round(d2_adt_hit3 / n_ns, 4),
                "d2_recall_at_3": round(d2_rec3_sum / n_ns, 4),
                "d2_mrr": round(d2_mrr_sum / n_ns, 4),
            },
            # Enterprise Pillar 2: Groundedness & Faithfulness (Red-Line)
            "faithfulness": {
                "structured_numeric_verified_rate": orig.get("verified_rate", 1.0),
                "narrative_numbers_total": tot_nar_nums,
                "narrative_numbers_grounded": tot_nar_ok,
                "narrative_number_grounding_rate": round(tot_nar_ok / tot_nar_nums, 4) if tot_nar_nums else 1.0,
                "zero_numeric_hallucination_rate": round(zero_num_hal_cases / n_num, 4),
                "zero_extrinsic_fabrication_rate": round(zero_fab_cases / n_num, 4),
                "boundary_refusal_rate": round(boundary_ok_cases / n_bnd, 4) if boundary_tasks else None,
                "faithfulness_pass_rate": round(faithfulness_pass_cases / n_all, 4),
                "diagnostics_sample": faithfulness_diagnostics[:5],
            },
            # Enterprise Pillar 3: Efficiency & Cost
            "efficiency_and_cost": summarize_efficiency_and_cost(eff_records, model_name),
        }

    return {
        "suite": summary_raw.get("suite", "v2"),
        "split": summary_raw["split"],
        "model": model_name,
        "evaluation_note": (
            "Post-hoc Enterprise 3-Pillar RCA Audit over frozen trajectories (0 new LLM calls): "
            "Localization (Hit@1/Hit@3/Recall@3/MRR/Adtributor), Faithfulness Red-Line (number grounding + zero causal fabrication), "
            "and Efficiency/Cost (P50/P95 latency, SLA, USD/CNY cost)."
        ),
        "arms": enriched_arms,
    }


def _print_compact_summary(label: str, audit: dict) -> None:
    print(f"\n=== {label} ({audit['suite']}/{audit['split']}, model={audit['model']}) ===")
    for arm, data in audit["arms"].items():
        loc = data["localization"]
        faith = data["faithfulness"]
        eff = data["efficiency_and_cost"]
        print(
            f"  [{arm}] "
            f"D2 Hit@1={loc['d2_hit_at_1']:.1%} | D2 Hit@3={loc['d2_hit_at_3']:.1%} | "
            f"D2 Recall@3={loc['d2_recall_at_3']:.1%} | Adtributor@3={loc['d2_adtributor_hit_at_3']:.1%} | "
            f"MRR={loc['d2_mrr']:.3f} || "
            f"NumGround={faith['narrative_number_grounding_rate']:.1%} ({faith['narrative_numbers_grounded']}/{faith['narrative_numbers_total']}) | "
            f"ZeroFab={faith['zero_extrinsic_fabrication_rate']:.1%} | RedLinePass={faith['faithfulness_pass_rate']:.1%} || "
            f"DB={eff['avg_db_queries_on_inv']} | Steps={eff['avg_steps_on_inv']} | "
            f"Inv P50/P95={eff['latency_s_inv']['p50']}s/{eff['latency_s_inv']['p95']}s (SLA={eff['latency_s_inv']['sla_pass_rate']:.1%}) | "
            f"Cost/inv=¥{eff['avg_cost_cny_on_inv']:.4f}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Audit frozen D6 trajectories with Enterprise 3-Pillar RCA Metrics")
    p.add_argument("--database", required=True, help="Path to frozen olist_full.duckdb")
    p.add_argument("--suite", choices=["v2", "v3"], default="v2")
    p.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "var/runs")
    p.add_argument("--dev-dir", type=Path, default=None, help="Override dev run directory")
    p.add_argument("--holdout-dir", type=Path, default=None, help="Override holdout run directory")
    p.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "evaluation/results")
    args = p.parse_args()

    with duckdb.connect(args.database, read_only=True) as _chk:
        _ord_cnt = _chk.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    if _ord_cnt < 10_000:
        print(
            f"[WARNING] Database {args.database!r} has only {_ord_cnt} orders (synthetic demo DB). "
            "Frozen Exp-2 trajectories were recorded on full Olist (~99,441 orders); Oracle recall will differ.",
            file=sys.stderr,
        )

    dev_tasks = load_investigation_tasks("dev", suite=args.suite)
    holdout_tasks = load_investigation_tasks("holdout", allow_holdout=True, suite=args.suite)

    dev_run_dir = args.dev_dir or (args.runs_root / ("exp2-d6-dev" if args.suite == "v2" else "exp2-d6-v3-dev"))
    holdout_run_dir = args.holdout_dir or (args.runs_root / ("exp2-d6-holdout" if args.suite == "v2" else "exp2-d6-v3-holdout"))

    prefix = "exp2-d6" if args.suite == "v2" else "exp2-d6-v3"
    if dev_run_dir.exists():
        dev_enriched = audit_split(dev_run_dir, dev_tasks, args.database)
        (args.results_dir / f"{prefix}-dev-root-cause.json").write_text(dumps(dev_enriched) + "\n", encoding="utf-8")
        _print_compact_summary("DEV AUDIT", dev_enriched)
    if holdout_run_dir.exists():
        holdout_enriched = audit_split(holdout_run_dir, holdout_tasks, args.database)
        (args.results_dir / f"{prefix}-holdout-root-cause.json").write_text(dumps(holdout_enriched) + "\n", encoding="utf-8")
        _print_compact_summary("HOLDOUT AUDIT", holdout_enriched)


if __name__ == "__main__":
    main()
