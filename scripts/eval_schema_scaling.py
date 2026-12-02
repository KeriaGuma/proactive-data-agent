"""Schema Scaling Stress Benchmark (Noise Schema Injection: 9 -> 209 tables).

Demonstrates why full-schema prompting breaks down at enterprise scale (100+ tables) while
Hybrid RAG (BM25 + Vector + RRF) + Foreign-Key Shortest-Path Closure keeps context size O(1)
and maintains high table-set recall.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.guardrails.semantics import ASSETS_ROOT, PROJECT_ROOT, Catalog

from eval_retrieval import RETRIEVAL_CASES, _is_fk_connected

DOMAINS = [
    ("erp", "企业资源计划财务总账凭证", ["ledger_id", "voucher_no", "account_code", "debit_amt", "credit_amt", "fiscal_period", "cost_center"]),
    ("crm", "客户关系线索商机拜访记录", ["lead_id", "account_id", "owner_id", "stage_code", "expected_amount", "followup_date", "channel_src"]),
    ("wms", "仓储物流波次拣货库位盘点", ["warehouse_id", "bin_code", "sku_id", "batch_no", "qty_on_hand", "locked_qty", "inbound_ts"]),
    ("hr", "人力资源组织考勤薪酬绩效", ["emp_id", "dept_id", "job_grade", "base_salary", "bonus_amt", "attendance_days", "eval_score"]),
    ("ads", "广告投放计划素材曝光点击", ["campaign_id", "adgroup_id", "creative_id", "impressions", "clicks", "ad_spend", "conv_count"]),
]


def _estimate_tokens(text: str) -> int:
    # Conservative char-to-token approximation (~3.2 chars/token for mixed CN/EN JSON)
    return max(1, int(len(text) / 3.2))


def _inject_noise_tables(base_catalog: Catalog, n_noise: int) -> Catalog:
    cat = copy.deepcopy(base_catalog)
    entities = cat.schema_graph.setdefault("entities", {})
    for i in range(n_noise):
        prefix, desc_cn, cols = DOMAINS[i % len(DOMAINS)]
        tname = f"dwd_{prefix}_fact_{i:03d}"
        entities[tname] = {
            "grain": f"one row per {prefix} event {i}",
            "role": "auxiliary_fact",
            "description": f"{desc_cn}明细表 #{i}（用于模拟企业百表级数仓干扰）",
            "columns": [f"{c}_{i}" for c in cols],
            "foreign_keys": [],
        }
    return cat


def run_scaling_benchmark(noise_levels: tuple[int, ...] = (0, 50, 100, 200)) -> dict:
    base_cat = Catalog()
    results = []

    for n_noise in noise_levels:
        cat = _inject_noise_tables(base_cat, n_noise)
        total_tables = len(cat.schema_graph.get("entities", {}))
        full_schema_json = json.dumps(cat.schema_graph, ensure_ascii=False, separators=(",", ":"))
        full_prompt_tokens = _estimate_tokens(full_schema_json)

        retriever = HybridRetriever(cat, knowledge_dir=ASSETS_ROOT / "knowledge")
        full_recall = 0
        fk_joinable = 0
        metric_recall = 0
        rag_tokens_list = []

        for case in RETRIEVAL_CASES:
            bundle = retriever.retrieve(case["q"], top_tables=4, top_metrics=4, top_chunks=2)
            got_tables = {(t.get("table") or t.get("name")) if isinstance(t, dict) else str(t) for t in bundle.tables}
            got_metrics = {(m.get("id") or m.get("name")) if isinstance(m, dict) else str(m) for m in bundle.metrics}
            if case["tables"] <= got_tables:
                full_recall += 1
            if case["tables"] <= got_tables and _is_fk_connected(case["tables"], cat.schema_graph):
                fk_joinable += 1
            if case["metric"] in got_metrics:
                metric_recall += 1
            rag_payload = json.dumps({"tables": bundle.tables, "metrics": bundle.metrics}, ensure_ascii=False, separators=(",", ":"))
            rag_tokens_list.append(_estimate_tokens(rag_payload))

        avg_rag_tokens = round(sum(rag_tokens_list) / len(rag_tokens_list), 1)
        reduction_pct = round((1.0 - avg_rag_tokens / max(1, full_prompt_tokens)) * 100.0, 1)
        results.append(
            {
                "noise_tables": n_noise,
                "total_tables": total_tables,
                "full_schema_prompt_tokens": full_prompt_tokens,
                "hybrid_rag_avg_tokens": avg_rag_tokens,
                "token_reduction_pct": reduction_pct,
                "table_set_recall": round(full_recall / len(RETRIEVAL_CASES), 4),
                "fk_joinable_rate": round(fk_joinable / len(RETRIEVAL_CASES), 4),
                "metric_recall_at_4": round(metric_recall / len(RETRIEVAL_CASES), 4),
            }
        )
    return {"benchmark": "schema_scaling_noise_injection", "cases": len(RETRIEVAL_CASES), "levels": results}


def main() -> None:
    report = run_scaling_benchmark()
    out_path = PROJECT_ROOT / "evaluation" / "results" / "schema-scaling-summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("| Total Tables | Full-Schema Prompt Tokens | Hybrid RAG + FK Tokens | Token Reduction | Table-Set Recall | Metric Recall@4 |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in report["levels"]:
        print(
            f"| {r['total_tables']} | {r['full_schema_prompt_tokens']:,} | {r['hybrid_rag_avg_tokens']:,.0f} "
            f"| {r['token_reduction_pct']}% | {r['table_set_recall']*100:.1f}% | {r['metric_recall_at_4']*100:.1f}% |"
        )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
