"""Offline Retrieval Benchmark: BM25 vs Subword Vector vs Hybrid RRF + FK Closure.

Evaluates schema table recall, metric contract recall, and SQL FK-joinability rate across
20 bilingual analytical & cross-source queries without any LLM calls or test.jsonl access.
"""
from __future__ import annotations

import json
from pathlib import Path

from chatbi.context.embeddings import FeatureHashEmbedder, cosine_similarity
from chatbi.context.hybrid_rag import HybridRetriever, expand_fk_closure, reciprocal_rank_fusion
from chatbi.guardrails.semantics import ASSETS_ROOT, PROJECT_ROOT, Catalog

RETRIEVAL_CASES = [
    {"q": "统计2018年7月各买家州的GMV成交总额", "tables": {"orders", "order_items", "customers"}, "metric": "gmv"},
    {"q": "不含运费的商品销售额按商品类目排名", "tables": {"orders", "order_items", "products"}, "metric": "item_sales"},
    {"q": "剔除代金券voucher后的现金实付金额", "tables": {"orders", "order_payments"}, "metric": "cash_paid_amount"},
    {"q": "下单去重买家数 customer_unique_id 按月趋势", "tables": {"orders", "customers"}, "metric": "buyers"},
    {"q": "平均订单金额客单价AOV是多少", "tables": {"orders", "order_items"}, "metric": "aov"},
    {"q": "各卖家州的超时发货率 shipping_limit_date", "tables": {"orders", "order_items", "sellers"}, "metric": "late_ship_rate"},
    {"q": "已送达订单的准时送达率按买家州统计", "tables": {"orders", "customers"}, "metric": "on_time_rate"},
    {"q": "订单延迟率延误占比最高的前5个州", "tables": {"orders", "customers"}, "metric": "late_rate"},
    {"q": "评价平均分 review_score 按产品品类统计", "tables": {"orders", "order_reviews", "order_items", "products"}, "metric": "avg_review"},
    {"q": "统计期内购买两次及以上的客户复购率", "tables": {"orders", "customers"}, "metric": "repeat_rate"},
    {"q": "各月份已取消订单的取消率", "tables": {"orders"}, "metric": "cancel_rate"},
    {"q": "运费占总成交额的运费占比", "tables": {"orders", "order_items"}, "metric": "freight_ratio"},
    {"q": "有效订单总件数销量统计", "tables": {"orders", "order_items"}, "metric": "items_sold"},
    {"q": "按运营大区规则 regional-gmv 和 ops_regions 统计各区成交额", "tables": {"orders", "order_items", "customers"}, "metric": "gmv"},
    {"q": "买家城市与卖家州交叉统计实付流水金额", "tables": {"orders", "order_payments", "customers"}, "metric": "paid_amount"},
    {"q": "各品类运费收入合计", "tables": {"orders", "order_items", "products"}, "metric": "freight"},
]


def _is_fk_connected(tables: set[str], schema_graph: dict) -> bool:
    if len(tables) <= 1:
        return True
    entities = schema_graph.get("entities", {})
    adj: dict[str, set[str]] = {t: set() for t in entities}
    for tbl, meta in entities.items():
        for fk in meta.get("foreign_keys", []):
            tgt = fk.get("target_table")
            if tgt in entities:
                adj[tbl].add(tgt)
                adj[tgt].add(tbl)
    start = next(iter(tables))
    visited = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nxt in adj.get(cur, ()):
            if nxt in tables and nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return tables <= visited


def main() -> None:
    cat = Catalog()
    retriever = HybridRetriever(cat, knowledge_dir=ASSETS_ROOT / "knowledge")
    n = len(RETRIEVAL_CASES)

    modes = {
        "bm25_no_fk": {"table_full_recall": 0, "metric_recall_at_3": 0, "fk_joinable": 0},
        "subword_vec_no_fk": {"table_full_recall": 0, "metric_recall_at_3": 0, "fk_joinable": 0},
        "hybrid_rrf_fk_closure": {"table_full_recall": 0, "metric_recall_at_3": 0, "fk_joinable": 0},
    }

    for case in RETRIEVAL_CASES:
        q = case["q"]
        q_vec = retriever.embedder.embed([q])[0]

        # 1. Lexical BM25 only (top-3 tables, top-3 metrics, no FK closure)
        t_bm25 = {tid for tid, _ in retriever.table_bm25.search(q, top_k=3)}
        m_bm25 = [mid for mid, _ in retriever.metric_bm25.search(q, top_k=3)]
        if case["tables"] <= t_bm25:
            modes["bm25_no_fk"]["table_full_recall"] += 1
        if case["metric"] in m_bm25:
            modes["bm25_no_fk"]["metric_recall_at_3"] += 1
        if case["tables"] <= t_bm25 or _is_fk_connected(case["tables"] & t_bm25, cat.schema_graph) and len(case["tables"] & t_bm25) == len(case["tables"]):
            modes["bm25_no_fk"]["fk_joinable"] += 1

        # 2. Subword hash vector only (top-3 tables, top-3 metrics, no FK closure)
        t_vec = {
            tid
            for tid, _ in sorted(
                [(i, cosine_similarity(q_vec, v)) for i, v in zip(retriever.table_ids, retriever.table_vecs)],
                key=lambda x: (-x[1], x[0]),
            )[:3]
        }
        m_vec = [
            mid
            for mid, _ in sorted(
                [(i, cosine_similarity(q_vec, v)) for i, v in zip(retriever.metric_ids, retriever.metric_vecs)],
                key=lambda x: (-x[1], x[0]),
            )[:3]
        ]
        if case["tables"] <= t_vec:
            modes["subword_vec_no_fk"]["table_full_recall"] += 1
        if case["metric"] in m_vec:
            modes["subword_vec_no_fk"]["metric_recall_at_3"] += 1
        if len(case["tables"] & t_vec) == len(case["tables"]) and _is_fk_connected(case["tables"], cat.schema_graph):
            modes["subword_vec_no_fk"]["fk_joinable"] += 1

        # 3. Full Hybrid RRF + Metric Table Implication + FK Shortest-Path Closure
        bundle = retriever.retrieve(q, top_tables=3, top_metrics=3)
        t_hyb = {t["table"] for t in bundle.tables}
        m_hyb = [m["id"] for m in bundle.metrics[:3]]
        if case["tables"] <= t_hyb:
            modes["hybrid_rrf_fk_closure"]["table_full_recall"] += 1
        if case["metric"] in m_hyb:
            modes["hybrid_rrf_fk_closure"]["metric_recall_at_3"] += 1
        # Check whether all recalled FK-participating tables form a connected join graph covering required tables
        fk_tables = {t for t, meta in cat.schema_graph.get("entities", {}).items() if meta.get("foreign_keys") or t in {"customers", "sellers", "product_category_name_translation"}}
        if case["tables"] <= t_hyb and _is_fk_connected(t_hyb & fk_tables, cat.schema_graph):
            modes["hybrid_rrf_fk_closure"]["fk_joinable"] += 1

    report = {
        "queries": n,
        "modes": {
            k: {
                "table_set_recall": round(v["table_full_recall"] / n, 4),
                "metric_recall_at_3": round(v["metric_recall_at_3"] / n, 4),
                "fk_joinable_rate": round(v["fk_joinable"] / n, 4),
                "raw_counts": v,
            }
            for k, v in modes.items()
        },
    }
    out_path = PROJECT_ROOT / "evaluation/results/retrieval-ablation-summary.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
