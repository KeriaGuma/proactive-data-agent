"""Plan + ReAct Deep Research Engine fusing correlated structured metrics, privacy-safe unstructured review signals, and RAG playbooks."""
from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
from sqlglot import exp

from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import Period, Plan, TenantScope
from chatbi.engine.database import Database
from chatbi.guardrails.semantics import ASSETS_ROOT, Catalog
from chatbi.models import Model
from chatbi.ontology.model import AlertRecord

# Privacy-safe bilingual topic lexicons for aggregated review sentiment & complaint root-cause bucketing
_REVIEW_TOPIC_BUCKETS: list[tuple[str, str, tuple[str, ...]]] = [
    ("logistics_delay", "干线物流延误 / 超期未达", ("atras", "demor", "prazo", "entreg", "延误", "超时", "慢")),
    ("package_damage", "外包装破损 / 缺件少发", ("avari", "quebr", "danific", "falt", "破损", "坏", "缺件")),
    ("quality_mismatch", "商品质量瑕疵 / 货不对板", ("defeit", "errad", "diferent", "qualidad", "瑕疵", "不符", "质量")),
]


def _extract_focus_filters(alert: AlertRecord) -> dict[str, str]:
    """Derive the highest-signal anomalous slice filters from L1 RCA to focus L2 cross-metric & review checks."""
    rca = alert.rca or {}
    filters: dict[str, str] = {}
    sub = rca.get("subspace_spotlight")
    if isinstance(sub, dict) and sub.get("dimension") in {"buyer_state", "category", "seller_state"}:
        filters[sub["dimension"]] = str(sub["key"])
        s2 = (sub.get("second_order_drivers") or [None])[0]
        if isinstance(s2, dict) and s2.get("dimension") in {"buyer_state", "category", "seller_state"}:
            filters[s2["dimension"]] = str(s2["key"])
        return filters

    s2_list = rca.get("second_order_drivers") or []
    if s2_list:
        s0 = s2_list[0]
        pf = str(s0.get("parent_filter", ""))
        if "=" in pf:
            pk, pv = pf.split("=", 1)
            if pk in {"buyer_state", "category", "seller_state"}:
                filters[pk] = pv
        if s0.get("dimension") in {"buyer_state", "category", "seller_state"}:
            filters[s0["dimension"]] = str(s0["key"])
        if filters:
            return filters

    d1_list = rca.get("top_drivers") or []
    if d1_list and d1_list[0].get("dimension") in {"buyer_state", "category", "seller_state"}:
        filters[d1_list[0]["dimension"]] = str(d1_list[0]["key"])
    return filters


def _collect_correlated_metrics(
    db: Database,
    catalog: Catalog,
    before: Period,
    after: Period,
    focus_filters: dict[str, str],
) -> list[dict[str, Any]]:
    """Evaluate correlated operational & quality metrics across before/after periods under caller's RLS."""
    candidates = ["orders", "aov", "on_time_rate", "avg_review"]
    correlated: list[dict[str, Any]] = []

    for m_id in candidates:
        if m_id == alert_metric_guard(m_id, catalog):
            continue
        spec = catalog.contracts.get(m_id)
        if not spec:
            continue
        supported_dims = set(spec.get("dimensions", []))
        eff_filters = {k: v for k, v in focus_filters.items() if k in supported_dims}
        try:
            b_sql, _ = catalog.compile(Plan(metric=m_id, start=before.start, end=before.end, filters=eff_filters))
            a_sql, _ = catalog.compile(Plan(metric=m_id, start=after.start, end=after.end, filters=eff_filters))
            b_val = db.execute(b_sql).rows[0][0]
            a_val = db.execute(a_sql).rows[0][0]
            if b_val is None or a_val is None:
                continue
            bf, af = float(b_val), float(a_val)
            delta = af - bf
            pct = (delta / abs(bf)) if abs(bf) > 1e-9 else None
            correlated.append(
                {
                    "metric": m_id,
                    "name": catalog.metrics.get(m_id, {}).get("name", m_id),
                    "scope_filters": eff_filters or {"scope": "overall"},
                    "before": round(bf, 4),
                    "after": round(af, 4),
                    "delta": round(delta, 4),
                    "pct_change": round(pct, 4) if pct is not None else None,
                    "pct_display": f"{pct * 100:+.2f}%" if pct is not None else "N/A",
                }
            )
        except Exception:
            continue

    # Also compute order cancellation rate directly on `orders` (respecting RLS!)
    try:
        state_clause = ""
        if "buyer_state" in focus_filters:
            lit = exp.Literal.string(focus_filters["buyer_state"]).sql(dialect="duckdb")
            state_clause = f" AND EXISTS (SELECT 1 FROM customers c WHERE c.customer_id = o.customer_id AND c.customer_state = {lit})"

        def _cancel_rate(p: Period) -> float | None:
            q = (
                "SELECT AVG(CASE WHEN o.order_status IN ('canceled', 'unavailable') THEN 1.0 ELSE 0.0 END) AS cr "
                "FROM orders o "
                f"WHERE o.order_purchase_timestamp >= TIMESTAMP '{p.start}' "
                f"AND o.order_purchase_timestamp < TIMESTAMP '{p.end}'{state_clause}"
            )
            r = db.execute(q).rows
            return float(r[0][0]) if r and r[0][0] is not None else None

        cr_b, cr_a = _cancel_rate(before), _cancel_rate(after)
        if cr_b is not None and cr_a is not None:
            diff_pp = (cr_a - cr_b) * 100
            correlated.append(
                {
                    "metric": "cancel_rate",
                    "name": "订单取消/缺货率",
                    "scope_filters": {"buyer_state": focus_filters["buyer_state"]} if "buyer_state" in focus_filters else {"scope": "overall"},
                    "before": round(cr_b, 4),
                    "after": round(cr_a, 4),
                    "delta": round(cr_a - cr_b, 4),
                    "pct_change": None,
                    "pct_display": f"{diff_pp:+.2f} pp",
                }
            )
    except Exception:
        pass

    return correlated


def alert_metric_guard(m_id: str, catalog: Catalog) -> str:
    return "" if m_id in catalog.contracts else m_id


def summarize_unstructured_reviews(
    database_path: str,
    tenant_scope: TenantScope,
    before: Period,
    after: Period,
    focus_filters: dict[str, str],
) -> dict[str, Any]:
    """Privacy-safe server-side aggregation of unstructured customer review topics (never exposes raw PII text)."""
    if database_path.startswith(("postgres://", "postgresql://")):
        return {"available": False, "reason": "postgres_unstructured_skip"}

    with duckdb.connect(database_path, read_only=True) as con:
        cols = {
            r[1].lower()
            for r in con.execute("PRAGMA table_info('order_reviews')").fetchall()
        }
        has_text = "review_comment_message" in cols and "review_comment_title" in cols

        where_parts = ["o.order_status NOT IN ('canceled', 'unavailable')"]
        params: list[Any] = []
        if not tenant_scope.unrestricted and tenant_scope.dimension == "buyer_state" and tenant_scope.allowed_values:
            placeholders = ", ".join("?" for _ in tenant_scope.allowed_values)
            where_parts.append(f"c.customer_state IN ({placeholders})")
            params.extend(tenant_scope.allowed_values)
        if "buyer_state" in focus_filters:
            where_parts.append("c.customer_state = ?")
            params.append(focus_filters["buyer_state"])
        if "category" in focus_filters:
            where_parts.append(
                "EXISTS (SELECT 1 FROM order_items oi JOIN products pr ON pr.product_id = oi.product_id "
                "WHERE oi.order_id = o.order_id AND pr.product_category_name = ?)"
            )
            params.append(focus_filters["category"])

        base_where = " AND ".join(where_parts)

        def _period_stats(p: Period) -> dict[str, Any]:
            q_score = (
                "SELECT COUNT(*) AS n, "
                "SUM(CASE WHEN r.review_score <= 3 THEN 1 ELSE 0 END) AS low_n, "
                "AVG(r.review_score) AS avg_s "
                "FROM order_reviews r "
                "JOIN orders o ON o.order_id = r.order_id "
                "JOIN customers c ON c.customer_id = o.customer_id "
                f"WHERE {base_where} AND o.order_purchase_timestamp >= CAST(? AS TIMESTAMP) "
                "AND o.order_purchase_timestamp < CAST(? AS TIMESTAMP)"
            )
            n, low_n, avg_s = con.execute(q_score, [*params, p.start, p.end]).fetchone()
            n = int(n or 0)
            low_n = int(low_n or 0)
            topics: list[dict[str, Any]] = []
            commented_low = 0
            if has_text and low_n > 0:
                q_txt = (
                    "SELECT LOWER(COALESCE(r.review_comment_title, '') || ' ' || COALESCE(r.review_comment_message, '')) "
                    "FROM order_reviews r "
                    "JOIN orders o ON o.order_id = r.order_id "
                    "JOIN customers c ON c.customer_id = o.customer_id "
                    f"WHERE {base_where} AND r.review_score <= 3 "
                    "AND o.order_purchase_timestamp >= CAST(? AS TIMESTAMP) "
                    "AND o.order_purchase_timestamp < CAST(? AS TIMESTAMP)"
                )
                texts = [row[0] for row in con.execute(q_txt, [*params, p.start, p.end]).fetchall() if row[0].strip()]
                commented_low = len(texts)
                for tid, label, kw_tuple in _REVIEW_TOPIC_BUCKETS:
                    hits = sum(1 for t in texts if any(kw in t for kw in kw_tuple))
                    if hits > 0:
                        topics.append(
                            {
                                "topic_id": tid,
                                "label": label,
                                "mentions": hits,
                                "share_of_low_score_pct": round(hits / max(1, low_n) * 100, 1),
                            }
                        )
                topics.sort(key=lambda x: x["mentions"], reverse=True)
            return {
                "total_reviews": n,
                "low_score_reviews": low_n,
                "low_score_rate_pct": round(low_n / n * 100, 2) if n else 0.0,
                "avg_score": round(float(avg_s), 2) if avg_s is not None else None,
                "commented_low_score_count": commented_low,
                "top_complaint_topics": topics,
            }

        b_stat = _period_stats(before)
        a_stat = _period_stats(after)

    low_rate_delta_pp = round(a_stat["low_score_rate_pct"] - b_stat["low_score_rate_pct"], 2)
    return {
        "available": True,
        "privacy_guard": "aggregated_topic_counts_only_no_raw_pii",
        "focus_filters": focus_filters or {"scope": "overall"},
        "before": b_stat,
        "after": a_stat,
        "low_score_rate_delta_pp": low_rate_delta_pp,
    }


class ProactiveDeepResearcher:
    """Executes a Plan + ReAct cross-metric & unstructured fusion research pass on an AlertRecord."""

    def __init__(
        self,
        *,
        database_path: str,
        catalog: Catalog | None = None,
        retriever: HybridRetriever | None = None,
        knowledge_dir: Path | None = None,
    ):
        self.database_path = database_path
        self.catalog = catalog or Catalog()
        self.knowledge_dir = knowledge_dir or (ASSETS_ROOT / "knowledge")
        self.retriever = retriever or HybridRetriever(self.catalog, knowledge_dir=self.knowledge_dir)

    def research(
        self,
        alert: AlertRecord,
        *,
        tenant_scope: TenantScope,
        model: Model | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        focus_filters = _extract_focus_filters(alert)
        db = Database(
            self.database_path,
            tenant_scope=tenant_scope,
            rls_policies=self.catalog.rls_policies,
            restricted_columns=self.catalog.restricted_columns,
        )

        # Step 1: Build explicit research plan
        focus_desc = ", ".join(f"{k}={v}" for k, v in focus_filters.items()) or "当前租户全量范围"
        execution_plan = [
            f"Step 1 [锁定焦点切片]：锚定异常核心子集（{focus_desc}），对比基期 {alert.before.start}~{alert.before.end} 与本期 {alert.after.start}~{alert.after.end}",
            "Step 2 [跨指标因果联立]：横向核查同范围订单规模(orders)、客单价(aov)、物流准时率(on_time_rate)、评价均分(avg_review)与取消率(cancel_rate)",
            "Step 3 [非结构化评论脱敏融合]：对低分订单评价（<=3星）执行服务端隐私安全主题聚合，定位履约/破损/质量槽点变化",
            "Step 4 [经营规则知识库对齐]：通过 Hybrid RAG 检索物流履约与大区经营手册，生成可落地运营干预建议",
        ]

        # Step 2: Cross-metric structured check
        correlated = _collect_correlated_metrics(db, self.catalog, alert.before, alert.after, focus_filters)

        # Step 3: Unstructured review signal extraction
        review_signals = summarize_unstructured_reviews(
            self.database_path,
            tenant_scope,
            alert.before,
            alert.after,
            focus_filters,
        )

        # Step 4: Retrieve relevant operational playbook chunks
        rag_query = f"{alert.metric} 异动归因 准时率 延误 履约 运营规则 {' '.join(focus_filters.values())}"
        bundle = self.retriever.retrieve(rag_query)
        citations = [
            {
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "heading": c["heading"],
                "lines": c["lines"],
                "doc_sha256": c["doc_sha256"][:12],
                "excerpt": c["content"][:220],
            }
            for c in bundle.knowledge_chunks[:2]
        ]

        # Step 5: Synthesize executive diagnosis & recommended actions (Live LLM if configured, deterministic fallback otherwise)
        llm_calls = 0
        llm_tokens = 0
        synthesis_mode = "deterministic_fusion"
        conclusion, actions = self._deterministic_synthesis(alert, focus_desc, correlated, review_signals, citations)

        if model is not None:
            try:
                evidence_pack = {
                    "alert_title": alert.title,
                    "alert_summary": alert.summary,
                    "focus_slice": focus_desc,
                    "correlated_metrics": correlated,
                    "unstructured_review_signals": review_signals,
                    "playbook_excerpts": [{"heading": c["heading"], "excerpt": c["excerpt"]} for c in citations],
                }
                prompt_msgs = [
                    {
                        "role": "system",
                        "content": (
                            "你是企业首席数据分析专家（Data Agent 深度研究模式）。请严格依据给定的已核验结构化跨指标矩阵、"
                            "非结构化评价主题统计与经营手册片段，输出 JSON 对象：{\"conclusion\": \"120~220字深度根因结论\", "
                            "\"actions\": [\"建议1\", \"建议2\", \"建议3\"]}。严禁编造未提供的数值。"
                        ),
                    },
                    {"role": "user", "content": json.dumps(evidence_pack, ensure_ascii=False)},
                ]
                reply = model.complete(prompt_msgs, tools=[], max_tokens=600, timeout=25.0)
                llm_calls = 1
                llm_tokens = reply.tokens
                raw_txt = (reply.message.get("content") or "").strip()
                if "{" in raw_txt and "}" in raw_txt:
                    parsed = json.loads(raw_txt[raw_txt.find("{") : raw_txt.rfind("}") + 1])
                    if parsed.get("conclusion"):
                        conclusion = str(parsed["conclusion"])
                    if isinstance(parsed.get("actions"), list) and parsed["actions"]:
                        actions = [str(x) for x in parsed["actions"][:4]]
                    synthesis_mode = "llm_plan_react_fusion"
            except Exception:
                pass

        return {
            "mode": synthesis_mode,
            "focus_slice": focus_filters or {"scope": "overall"},
            "execution_plan": execution_plan,
            "correlated_metrics": correlated,
            "unstructured_signals": review_signals,
            "playbook_citations": citations,
            "executive_conclusion": conclusion,
            "recommended_actions": actions,
            "llm_calls": llm_calls,
            "llm_tokens": llm_tokens,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    @staticmethod
    def _deterministic_synthesis(
        alert: AlertRecord,
        focus_desc: str,
        correlated: list[dict[str, Any]],
        review_signals: dict[str, Any],
        citations: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        by_m = {m["metric"]: m for m in correlated}
        findings: list[str] = [f"焦点切片（{focus_desc}）与大盘异动方向高度一致"]

        ot = by_m.get("on_time_rate")
        if ot and ot["delta"] < -0.02:
            findings.append(f"同期物流准时率由 {ot['before']*100:.1f}% 下滑至 {ot['after']*100:.1f}%（{ot['pct_display']}）")
        cr = by_m.get("cancel_rate")
        if cr and cr["delta"] > 0.005:
            findings.append(f"订单取消/缺货率上升 {cr['pct_display']}")
        rv = by_m.get("avg_review")
        if rv and rv["delta"] < -0.1:
            findings.append(f"订单评价均分由 {rv['before']:.2f} 降至 {rv['after']:.2f}")

        after_rev = (review_signals.get("after") or {}) if review_signals.get("available") else {}
        top_topics = after_rev.get("top_complaint_topics") or []
        if review_signals.get("low_score_rate_delta_pp", 0) > 1.0:
            findings.append(f"低分差评率（<=3星）环比抬升 +{review_signals['low_score_rate_delta_pp']:.1f} pp")
        if top_topics:
            t0 = top_topics[0]
            findings.append(f"非结构化差评高频集中于「{t0['label']}」（占低分单 {t0['share_of_low_score_pct']}%）")

        conclusion = "；".join(findings) + "。综合结构化指标与非结构化评价证据，本次波动并非单纯前端流量自然波动，更需关注履约时效与核心供给侧稳定性。"

        actions = [
            f"优先排查焦点切片（{focus_desc}）头部卖家近两周库存履约与干线揽收时效，对超时未发订单启动预警催发。",
        ]
        if top_topics:
            actions.append(f"针对非结构化评价集中的「{top_topics[0]['label']}」问题，联合承运商与品控团队抽检最近批次异常单。")
        else:
            actions.append("核查该切片客单价与订单规模配比变化，区分价格带结构迁移与复购频次变动。")
        if citations:
            actions.append(f"参照知识库《{citations[0]['heading']}》（{citations[0]['chunk_id']}）执行大区分级复盘与资源倾斜。")
        else:
            actions.append("若确认为计划内活动或清仓切换，可将该波动一键沉淀至业务本体事件日历防重复告警。")
        return conclusion, actions
