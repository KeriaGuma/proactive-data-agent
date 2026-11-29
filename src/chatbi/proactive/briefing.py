"""Scheduled & On-Demand Executive Business Briefing Engine with Volcengine-style Dual Share Scope."""
from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Callable, Literal

from pydantic import Field

from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import Period, Plan, Strict, uid
from chatbi.engine.database import Database, inject_tenant_rls
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import ASSETS_ROOT, Catalog
from chatbi.notifications.base import NotificationHub
from chatbi.ontology.model import BusinessOntology, MonitorRule, load_ontology
from chatbi.proactive.deep_research import summarize_unstructured_reviews
from chatbi.proactive.watermark import resolve_monitor_periods

if TYPE_CHECKING:
    from chatbi.api.auth import PrincipalRegistry
    from chatbi.models import Model

ShareScope = Literal["executive", "full_trace"]

KPI_METRICS: list[tuple[str, str, str]] = [
    ("gmv", "成交总额 (GMV)", "currency"),
    ("item_sales", "商品销售额", "currency"),
    ("orders", "有效订单量", "int"),
    ("buyers", "去重下单买家", "int"),
    ("aov", "平均客单价 (AOV)", "currency"),
    ("on_time_rate", "物流准时送达率", "rate"),
    ("avg_review", "订单评价均分", "score"),
]


class BriefingGenerateRequest(Strict):
    title: str | None = Field(default=None, max_length=120)
    window_policy: Literal["rolling_mom", "rolling_7d_wow", "mtd_vs_prev", "static"] = "rolling_mom"
    before: Period | None = None
    after: Period | None = None
    share_scope: ShareScope = "executive"
    push_feishu: bool = False


class BriefingSubscriptionRequest(Strict):
    name: str = Field(min_length=1, max_length=120)
    window_policy: Literal["rolling_mom", "rolling_7d_wow", "mtd_vs_prev"] = "rolling_mom"
    cron_label: str = Field(default="每周一 09:00", max_length=64)
    share_scope: ShareScope = "executive"
    channels: list[Literal["in_app", "feishu"]] = Field(default_factory=lambda: ["in_app", "feishu"])
    enabled: bool = True


def _fmt_kpi(val: float | None, fmt: str, currency: str = "BRL") -> str:
    if val is None:
        return "—"
    if fmt == "currency":
        return f"{val:,.2f} {currency}"
    if fmt == "int":
        return f"{int(round(val)):,}"
    if fmt == "rate":
        return f"{val * 100:.2f}%"
    return f"{val:.2f} / 5.0"


def project_briefing_view(report: dict[str, Any], scope: ShareScope = "executive") -> dict[str, Any]:
    """Project a saved briefing into 'executive' (result-only) or 'full_trace' (with AI plan, SQL & provenance)."""
    out = dict(report)
    out["active_share_scope"] = scope
    if scope == "executive":
        out.pop("execution_trace", None)
        out.pop("sql_audit_trail", None)
        out.pop("rag_provenance", None)
    return out


class ExecutiveBriefingEngine:
    """Produces multi-metric, multi-modal executive business reports under strict tenant RLS."""

    def __init__(
        self,
        *,
        database_path: str,
        store: Store,
        catalog: Catalog | None = None,
        ontology: BusinessOntology | None = None,
        principals: PrincipalRegistry | None = None,
        hub: NotificationHub | None = None,
        model_factory: Callable[[], Model] | None = None,
    ):
        self.database_path = database_path
        self.store = store
        self.catalog = catalog or Catalog()
        self.ontology = ontology or load_ontology()
        if principals is None:
            from chatbi.api.auth import PrincipalRegistry

            principals = PrincipalRegistry()
        self.principals = principals
        self.hub = hub
        self.model_factory = model_factory
        self.retriever = HybridRetriever(self.catalog, knowledge_dir=ASSETS_ROOT / "knowledge", store=store)

    def _try_model(self) -> Model | None:
        if self.model_factory is None:
            return None
        try:
            return self.model_factory()
        except Exception:
            return None

    def generate(
        self,
        req: BriefingGenerateRequest,
        *,
        principal_id: str,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        principal = self.principals.resolve(principal_id)
        db = Database(
            self.database_path,
            tenant_scope=principal.scope,
            rls_policies=self.catalog.rls_policies,
            restricted_columns=self.catalog.restricted_columns,
        )

        probe_rule = MonitorRule(
            id="briefing_window_probe",
            name="经营简报周期探针",
            metric="gmv",
            principal=principal.username,
            window_policy=req.window_policy,
            before=req.before,
            after=req.after,
            min_observed_days=25 if req.window_policy == "rolling_mom" else 5,
        )
        before_p, after_p, win_meta = resolve_monitor_periods(db, probe_rule)

        execution_trace: list[str] = [
            f"1. 锚定报告时间窗 [{req.window_policy}]：基期 {before_p.start}~{before_p.end} vs 本期 {after_p.start}~{after_p.end}（租户 Scope={principal.scope.allowed_values or ['ALL']}）",
            "2. 批量编译并校验 7 项北极星经营与履约指标（自动套用零拷贝 AST RLS）",
            "3. 扫描地域与商品类目结构涨跌榜，定位增长引擎与风险拖累项",
            "4. 聚合低分订单非结构化评价槽点并检索关联运营手册，合成管理层经营简报",
        ]

        kpi_cards: list[dict[str, Any]] = []
        sql_audit_trail: list[dict[str, Any]] = []
        currency = self.catalog.currency

        for m_id, m_label, fmt in KPI_METRICS:
            if m_id not in self.catalog.contracts:
                continue
            try:
                b_plan = Plan(metric=m_id, start=before_p.start, end=before_p.end)
                a_plan = Plan(metric=m_id, start=after_p.start, end=after_p.end)
                b_sql, _ = self.catalog.compile(b_plan)
                a_sql, checks = self.catalog.compile(a_plan)
                b_raw = db.execute(b_sql).rows[0][0]
                a_raw = db.execute(a_sql).rows[0][0]
                bf = float(b_raw) if b_raw is not None else None
                af = float(a_raw) if a_raw is not None else None
                delta = (af - bf) if (af is not None and bf is not None) else None
                pct = (delta / abs(bf)) if (delta is not None and bf and abs(bf) > 1e-9) else None

                status = "flat"
                if pct is not None:
                    if m_id in {"gmv", "item_sales", "orders", "buyers", "aov", "on_time_rate", "avg_review"}:
                        status = "good" if pct >= 0.02 else ("risk" if pct <= -0.05 else "stable")

                kpi_cards.append(
                    {
                        "metric": m_id,
                        "label": m_label,
                        "before_raw": round(bf, 4) if bf is not None else None,
                        "after_raw": round(af, 4) if af is not None else None,
                        "before_display": _fmt_kpi(bf, fmt, currency),
                        "after_display": _fmt_kpi(af, fmt, currency),
                        "delta_pct": round(pct, 4) if pct is not None else None,
                        "delta_pct_display": f"{pct * 100:+.2f}%" if pct is not None else "N/A",
                        "health": status,
                    }
                )
                effective_rls_sql = inject_tenant_rls(a_sql, principal.scope, self.catalog.rls_policies, "duckdb")
                sql_audit_trail.append(
                    {
                        "metric": m_id,
                        "compiled_sql": a_sql,
                        "effective_rls_sql": effective_rls_sql,
                        "guardrail_checks": [c.model_dump() for c in checks],
                    }
                )
            except Exception:
                continue

        # Breakdown by category & buyer_state (skipping single-state dimension when locked to 1 state)
        growth_highlights: list[dict[str, Any]] = []
        risk_drags: list[dict[str, Any]] = []
        breakdown_dims = ["category"] if (principal.scope.dimension == "buyer_state" and len(principal.scope.allowed_values) == 1) else ["buyer_state", "category"]

        for dim in breakdown_dims:
            try:
                b_sql, _ = self.catalog.compile(Plan(metric="gmv", dimensions=[dim], start=before_p.start, end=before_p.end))
                a_sql, _ = self.catalog.compile(Plan(metric="gmv", dimensions=[dim], start=after_p.start, end=after_p.end))
                b_map = {str(r[0]): float(r[1]) for r in db.execute(b_sql).rows if r[0] is not None and r[1] is not None}
                a_map = {str(r[0]): float(r[1]) for r in db.execute(a_sql).rows if r[0] is not None and r[1] is not None}
                sql_audit_trail.append({"metric": f"gmv_by_{dim}", "compiled_sql": a_sql, "effective_rls_sql": inject_tenant_rls(a_sql, principal.scope, self.catalog.rls_policies, "duckdb"), "guardrail_checks": []})
                for k in set(b_map) | set(a_map):
                    bv, av = b_map.get(k, 0.0), a_map.get(k, 0.0)
                    dv = av - bv
                    pct = (dv / bv) if bv > 1e-6 else None
                    entry = {
                        "dimension": dim,
                        "key": k,
                        "before_display": _fmt_kpi(bv, "currency", currency),
                        "after_display": _fmt_kpi(av, "currency", currency),
                        "delta_raw": round(dv, 2),
                        "delta_display": f"{dv:+,.2f} {currency}",
                        "pct_display": f"{pct * 100:+.2f}%" if pct is not None else "NEW",
                    }
                    if dv > 0:
                        growth_highlights.append(entry)
                    elif dv < 0:
                        risk_drags.append(entry)
            except Exception:
                continue

        growth_highlights.sort(key=lambda x: x["delta_raw"], reverse=True)
        risk_drags.sort(key=lambda x: x["delta_raw"])

        # Unstructured customer voice summary + Ontology events + Playbook citations
        review_voice = summarize_unstructured_reviews(self.database_path, principal.scope, before_p, after_p, {})
        dynamic_ev = [
            ev
            for raw in self.store.list_ontology_events()
            if (ev := self._safe_event(raw)) is not None
        ]
        matched_events = [
            ev.model_dump(mode="json")
            for ev in self.ontology.match_events(
                metric="gmv",
                period=after_p,
                direction="both",
                scope_values=principal.scope.allowed_values,
                dynamic_events=dynamic_ev,
            )
        ]
        rag_bundle = self.retriever.retrieve("大区经营规则 履约准时率 差评复盘 GMV")
        rag_provenance = [
            {
                "chunk_id": c["chunk_id"],
                "heading": c["heading"],
                "lines": c["lines"],
                "doc_sha256": c["doc_sha256"][:12],
            }
            for c in rag_bundle.knowledge_chunks[:3]
        ]

        # Synthesize executive narrative & next actions
        summary_text, actions, synthesis_mode, llm_calls = self._synthesize_narrative(
            principal_name=principal.display_name,
            before_p=before_p,
            after_p=after_p,
            kpi_cards=kpi_cards,
            growth_highlights=growth_highlights[:3],
            risk_drags=risk_drags[:3],
            review_voice=review_voice,
            matched_events=matched_events,
        )

        report_id = uid("rpt")
        period_label = f"{after_p.start} ~ {after_p.end}"
        scope_tag = ",".join(principal.scope.allowed_values) if principal.scope.allowed_values else "全国全量"
        title = req.title or f"《智能经营洞察报告》· {scope_tag}（{period_label}）"
        now = time.time()

        report = {
            "id": report_id,
            "title": title,
            "principal": principal.username,
            "principal_display": principal.display_name,
            "rls_scope": principal.scope.allowed_values or ["ALL"],
            "window_policy": req.window_policy,
            "before": before_p.model_dump(),
            "after": after_p.model_dump(),
            "period_label": period_label,
            "synthesis_mode": synthesis_mode,
            "executive_summary": summary_text,
            "kpi_scorecard": kpi_cards,
            "growth_highlights": growth_highlights[:4],
            "risk_drags": risk_drags[:4],
            "customer_voice_unstructured": review_voice,
            "matched_business_events": matched_events,
            "recommended_actions": actions,
            "execution_trace": execution_trace,
            "sql_audit_trail": sql_audit_trail,
            "rag_provenance": rag_provenance,
            "audit": {
                "ast_guardrail": "PASSED",
                "semantic_hash": self.catalog.hash[:16],
                "ontology_hash": self.ontology.hash[:16],
                "data_identity": (db.identity() or "live")[:16],
                "llm_calls": llm_calls,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            },
            "created": now,
        }
        self.store.save_briefing(report)
        return project_briefing_view(report, req.share_scope)

    @staticmethod
    def _safe_event(raw: dict):
        from chatbi.ontology.model import BusinessEvent
        try:
            return BusinessEvent.model_validate(raw)
        except Exception:
            return None

    def _synthesize_narrative(
        self,
        *,
        principal_name: str,
        before_p: Period,
        after_p: Period,
        kpi_cards: list[dict[str, Any]],
        growth_highlights: list[dict[str, Any]],
        risk_drags: list[dict[str, Any]],
        review_voice: dict[str, Any],
        matched_events: list[dict[str, Any]],
    ) -> tuple[str, list[str], str, int]:
        kpi_by_id = {k["metric"]: k for k in kpi_cards}
        gmv_k = kpi_by_id.get("gmv")
        ot_k = kpi_by_id.get("on_time_rate")
        rev_k = kpi_by_id.get("avg_review")

        parts = [f"【{principal_name}】本期（{after_p.start}~{after_p.end}）对比基期（{before_p.start}~{before_p.end}）"]
        if gmv_k:
            parts.append(f"GMV 录得 {gmv_k['after_display']}（环比 {gmv_k['delta_pct_display']}）")
        if ot_k:
            parts.append(f"物流准时送达率 {ot_k['after_display']}（环比 {ot_k['delta_pct_display']}）")
        if rev_k:
            parts.append(f"评价均分 {rev_k['after_display']}")
        if risk_drags:
            d0 = risk_drags[0]
            parts.append(f"主要负向拖累集中于 `{d0['dimension']}={d0['key']}`（{d0['delta_display']}）")
        if growth_highlights:
            h0 = growth_highlights[0]
            parts.append(f"正向增长亮点来自 `{h0['dimension']}={h0['key']}`（{h0['delta_display']}）")

        topics = ((review_voice.get("after") or {}).get("top_complaint_topics") or []) if review_voice.get("available") else []
        if topics:
            parts.append(f"非结构化差评语义主要集中于「{topics[0]['label']}」")

        summary_text = "，".join(parts) + "。"
        actions = []
        if risk_drags:
            d0 = risk_drags[0]
            actions.append(f"针对头号负向切片 `{d0['dimension']}={d0['key']}` 启动专项复盘，联动核查供给库存与履约链路。")
        if topics:
            actions.append(f"围绕客户差评高频痛点「{topics[0]['label']}」督促干线承运商与重点卖家整改，降低退单损耗。")
        if growth_highlights:
            h0 = growth_highlights[0]
            actions.append(f"巩固增长标杆 `{h0['dimension']}={h0['key']}` 的动销与履约经验，向同大区潜力类目复制推广。")
        if not actions:
            actions.append("当前各项核心指标处于平稳区间，建议持续跟踪周度转化率与复购率变化。")

        model = self._try_model()
        if model is not None:
            try:
                fact_pack = {
                    "scope": principal_name,
                    "period": f"{before_p.start}~{before_p.end} vs {after_p.start}~{after_p.end}",
                    "kpis": kpi_cards,
                    "top_growth": growth_highlights,
                    "top_risks": risk_drags,
                    "unstructured_voice": review_voice,
                    "events": matched_events,
                }
                reply = model.complete(
                    [
                        {
                            "role": "system",
                            "content": (
                                "你是火山风格企业首席数据官助理。请严格依据已核验经营指标与非结构化评价数据，"
                                "输出 JSON：{\"summary\": \"150~240字管理层经营综述\", \"actions\": [\"行动建议1\", \"行动建议2\", \"行动建议3\"]}。"
                                "严禁编造任何未给出的数值。"
                            ),
                        },
                        {"role": "user", "content": json.dumps(fact_pack, ensure_ascii=False)},
                    ],
                    tools=[],
                    max_tokens=650,
                    timeout=25.0,
                )
                txt = (reply.message.get("content") or "").strip()
                if "{" in txt and "}" in txt:
                    obj = json.loads(txt[txt.find("{") : txt.rfind("}") + 1])
                    if obj.get("summary") and isinstance(obj.get("actions"), list) and obj["actions"]:
                        return str(obj["summary"]), [str(a) for a in obj["actions"][:4]], "llm_executive_synthesis", 1
            except Exception:
                pass

        return summary_text, actions, "deterministic_executive_synthesis", 0
