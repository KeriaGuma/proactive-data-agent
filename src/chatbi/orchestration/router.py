"""Adaptive Dual-Speed Intent Router dispatching between Fast Query/Comparison Path and Deep Investigation Loop."""
from __future__ import annotations

import os
import re
from typing import Callable, Literal

from pydantic import Field

from chatbi.contracts import AnalysisGoal, Period, State, Status, StreamEvent, Strict, uid
from chatbi.models import Model
from chatbi.observability import METRICS
from chatbi.orchestration.investigation import InvestigationRuntime
from chatbi.orchestration.runtime import Limits, Runtime
from chatbi.orchestration.tools import Tools
from chatbi.orchestration.workflow import WorkflowRuntime

_INVESTIGATION_CUES = re.compile(
    r"(调查|归因|为什么(?:下降|上升|增长|减少|下跌|波动|变化)|原因拆解|下钻分析|异动分析|root\s*cause|investigate)",
    re.I,
)
_MONTH_PAIR_CN = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月.*?(?:相比|对比|与|和|至|到|vs\.?)\s*(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月", re.I)
_MONTH_PAIR_ISO = re.compile(r"(\d{4})\s*[-/]\s*(\d{1,2})(?!\s*[-/]\s*\d).*?(?:相比|对比|与|和|至|到|vs\.?)\s*(?:(\d{4})\s*[-/]\s*)?(\d{1,2})(?!\s*[-/]\s*\d)", re.I)

# Deterministic pre-execution complexity cues (0 LLM tokens)
_COMPLEX_OPERATOR_CUES: list[tuple[str, re.Pattern[str], int]] = [
    ("window_or_pareto", re.compile(r"(集中度|帕累托|累计|累积|累加|首次达到|分位数|中位数|百分位|滚动|移动平均|每(?:个|一)?(?:州|月|类目|品类|大区).{0,6}(?:前|top)\s*\d+|排名变化)", re.I), 3),
    ("cohort_or_retention", re.compile(r"(首单|首次下单|新客|老客|复购|留存|回头客|连续\s*\d+|历史.*买过|买过\s*[≥>=]\s*2|cohort|retention)", re.I), 3),
    ("cross_entity_or_conditional", re.compile(r"(相同.*不同|是否.*相同|只有一个卖家|拆成两类|订单级评分|占全部|占总体|比重|只保留.{0,12}[≥>=]|至少\s*\d+\s*(?:单|件|个))", re.I), 2),
    ("fine_grained_entity", re.compile(r"(customer_unique_id|seller_id|product_id|单个客户|具体客户|卖家\s*id|商品\s*id)", re.I), 2),
    ("multi_period_growth", re.compile(r"(环比|同比|贡献率|拉动|增量|相比.{0,16}(?:增长|下降|变化))", re.I), 1),
]


class ComplexityAssessment(Strict):
    tier: Literal["standard", "complex"]
    recommended_model_tier: Literal["plus", "max"]
    score: int
    semantic_level: int | None = None
    threshold: int = 4
    reasons: list[str] = Field(default_factory=list)


class RouteDecision(Strict):
    route: Literal["fast_agent", "fast_workflow", "deep_investigation"]
    reason: str
    goal: AnalysisGoal | None = Field(default=None)
    complexity: ComplexityAssessment | None = Field(default=None)


_SEMANTIC_ROUTER_PROMPT = """你是企业 Data Agent 的 SQL 复杂度评分器。请对用户数据分析问题的 SQL 实现难度打 1 到 5 分，只能输出一个整数（1、2、3、4 或 5），不要输出任何解释：

1 = 极简单期汇总（单一总体指标或无复杂条件的单维分组汇总）；
2 = 常规单期分组统计（按时间/地区/类目分组、简单排序 Top N、常见标准比率如准时率/取消率/运费占比）；
3 = 中等常规分析（单阈值 HAVING 过滤 + Top N、单维占比、常规两期对比或同比/环比增长率）；
4 = 高难度自由 SQL（跨实体属性同异拆类、一对多特殊去重计数、跨表两列日期比较、带同期门槛的复合跨期对比、先聚合筛选子集再求二次占比）；
5 = 极高难度分析（窗口累加/帕累托集中度、历史跨年首单/留存/复购队列、跨多实体集合计数、多层嵌套 CTE 或根因归因）。"""


def _default_router_threshold() -> int:
    try:
        val = int(os.getenv("CHATBI_ROUTER_THRESHOLD", "4"))
        return max(1, min(5, val))
    except ValueError:
        return 4


def estimate_query_complexity(
    message: str,
    *,
    decision: RouteDecision,
    catalog=None,
    retrieved_tables: list[str] | None = None,
    cross_source: bool = False,
    classifier_model: Model | None = None,
    router_threshold: int | None = None,
) -> ComplexityAssessment:
    """Two-stage complexity router: Layer-1 structural rules + Layer-2 1-5 semantic scoring with configurable threshold."""
    threshold = _default_router_threshold() if router_threshold is None else max(1, min(5, router_threshold))
    score = 0
    reasons: list[str] = []

    if decision.route == "deep_investigation":
        score += 4
        reasons.append("deep_investigation_route(+4)")

    if cross_source:
        score += 3
        reasons.append("cross_source_fusion(+3)")

    # Schema graph multi-fact Chasm Trap risk & join breadth
    tables = list(retrieved_tables or [])
    if catalog is not None and tables:
        entities = (catalog.schema_graph or {}).get("entities", {})
        fact_tables = [t for t in tables if (entities.get(t) or {}).get("role") == "one_to_many_fact"]
        if len(fact_tables) >= 2:
            score += 3
            reasons.append(f"multi_1n_fact_tables:{','.join(sorted(fact_tables))}(+3)")
        if len(tables) >= 5:
            score += 2
            reasons.append(f"fk_expanded_wide_join:{len(tables)}(+2)")

    for label, pat, weight in _COMPLEX_OPERATOR_CUES:
        if pat.search(message):
            score += weight
            reasons.append(f"{label}(+{weight})")

    # Hard structural shortcuts (deep investigation / cross-source / multi-1:N Chasm Trap) bypass classifier
    if decision.route == "deep_investigation" or cross_source or (classifier_model is None and score >= 3):
        return ComplexityAssessment(
            tier="complex",
            recommended_model_tier="max",
            score=score,
            semantic_level=5 if decision.route == "deep_investigation" else None,
            threshold=threshold,
            reasons=reasons,
        )

    # Layer-2: Lightweight 1-5 semantic complexity scorer (e.g. qwen-flash) with tunable Cost-Quality threshold
    if classifier_model is not None:
        try:
            rep = classifier_model.complete(
                [
                    {"role": "system", "content": _SEMANTIC_ROUTER_PROMPT},
                    {"role": "user", "content": message},
                ],
                [],
                max_tokens=8,
                timeout=10.0,
            )
            raw = str((rep.message or {}).get("content", "")).strip()
            m = re.search(r"[1-5]", raw)
            if m:
                level = int(m.group(0))
                is_complex = level >= threshold
                reasons.append(f"layer2_semantic_level:{level}/5(threshold={threshold})")
                return ComplexityAssessment(
                    tier="complex" if is_complex else "standard",
                    recommended_model_tier="max" if is_complex else "plus",
                    score=score,
                    semantic_level=level,
                    threshold=threshold,
                    reasons=reasons,
                )
            reasons.append(f"layer2_unparsed:{raw[:20]}")
        except Exception as exc:
            reasons.append(f"layer2_semantic_classifier_fallback:{type(exc).__name__}")

    is_complex = score >= 3
    return ComplexityAssessment(
        tier="complex" if is_complex else "standard",
        recommended_model_tier="max" if is_complex else "plus",
        score=score,
        semantic_level=None,
        threshold=threshold,
        reasons=reasons,
    )


def _next_month(year: int, month: int) -> str:
    ny, nm = divmod(year * 12 + month, 12)
    return f"{ny:04d}-{nm + 1:02d}-01"


def _infer_investigation_goal(message: str, explicit_goal: AnalysisGoal | None = None) -> AnalysisGoal | None:
    if explicit_goal is not None:
        return explicit_goal
    m = _MONTH_PAIR_CN.search(message) or _MONTH_PAIR_ISO.search(message)
    if not m:
        return None
    y1, m1 = int(m.group(1)), int(m.group(2))
    y2 = int(m.group(3)) if m.group(3) else y1
    m2 = int(m.group(4))
    p1 = Period(start=f"{y1:04d}-{m1:02d}-01", end=_next_month(y1, m1))
    p2 = Period(start=f"{y2:04d}-{m2:02d}-01", end=_next_month(y2, m2))
    before, after = (p1, p2) if p1.start < p2.start else (p2, p1)
    metric = None
    lowered = message.lower()
    if any(k in lowered for k in ("商品金额", "不含运费", "item_sales", "商品销售额")):
        metric = "item_sales"
    elif any(k in lowered for k in ("gmv", "成交额", "含运费")):
        metric = "gmv"
    return AnalysisGoal(metric=metric, before=before, after=after, mode="investigate")


def route_query(
    message: str,
    *,
    preferred_runner: Literal["auto", "agent", "workflow", "investigate"] = "auto",
    explicit_goal: AnalysisGoal | None = None,
) -> RouteDecision:
    if preferred_runner == "workflow":
        return RouteDecision(route="fast_workflow", reason="explicit_workflow_mode")
    if preferred_runner == "investigate" or explicit_goal is not None:
        goal = _infer_investigation_goal(message, explicit_goal)
        if goal is not None:
            return RouteDecision(route="deep_investigation", reason="explicit_investigation_goal", goal=goal)
    if preferred_runner == "auto" and _INVESTIGATION_CUES.search(message):
        goal = _infer_investigation_goal(message)
        if goal is not None:
            return RouteDecision(route="deep_investigation", reason="root_cause_intent_detected", goal=goal)
    return RouteDecision(route="fast_agent", reason="standard_analytics_query")


class AdaptiveOrchestrator:
    """Unified entry point coordinating route selection, state persistence, and SSE event emission."""

    def __init__(
        self,
        model: Model,
        tools: Tools,
        store,
        *,
        strong_model: Model | None = None,
        classifier_model: Model | None = None,
        limits: Limits | None = None,
        context_mode: str = "hybrid",
        on_event: Callable[[StreamEvent], None] | None = None,
        cancel_event=None,
        trace_id: str | None = None,
    ):
        self.model = model
        self.strong_model = strong_model
        self.classifier_model = classifier_model
        self.tools = tools
        self.store = store
        self.limits = limits
        self.context_mode = context_mode
        self.on_event = on_event
        self.cancel_event = cancel_event
        self.trace_id = trace_id

    def handle(
        self,
        session_id: str,
        message: str,
        *,
        mode: Literal["auto", "agent", "workflow", "investigate"] = "auto",
        goal: AnalysisGoal | None = None,
        request_id: str | None = None,
        clarification_id: str | None = None,
    ) -> State:
        existing = self.store.load(session_id)
        if existing and "investigation" in existing.workflow_data:
            saved_goal = AnalysisGoal.model_validate(existing.workflow_data["investigation"]["goal"])
            decision = RouteDecision(route="deep_investigation", reason="resume_existing_investigation", goal=saved_goal)
        elif existing and existing.runner_hint if hasattr(existing, "runner_hint") else False:
            decision = route_query(message, preferred_runner=mode, explicit_goal=goal)
        else:
            decision = route_query(message, preferred_runner=mode, explicit_goal=goal)

        # Pre-execution zero-token complexity estimation for task-level model routing
        retrieved_tables: list[str] = []
        if self.tools.retriever is not None:
            try:
                bundle = self.tools.retriever.retrieve(message, top_tables=4, top_metrics=4, top_chunks=1)
                retrieved_tables = [(t.get("table") or t.get("name")) if isinstance(t, dict) else str(t) for t in bundle.tables]
            except Exception:
                retrieved_tables = []
        cross_req = bool(re.search(r"(大区|区域规则|ops_regions|regional|playbook|手册)", message, re.I))
        complexity = estimate_query_complexity(
            message,
            decision=decision,
            catalog=self.tools.catalog,
            retrieved_tables=retrieved_tables,
            cross_source=cross_req,
            classifier_model=self.classifier_model,
        )
        decision = decision.model_copy(update={"complexity": complexity})

        selected_model = self.strong_model if (complexity.tier == "complex" and self.strong_model is not None) else self.model

        if self.on_event:
            self.on_event(
                StreamEvent(
                    event="route_selected",
                    session_id=session_id,
                    run_id=existing.run_id if existing else uid("run"),
                    data=decision.model_dump(mode="json"),
                )
            )

        if decision.route == "deep_investigation" and decision.goal is not None:
            inv_rt = InvestigationRuntime(
                selected_model,
                self.tools,
                self.store,
                decision.goal,
                limits=self.limits,
                on_event=self.on_event,
                cancel_event=self.cancel_event,
                trace_id=self.trace_id,
            )
            return inv_rt.turn(session_id, message=message, request_id=request_id, clarification_id=clarification_id)

        if decision.route == "fast_workflow":
            wf_rt = WorkflowRuntime(
                selected_model,
                self.tools,
                self.store,
                limits=self.limits,
                context_mode=self.context_mode,
                on_event=self.on_event,
                cancel_event=self.cancel_event,
                trace_id=self.trace_id,
            )
            return wf_rt.turn(session_id, message=message, request_id=request_id, clarification_id=clarification_id)

        agent_rt = Runtime(
            selected_model,
            self.tools,
            self.store,
            limits=self.limits,
            context_mode=self.context_mode,
            on_event=self.on_event,
            cancel_event=self.cancel_event,
            trace_id=self.trace_id,
        )
        state = agent_rt.turn(session_id, message=message, request_id=request_id, clarification_id=clarification_id)

        # Layer 3: Clean-slate task-level retry escalation (never switches mid-turn to preserve KV cache & avoid anchoring)
        if (
            state.status in {Status.FAILED, Status.EXHAUSTED}
            and selected_model is self.model
            and self.strong_model is not None
            and self.strong_model is not self.model
            and not (self.cancel_event is not None and self.cancel_event.is_set())
        ):
            METRICS.inc("chatbi_model_fallback_total", from_model="standard_tier", to_model="strong_tier_clean_retry")
            if self.on_event:
                self.on_event(
                    StreamEvent(
                        event="model_fallback",
                        session_id=session_id,
                        run_id=state.run_id,
                        data={"reason": f"clean_slate_retry_after_{state.status}", "from_tier": "plus", "to_tier": "max"},
                    )
                )
            retry_session_id = f"{session_id}__escalated_{uid('r')}"
            strong_rt = Runtime(
                self.strong_model,
                self.tools,
                self.store,
                limits=self.limits,
                context_mode=self.context_mode,
                on_event=self.on_event,
                cancel_event=self.cancel_event,
                trace_id=self.trace_id,
            )
            escalated = strong_rt.turn(retry_session_id, message=message, request_id=uid("req_esc"))
            escalated.session_id = session_id
            escalated.workflow_data["escalated_from_run"] = state.run_id
            self.store.save(escalated)
            return escalated

        return state

    def resume(self, session_id: str, run_id: str | None = None) -> State:
        """Resume an interrupted/cancelled session from its latest persisted checkpoint."""
        loaded = self.store.latest_checkpoint(session_id, run_id=run_id)
        existing = loaded[0] if loaded else self.store.load(session_id)
        if existing and "investigation" in existing.workflow_data:
            saved_goal = AnalysisGoal.model_validate(existing.workflow_data["investigation"]["goal"])
            inv_rt = InvestigationRuntime(
                self.model,
                self.tools,
                self.store,
                saved_goal,
                limits=self.limits,
                on_event=self.on_event,
                cancel_event=self.cancel_event,
                trace_id=self.trace_id,
            )
            return inv_rt.resume(session_id, run_id=run_id)
        agent_rt = Runtime(
            self.model,
            self.tools,
            self.store,
            limits=self.limits,
            context_mode=self.context_mode,
            on_event=self.on_event,
            cancel_event=self.cancel_event,
            trace_id=self.trace_id,
        )
        return agent_rt.resume(session_id, run_id=run_id)
