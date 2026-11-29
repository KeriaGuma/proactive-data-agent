"""Adaptive Dual-Speed Intent Router dispatching between Fast Query/Comparison Path and Deep Investigation Loop."""
from __future__ import annotations

import re
from typing import Callable, Literal

from pydantic import Field

from chatbi.contracts import AnalysisGoal, Period, State, StreamEvent, Strict, uid
from chatbi.models import Model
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


class RouteDecision(Strict):
    route: Literal["fast_agent", "fast_workflow", "deep_investigation"]
    reason: str
    goal: AnalysisGoal | None = Field(default=None)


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
        limits: Limits | None = None,
        context_mode: str = "hybrid",
        on_event: Callable[[StreamEvent], None] | None = None,
    ):
        self.model = model
        self.tools = tools
        self.store = store
        self.limits = limits
        self.context_mode = context_mode
        self.on_event = on_event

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
                self.model,
                self.tools,
                self.store,
                decision.goal,
                limits=self.limits,
                on_event=self.on_event,
            )
            return inv_rt.turn(session_id, message=message, request_id=request_id, clarification_id=clarification_id)

        if decision.route == "fast_workflow":
            wf_rt = WorkflowRuntime(
                self.model,
                self.tools,
                self.store,
                limits=self.limits,
                context_mode=self.context_mode,
                on_event=self.on_event,
            )
            return wf_rt.turn(session_id, message=message, request_id=request_id, clarification_id=clarification_id)

        agent_rt = Runtime(
            self.model,
            self.tools,
            self.store,
            limits=self.limits,
            context_mode=self.context_mode,
            on_event=self.on_event,
        )
        return agent_rt.turn(session_id, message=message, request_id=request_id, clarification_id=clarification_id)
