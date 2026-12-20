"""Core domain contracts shared across orchestration, guardrails, and storage."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


def uid(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:16]}"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Status(StrEnum):
    RUNNING = "running"
    WAITING = "awaiting_user"
    COMPLETED = "completed"
    FAILED = "failed"
    EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class TenantScope(Strict):
    """Row-level security scope bound to an authenticated principal."""
    principal: str = "local_analyst"
    department: str = "all"
    dimension: str | None = None
    allowed_values: list[str] = Field(default_factory=list)

    @property
    def unrestricted(self) -> bool:
        return self.dimension is None


class Plan(Strict):
    metric: str
    start: str = "2017-01-01"
    end: str = "2018-09-01"  # exclusive upper bound
    dimensions: list[str] = Field(default_factory=list, max_length=4)
    filters: dict[str, str] = Field(default_factory=dict)
    limit: int | None = Field(default=None, ge=1, le=1000)
    descending: bool = False
    aliases: dict[str, str] = Field(default_factory=dict)
    version: str = "olist-v0.1"


class Table(Strict):
    columns: list[str]
    rows: list[list[Any]]
    types: list[str] = Field(default_factory=list)
    complete: bool = True


class Check(Strict):
    name: str
    status: Literal["passed", "failed", "not_covered"]
    detail: str
    severity: Literal["hard", "soft"] | None = None
    location: dict[str, Any] | None = None
    suggested_fix: str | None = None


class OutputColumn(Strict):
    name: str = Field(min_length=1, max_length=64)
    source: str | None = Field(default=None, min_length=1, max_length=64)


class OutputOrder(Strict):
    column: str = Field(min_length=1, max_length=64, description="Target output column name")
    descending: bool = False


class OutputPlan(Strict):
    columns: list[OutputColumn] = Field(min_length=1, max_length=20)
    order_by: list[OutputOrder] = Field(default_factory=list, max_length=5)
    limit: int | None = Field(default=None, ge=1, le=1000)
    evidence: str = Field(default="", max_length=500)


class Period(Strict):
    start: str
    end: str = Field(description="Exclusive end date YYYY-MM-DD")


ComparisonPreset = Literal[
    "yoy_ytd",
    "yoy_last_month",
    "rolling_mom",
    "mtd_vs_prev",
    "rolling_7d_wow",
]


class ComparisonColumn(Strict):
    name: str = Field(min_length=1, max_length=64)
    role: str


class ComparisonSort(Strict):
    role: str
    descending: bool = False


class ComparisonPlan(Strict):
    metric: str
    before: Period | None = None
    after: Period | None = None
    time_preset: ComparisonPreset | None = Field(
        default=None,
        description=(
            "推荐用于同比/环比等相对周期对比（如 yoy_ytd 今年迄今同比去年同期、yoy_last_month 最新完整月同比、"
            "rolling_mom 最新完整月环比、mtd_vs_prev 当月截至水位线环比、rolling_7d_wow 近7天环比）。"
            "传入 time_preset 时由系统按数仓最新水位线确定性计算 (before, after)，禁止同时手填 before/after。"
        ),
    )
    allow_unequal_span: bool = Field(
        default=False,
        description="默认拒绝跨度差超过 3 天的不等长两期对比（防今年 YTD 与去年全年错位）；仅当业务明确要求时设为 true。",
    )
    dimensions: list[str] = Field(default_factory=list, max_length=2)
    filters: dict[str, str] = Field(default_factory=dict)
    exclude_nulls: list[str] = Field(default_factory=list)
    minimum_before: Decimal | None = None
    columns: list[ComparisonColumn] = Field(min_length=1, max_length=8)
    order_by: list[ComparisonSort] = Field(default_factory=list, max_length=4)
    limit: int | None = Field(default=None, ge=1, le=1000)
    evidence: str = Field(min_length=1, max_length=500)
    version: str = "olist-v0.1"

    @model_validator(mode="after")
    def validate_periods(self) -> ComparisonPlan:
        has_before = self.before is not None
        has_after = self.after is not None
        if self.time_preset is not None:
            if has_before or has_after:
                raise ValueError("comparison_plan: time_preset 与手动 before/after 不可同时传入；请二选一")
            return self
        if not (has_before and has_after):
            raise ValueError("comparison_plan: 必须提供成对的 before/after 或使用 time_preset")
        assert self.before is not None and self.after is not None
        parsed: list[tuple[date, date]] = []
        for label, p in (("before", self.before), ("after", self.after)):
            try:
                s, e = date.fromisoformat(p.start), date.fromisoformat(p.end)
            except ValueError as exc:
                raise ValueError(f"comparison_plan: {label} 日期须为 YYYY-MM-DD 格式") from exc
            if s.isoformat() != p.start or e.isoformat() != p.end:
                raise ValueError(f"comparison_plan: {label} 日期须为严格 YYYY-MM-DD 格式")
            if s >= e:
                raise ValueError(f"comparison_plan: {label} 开始日必须早于结束日（结束日不含）")
            parsed.append((s, e))
        (b_start, b_end), (a_start, a_end) = parsed
        if b_end > a_start:
            raise ValueError(
                f"comparison_plan: 两期必须按时间先后排列且不重叠（before={self.before.start}~{self.before.end}, "
                f"after={self.after.start}~{self.after.end}）；请勿将今年与去年填反"
            )
        b_days = (b_end - b_start).days
        a_days = (a_end - a_start).days
        if not self.allow_unequal_span and abs(b_days - a_days) > 3:
            raise ValueError(
                f"comparison_plan: 两期跨度不等长（before={b_days}天 vs after={a_days}天），"
                "疑似将未满一年的今年(YTD)与去年全年错位对比；请改用 time_preset='yoy_ytd' 对齐同期窗口，"
                "或在确认业务确需不等长对比时显式设置 allow_unequal_span=true"
            )
        return self


Requirement = Literal[
    "refund_events", "payment_event_time", "cost",
    "causal_proof", "enterprise_complete", "published_definition",
]
EvidenceId = Annotated[str, Field(pattern=r"^analysis_evidence_[0-9a-f]{16}$")]


class AnalysisGoal(Strict):
    metric: str | None = Field(default=None, max_length=64)
    after: Period
    before: Period | None = None
    mode: Literal["auto", "query", "investigate"] = "auto"
    filters: dict[str, str] = Field(default_factory=dict, max_length=8)
    requirements: list[Requirement] = Field(default_factory=list, max_length=6)
    coverage: Literal["public_sample", "upstream_complete"] = "public_sample"
    scenario: Literal["auto", "transaction", "structure", "fulfillment", "reviews"] = "auto"

    @model_validator(mode="after")
    def validate_windows(self):
        for p in (self.before, self.after):
            if p is not None:
                start, end = date.fromisoformat(p.start), date.fromisoformat(p.end)
                if start.isoformat() != p.start or end.isoformat() != p.end:
                    raise ValueError("analysis_goal: 日期须为 YYYY-MM-DD 格式")
                if start >= end:
                    raise ValueError("analysis_goal: 开始日须早于结束日")
        if self.before and self.before.end > self.after.start:
            raise ValueError("analysis_goal: 两期须按时间先后且不重叠")
        if len(self.requirements) != len(set(self.requirements)):
            raise ValueError("analysis_goal: 重复的数据要求")
        return self

    @property
    def resolved_mode(self) -> Literal["query", "investigate"]:
        if self.mode == "auto":
            return "investigate" if self.before else "query"
        return self.mode


class Investigation(Strict):
    schema_version: Literal[1] = 1
    goal: AnalysisGoal
    binding: dict[str, Any]
    assessment: dict[str, Any] = Field(default_factory=dict)
    overview: str | None = None
    receipts: dict[str, str] = Field(default_factory=dict)
    hypotheses: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    observations: list[dict[str, Any]] = Field(default_factory=list, max_length=24)
    revisions: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    rag_citations: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    database_executions: int = 0
    no_new_evidence: int = 0
    stop_reason: str | None = None


class State(Strict):
    session_id: str
    run_id: str = Field(default_factory=lambda: uid("run"))
    revision: int = 0
    status: Status = Status.RUNNING
    messages: list[dict[str, Any]] = Field(default_factory=list)
    question: str = ""
    pending: dict[str, Any] | None = None
    clarifications: list[dict[str, Any]] = Field(default_factory=list)
    plans: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    rag_citations: list[dict[str, Any]] = Field(default_factory=list)
    final: dict[str, Any] | None = None
    steps: int = 0
    tokens: int = 0
    unknown_usage_calls: int = 0
    cache_hits: int = 0
    elapsed: float = 0
    error: str | None = None
    last_action: str | None = None
    repeats: int = 0
    workflow_node: str = "decide"
    workflow_data: dict[str, Any] = Field(default_factory=dict)
    processed_requests: list[str] = Field(default_factory=list)
    output_plan: OutputPlan | None = None
    output_origin: str | None = None


class StreamEvent(Strict):
    event: Literal[
        "route_selected",
        "context_retrieved",
        "context_compacted",
        "ambiguity_check",
        "model_step",
        "model_fallback",
        "tool_result",
        "cache_hit",
        "hypothesis_update",
        "checkpoint_resumed",
        "cancelled",
        "ood_refused",
        "completed",
        "awaiting_user",
        "error",
    ]
    session_id: str
    run_id: str
    data: dict[str, Any]


def json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(type(value).__name__)
