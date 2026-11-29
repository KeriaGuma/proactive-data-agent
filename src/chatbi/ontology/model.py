"""Declarative 4-layer Business Ontology models: Entities, Metric Causal Tree, Event Calendar, Monitor Policies."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from chatbi.contracts import Period, Strict
from chatbi.engine.storage import fingerprint
from chatbi.guardrails.semantics import ASSETS_ROOT


class EntityRouting(Strict):
    default_channel: str = "feishu_ops_hq"
    overrides: dict[str, dict[str, str]] = Field(default_factory=dict)


class EntityNode(Strict):
    id: str
    name: str
    table: str
    key_column: str
    owner_principal: str = "hq_analyst"
    description: str = ""
    drilldown_children: list[str] = Field(default_factory=list)
    routing: EntityRouting = Field(default_factory=EntityRouting)


class MetricTreeNode(Strict):
    name: str
    additivity: Literal["additive", "ratio"] = "additive"
    formula: str = ""
    decomposition: Literal["symmetric_two_factor", "none"] = "none"
    factors: list[str] = Field(default_factory=list)
    drilldown_order: list[str] = Field(default_factory=list)
    orthogonal_pairs: dict[str, str] = Field(default_factory=dict)
    playbook_ref: str = ""


class BusinessEvent(Strict):
    id: str
    name: str
    start: str
    end: str
    affected_metrics: list[str] = Field(default_factory=list)
    affected_scopes: list[str] = Field(default_factory=lambda: ["*"])
    expected_direction: Literal["drop", "spike", "both"] = "both"
    suppress_alert: bool = True
    note: str = ""
    source: Literal["yaml", "user_feedback"] = "yaml"

    @model_validator(mode="after")
    def _validate_date_window(self) -> BusinessEvent:
        s = date.fromisoformat(self.start)
        e = date.fromisoformat(self.end)
        if s > e:
            raise ValueError("start date must be on or before end date")
        return self

    def overlaps_period(self, period: Period) -> bool:
        e_start = date.fromisoformat(self.start)
        e_end = date.fromisoformat(self.end)
        p_start = date.fromisoformat(period.start)
        p_end = date.fromisoformat(period.end)
        return e_start < p_end and e_end > p_start

    def matches(self, *, metric: str, period: Period, direction: str, scope_values: list[str]) -> bool:
        if "*" not in self.affected_metrics and metric not in self.affected_metrics:
            return False
        if not self.overlaps_period(period):
            return False
        if self.expected_direction != "both" and self.expected_direction != direction:
            return False
        if "*" in self.affected_scopes or not scope_values:
            return True
        return any(s in self.affected_scopes for s in scope_values)


class MonitorRule(Strict):
    id: str
    name: str
    metric: str
    principal: str = "hq_analyst"
    window_policy: Literal["static", "rolling_mom", "rolling_7d_wow", "mtd_vs_prev"] = "static"
    before: Period | None = None
    after: Period | None = None
    filters: dict[str, str] = Field(default_factory=dict)
    direction: Literal["drop", "spike", "both"] = "both"
    min_abs_delta: float = Field(default=0.0, ge=0.0)
    min_pct_change: float = Field(default=0.05, ge=0.0)
    p1_pct_change: float = Field(default=0.15, ge=0.0)
    zscore_threshold: float | None = Field(default=None, ge=0.5)
    min_observed_days: int = Field(default=25, ge=1, le=366)
    auto_rca: bool = True
    subspace_spotlight: bool = False
    subspace_min_share: float = Field(default=0.10, ge=0.01, le=1.0)
    subspace_min_pct_change: float = Field(default=0.25, ge=0.05)
    auto_deep_research: bool = False
    channels: list[Literal["in_app", "feishu"]] = Field(default_factory=lambda: ["in_app", "feishu"])
    enabled: bool = True

    @model_validator(mode="after")
    def _validate_window(self) -> MonitorRule:
        if self.window_policy == "static" and (self.before is None or self.after is None):
            raise ValueError("static window_policy requires explicit before and after periods")
        return self


class AlertRecord(Strict):
    id: str
    run_id: str
    monitor_id: str
    monitor_name: str
    metric: str
    principal: str
    alert_type: Literal["business_anomaly", "masked_subspace_anomaly", "data_quality", "suppressed_digest"]
    severity: Literal["P1", "P2", "P3", "INFO"]
    status: Literal["open", "acknowledged", "resolved", "false_positive", "suppressed"]
    dedup_key: str
    before: Period
    after: Period
    title: str
    summary: str
    metrics_snapshot: dict[str, Any] = Field(default_factory=dict)
    rca: dict[str, Any] = Field(default_factory=dict)
    deep_research: dict[str, Any] | None = None
    suppressed_by: list[dict[str, Any]] = Field(default_factory=list)
    audit: dict[str, Any] = Field(default_factory=dict)
    deliveries: list[dict[str, Any]] = Field(default_factory=list)
    created: float
    updated: float


class AlertActionRequest(Strict):
    action: Literal["acknowledge", "resolve", "false_positive", "repush_feishu", "deep_research"]
    note: str = Field(default="", max_length=500)
    register_event_name: str | None = Field(default=None, max_length=120)
    suppress_future: bool = True


class BusinessOntology:
    """In-memory view of the 4-layer Business Ontology, merged with dynamic feedback events."""

    def __init__(self, raw: dict[str, Any], path: Path | None = None):
        self.raw = raw
        self.path = path
        self.id: str = str(raw.get("id", "business-ontology-v1"))
        self.domain: str = str(raw.get("domain", "ecommerce"))
        self.currency: str = str(raw.get("currency", "BRL"))
        self.hash: str = fingerprint(raw)
        self.entities: dict[str, EntityNode] = {
            e["id"]: EntityNode.model_validate(e) for e in raw.get("entities", [])
        }
        self.metric_tree: dict[str, MetricTreeNode] = {
            k: MetricTreeNode.model_validate(v) for k, v in raw.get("metric_tree", {}).items()
        }
        self.static_events: list[BusinessEvent] = [
            BusinessEvent.model_validate({**ev, "source": "yaml"}) for ev in raw.get("events", [])
        ]
        self.monitors: list[MonitorRule] = [
            MonitorRule.model_validate(m) for m in raw.get("monitors", [])
        ]

    def get_metric_node(self, metric: str) -> MetricTreeNode | None:
        return self.metric_tree.get(metric)

    def get_drilldown_path(self, metric: str) -> list[str]:
        node = self.metric_tree.get(metric)
        return list(node.drilldown_order) if node else ["buyer_state", "category"]

    def get_orthogonal_dimension(self, metric: str, primary_dim: str) -> str | None:
        node = self.metric_tree.get(metric)
        if not node:
            return None
        return node.orthogonal_pairs.get(primary_dim)

    def resolve_channel(self, scope_values: list[str]) -> str:
        ent = self.entities.get("buyer_state")
        if ent and len(scope_values) == 1 and scope_values[0] in ent.routing.overrides:
            return ent.routing.overrides[scope_values[0]].get("channel", ent.routing.default_channel)
        return ent.routing.default_channel if ent else "feishu_ops_hq"

    def match_events(
        self,
        *,
        metric: str,
        period: Period,
        direction: str,
        scope_values: list[str],
        dynamic_events: list[BusinessEvent] | None = None,
    ) -> list[BusinessEvent]:
        all_events = [*self.static_events, *(dynamic_events or [])]
        return [
            ev
            for ev in all_events
            if ev.matches(metric=metric, period=period, direction=direction, scope_values=scope_values)
        ]

    def to_summary(self, dynamic_events: list[BusinessEvent] | None = None) -> dict[str, Any]:
        return {
            "id": self.id,
            "domain": self.domain,
            "currency": self.currency,
            "hash": self.hash[:16],
            "entities": [e.model_dump() for e in self.entities.values()],
            "metric_tree": {k: v.model_dump() for k, v in self.metric_tree.items()},
            "events": [e.model_dump() for e in [*self.static_events, *(dynamic_events or [])]],
            "monitors": [m.model_dump() for m in self.monitors],
        }


def load_ontology(path: Path | None = None) -> BusinessOntology:
    target = path or (ASSETS_ROOT / "semantics" / "business_ontology.yaml")
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    return BusinessOntology(data, path=target)
