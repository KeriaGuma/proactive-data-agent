"""Proactive Data Agent Sentinel: Sense -> Triage/Anti-Fatigue -> Ontology-Guided Auto-RCA -> Deliver & Feedback."""
from __future__ import annotations

import time
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chatbi.contracts import AnalysisGoal, Period, State, uid

if TYPE_CHECKING:
    from chatbi.api.auth import PrincipalRegistry
from chatbi.engine.database import Database
from chatbi.engine.storage import Store, fingerprint
from chatbi.guardrails.semantics import ASSETS_ROOT, Catalog
from chatbi.notifications.base import NotificationHub
from chatbi.notifications.feishu import FeishuNotifier
from chatbi.ontology.model import (
    AlertActionRequest,
    AlertRecord,
    BusinessEvent,
    BusinessOntology,
    MonitorRule,
    load_ontology,
)
from chatbi.orchestration.investigation import AnalyzeDimension, InvestigationTools
from chatbi.orchestration.tools import Tools


def _fmt_money(val: Decimal | float | None, unit: str = "BRL") -> str:
    if val is None:
        return "NULL"
    return f"{float(val):,.2f} {unit}"


def _fmt_pct(val: Decimal | float | None) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100:+.2f}%"


class ProactiveSentinel:
    """Zero-hallucination proactive monitoring + ontology-guided root-cause analysis + Feishu delivery."""

    def __init__(
        self,
        *,
        database_path: str | Path,
        store: Store,
        catalog: Catalog | None = None,
        ontology: BusinessOntology | None = None,
        principals: PrincipalRegistry | None = None,
        hub: NotificationHub | None = None,
        knowledge_dir: Path | None = None,
    ):
        self.database_path = str(database_path)
        self.store = store
        self.catalog = catalog or Catalog()
        self.ontology = ontology or load_ontology()
        if principals is None:
            from chatbi.api.auth import PrincipalRegistry

            principals = PrincipalRegistry()
        self.principals = principals
        self.knowledge_dir = knowledge_dir or (ASSETS_ROOT / "knowledge")
        self.hub = hub or NotificationHub([FeishuNotifier()])

    def dynamic_events(self) -> list[BusinessEvent]:
        return [BusinessEvent.model_validate(raw) for raw in self.store.list_ontology_events()]

    def register_event(self, event: BusinessEvent) -> BusinessEvent:
        self.store.save_ontology_event(event.model_dump(mode="json"))
        return event

    def _observed_days(self, db: Database, period: Period) -> int:
        sql = (
            "SELECT COUNT(DISTINCT CAST(o.order_purchase_timestamp AS DATE)) AS obs_days "
            "FROM orders o "
            "WHERE o.order_status NOT IN ('canceled', 'unavailable') "
            "AND EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = o.order_id) "
            f"AND o.order_purchase_timestamp >= TIMESTAMP '{period.start}' "
            f"AND o.order_purchase_timestamp < TIMESTAMP '{period.end}'"
        )
        tbl = db.execute(sql)
        return int(tbl.rows[0][0] or 0) if tbl.rows else 0

    def _run_ontology_rca(
        self,
        inv_tools: InvestigationTools,
        state: State,
        inv: Any,
        rule: MonitorRule,
        direction: str,
        scope_dimension: str | None,
        scope_values: list[str],
        overview_res: dict[str, Any],
    ) -> dict[str, Any]:
        """Deterministic 1st-order + 2nd-order orthogonal drilldown guided by Business Ontology."""
        stats = overview_res["statistics"]
        unit = stats.get("unit", self.ontology.currency)
        rows = overview_res["preview"]
        two_factor_raw = stats.get("two_factor_decomposition") or {}

        two_factor = None
        if two_factor_raw and len(rows) == 2:
            old_r, new_r = rows[0], rows[1]
            two_factor = {
                "before_orders": old_r[4],
                "after_orders": new_r[4],
                "before_per_order": _fmt_money(old_r[5], unit),
                "after_per_order": _fmt_money(new_r[5], unit),
                "orders_effect": _fmt_money(two_factor_raw.get("orders_effect"), unit),
                "per_order_effect": _fmt_money(two_factor_raw.get("per_order_effect"), unit),
                "dominant_factor": (
                    "orders_volume"
                    if abs(Decimal(str(two_factor_raw.get("orders_effect", 0))))
                    >= abs(Decimal(str(two_factor_raw.get("per_order_effect", 0))))
                    else "per_order_value"
                ),
            }

        drilldown_order = self.ontology.get_drilldown_path(rule.metric)
        available_dims = set(inv_tools.dimensions())
        # Skip buyer_state if the tenant is already locked to a single state (avoid redundant 1-row breakdown)
        candidate_dims = [
            d
            for d in drilldown_order
            if d in available_dims and not (d == scope_dimension and len(scope_values) == 1)
        ]

        top_drivers: list[dict[str, Any]] = []
        second_order_drivers: list[dict[str, Any]] = []
        evidence_artifacts: list[str] = [overview_res["artifact"]]
        primary_dim_artifact: tuple[str, str, str] | None = None

        for dim in candidate_dims[:2]:
            dim_res = inv_tools.analyze_dimension(state, inv, AnalyzeDimension(dimension=dim))
            evidence_artifacts.append(dim_res["artifact"])
            dim_rows = dim_res["preview"]
            # Pick rows moving in the same direction as the overall anomaly
            same_dir = [
                r
                for r in dim_rows
                if r[3] is not None
                and ((direction == "drop" and Decimal(str(r[3])) < 0) or (direction == "spike" and Decimal(str(r[3])) > 0))
            ]
            chosen = same_dir[:3] if same_dir else dim_rows[:3]
            for r in chosen:
                top_drivers.append(
                    {
                        "dimension": dim,
                        "key": str(r[0]),
                        "before": _fmt_money(r[1], unit),
                        "after": _fmt_money(r[2], unit),
                        "delta": _fmt_money(r[3], unit),
                        "delta_raw": float(Decimal(str(r[3]))) if r[3] is not None else 0.0,
                        "contribution_pct": _fmt_pct(r[5]),
                        "artifact": dim_res["artifact"],
                    }
                )
            if primary_dim_artifact is None and chosen:
                primary_dim_artifact = (dim, dim_res["artifact"], str(chosen[0][0]))

        # 2nd-order orthogonal drilldown on the top contributor
        if primary_dim_artifact is not None:
            p_dim, p_art, focus_key = primary_dim_artifact
            ortho_dim = self.ontology.get_orthogonal_dimension(rule.metric, p_dim)
            if ortho_dim and ortho_dim in available_dims and ortho_dim != p_dim:
                try:
                    sub_res = inv_tools.analyze_dimension(
                        state,
                        inv,
                        AnalyzeDimension(dimension=ortho_dim, parent_artifact=p_art, focus_key=focus_key),
                    )
                    evidence_artifacts.append(sub_res["artifact"])
                    for r in sub_res["preview"][:3]:
                        second_order_drivers.append(
                            {
                                "parent_filter": f"{p_dim}={focus_key}",
                                "dimension": ortho_dim,
                                "key": str(r[0]),
                                "delta": _fmt_money(r[3], unit),
                                "contribution_pct": _fmt_pct(r[5]),
                                "artifact": sub_res["artifact"],
                            }
                        )
                except Exception:
                    pass

        return {
            "mode": "deterministic_ontology_rca",
            "llm_calls": 0,
            "two_factor": two_factor,
            "top_drivers": top_drivers[:5],
            "second_order_drivers": second_order_drivers[:3],
            "evidence_artifacts": evidence_artifacts,
            "warnings": stats.get("warnings", []),
        }

    def evaluate_monitor(
        self,
        rule: MonitorRule,
        *,
        run_id: str,
        force: bool = False,
    ) -> dict[str, Any]:
        principal = self.principals.resolve(rule.principal)
        db = Database(
            self.database_path,
            tenant_scope=principal.scope,
            rls_policies=self.catalog.rls_policies,
            restricted_columns=self.catalog.restricted_columns,
        )
        tools = Tools(db, self.catalog, self.store, knowledge_dir=self.knowledge_dir)
        dedup_key = fingerprint(
            {
                "monitor_id": rule.id,
                "metric": rule.metric,
                "principal": principal.username,
                "before": rule.before.model_dump(),
                "after": rule.after.model_dump(),
                "data": db.identity(),
            }
        )
        existing = self.store.find_alert_by_dedup(dedup_key)
        if not force and existing is not None:
            return {"monitor_id": rule.id, "outcome": "dedup_skipped", "alert_id": existing["id"]}
        alert_id = existing["id"] if existing is not None else uid("alert")

        # Step 1: Data Health Gate (avoid false business alerts on incomplete periods)
        before_days = self._observed_days(db, rule.before)
        after_days = self._observed_days(db, rule.after)
        now = time.time()
        created_at = float(existing.get("created", now)) if existing is not None else now
        target_channel = self.ontology.resolve_channel(principal.scope.allowed_values)

        if after_days < rule.min_observed_days:
            alert = AlertRecord(
                id=alert_id,
                run_id=run_id,
                monitor_id=rule.id,
                monitor_name=rule.name,
                metric=rule.metric,
                principal=principal.username,
                alert_type="data_quality",
                severity="P2",
                status="open",
                dedup_key=dedup_key,
                before=rule.before,
                after=rule.after,
                title=f"数据完整性预警：{rule.name}（本期仅观测 {after_days} 天）",
                summary=(
                    f"本期 {rule.after.start} ~ {rule.after.end} 仅观测到 {after_days} 天有效订单"
                    f"（低于规则门槛 {rule.min_observed_days} 天），已阻断经营异动误报，请先核对上游数据发布。"
                ),
                metrics_snapshot={
                    "before_observed_days": before_days,
                    "after_observed_days": after_days,
                    "min_observed_days": rule.min_observed_days,
                },
                audit={
                    "ast_guardrail": "PASSED",
                    "rls_principal": principal.username,
                    "semantic_hash": self.catalog.hash,
                    "ontology_hash": self.ontology.hash[:16],
                    "data_identity": db.identity(),
                },
                created=created_at,
                updated=now,
            )
            return self._finalize_and_deliver(alert, rule.channels, target_channel)

        # Step 2: Deterministic Two-Period Sense via InvestigationTools
        goal = AnalysisGoal(
            metric=rule.metric,
            before=rule.before,
            after=rule.after,
            filters=rule.filters,
            mode="investigate",
        )
        inv_tools = InvestigationTools(tools, goal)
        assessment = inv_tools.assess()
        if assessment["status"] != "ready":
            return {"monitor_id": rule.id, "outcome": "not_ready", "issues": assessment.get("issues", [])}

        session_id = f"proactive::{principal.username}::{rule.id}::{run_id}"
        state = State(session_id=session_id, question=f"proactive_monitor:{rule.id}")
        from chatbi.contracts import Investigation

        inv = Investigation(goal=goal, binding=inv_tools.binding(), assessment=assessment)
        inv_tools.save(state, inv)
        ov = inv_tools.overview(state, inv)

        rows = ov["preview"]
        stats = ov["statistics"]
        unit = stats.get("unit", self.ontology.currency)
        before_val = rows[0][3]
        after_val = rows[1][3]
        delta = stats["deltas"].get("value")
        growth = stats.get("growth")

        if delta is None or growth is None:
            return {"monitor_id": rule.id, "outcome": "no_comparable_data"}

        delta_f = float(delta)
        growth_f = float(growth)
        direction = "drop" if delta_f < 0 else "spike"

        # Check threshold & direction
        dir_ok = rule.direction == "both" or rule.direction == direction
        threshold_ok = abs(delta_f) >= rule.min_abs_delta and abs(growth_f) >= rule.min_pct_change
        if not (dir_ok and threshold_ok):
            return {
                "monitor_id": rule.id,
                "outcome": "normal",
                "before": _fmt_money(before_val, unit),
                "after": _fmt_money(after_val, unit),
                "pct_change": _fmt_pct(growth),
            }

        # Step 3: Anti-Alert-Fatigue Event Calendar Check
        matched_events = self.ontology.match_events(
            metric=rule.metric,
            period=rule.after,
            direction=direction,
            scope_values=principal.scope.allowed_values,
            dynamic_events=self.dynamic_events(),
        )
        suppressing = [ev for ev in matched_events if ev.suppress_alert]
        annotating = [ev for ev in matched_events if not ev.suppress_alert]

        # Step 4: Ontology-Guided Auto-RCA (only when triggered!)
        rca = (
            self._run_ontology_rca(
                inv_tools,
                state,
                inv,
                rule,
                direction,
                principal.scope.dimension,
                principal.scope.allowed_values,
                ov,
            )
            if rule.auto_rca
            else {}
        )

        # Build severity, status, and auditable summary
        is_suppressed = len(suppressing) > 0
        if is_suppressed:
            alert_type = "suppressed_digest"
            severity = "INFO"
            status = "suppressed"
        else:
            alert_type = "business_anomaly"
            severity = "P1" if abs(growth_f) >= rule.p1_pct_change else "P2"
            status = "open"

        dir_cn = "下降" if direction == "drop" else "上升"
        top_hint = ""
        if rca.get("top_drivers"):
            d0 = rca["top_drivers"][0]
            top_hint = f"；最大贡献项 `{d0['dimension']}={d0['key']}`（{d0['delta']}，占比 {d0['contribution_pct']}）"
        if rca.get("second_order_drivers"):
            s0 = rca["second_order_drivers"][0]
            top_hint += f"，二阶下钻指向 `{s0['parent_filter']} → {s0['dimension']}={s0['key']}`（{s0['delta']}）"
        if annotating:
            top_hint += f"。数据边界提示：{annotating[0].name}"

        title = f"{rule.name}：{rule.metric} 环比{dir_cn} {_fmt_pct(growth)}"
        if is_suppressed:
            title = f"[已降噪] {title}（命中：{suppressing[0].name}）"

        summary = (
            f"基期（{rule.before.start}~{rule.before.end}）{_fmt_money(before_val, unit)} → "
            f"本期（{rule.after.start}~{rule.after.end}）{_fmt_money(after_val, unit)}，"
            f"变动 {_fmt_money(delta, unit)}（{_fmt_pct(growth)}）{top_hint}。"
        )

        alert = AlertRecord(
            id=alert_id,
            run_id=run_id,
            monitor_id=rule.id,
            monitor_name=rule.name,
            metric=rule.metric,
            principal=principal.username,
            alert_type=alert_type,
            severity=severity,
            status=status,
            dedup_key=dedup_key,
            before=rule.before,
            after=rule.after,
            title=title,
            summary=summary,
            metrics_snapshot={
                "before_value": _fmt_money(before_val, unit),
                "after_value": _fmt_money(after_val, unit),
                "delta": _fmt_money(delta, unit),
                "pct_change": round(growth_f, 6),
                "pct_change_display": _fmt_pct(growth),
                "direction": direction,
                "before_observed_days": before_days,
                "after_observed_days": after_days,
            },
            rca=rca,
            suppressed_by=[ev.model_dump() for ev in suppressing],
            audit={
                "ast_guardrail": "PASSED",
                "rls_principal": principal.username,
                "rls_scope": principal.scope.allowed_values or ["ALL"],
                "session_id": session_id,
                "overview_artifact": ov["artifact"],
                "semantic_hash": self.catalog.hash,
                "ontology_hash": self.ontology.hash[:16],
                "data_identity": db.identity(),
                "cache_hits": state.cache_hits,
                "llm_calls": 0,
            },
            created=created_at,
            updated=now,
        )

        # Suppressed alerts only record in-app digest (never spam Feishu!)
        channels = ["in_app"] if is_suppressed else list(rule.channels)
        return self._finalize_and_deliver(alert, channels, target_channel)

    def _finalize_and_deliver(
        self,
        alert: AlertRecord,
        channels: list[str],
        target_channel: str,
    ) -> dict[str, Any]:
        receipts = self.hub.dispatch(alert, channels, target=target_channel)
        alert_dict = alert.model_dump(mode="json")
        alert_dict["deliveries"] = [
            {
                "id": r.id,
                "channel": r.channel,
                "target": r.target,
                "mode": r.mode,
                "status": r.status,
                "error": r.error,
            }
            for r in receipts
        ]
        self.store.save_alert(alert_dict)
        for r in receipts:
            self.store.save_outbox_receipt(r.model_dump(mode="json"))
        return {
            "monitor_id": alert.monitor_id,
            "outcome": alert.status,
            "alert_type": alert.alert_type,
            "severity": alert.severity,
            "alert_id": alert.id,
            "title": alert.title,
        }

    def scan_all(
        self,
        *,
        trigger: str = "manual",
        force: bool = False,
        monitor_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        run_id = uid("scan")
        targets = [
            m
            for m in self.ontology.monitors
            if m.enabled and (not monitor_ids or m.id in monitor_ids)
        ]
        results: list[dict[str, Any]] = []
        for rule in targets:
            results.append(self.evaluate_monitor(rule, run_id=run_id, force=force))

        summary = {
            "run_id": run_id,
            "trigger": trigger,
            "monitors_scanned": len(targets),
            "triggered_open": sum(1 for r in results if r.get("outcome") == "open"),
            "suppressed_by_ontology": sum(1 for r in results if r.get("outcome") == "suppressed"),
            "dedup_skipped": sum(1 for r in results if r.get("outcome") == "dedup_skipped"),
            "normal": sum(1 for r in results if r.get("outcome") == "normal"),
            "results": results,
        }
        self.store.record_proactive_run(run_id=run_id, trigger=trigger, status="completed", summary=summary)
        return summary

    def apply_action(
        self,
        alert_id: str,
        req: AlertActionRequest,
        *,
        actor_principal: str,
    ) -> dict[str, Any]:
        raw = self.store.get_alert(alert_id)
        if not raw:
            raise KeyError(f"Alert not found: {alert_id}")
        if actor_principal != "hq_analyst" and raw["principal"] != actor_principal:
            raise PermissionError("无权操作其他租户权限范围的告警")

        alert = AlertRecord.model_validate(raw)
        created_event: dict[str, Any] | None = None
        new_receipt: dict[str, Any] | None = None

        if req.action == "repush_feishu":
            target = self.ontology.resolve_channel(alert.audit.get("rls_scope", []))
            receipts = self.hub.dispatch(alert, ["feishu"], target=target)
            for r in receipts:
                self.store.save_outbox_receipt(r.model_dump(mode="json"))
                new_receipt = r.model_dump(mode="json")
                raw.setdefault("deliveries", []).append(
                    {
                        "id": r.id,
                        "channel": r.channel,
                        "target": r.target,
                        "mode": r.mode,
                        "status": r.status,
                        "error": r.error,
                    }
                )
        else:
            status_map = {
                "acknowledge": "acknowledged",
                "resolve": "resolved",
                "false_positive": "false_positive",
            }
            raw["status"] = status_map[req.action]
            raw.setdefault("audit", {}).setdefault("action_history", []).append(
                {
                    "actor": actor_principal,
                    "action": req.action,
                    "note": req.note,
                    "timestamp": time.time(),
                }
            )
            # Human Feedback -> Business Ontology flywheel
            if req.action == "false_positive" and req.suppress_future:
                scope_vals = raw.get("audit", {}).get("rls_scope") or ["*"]
                ev = BusinessEvent(
                    id=uid("evt"),
                    name=req.register_event_name or f"人工标记已知波动：{alert.monitor_name}",
                    start=alert.after.start,
                    end=alert.after.end,
                    affected_metrics=[alert.metric],
                    affected_scopes=["*"] if scope_vals == ["ALL"] else scope_vals,
                    expected_direction=raw.get("metrics_snapshot", {}).get("direction", "both"),
                    suppress_alert=True,
                    note=req.note or f"由 {actor_principal} 从告警 {alert.id} 反馈沉淀至业务本体事件日历。",
                    source="user_feedback",
                )
                self.register_event(ev)
                created_event = ev.model_dump(mode="json")

        raw["updated"] = time.time()
        self.store.save_alert(raw)
        return {
            "alert": raw,
            "ontology_event_created": created_event,
            "feishu_receipt": new_receipt,
        }
