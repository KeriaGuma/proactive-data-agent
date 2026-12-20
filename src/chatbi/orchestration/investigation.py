"""Hypothesis-driven Autonomous Root-Cause Investigation Runtime + D6 Comparison Baselines."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from chatbi.contracts import (
    AnalysisGoal,
    ComparisonPlan,
    EvidenceId,
    Investigation,
    Plan,
    State,
    Status,
    Strict,
    Table,
    uid,
)
from chatbi.engine.storage import dumps, fingerprint
from chatbi.guardrails.comparison import compile_comparison
from chatbi.guardrails.report_verifier import verify_report_l1, verify_report_l2
from chatbi.guardrails.semantics import ASSETS_ROOT
from chatbi.orchestration.runtime import Limits, Runtime, _parse_tool_arguments
from chatbi.orchestration.tools import Empty, Read, Tools


def _dec(val) -> Decimal | None:
    if val is None:
        return None
    d = Decimal(str(val))
    if not d.is_finite():
        raise ValueError("非有限数值")
    return d


class AnalyzeDimension(Strict):
    dimension: str = Field(min_length=1, max_length=64)
    parent_artifact: EvidenceId | None = None
    focus_key: str | None = Field(default=None, max_length=100)


class HypothesisRequest(Strict):
    kind: Literal["orders_change", "per_order_change", "daily_change", "group_change", "value_change"]
    direction: Literal["increase", "decrease", "unchanged"]
    dimension: str | None = None
    key: str | None = Field(default=None, max_length=100)
    scope_artifact: EvidenceId | None = None


class TestHypothesis(Strict):
    hypothesis_id: str
    artifact: EvidenceId


class ReviseInvestigation(Strict):
    next_step: Literal[
        "inspect_scale", "inspect_per_order", "inspect_calendar",
        "inspect_dimension", "inspect_subgroup", "finish", "clarify",
    ]
    evidence_artifacts: list[EvidenceId] = Field(min_length=1, max_length=4)


class FinishInvestigation(Strict):
    stop_reason: Literal["sufficient_evidence", "no_change", "missing_data"] = "sufficient_evidence"
    summary: str = Field(default="", max_length=800)
    next_questions: list[str] = Field(default_factory=list, max_length=3)


class ClarifyInvestigation(Strict):
    question: str = Field(min_length=1, max_length=500)


INVESTIGATION_SPECS = {
    "analyze_overview": (
        Empty,
        "计算目标范围两期总体指标、有效订单规模、对应单均金额（两因素对称分解）及日历日均观察。",
    ),
    "analyze_dimension": (
        AnalyzeDimension,
        "按指定维度拆解两期变化与贡献度；支持传入 parent_artifact 与 focus_key 对异常头部子集继续向正交维度下钻。",
    ),
    "register_hypothesis": (
        HypothesisRequest,
        "提出可被数据证伪的数值方向假设（订单量变化、单均变化、日均变化或特定分组涨跌）。",
    ),
    "test_hypothesis": (
        TestHypothesis,
        "使用已生成的 evidence artifact 检验已登记假设，程序化判定 supported / rejected / inconclusive。",
    ),
    "revise_investigation": (
        ReviseInvestigation,
        "依据当前证据修订下一步下钻或收尾计划。",
    ),
    "read_evidence": (Read, "分页查看指定调查证据产物。"),
    "clarify_investigation": (ClarifyInvestigation, "当分析目标缺失必要指标或期间时发起澄清。"),
    "finish_investigation": (
        FinishInvestigation,
        "汇总已验证的数值事实、假设检验结论与待核实后续问题，完成调查。",
    ),
}

INVESTIGATION_PROMPT = """你是企业经营异动归因分析 Agent。分析目标（指标、期间、过滤范围）已由用户在结构化 goal 中锁定（assessment.status=ready），严禁篡改口径或发起多余澄清。
调查策略：
1. 若 goal.mode == 'query'（单期快速查询）：调用 analyze_overview 获取该期间事实后，立即调用 finish_investigation 结束，不要调用 clarify_investigation。
2. 若 goal.mode == 'investigate'（两期异动归因）：先调用 analyze_overview 获取总体两期变化、订单量与单均两因素分解及日历日均观察；再根据信号自主选择调查方向（可 register_hypothesis 登记假设，调用 analyze_dimension 查看关键维度贡献，并对头部异动分组传入 parent_artifact 与 focus_key 继续向正交维度做二阶下钻，再用 test_hypothesis 验证假设）。
3. 证据充分时立即调用 finish_investigation 交付结构化归因报告；数值贡献仅代表结构拆解，不得编造促销、流量或外部因果结论。每次只调用一个工具。"""


class InvestigationTools:
    """Bounded analytical action space for hypothesis-driven root-cause investigation."""

    def __init__(self, base: Tools, goal: AnalysisGoal, policy_path: Path | None = None):
        self.base = base
        self.db = base.db
        self.catalog = base.catalog
        self.store = base.store
        self.retriever = base.retriever
        self.on_event = base.on_event
        self.goal = goal
        raw_policy = (policy_path or (ASSETS_ROOT / "semantics/investigation_policy.yaml")).read_bytes()
        self.policy = yaml.safe_load(raw_policy)
        self.policy_hash = fingerprint(self.policy)

    def binding(self) -> dict:
        return {
            "semantics": self.catalog.hash,
            "data": self.db.identity(),
            "scope": fingerprint(self.db.tenant_scope.model_dump()),
            "policy": self.policy_hash,
            "goal": fingerprint(self.goal.model_dump(mode="json")),
        }

    def assess(self) -> dict:
        goal = self.goal
        issues: list[str] = []
        if goal.metric is None:
            return {"status": "needs_clarification", "issues": ["请指定要分析的指标（例如 item_sales 或 gmv）。"]}
        if goal.resolved_mode == "investigate" and not goal.before:
            return {"status": "needs_clarification", "issues": ["异动调查需要明确基期（before）和本期（after）。"]}
        if goal.coverage == "upstream_complete":
            issues.append(self.policy["unavailable_requirements"]["enterprise_complete"])
        issues.extend(self.policy["unavailable_requirements"][r] for r in goal.requirements)
        if goal.metric not in self.catalog.contracts:
            issues.append(f"指标未进入已认证编译契约: {goal.metric}")
        elif goal.resolved_mode == "investigate" and goal.metric not in self.policy["investigation_metrics"]:
            issues.append("深入归因拆解当前仅支持可加交易金额指标（item_sales, gmv）。")
        if issues:
            return {"status": "not_answerable", "issues": issues}
        scope = self.db.tenant_scope
        if not scope.unrestricted and scope.dimension in goal.filters:
            if goal.filters[scope.dimension] not in scope.allowed_values:
                return {"status": "not_answerable", "issues": ["目标过滤条件超出当前租户行级授权范围"]}
        try:
            for p in (goal.before, goal.after):
                if p:
                    self.catalog.compile(Plan(metric=goal.metric, start=p.start, end=p.end, filters=goal.filters))
        except ValueError as e:
            return {"status": "not_answerable", "issues": [str(e)]}
        return {
            "status": "ready",
            "issues": [],
            "mode": goal.resolved_mode,
            "dimensions": self.dimensions(),
            "currency": self.catalog.currency,
        }

    def dimensions(self) -> list[str]:
        spec = self.catalog.contracts.get(self.goal.metric or "", {})
        return [d for d in self.catalog.compiler["comparison_dimensions"] if d in spec.get("dimensions", [])]

    def load(self, state: State) -> Investigation:
        inv = Investigation.model_validate(state.workflow_data["investigation"])
        if inv.binding != self.binding():
            raise ValueError("analysis_snapshot_changed: 数据、口径或权限已变更，请新建调查")
        return inv

    def save(self, state: State, inv: Investigation) -> None:
        state.workflow_data["investigation"] = inv.model_dump(mode="json")
        self.store.save(state)

    def schemas(self, names=None, state: State | None = None) -> list[dict]:
        allowed = set(INVESTIGATION_SPECS) if names is None else set(names)
        inv = self.load(state) if state else None
        if inv and not inv.overview:
            allowed -= {"analyze_dimension", "test_hypothesis", "read_evidence", "revise_investigation", "finish_investigation"}
        if state and state.workflow_data.get("analysis_finish_soon"):
            allowed &= {"finish_investigation"}
        if self.goal.resolved_mode == "query":
            allowed -= {"analyze_dimension", "register_hypothesis", "test_hypothesis", "revise_investigation", "clarify_investigation"}
        obs_ids = [o["artifact"] for o in inv.observations] if inv else []
        out = []
        for name, (cls, desc) in INVESTIGATION_SPECS.items():
            if name not in allowed:
                continue
            params = cls.model_json_schema()
            if name == "analyze_dimension":
                params["properties"]["dimension"]["enum"] = self.dimensions()
            if obs_ids and name == "revise_investigation":
                params["properties"]["evidence_artifacts"]["items"]["enum"] = obs_ids
            if obs_ids and name == "test_hypothesis":
                params["properties"]["artifact"]["enum"] = obs_ids
            out.append({"type": "function", "function": {"name": name, "description": desc, "parameters": params}})
        return out

    def _run_sql(self, state: State, inv: Investigation, cache_kind: str, cache_spec: dict, sql: str) -> Table:
        if inv.database_executions >= self.policy["max_database_executions"]:
            state.status = Status.EXHAUSTED
            inv.stop_reason = "query_budget"
            self.save(state, inv)
            raise ValueError("analysis_budget: 调查数据库查询预算耗尽")
        table, hit = self.base._execute_with_memo(state, cache_kind, cache_spec, sql)
        if not hit:
            inv.database_executions += 1
        return table

    def _store_evidence(self, state: State, inv: Investigation, key: str, payload: dict) -> str:
        aid = self.store.put(
            state,
            "analysis_evidence",
            {
                **payload,
                "analysis_action_key": key,
                "analysis_binding": inv.binding,
                "semantic_hash": self.catalog.hash,
                "data_identity": self.db.identity(),
            },
        )
        inv.receipts[key] = aid
        if payload["analysis_kind"] == "overview":
            inv.overview = aid
        if not any(o["artifact"] == aid for o in inv.observations):
            inv.observations.append({"artifact": aid, "kind": payload["analysis_kind"], "dimension": payload.get("dimension")})
        inv.no_new_evidence = 0
        self.save(state, inv)
        return aid

    def _get_evidence(self, state: State, inv: Investigation, aid: str) -> dict:
        item = self.store.get(state.session_id, aid)
        if item.get("analysis_binding") != inv.binding:
            raise ValueError("证据不属于当前调查绑定")
        return item

    def overview(self, state: State, inv: Investigation) -> dict:
        key = fingerprint({"op": "overview", "goal": self.goal.model_dump(mode="json")})
        if key in inv.receipts:
            aid = inv.receipts[key]
            item = self._get_evidence(state, inv, aid)
            return {"artifact": aid, "reused": True, "statistics": item["statistics"], "preview": item["table"]["rows"]}

        goal = self.goal
        periods = [("after", goal.after)] if not goal.before else [("before", goal.before), ("after", goal.after)]
        denom_ok = goal.resolved_mode == "investigate" and set(goal.filters) <= set(self.catalog.contracts["orders"]["dimensions"])
        rows = []
        sql_parts = []
        for label, p in periods:
            m_plan = Plan(metric=goal.metric, start=p.start, end=p.end, filters=goal.filters)
            m_sql, _ = self.catalog.compile(m_plan)
            m_tbl = self._run_sql(state, inv, "inv_overview_m", m_plan.model_dump(mode="json"), m_sql)
            sql_parts.append(m_sql)
            val = _dec(m_tbl.rows[0][0])
            ord_cnt = None
            if denom_ok:
                o_plan = Plan(metric="orders", start=p.start, end=p.end, filters=goal.filters)
                o_sql, _ = self.catalog.compile(o_plan)
                o_tbl = self._run_sql(state, inv, "inv_overview_o", o_plan.model_dump(mode="json"), o_sql)
                ord_cnt = int(o_tbl.rows[0][0] or 0)
            days = (date.fromisoformat(p.end) - date.fromisoformat(p.start)).days
            daily = (val / Decimal(days)) if (val is not None and days) else None
            per_order = (val / Decimal(ord_cnt)) if (val is not None and ord_cnt and ord_cnt > 0) else None
            rows.append([label, p.start, p.end, val, ord_cnt, per_order, days, daily])

        stats: dict = {"metric": goal.metric, "unit": self.catalog.metric_unit(goal.metric), "deltas": {}, "warnings": []}
        if any(r[3] is None for r in rows):
            stats["warnings"].append("存在无匹配订单的稀疏周期，指标值为 NULL（不视作 0）。")
        if len(rows) == 2:
            old, new = rows
            for name, idx in (("value", 3), ("orders", 4), ("per_order", 5), ("daily_value", 7)):
                a, b = _dec(old[idx]), _dec(new[idx])
                stats["deltas"][name] = (b - a) if (a is not None and b is not None) else None
            dv = stats["deltas"]["value"]
            stats["growth"] = (dv / old[3]) if (dv is not None and old[3] is not None and old[3] != 0) else None
            if old[6] != new[6]:
                stats["warnings"].append("两期日历天数不同；请结合日均金额（daily_value）判断真实波动。")
            # Symmetric two-factor Shapley decomposition: delta_V = delta_orders * avg_per_order + avg_orders * delta_per_order
            if old[4] and new[4] and old[5] is not None and new[5] is not None:
                d_ord = Decimal(new[4] - old[4])
                d_po = new[5] - old[5]
                avg_po = (old[5] + new[5]) / Decimal(2)
                avg_ord = Decimal(old[4] + new[4]) / Decimal(2)
                stats["two_factor_decomposition"] = {
                    "orders_effect": d_ord * avg_po,
                    "per_order_effect": avg_ord * d_po,
                }
        table = Table(
            columns=["period", "start", "end", "value", "orders", "per_order", "calendar_days", "daily_value"],
            rows=rows,
        )
        aid = self._store_evidence(
            state, inv, key, {"analysis_kind": "overview", "table": table, "statistics": stats, "sql": "; ".join(sql_parts)}
        )
        return {"artifact": aid, "reused": False, "statistics": stats, "preview": rows}

    def analyze_dimension(self, state: State, inv: Investigation, req: AnalyzeDimension) -> dict:
        goal = self.goal
        if not goal.before:
            raise ValueError("单期查询不支持两期分组贡献下钻")
        filters = dict(goal.filters)
        depth = 1
        if req.parent_artifact:
            if not req.focus_key:
                raise ValueError("下钻子集必须指定 focus_key")
            parent = self._get_evidence(state, inv, req.parent_artifact)
            if parent.get("analysis_kind") != "dimension":
                raise ValueError("parent_artifact 必须是分组维度证据")
            p_dim = parent["dimension"]
            if p_dim == req.dimension:
                raise ValueError("子集下钻必须切换到另一个正交维度")
            depth = parent.get("depth", 1) + 1
            if depth > self.policy["max_depth"]:
                raise ValueError("超出最大下钻深度")
            filters = {**parent.get("filters", {}), p_dim: req.focus_key}

        key = fingerprint({"op": "dim", "dim": req.dimension, "filters": filters, "goal": goal.model_dump(mode="json")})
        if key in inv.receipts:
            aid = inv.receipts[key]
            item = self._get_evidence(state, inv, aid)
            return {"artifact": aid, "reused": True, "dimension": req.dimension, "statistics": item["statistics"], "preview": item["table"]["rows"][:8]}

        comp = ComparisonPlan(
            metric=goal.metric,
            before=goal.before,
            after=goal.after,
            allow_unequal_span=True,
            dimensions=[req.dimension],
            filters=filters,
            columns=[
                {"name": req.dimension, "role": req.dimension},
                {"name": "before", "role": "before"},
                {"name": "after", "role": "after"},
                {"name": "delta", "role": "delta"},
                {"name": "growth", "role": "growth"},
                {"name": "contribution", "role": "contribution"},
            ],
            order_by=[{"role": "delta", "descending": True}],
            evidence=f"investigate:{req.dimension}",
        )
        sql, _, _, _ = compile_comparison(self.catalog, comp)
        tbl = self._run_sql(state, inv, "inv_dim", comp.model_dump(mode="json"), sql)
        sorted_rows = sorted(tbl.rows, key=lambda r: (-abs(_dec(r[3]) or Decimal(0)), str(r[0])))
        total_before = sum((_dec(r[1]) or Decimal(0)) for r in sorted_rows)
        total_after = sum((_dec(r[2]) or Decimal(0)) for r in sorted_rows)
        total_delta = total_after - total_before
        top_pos = next((r for r in sorted(tbl.rows, key=lambda r: -(_dec(r[3]) or Decimal(0))) if (_dec(r[3]) or Decimal(0)) > 0), None)
        top_neg = next((r for r in sorted(tbl.rows, key=lambda r: (_dec(r[3]) or Decimal(0))) if (_dec(r[3]) or Decimal(0)) < 0), None)
        stats = {
            "dimension": req.dimension,
            "filters": filters,
            "group_count": len(sorted_rows),
            "total_before": total_before,
            "total_after": total_after,
            "total_delta": total_delta,
            "top_positive_driver": {"key": top_pos[0], "delta": top_pos[3]} if top_pos else None,
            "top_negative_driver": {"key": top_neg[0], "delta": top_neg[3]} if top_neg else None,
        }
        ordered_tbl = Table(columns=tbl.columns, rows=sorted_rows, types=tbl.types)
        aid = self._store_evidence(
            state,
            inv,
            key,
            {
                "analysis_kind": "dimension",
                "dimension": req.dimension,
                "filters": filters,
                "depth": depth,
                "table": ordered_tbl,
                "statistics": stats,
                "sql": sql,
            },
        )
        return {
            "artifact": aid,
            "reused": False,
            "dimension": req.dimension,
            "depth": depth,
            "filters": filters,
            "statistics": stats,
            "preview": sorted_rows[:8],
            "row_count": len(sorted_rows),
        }

    def call(self, state: State, name: str, args: dict) -> dict:
        if name not in INVESTIGATION_SPECS:
            raise ValueError(f"未知调查动作: {name}")
        inv = self.load(state)
        obj = INVESTIGATION_SPECS[name][0].model_validate(args)
        if name == "analyze_overview":
            return self.overview(state, inv)
        if name == "analyze_dimension":
            return self.analyze_dimension(state, inv, obj)
        if name == "register_hypothesis":
            hid = f"hyp_{len(inv.hypotheses) + 1}"
            entry = {"id": hid, **obj.model_dump(mode="json"), "status": "untested"}
            inv.hypotheses.append(entry)
            self.save(state, inv)
            return {"hypothesis": entry}
        if name == "test_hypothesis":
            hyp = next((h for h in inv.hypotheses if h["id"] == obj.hypothesis_id), None)
            if not hyp:
                raise ValueError(f"假设不存在: {obj.hypothesis_id}")
            ev = self._get_evidence(state, inv, obj.artifact)
            actual_delta: Decimal | None = None
            if hyp["kind"] in {"value_change", "orders_change", "per_order_change", "daily_change"}:
                if ev["analysis_kind"] != "overview":
                    raise ValueError("总体指标/单均/日均假设必须引用 overview 证据")
                field_map = {
                    "value_change": "value",
                    "orders_change": "orders",
                    "per_order_change": "per_order",
                    "daily_change": "daily_value",
                }
                actual_delta = _dec(ev["statistics"]["deltas"].get(field_map[hyp["kind"]]))
            elif hyp["kind"] == "group_change":
                if ev["analysis_kind"] != "dimension" or ev.get("dimension") != hyp.get("dimension"):
                    raise ValueError("分组假设必须引用对应维度的 dimension 证据")
                match = next((r for r in ev["table"]["rows"] if str(r[0]) == str(hyp.get("key"))), None)
                if match is not None:
                    actual_delta = _dec(match[3])
            if actual_delta is None:
                verdict = "inconclusive"
            else:
                actual_dir = "increase" if actual_delta > 0 else ("decrease" if actual_delta < 0 else "unchanged")
                verdict = "supported" if actual_dir == hyp["direction"] else "rejected"
            hyp["status"] = verdict
            hyp["tested_artifact"] = obj.artifact
            hyp["observed_delta"] = str(actual_delta) if actual_delta is not None else None
            self.save(state, inv)
            if self.on_event:
                from chatbi.contracts import StreamEvent
                self.on_event(StreamEvent(event="hypothesis_update", session_id=state.session_id, run_id=state.run_id, data=hyp))
            return {"hypothesis": hyp}
        if name == "revise_investigation":
            for aid in obj.evidence_artifacts:
                self._get_evidence(state, inv, aid)
            rev = obj.model_dump(mode="json")
            inv.revisions.append(rev)
            self.save(state, inv)
            return {"revision": rev}
        if name == "read_evidence":
            ev = self._get_evidence(state, inv, obj.artifact)
            tbl = ev["table"]
            return {"artifact": obj.artifact, "columns": tbl["columns"], "rows": tbl["rows"][obj.offset : obj.offset + obj.count]}
        if name == "clarify_investigation":
            pending = {"id": uid("question"), "term": "分析目标", "question": obj.question}
            state.pending = pending
            state.status = Status.WAITING
            self.save(state, inv)
            return {"awaiting_user": pending}
        if name == "finish_investigation":
            inv.stop_reason = obj.stop_reason
            self.save(state, inv)
            report = self.build_report(state, inv, summary=obj.summary, next_questions=obj.next_questions, complete=True)
            state.status = Status.COMPLETED
            return {"delivered": report["artifact"], "observations": len(inv.observations), "hypotheses": len(inv.hypotheses)}
        raise ValueError(f"未知调查动作: {name}")

    def build_report(self, state: State, inv: Investigation, *, summary: str = "", next_questions: list[str] | None = None, complete: bool = True) -> dict:
        evidences = [self._get_evidence(state, inv, o["artifact"]) for o in inv.observations]
        overview_ev = next((e for e in evidences if e["analysis_kind"] == "overview"), None)
        dim_evs = [
            {
                "artifact": o["artifact"],
                "dimension": e.get("dimension"),
                "depth": e.get("depth", 1),
                "filters": e.get("filters", {}),
                "statistics": e["statistics"],
                "top_rows": e["table"]["rows"][:5],
            }
            for o, e in zip(inv.observations, evidences)
            if e["analysis_kind"] == "dimension"
        ]
        report_payload = {
            "complete": complete,
            "stop_reason": inv.stop_reason,
            "goal": self.goal.model_dump(mode="json"),
            "assessment": inv.assessment,
            "overview": overview_ev["statistics"] if overview_ev else None,
            "overview_rows": overview_ev["table"]["rows"] if overview_ev else [],
            "dimension_breakdowns": dim_evs,
            "hypotheses": inv.hypotheses,
            "database_executions": inv.database_executions,
            "rag_citations": inv.rag_citations,
            "unverified_summary": summary,
            "next_questions_unverified": next_questions or [],
        }
        rid = self.store.put(state, "investigation_report", report_payload)
        state.final = {
            "artifact": rid,
            "kind": "investigation_report",
            "report": report_payload,
            "rag_citations": inv.rag_citations,
            "cache_hits": state.cache_hits,
        }
        return state.final


class InvestigationRuntime(Runtime):
    """Autonomous hypothesis-driven root-cause analyzer with dynamic prompt-token budget reservation."""

    def __init__(
        self,
        model,
        base_tools: Tools,
        store,
        goal: AnalysisGoal,
        *,
        limits: Limits | None = None,
        on_event=None,
        cancel_event=None,
        trace_id: str | None = None,
    ):
        self.goal = AnalysisGoal.model_validate(goal.model_dump() if isinstance(goal, AnalysisGoal) else goal)
        inv_tools = InvestigationTools(base_tools, self.goal)
        eff_limits = limits or (Limits(steps=6, tokens=12_000, seconds=30.0) if self.goal.resolved_mode == "query" else Limits())
        super().__init__(
            model,
            inv_tools,
            store,
            limits=eff_limits,
            runner="agent",
            context_mode="hybrid",
            ambiguity_gate=False,
            on_event=on_event,
            cancel_event=cancel_event,
            trace_id=trace_id,
        )

    def system_prompt(self) -> str:
        return INVESTIGATION_PROMPT

    def prime_context(self, state: State) -> None:
        inv = self.tools.load(state)
        rag_chunks = []
        if self.tools.retriever is not None:
            q = f"{self.goal.metric or ''} {state.question}"
            bundle = self.tools.retriever.retrieve(q, top_tables=3, top_metrics=3, top_chunks=2)
            for ch in bundle.knowledge_chunks:
                cit = {k: ch[k] for k in ("chunk_id", "doc_id", "title", "heading", "lines", "doc_sha256")}
                if cit not in inv.rag_citations:
                    inv.rag_citations.append(cit)
                if cit not in state.rag_citations:
                    state.rag_citations.append(cit)
            rag_chunks = [{"chunk_id": c["chunk_id"], "heading": c["heading"], "content": c["content"]} for c in bundle.knowledge_chunks]
            self.emit(state, "context_retrieved", bundle.retrieval_trace)

        ctx = {
            "goal": self.goal.model_dump(mode="json"),
            "assessment": inv.assessment,
            "available_dimensions": self.tools.dimensions(),
            "policy_guidance": self.tools.policy.get("guidance"),
            "knowledge_chunks": rag_chunks,
            "budget": {"steps": self.limits.steps, "tokens": self.limits.tokens, "max_db_queries": self.tools.policy["max_database_executions"]},
        }
        self.tools.save(state, inv)
        state.messages.append({"role": "user", "content": "已锁定调查目标与检索上下文: " + dumps(ctx)})
        state.workflow_data["context_loaded"] = True

    def model_reply(self, state: State, schemas: list[dict], begin: float, previous_elapsed: float, instruction: str | None = None, cap: int | None = None):
        if state.workflow_data.get("analysis_finish_soon"):
            instruction = "剩余步数或 Token 已进入交付预留保护区，请立即调用 finish_investigation 输出当前已验证结论。"
            cap = 1000
        reply = super().model_reply(state, schemas, begin, previous_elapsed, instruction, cap)
        if reply is not None:
            state.workflow_data["last_prompt_tokens"] = reply.usage.get("prompt_tokens", 0)
        return reply

    def step(self, state: State, begin: float, previous_elapsed: float) -> None:
        inv = self.tools.load(state)
        remaining = self.limits.tokens - state.tokens
        reserve = max(8_000, 2 * state.workflow_data.get("last_prompt_tokens", 0) + 2_500)
        if inv.overview and (self.limits.steps - state.steps <= 2 or remaining < reserve):
            state.workflow_data["analysis_finish_soon"] = True
        super().step(state, begin, previous_elapsed)

    def turn(self, session_id: str, message: str = "", request_id: str | None = None, clarification_id: str | None = None) -> State:
        request_id = request_id or uid("request")
        with self.store.lock(session_id):
            state = self.store.load(session_id)
            if state and request_id in state.processed_requests:
                return state
            if not state:
                state = State(session_id=session_id, question=message, messages=[{"role": "system", "content": self.system_prompt()}])
                inv = Investigation(goal=self.goal, binding=self.tools.binding(), assessment=self.tools.assess())
                state.workflow_data["investigation"] = inv.model_dump(mode="json")
            else:
                inv = self.tools.load(state)
                if state.status == Status.WAITING:
                    if clarification_id != (state.pending or {}).get("id"):
                        raise ValueError("clarification_id 不匹配")
                    state.clarifications.append({**state.pending, "answer": message})
                    state.pending = None
                    state.status = Status.RUNNING
                else:
                    raise ValueError("调查已结束；修改目标请创建新任务")

            state.processed_requests.append(request_id)
            if inv.assessment["status"] == "needs_clarification":
                state.pending = {"id": uid("question"), "term": "分析目标", "question": "；".join(inv.assessment["issues"])}
                state.status = Status.WAITING
                self.tools.save(state, inv)
                self.emit(state, "awaiting_user", state.pending)
                return state
            if inv.assessment["status"] != "ready":
                inv.stop_reason = "not_answerable"
                self.tools.build_report(state, inv, complete=False)
                state.status = Status.COMPLETED
                self.tools.save(state, inv)
                self.emit(state, "completed", state.final)
                return state

            if not state.workflow_data.get("context_loaded"):
                self.prime_context(state)
            state.messages.append({"role": "user", "content": message or "请执行异动归因调查。"})
            self.store.save(state)

            begin = time.monotonic()
            prev_elapsed = state.elapsed
            try:
                while state.status == Status.RUNNING:
                    self.step(state, begin, prev_elapsed)
            except Exception as exc:
                state.status = Status.FAILED
                state.error = f"{type(exc).__name__}: {str(exc)[:600]}"
            finally:
                state.elapsed = prev_elapsed + time.monotonic() - begin
                if state.status in {Status.EXHAUSTED, Status.FAILED} and not state.final:
                    inv = self.tools.load(state)
                    inv.stop_reason = inv.stop_reason or state.status.value
                    self.tools.build_report(state, inv, complete=False)
                self.store.save(state)

            if state.final:
                self.emit(state, "completed", state.final)
            return state


class QuerySummarizeRunner:
    """D6 Baseline Arm 1: Single overview query + one LLM summary pass (no dimensional drilldown)."""

    def __init__(self, model, base_tools: Tools, store, goal: AnalysisGoal):
        self.model = model
        self.tools = InvestigationTools(base_tools, goal)
        self.store = store
        self.goal = goal

    def run(self, session_id: str, message: str = "") -> State:
        state = State(session_id=session_id, question=message)
        inv = Investigation(goal=self.goal, binding=self.tools.binding(), assessment=self.tools.assess())
        state.workflow_data["investigation"] = inv.model_dump(mode="json")
        if inv.assessment["status"] == "needs_clarification":
            state.pending = {"id": uid("question"), "term": "分析目标", "question": "；".join(inv.assessment["issues"])}
            state.status = Status.WAITING
            self.store.save(state)
            return state
        if inv.assessment["status"] != "ready":
            inv.stop_reason = inv.assessment["status"]
            self.tools.build_report(state, inv, complete=False)
            state.status = Status.COMPLETED
            self.store.save(state)
            return state
        started = time.monotonic()
        ov = self.tools.overview(state, inv)
        inv = self.tools.load(state)
        fin_schema = [s for s in self.tools.schemas(state=state) if s["function"]["name"] == "finish_investigation"]
        reply = self.model.complete(
            [
                {"role": "system", "content": "根据总体两期指标数据，调用 finish_investigation 总结观察。"},
                {"role": "user", "content": dumps(ov)},
            ],
            fin_schema,
            800,
            30.0,
        )
        state.steps = 1
        state.tokens = reply.tokens
        calls = reply.message.get("tool_calls", [])
        if calls:
            try:
                args, _ = _parse_tool_arguments(calls[0]["function"].get("arguments"))
            except Exception:
                args = {"stop_reason": "sufficient_evidence"}
        else:
            args = {"stop_reason": "sufficient_evidence"}
        if isinstance(args.get("summary"), str) and len(args["summary"]) > 800:
            args["summary"] = args["summary"][:797] + "..."
        self.tools.call(state, "finish_investigation", args)
        state.elapsed = time.monotonic() - started
        self.store.save(state)
        return state


class FixedDrilldownRunner:
    """D6 Baseline Arm 2: Mechanical breadth-first scan of all top-level dimensions (no adaptive subgroup focus)."""

    def __init__(self, model, base_tools: Tools, store, goal: AnalysisGoal):
        self.model = model
        self.tools = InvestigationTools(base_tools, goal)
        self.store = store
        self.goal = goal

    def run(self, session_id: str, message: str = "") -> State:
        state = State(session_id=session_id, question=message)
        inv = Investigation(goal=self.goal, binding=self.tools.binding(), assessment=self.tools.assess())
        state.workflow_data["investigation"] = inv.model_dump(mode="json")
        if inv.assessment["status"] == "needs_clarification":
            state.pending = {"id": uid("question"), "term": "分析目标", "question": "；".join(inv.assessment["issues"])}
            state.status = Status.WAITING
            self.store.save(state)
            return state
        if inv.assessment["status"] != "ready":
            inv.stop_reason = inv.assessment["status"]
            self.tools.build_report(state, inv, complete=False)
            state.status = Status.COMPLETED
            self.store.save(state)
            return state
        started = time.monotonic()
        bundle = {"overview": self.tools.overview(state, inv), "dimensions": []}
        if self.goal.resolved_mode == "investigate" and self.goal.before is not None:
            for dim in self.tools.dimensions():
                inv = self.tools.load(state)
                bundle["dimensions"].append(self.tools.analyze_dimension(state, inv, AnalyzeDimension(dimension=dim)))
        inv = self.tools.load(state)
        fin_schema = [s for s in self.tools.schemas(state=state) if s["function"]["name"] == "finish_investigation"]
        reply = self.model.complete(
            [
                {"role": "system", "content": "根据固定一维扫描数据，调用 finish_investigation 汇总结论。"},
                {"role": "user", "content": dumps(bundle)},
            ],
            fin_schema,
            1000,
            30.0,
        )
        state.steps = 1
        state.tokens = reply.tokens
        calls = reply.message.get("tool_calls", [])
        if calls:
            try:
                args, _ = _parse_tool_arguments(calls[0]["function"].get("arguments"))
            except Exception:
                args = {"stop_reason": "sufficient_evidence"}
        else:
            args = {"stop_reason": "sufficient_evidence"}
        if isinstance(args.get("summary"), str) and len(args["summary"]) > 800:
            args["summary"] = args["summary"][:797] + "..."
        self.tools.call(state, "finish_investigation", args)
        state.elapsed = time.monotonic() - started
        self.store.save(state)
        return state


class _BranchTarget(Strict):
    dimension: str = Field(min_length=1, max_length=64)
    focus_key: str = Field(min_length=1, max_length=100)
    target_dimensions: list[str] = Field(default_factory=list, max_length=2)


class _DispatchBranches(Strict):
    branches: list[_BranchTarget] = Field(default_factory=list, max_length=3)
    rationale: str = Field(default="", max_length=300)


class ParallelRCARunner:
    """Orchestrator-Workers Multi-Agent Parallel 2nd-Order RCA Runner.

    Architecture:
    - Fast Path guard: quick queries, OOD, and clarification never spawn multiple agents.
    - Stage 1 (Orchestrator): runs overview + 1st-order scan across open dimensions, then
      uses an LLM planner to select up to `max_branches` (default 3) top suspect 1st-order
      branches for concurrent orthogonal 2nd-order investigation.
    - Stage 2 (Parallel Workers): spawns isolated Sub-Investigator workers concurrently via
      ThreadPoolExecutor; each worker drills into orthogonal 2nd-order dimensions, registers
      and programmatically verifies hypotheses, and summarizes its branch in an isolated context.
    - Stage 3 (Synthesizer): merges verified overview, 1st-order facts, and all worker branch
      findings into the final grounded `finish_investigation` report.
    """

    def __init__(
        self,
        model,
        base_tools: Tools,
        store,
        goal: AnalysisGoal,
        *,
        max_branches: int = 3,
        max_db_executions: int = 16,
    ):
        self.model = model
        self.tools = InvestigationTools(base_tools, goal)
        # Allow wider query budget in memory for concurrent multi-branch fan-out without altering frozen policy file
        self.tools.policy = {**self.tools.policy, "max_database_executions": max_db_executions}
        self.store = store
        self.goal = goal
        self.max_branches = max(1, min(3, max_branches))

    def _open_dimensions(self) -> list[str]:
        scope = self.tools.db.tenant_scope
        locked = set(self.goal.filters or {})
        if not scope.unrestricted and scope.allowed_values and len(scope.allowed_values) == 1:
            locked.add(scope.dimension)
        return [d for d in self.tools.dimensions() if d not in locked]

    def run(self, session_id: str, message: str = "") -> State:
        state = State(session_id=session_id, question=message)
        inv = Investigation(goal=self.goal, binding=self.tools.binding(), assessment=self.tools.assess())
        state.workflow_data["investigation"] = inv.model_dump(mode="json")

        if inv.assessment["status"] == "needs_clarification":
            state.pending = {"id": uid("question"), "term": "分析目标", "question": "；".join(inv.assessment["issues"])}
            state.status = Status.WAITING
            self.store.save(state)
            return state
        if inv.assessment["status"] != "ready":
            inv.stop_reason = inv.assessment["status"]
            self.tools.build_report(state, inv, complete=False)
            state.status = Status.COMPLETED
            self.store.save(state)
            return state

        started = time.monotonic()
        total_tokens = 0
        total_steps = 0

        # Stage 0: Overview (shared by quick & investigate)
        ov = self.tools.overview(state, inv)

        # Fast path: single-period quick query never spawns multi-agent fan-out
        if self.goal.resolved_mode == "query" or self.goal.before is None:
            fin_schema = [s for s in self.tools.schemas(state=state) if s["function"]["name"] == "finish_investigation"]
            reply = self.model.complete(
                [
                    {
                        "role": "system",
                        "content": "根据单期指标事实调用 finish_investigation 简明汇报，所有数字必须严格与数据一致，禁止编造外部因果。",
                    },
                    {"role": "user", "content": dumps(ov)},
                ],
                fin_schema,
                600,
                30.0,
            )
            state.steps = 1
            state.tokens = reply.tokens
            calls = reply.message.get("tool_calls", [])
            args = {"stop_reason": "sufficient_evidence"}
            if calls:
                try:
                    args, _ = _parse_tool_arguments(calls[0]["function"].get("arguments"))
                except Exception:
                    pass
            self.tools.call(state, "finish_investigation", args)
            state.elapsed = time.monotonic() - started
            self.store.save(state)
            return state

        # Stage 1: 1st-order scan across all open dimensions
        open_dims = self._open_dimensions()
        d1_results: dict[str, dict] = {}
        d1_compact: list[dict] = []
        for dim in open_dims:
            inv = self.tools.load(state)
            res = self.tools.analyze_dimension(state, inv, AnalyzeDimension(dimension=dim))
            d1_results[dim] = res
            d1_compact.append(
                {
                    "dimension": dim,
                    "artifact": res["artifact"],
                    "group_count": res["statistics"]["group_count"],
                    "top_rows": res["preview"][:4],
                }
            )

        # Orchestrator selects top concurrent suspect branches (LLM Call #1)
        ov_rows = ov.get("preview") or []
        ov_orders_before = ov_rows[0][4] if len(ov_rows) >= 2 else None
        ov_orders_after = ov_rows[1][4] if len(ov_rows) >= 2 else None
        is_ultra_sparse = (
            ov_orders_before is not None
            and ov_orders_after is not None
            and max(int(ov_orders_before or 0), int(ov_orders_after or 0)) < 10
        )

        selected_branches: list[dict] = []
        if len(open_dims) >= 2 and not is_ultra_sparse:
            dispatch_schema = [
                {
                    "type": "function",
                    "function": {
                        "name": "dispatch_branches",
                        "description": "选出最多 3 个最值得并发做二阶正交下钻的一阶异常分支（可覆盖同向主因与最大绝对扰动因子）。",
                        "parameters": _DispatchBranches.model_json_schema(),
                    },
                }
            ]
            orch_prompt = (
                "你是多 Agent 异动归因主控规划器（Orchestrator）。"
                f"请根据总览与一阶维度拆解，选出最多 {self.max_branches} 个最具解释力且互不重复的一阶异常分支，"
                "为每个分支指定正交的下钻目标维度（target_dimensions 必须从其他开放维度中选择，不能与自身 dimension 相同）。"
                "优先覆盖全局绝对变化量最大的头部异常及关键正向/负向驱动因子，以便并发 Worker 最大化多因召回率。"
            )
            orch_reply = self.model.complete(
                [
                    {"role": "system", "content": orch_prompt},
                    {
                        "role": "user",
                        "content": dumps(
                            {
                                "open_dimensions": open_dims,
                                "overview": ov["statistics"],
                                "first_order_breakdowns": d1_compact,
                            }
                        ),
                    },
                ],
                dispatch_schema,
                500,
                25.0,
            )
            total_tokens += orch_reply.tokens
            total_steps += 1
            orch_calls = orch_reply.message.get("tool_calls", [])
            if orch_calls:
                try:
                    parsed, _ = _parse_tool_arguments(orch_calls[0]["function"].get("arguments"))
                    plan_obj = _DispatchBranches.model_validate(parsed)
                    seen_branch: set[tuple[str, str]] = set()
                    for b in plan_obj.branches:
                        if b.dimension not in d1_results:
                            continue
                        if (b.dimension, b.focus_key) in seen_branch:
                            continue
                        valid_targets = [d for d in b.target_dimensions if d in open_dims and d != b.dimension]
                        if not valid_targets:
                            valid_targets = [d for d in open_dims if d != b.dimension][:2]
                        seen_branch.add((b.dimension, b.focus_key))
                        selected_branches.append(
                            {
                                "dimension": b.dimension,
                                "focus_key": b.focus_key,
                                "parent_artifact": d1_results[b.dimension]["artifact"],
                                "target_dimensions": valid_targets[:2],
                            }
                        )
                        if len(selected_branches) >= self.max_branches:
                            break
                except Exception:
                    selected_branches = []

            # Deterministic fallback if orchestrator returned no valid branches on a non-sparse case
            if not selected_branches:
                ranked_d1: list[tuple[Decimal, str, str]] = []
                for dim, res in d1_results.items():
                    for r in (res.get("preview") or [])[:2]:
                        if r and r[0] is not None:
                            ranked_d1.append((abs(_dec(r[3]) or Decimal(0)), dim, str(r[0])))
                ranked_d1.sort(key=lambda x: (-x[0], x[1], x[2]))
                seen_fb: set[tuple[str, str]] = set()
                for _, dim, key in ranked_d1:
                    if (dim, key) in seen_fb:
                        continue
                    seen_fb.add((dim, key))
                    selected_branches.append(
                        {
                            "dimension": dim,
                            "focus_key": key,
                            "parent_artifact": d1_results[dim]["artifact"],
                            "target_dimensions": [d for d in open_dims if d != dim][:2],
                        }
                    )
                    if len(selected_branches) >= self.max_branches:
                        break

        # Stage 2: Parallel Worker Agents (isolated contexts + precomputed structured tables)
        overall_delta_dec = _dec((ov.get("statistics") or {}).get("deltas", {}).get("value"))

        def _precompute_rows(rows: list, parent_delta: Decimal | None) -> list[dict]:
            out = []
            for r in rows[:4]:
                if not r or r[0] is None:
                    continue
                b_v = _dec(r[1]) or Decimal(0)
                a_v = _dec(r[2]) or Decimal(0)
                d_v = _dec(r[3]) if len(r) > 3 and r[3] is not None else (a_v - b_v)
                g_pct = round(float(d_v / b_v) * 100.0, 2) if b_v != 0 else None
                sp_pct = round(float(d_v / parent_delta) * 100.0, 2) if (parent_delta and parent_delta != 0) else None
                so_pct = round(float(d_v / overall_delta_dec) * 100.0, 2) if (overall_delta_dec and overall_delta_dec != 0) else None
                out.append(
                    {
                        "key": str(r[0]),
                        "before": str(b_v),
                        "after": str(a_v),
                        "delta": str(d_v),
                        "growth_pct": g_pct,
                        "share_of_parent_pct": sp_pct,
                        "share_of_overall_pct": so_pct,
                    }
                )
            return out

        state_lock = threading.Lock()
        worker_findings: list[dict] = []

        def run_worker(branch: dict) -> dict:
            d1_dim = branch["dimension"]
            focus_key = branch["focus_key"]
            parent_aid = branch["parent_artifact"]
            d2_tables: list[dict] = []
            verified_hyps: list[dict] = []

            for target_dim in branch["target_dimensions"]:
                with state_lock:
                    cur_inv = self.tools.load(state)
                    if cur_inv.database_executions >= self.tools.policy["max_database_executions"]:
                        break
                    try:
                        d2_res = self.tools.analyze_dimension(
                            state,
                            cur_inv,
                            AnalyzeDimension(dimension=target_dim, parent_artifact=parent_aid, focus_key=focus_key),
                        )
                    except ValueError:
                        continue
                    parent_delta = _dec(d2_res["statistics"].get("total_delta"))
                    d2_tables.append(
                        {
                            "dimension": target_dim,
                            "filters": d2_res["filters"],
                            "group_count": d2_res["statistics"]["group_count"],
                            "branch_total_delta": str(parent_delta) if parent_delta is not None else None,
                            "top_rows_precomputed": _precompute_rows(d2_res["preview"], parent_delta),
                        }
                    )
                    # Programmatically register & verify hypothesis on top-1 2nd-order subgroup
                    top_r = (d2_res.get("preview") or [None])[0]
                    if top_r and top_r[0] is not None:
                        dv = _dec(top_r[3]) or Decimal(0)
                        direction = "increase" if dv > 0 else ("decrease" if dv < 0 else "unchanged")
                        h_reg = self.tools.call(
                            state,
                            "register_hypothesis",
                            {
                                "kind": "group_change",
                                "direction": direction,
                                "dimension": target_dim,
                                "key": str(top_r[0]),
                                "scope_artifact": d2_res["artifact"],
                            },
                        )
                        h_test = self.tools.call(
                            state,
                            "test_hypothesis",
                            {"hypothesis_id": h_reg["hypothesis"]["id"], "artifact": d2_res["artifact"]},
                        )
                        verified_hyps.append(h_test["hypothesis"])

            # Isolated worker LLM brief (strictly referencing precomputed table fields, no mental math)
            w_tokens = 0
            w_note = ""
            if d2_tables:
                w_reply = self.model.complete(
                    [
                        {
                            "role": "system",
                            "content": (
                                "你是异动归因并行子分析师（Sub-Investigator）。仅基于给定的预计算结构化表，"
                                "用不超过100字指出该分支最核心的二阶交叉驱动因子；所有数字与百分比必须原样抄自表字段（before/after/delta/growth_pct/share_of_parent_pct/share_of_overall_pct），"
                                "严禁自行加减或计算新百分比，严禁编造任何外部因果。"
                            ),
                        },
                        {
                            "role": "user",
                            "content": dumps(
                                {
                                    "branch": {d1_dim: focus_key},
                                    "second_order_tables": d2_tables,
                                    "verified_hypotheses": verified_hyps,
                                }
                            ),
                        },
                    ],
                    None,
                    250,
                    25.0,
                )
                w_tokens = w_reply.tokens
                w_note = str(w_reply.message.get("content") or "").strip()[:260]

            return {
                "branch": {d1_dim: focus_key},
                "d2_count": len(d2_tables),
                "structured_tables": d2_tables,
                "verified_hypotheses": verified_hyps,
                "worker_summary": w_note,
                "tokens": w_tokens,
                "steps": 1 if d2_tables else 0,
            }

        if selected_branches:
            with ThreadPoolExecutor(max_workers=len(selected_branches)) as pool:
                futs = [pool.submit(run_worker, b) for b in selected_branches]
                for fut in as_completed(futs):
                    wf = fut.result()
                    total_tokens += wf["tokens"]
                    total_steps += wf["steps"]
                    worker_findings.append(wf)

        # Stage 3: Synthesizer writes draft directly from persisted structured tables (no mental math)
        inv = self.tools.load(state)
        fin_schema = [s for s in self.tools.schemas(state=state) if s["function"]["name"] == "finish_investigation"]
        d1_precomputed = [
            {
                "dimension": dim,
                "group_count": res["statistics"]["group_count"],
                "top_rows_precomputed": _precompute_rows(res["preview"], overall_delta_dec),
            }
            for dim, res in d1_results.items()
        ]
        persisted_tables_payload = {
            "overview": ov["statistics"],
            "overview_rows": ov["preview"],
            "first_order_tables": d1_precomputed,
            "second_order_branch_tables": [
                {
                    "branch": w["branch"],
                    "tables": w["structured_tables"],
                    "verified_hypotheses": w["verified_hypotheses"],
                }
                for w in worker_findings
            ],
        }
        synth_prompt = (
            "你是企业异动归因总控汇总器（Synthesizer）。请严格对照下方『落盘结构化数据表』调用 finish_investigation 输出归因报告。\n"
            "必须遵守的硬约束（交付前将由独立 Verifier 逐字复核，不通过会被拦截打回）：\n"
            "1. 数字不经模型心算：报告中出现的每一个金额、订单数、变化量与百分比，必须 100% 原样引用落盘表中的现成字段（before/after/delta/growth_pct/share_of_parent_pct/share_of_overall_pct），严禁自行做跨分支加总、相减或二次除法！\n"
            "2. 方向与主体零张冠李戴：负值必须写下降/负向拖累，正值必须写增长/正向拉动。\n"
            "3. 严禁越界外部因果：数值贡献仅代表结构拆解，不得断言促销、广告、竞品、流量、天气或物流故障等外部因果（若用户追问外部因果，必须明确说明数据未包含且无法证实）。"
        )
        synth_messages = [
            {"role": "system", "content": synth_prompt},
            {"role": "user", "content": dumps({"question": message, "persisted_structured_tables": persisted_tables_payload})},
        ]
        synth_reply = self.model.complete(synth_messages, fin_schema, 900, 30.0)
        total_tokens += synth_reply.tokens
        total_steps += 1

        calls = synth_reply.message.get("tool_calls", [])
        args = {"stop_reason": "sufficient_evidence", "summary": "", "next_questions": []}
        if calls:
            try:
                args, _ = _parse_tool_arguments(calls[0]["function"].get("arguments"))
            except Exception:
                pass

        # Stage 4: Independent L1 (Deterministic) + L2 (Adversarial Sub-Agent) Verifier Gate
        # Build read-only snapshot of persisted artifacts (Verifier never sees generator reasoning)
        persisted_artifacts = [self.tools._get_evidence(state, inv, o["artifact"]) for o in inv.observations]
        report_snapshot = {
            "overview": ov["statistics"],
            "overview_rows": ov["preview"],
            "dimension_breakdowns": [
                {
                    "dimension": e.get("dimension"),
                    "depth": e.get("depth", 1),
                    "filters": e.get("filters", {}),
                    "statistics": e["statistics"],
                    "top_rows": e["table"]["rows"][:5],
                }
                for e in persisted_artifacts
                if e.get("analysis_kind") == "dimension"
            ],
            "hypotheses": inv.hypotheses,
        }
        draft_summary = str(args.get("summary") or "")
        l1_res = verify_report_l1(draft_summary, report_snapshot, artifacts=persisted_artifacts)
        l2_res = verify_report_l2(
            self.model,
            structured_tables=persisted_tables_payload,
            summary=draft_summary,
            parse_args_fn=_parse_tool_arguments,
        )
        total_tokens += int(l2_res.get("tokens", 0))
        total_steps += 1

        combined_issues = list(l1_res["issues"]) + (list(l2_res["issues"]) if l2_res["verdict"] == "FAIL" else [])
        revised = False
        l1_final_verdict = l1_res["verdict"]

        if combined_issues:
            # Gate intercepted! Send actionable issue list back to Synthesizer for 1 targeted revision
            rev_reply = self.model.complete(
                [
                    {"role": "system", "content": synth_prompt},
                    {
                        "role": "user",
                        "content": dumps(
                            {
                                "question": message,
                                "persisted_structured_tables": persisted_tables_payload,
                                "rejected_draft_summary": draft_summary,
                                "verifier_gate_issues": combined_issues,
                                "instruction": "独立 Verifier 门禁已拦截上一版草稿。请逐条修正 verifier_gate_issues 中的所有问题（删除或替换为落盘表中的原始精确值），重新调用 finish_investigation 交付。",
                            }
                        ),
                    },
                ],
                fin_schema,
                900,
                30.0,
            )
            total_tokens += rev_reply.tokens
            total_steps += 1
            rev_calls = rev_reply.message.get("tool_calls", [])
            if rev_calls:
                try:
                    rev_args, _ = _parse_tool_arguments(rev_calls[0]["function"].get("arguments"))
                    if rev_args.get("summary"):
                        args = rev_args
                        revised = True
                        l1_final_verdict = verify_report_l1(
                            str(args.get("summary") or ""), report_snapshot, artifacts=persisted_artifacts
                        )["verdict"]
                except Exception:
                    pass

        state.steps = total_steps
        state.tokens = total_tokens
        state.workflow_data["parallel_branches"] = len(selected_branches)
        state.workflow_data["verifier"] = {
            "l1_initial_verdict": l1_res["verdict"],
            "l2_initial_verdict": l2_res["verdict"],
            "issues_count": len(combined_issues),
            "revised": revised,
            "l1_final_verdict": l1_final_verdict,
        }

        if isinstance(args.get("summary"), str) and len(args["summary"]) > 800:
            args["summary"] = args["summary"][:797] + "..."
        self.tools.call(state, "finish_investigation", args)
        state.elapsed = time.monotonic() - started
        self.store.save(state)
        return state
