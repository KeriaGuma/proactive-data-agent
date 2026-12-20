"""Unified tool executor integrating semantic compilation, AST guardrails, Hybrid RAG, and deterministic memoization."""
from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path
from typing import Callable

from pydantic import Field

from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.context.sources import CrossSourcePlan, SourceRegistry, rollup
from chatbi.contracts import (
    Check,
    ComparisonPlan,
    OutputPlan,
    Plan,
    State,
    Status,
    StreamEvent,
    Strict,
    Table,
    uid,
)
from chatbi.engine.cache import ExecutionCache
from chatbi.engine.database import Database
from chatbi.guardrails.sanity import audit_execution_result
from chatbi.observability import METRICS
from chatbi.engine.storage import Store
from chatbi.guardrails.comparison import compile_comparison
from chatbi.guardrails.output import (
    bind_plan,
    bind_requirements,
    deliver,
    delivery_plan,
    proposed_bindings,
    query_scope,
    validate_bindings,
)
from chatbi.guardrails.semantics import Catalog
from chatbi.guardrails.sql_ast import (
    evaluate_guardrail_mode,
    format_guardrail_error,
    inspect_sql_semantics,
    normalize_guardrail_mode,
)


class Empty(Strict):
    pass


class InspectSchemaArgs(Strict):
    table: str | None = Field(default=None, description="可选：仅按需拉取单张表的字段结构与枚举画像（动态补表兜底）。")
    tables: list[str] | None = Field(default=None, description="可选：仅按需拉取指定多张表的字段结构与枚举画像。")


class Lookup(Strict):
    structured: bool = True


class Query(Strict):
    plan: Plan | None = None
    sql: str | None = None
    output: OutputPlan | None = Field(
        default=None,
        description=(
            "可选。仅在系统尚未绑定用户输出契约，或需要为 Top N 补全 order_by 时填写；"
            "若前文已绑定用户输出契约，或当前为中间步骤查询，请务必省略此字段。"
        ),
    )
    bindings: dict[str, str] = Field(default_factory=dict, max_length=20)
    contract: Plan | None = Field(default=None)


class Ask(Strict):
    term: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=500)
    subject: str | None = Field(default=None, max_length=80)


class Finalize(Strict):
    artifact: str
    note: str = Field(default="", max_length=500)
    bindings: dict[str, str] = Field(default_factory=dict, max_length=20)


class ComparisonQuery(Strict):
    comparison: ComparisonPlan


class CrossSourceQuery(Strict):
    cross_source: CrossSourcePlan


class Read(Strict):
    artifact: str
    offset: int = Field(default=0, ge=0)
    count: int = Field(default=20, ge=1, le=100)


class Compare(Strict):
    before: str
    after: str
    output: OutputPlan | None = None
    bindings: dict[str, str] = Field(default_factory=dict, max_length=20)


class RetrieveKnowledge(Strict):
    query: str = Field(min_length=1, max_length=200)
    top_k: int = Field(default=3, ge=1, le=6)


class DocumentLookup(Strict):
    query: str = Field(default="", max_length=100)
    source_id: str | None = Field(default=None, max_length=80)


SPECS = {
    "execute_sql": (
        Query,
        "执行结构化指标计划 plan（优先推荐）或只读自由 SQL，二选一。首次查询可在 output 中声明最终列、排序与 Top N；bindings 映射本次来源列。结束日不含。",
    ),
    "execute_comparison": (
        ComparisonQuery,
        "一次编译并执行完整两期对比查询（before/after/delta/growth/contribution），包含基期阈值、NULL 排除、排序和 Top N。同比/环比等相对周期优先传 time_preset（如 yoy_ytd/yoy_last_month/rolling_mom）由脚本按数仓水位线确定性计算窗口。",
    ),
    "execute_cross_source": (
        CrossSourceQuery,
        "读取已登记 Markdown 规则与 CSV 映射执行跨源汇总，输出分组、指标、占比、重点标签及行级来源凭证与总额对平校验。",
    ),
    "retrieve_knowledge": (
        RetrieveKnowledge,
        "通过 BM25 + Embedding 混合检索查询业务手册、指标细则或映射文档片段，返回带文件行号与哈希的证据块。",
    ),
    "lookup_document": (
        DocumentLookup,
        "按登记 source_id 读取完整规则或映射文档并记录版本快照。",
    ),
    "ask_user": (
        Ask,
        "仅当业务口径缺失且实质改变计算结果时向用户发起单点澄清。term 填目录标准歧义词或 '其他'。",
    ),
    "read_result": (
        Read,
        "分页读取本会话已生成的完整结果表。",
    ),
    "compare_results": (
        Compare,
        "对两个同口径同维度的完整单期可加指标结果计算差额与贡献率。",
    ),
    "inspect_schema": (InspectSchemaArgs, "读取数据库授权表与字段结构；可传 table/tables 按需动态补表。"),
    "lookup_semantics": (Lookup, "读取完整语义目录与指标定义。"),
    "finalize_analysis": (
        Finalize,
        "指定验证通过的完整 artifact 交付最终结果，bindings 可修正该 artifact 到最终输出列的映射。",
    ),
}


def tool_schemas(names=None) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {"name": name, "description": desc, "parameters": cls.model_json_schema()},
        }
        for name, (cls, desc) in SPECS.items()
        if names is None or name in names
    ]


class Tools:
    """Stateful tool surface with automatic execution-layer memoization and guardrail checks."""

    def __init__(
        self,
        db: Database,
        catalog: Catalog,
        store: Store,
        *,
        knowledge_dir: Path | None = None,
        retriever: HybridRetriever | None = None,
        semantic_mode: str = "checked",
        enforce_output: bool = True,
        policy: str = "planned",
        enable_cache: bool = True,
        guardrail_mode: str | None = None,
        on_event: Callable[[StreamEvent], None] | None = None,
    ):
        if semantic_mode not in {"text", "checked"}:
            raise ValueError("未知语义模式")
        if policy not in {"legacy", "efficient", "planned", "cached_planned"}:
            raise ValueError("未知执行策略")
        # Automatically attach catalog RLS & column RBAC policies when tenant scope is restricted
        self.db = (
            db.with_scope(db.tenant_scope, catalog.rls_policies, catalog.restricted_columns)
            if (not db.rls_policies or not db.restricted_columns)
            else db
        )
        self.catalog = catalog
        self.store = store
        self.knowledge_dir = knowledge_dir
        self.retriever = retriever
        self.semantic_mode = semantic_mode
        self.structured = semantic_mode == "checked"
        self.enforce_output = enforce_output
        self.policy = policy
        self.guardrail_mode = normalize_guardrail_mode(
            guardrail_mode if guardrail_mode is not None else os.getenv("CHATBI_GUARDRAIL_MODE", "strict")
        )
        self.cache = ExecutionCache(store) if enable_cache else None
        self.on_event = on_event

    @property
    def optimized(self) -> bool:
        return self.policy != "legacy"

    @property
    def is_planned(self) -> bool:
        return self.policy in {"planned", "cached_planned"}

    @property
    def is_cached_planned(self) -> bool:
        return self.policy == "cached_planned"

    def emit(self, state: State, event_name: str, data: dict) -> None:
        if self.on_event:
            self.on_event(StreamEvent(event=event_name, session_id=state.session_id, run_id=state.run_id, data=data))

    def source_registry(self) -> SourceRegistry:
        if not self.knowledge_dir or not (self.knowledge_dir / "manifest.json").is_file():
            raise ValueError("source_contract: 未配置跨源资料清单")
        return SourceRegistry(self.knowledge_dir)

    def cross_requested(self, state: State | None) -> bool:
        if not state or not self.knowledge_dir or not (self.knowledge_dir / "manifest.json").is_file():
            return False
        q = state.question.lower()
        if any(w in q for w in ("不用csv", "不用规则", "只查数据库")):
            return False
        return bool(state.workflow_data.get("previous_cross_source")) or any(
            w in q for w in ("跨源", "markdown", "csv", "运营组", "regional")
        )

    def schemas(self, names=None, state: State | None = None) -> list[dict]:
        automatic = names is None
        if self.is_cached_planned and names is None:
            # Fixed tool definitions across steps and questions to preserve exact-prefix prompt caching.
            fixed = set(SPECS) - {"inspect_schema", "lookup_semantics"}
            if not self.retriever:
                fixed.discard("retrieve_knowledge")
            has_docs = bool(self.knowledge_dir and (self.knowledge_dir / "manifest.json").is_file())
            if self.semantic_mode == "text":
                fixed -= {"execute_comparison", "execute_cross_source"}
            if not has_docs:
                fixed -= {"lookup_document", "execute_cross_source"}
            schemas = tool_schemas(fixed)
        else:
            if self.optimized and names is None:
                names = set(SPECS)
                if state and state.workflow_data.get("context_loaded"):
                    names -= {"inspect_schema", "lookup_semantics"}
                if not self.retriever:
                    names.discard("retrieve_knowledge")
                if not state or not any(
                    a.startswith(("query_", "comparison_", "planned_comparison_", "cross_source_", "delivery_"))
                    for a in state.artifacts
                ):
                    names -= {"read_result", "finalize_analysis"}
                if not state or len(state.workflow_data.get("compiled_query_artifacts", [])) < 2:
                    names.discard("compare_results")
                if not self.knowledge_dir or not (self.knowledge_dir / "manifest.json").is_file():
                    names.discard("lookup_document")
            schemas = tool_schemas(names)
            if automatic and not self.cross_requested(state):
                schemas = [s for s in schemas if s["function"]["name"] not in {"execute_cross_source", "lookup_document"}]
            if self.semantic_mode == "text" or not self.is_planned:
                schemas = [s for s in schemas if s["function"]["name"] not in {"execute_cross_source", "execute_comparison"}]
            elif automatic and state is not None and self.optimized:
                if not any(w in state.question for w in ("比较", "同比", "环比", "两期", "增量", "增长", "变化", "比去年", "比上月", "贡献")):
                    schemas = [s for s in schemas if s["function"]["name"] != "execute_comparison"]

        for schema in schemas:
            fname = schema["function"]["name"]
            if fname == "execute_sql" and self.semantic_mode == "text":
                params = schema["function"]["parameters"]
                params["properties"].pop("plan", None)
                params["required"] = ["sql"]
            if fname == "ask_user":
                schema["function"]["parameters"]["properties"]["term"]["enum"] = [
                    t["term"] for t in self.catalog.data["ambiguous_terms"]
                ] + ["其他"]

        def customize(value):
            if isinstance(value, list):
                for v in value:
                    customize(v)
                return
            if not isinstance(value, dict):
                return
            props = value.get("properties", {})
            if "metric" in props and "version" in props:
                props["metric"]["enum"] = sorted(self.catalog.contracts)
                props["version"]["default"] = self.catalog.version
                if "start" in props:
                    props["start"]["default"] = str(self.catalog.spec.start)
                if "end" in props:
                    props["end"]["default"] = str(self.catalog.spec.end)
                if "dimensions" in props:
                    props["dimensions"]["items"]["enum"] = list(self.catalog.compiler["dimension_sql"])
            if "role" in props:
                props["role"]["enum"] = [
                    *self.catalog.compiler["dimension_sql"],
                    "before", "after", "delta", "growth", "contribution",
                ]
            for v in value.values():
                customize(v)

        customize(schemas)
        return schemas

    def bind_output(self, state: State, output: OutputPlan | None, bindings: dict[str, str]) -> dict[str, str]:
        if self.policy == "legacy":
            bind_plan(state, output)
            return {}
        bind_requirements(state, output)
        return proposed_bindings(state, output, bindings)

    def _execute_with_memo(self, state: State, cache_kind: str, cache_spec: dict | str, sql: str) -> tuple[Table, bool]:
        key = (
            self.cache.make_key(
                kind=cache_kind,
                spec=cache_spec,
                semantic_hash=self.catalog.hash,
                data_identity=self.db.identity(),
                scope=self.db.tenant_scope,
                dialect=self.db.dialect,
            )
            if self.cache
            else None
        )
        cached = self.cache.lookup(key) if self.cache else None
        if cached is not None:
            state.cache_hits += 1
            self.store.event(state, {"type": "cache_hit", "kind": cache_kind, "cache_key": key})
            self.emit(state, "cache_hit", {"kind": cache_kind, "cache_key": key[:12]})
            return Table.model_validate(cached), True
        table = self.db.execute(sql)
        if self.cache and key:
            self.cache.put(key, cache_kind, table.model_dump(mode="json"))
        return table, False

    def current_artifact(self, state: State, artifact_id: str) -> dict:
        item = self.store.get(state.session_id, artifact_id)
        if item.get("semantic_hash") and item["semantic_hash"] != self.catalog.hash:
            raise ValueError("结果口径版本已过期，请重新查询")
        now_id = self.db.identity()
        if item.get("data_identity") != now_id:
            raise ValueError("数据快照已变更，不能复用旧结果")
        if item.get("source_dependencies"):
            self.source_registry().validate(item["source_dependencies"])
        return item

    def call(self, state: State, name: str, args: dict) -> dict:
        if name not in SPECS:
            raise ValueError(f"不存在的工具: {name}")
        obj = SPECS[name][0].model_validate(args)
        for field_name in ("plan", "contract", "comparison"):
            val = getattr(obj, field_name, None)
            if val is not None:
                setattr(obj, field_name, self.catalog.normalize(val))

        if name == "inspect_schema":
            full_cols = self.db.schema()
            requested: list[str] = []
            if obj.table:
                requested.append(obj.table)
            if obj.tables:
                requested.extend(obj.tables)
            if requested:
                req_low = {t.lower() for t in requested}
                matched_cols = [c for c in full_cols if str(c.get("table", "")).lower() in req_low]
                avail_tables = sorted({str(c["table"]) for c in full_cols})
                all_profiles = self.db.profile_schema()
                matched_profiles = {t: p for t, p in all_profiles.items() if t.lower() in req_low}
                return {
                    "dialect": self.db.dialect,
                    "columns": matched_cols,
                    "value_profiles": matched_profiles,
                    "available_tables": avail_tables,
                }
            return {
                "dialect": self.db.dialect,
                "columns": full_cols,
                "value_profiles": self.db.profile_schema(),
            }
        if name == "lookup_semantics":
            return self.catalog.context(self.structured)
        if name == "retrieve_knowledge":
            if not self.retriever:
                raise ValueError("未启用混合检索器")
            bundle = self.retriever.retrieve(obj.query, top_tables=3, top_metrics=3, top_chunks=obj.top_k)
            for ch in bundle.knowledge_chunks:
                citation = {k: ch[k] for k in ("chunk_id", "doc_id", "title", "heading", "lines", "doc_sha256")}
                if citation not in state.rag_citations:
                    state.rag_citations.append(citation)
            return {"chunks": bundle.knowledge_chunks, "metrics": [m["id"] for m in bundle.metrics]}
        if name == "lookup_document":
            reg = self.source_registry()
            if obj.source_id:
                doc = reg.read(obj.source_id)
                return doc
            return {"sources": reg.index()}
        if name == "ask_user":
            allowed = {t["term"] for t in self.catalog.data["ambiguous_terms"]} | {"其他"}
            if obj.term not in allowed:
                raise ValueError("term 必须是目录中的标准歧义词或 '其他'")
            if obj.term == "其他" and not (obj.subject and obj.subject.strip()):
                raise ValueError("term='其他' 时必须填写 subject")
            pending = {
                "id": uid("question"),
                "term": obj.subject.strip() if obj.term == "其他" else obj.term,
                "question": obj.question,
            }
            state.pending = pending
            state.status = Status.WAITING
            return {"awaiting_user": pending}
        if name == "execute_sql":
            if bool(obj.plan) == bool(obj.sql):
                raise ValueError("plan 与 sql 必须且只能提供一个")
            bindings = self.bind_output(state, obj.output, obj.bindings)
            plan = obj.plan
            if self.semantic_mode == "text" and plan:
                raise ValueError("文本语义对照组禁用结构化编译器，请编写 SQL")
            guardrail_warnings: list[dict] = []
            if plan:
                sql, checks = self.catalog.compile(plan)
                cache_kind, cache_spec = "compiled_plan", plan.model_dump(mode="json")
            else:
                sql = obj.sql
                inspected = inspect_sql_semantics(sql, state.question, self.db.schema(), obj.contract, self.catalog)
                blocking, guardrail_warnings = evaluate_guardrail_mode(inspected, self.guardrail_mode)
                if blocking:
                    for b in blocking:
                        METRICS.inc("chatbi_guardrail_rejections_total", reason=b["name"])
                    blocked_rules = state.workflow_data.setdefault("guardrail_blocked_rules", [])
                    for b in blocking:
                        if b["name"] not in blocked_rules:
                            blocked_rules.append(b["name"])
                    raise ValueError(f"business_check: {format_guardrail_error(blocking)}")
                for w in guardrail_warnings:
                    METRICS.inc("chatbi_guardrail_warnings_total", reason=w["name"], mode=self.guardrail_mode)
                checks = [Check.model_validate(c) for c in inspected]
                cache_kind, cache_spec = "free_sql", sql

            state.workflow_data["output_locked"] = True
            table, cache_hit = self._execute_with_memo(state, cache_kind, cache_spec, sql)
            repaired_rules: list[str] = list(state.workflow_data.pop("guardrail_blocked_rules", []))
            if repaired_rules and not guardrail_warnings:
                for rule_name in repaired_rules:
                    METRICS.inc("chatbi_guardrail_repairs_total", reason=rule_name)
            sanity_warnings = audit_execution_result(sql, table, self.db.dialect)
            for w in sanity_warnings:
                METRICS.inc("chatbi_sanity_warnings_total", kind=w["kind"])
            payload = {
                "table": table,
                "sql": sql,
                "plan": plan.model_dump() if plan else None,
                "semantic_hash": self.catalog.hash,
                "checks": [c.model_dump() for c in checks],
                "engine": self.db.dialect,
                "data_identity": self.db.identity(),
                "cache_hit": cache_hit,
                "row_scope": query_scope(sql, self.db.dialect),
                "output_bindings": bindings,
                **({"sanity_warnings": sanity_warnings} if sanity_warnings else {}),
            }
            aid = self.store.put(state, "query", payload)
            if plan:
                state.plans.append({"artifact": aid, **plan.model_dump()})
                state.workflow_data.setdefault("compiled_query_artifacts", []).append(aid)
            resp = {
                "artifact": aid,
                "columns": table.columns,
                "preview": table.rows[:20],
                "row_count": len(table.rows),
                "preview_truncated": len(table.rows) > 20,
                "cache_hit": cache_hit,
                "checks": payload["checks"],
                "sql": sql,
            }
            if guardrail_warnings:
                resp["guardrail_warnings"] = guardrail_warnings
                resp["guardrail_mode"] = self.guardrail_mode
            if repaired_rules and not guardrail_warnings:
                resp["guardrail_repaired"] = repaired_rules
            if sanity_warnings:
                resp["sanity_warnings"] = sanity_warnings
            return resp
        if name == "execute_comparison":
            comp_req = obj.comparison
            time_resolution: dict | None = None
            if comp_req.time_preset is not None:
                from chatbi.proactive.watermark import resolve_comparison_preset

                b_period, a_period, time_resolution = resolve_comparison_preset(
                    self.db, self.catalog, comp_req.time_preset
                )
                comp_req = comp_req.model_copy(
                    update={"before": b_period, "after": a_period, "time_preset": None}
                )
                comp_req = ComparisonPlan.model_validate(comp_req.model_dump())
            sql, output, plan_meta, checks = compile_comparison(
                self.catalog, comp_req, time_resolution=time_resolution
            )
            self.bind_output(state, output, {})
            state.workflow_data["output_locked"] = True
            table, cache_hit = self._execute_with_memo(
                state, "planned_comparison", comp_req.model_dump(mode="json"), sql
            )
            payload = {
                "table": table,
                "sql": sql,
                "plan": plan_meta,
                "checks": checks,
                "semantic_hash": self.catalog.hash,
                "engine": self.db.dialect,
                "data_identity": self.db.identity(),
                "cache_hit": cache_hit,
                "row_scope": query_scope(sql, self.db.dialect),
                "output_bindings": {c.name: c.name for c in comp_req.columns},
                **({"time_resolution": time_resolution} if time_resolution else {}),
            }
            aid = self.store.put(state, "planned_comparison", payload)
            state.plans.extend([{"artifact": aid, **plan_meta["before"]}, {"artifact": aid, **plan_meta["after"]}])
            resp = {
                "artifact": aid,
                "columns": table.columns,
                "preview": table.rows[:20],
                "row_count": len(table.rows),
                "preview_truncated": len(table.rows) > 20,
                "cache_hit": cache_hit,
                "checks": checks,
                "sql": sql,
            }
            if time_resolution:
                resp["time_resolution"] = time_resolution
            return resp
        if name == "execute_cross_source":
            reg = self.source_registry()
            rule, mapping, base_plan, sources = reg.prepare(obj.cross_source, self.catalog)
            sql, base_checks = self.catalog.compile(base_plan)
            raw_table, cache_hit = self._execute_with_memo(state, "cross_base", base_plan.model_dump(mode="json"), sql)
            merged_table, coverage, totals, rollup_checks = rollup(raw_table, rule, mapping)
            receipts = [{**reg.receipt(s), "used_lines": s["used_lines"]} for s in sources]
            output = OutputPlan(
                columns=[
                    {"name": c, "source": c} for c in [rule.group_column, rule.metric, "share", "is_priority"]
                ],
                evidence=state.question[:200] or rule.id,
            )
            if not state.output_plan:
                state.output_plan = output
                state.output_origin = "cross_source_contract"
            state.workflow_data["output_locked"] = True
            payload = {
                "table": merged_table,
                "sql": sql,
                "plan": {"cross_source": obj.cross_source.model_dump(mode="json"), "base": base_plan.model_dump()},
                "checks": [c.model_dump() for c in base_checks] + rollup_checks,
                "coverage": coverage,
                "totals": totals,
                "source_dependencies": [reg.receipt(s) for s in sources],
                "source_citations": receipts,
                "semantic_hash": self.catalog.hash,
                "engine": self.db.dialect,
                "data_identity": self.db.identity(),
                "cache_hit": cache_hit,
                "row_scope": {"limit": None, "order": []},
                "output_bindings": {c: c for c in merged_table.columns},
            }
            aid = self.store.put(state, "cross_source", payload)
            return {
                "artifact": aid,
                "columns": merged_table.columns,
                "preview": merged_table.rows[:20],
                "row_count": len(merged_table.rows),
                "coverage": coverage,
                "source_citations": receipts,
                "checks": payload["checks"],
                "sql": sql,
            }
        if name == "read_result":
            item = self.current_artifact(state, obj.artifact)
            tbl = item["table"]
            return {
                "artifact": obj.artifact,
                "columns": tbl["columns"],
                "rows": tbl["rows"][obj.offset : obj.offset + obj.count],
                "total_rows": len(tbl["rows"]),
                "offset": obj.offset,
            }
        if name == "compare_results":
            bindings = self.bind_output(state, obj.output, obj.bindings)
            b_item = self.current_artifact(state, obj.before)
            a_item = self.current_artifact(state, obj.after)
            b_plan, a_plan = b_item.get("plan"), a_item.get("plan")
            if not b_plan or not a_plan or "metric" not in b_plan or "metric" not in a_plan:
                raise ValueError("compare_results 仅支持两个已编译的单期指标产物")
            if b_plan["metric"] != a_plan["metric"] or b_plan["dimensions"] != a_plan["dimensions"]:
                raise ValueError("两期指标或分组维度不一致")
            metric = b_plan["metric"]
            if metric not in self.catalog.additive_metrics:
                raise ValueError("非可加指标不能做线性差额与贡献拆解")
            if b_plan.get("limit") or a_plan.get("limit"):
                raise ValueError("禁止在已截断 LIMIT 的分组表上计算贡献")
            dims = b_plan["dimensions"]
            k_len = len(dims)
            b_map = {tuple(r[:k_len]): Decimal(str(r[k_len])) for r in b_item["table"]["rows"]}
            a_map = {tuple(r[:k_len]): Decimal(str(r[k_len])) for r in a_item["table"]["rows"]}
            all_keys = sorted(set(b_map) | set(a_map), key=lambda k: [str(x) for x in k])
            raw_rows = []
            total_delta = Decimal(0)
            for k in all_keys:
                bv = b_map.get(k, Decimal(0))
                av = a_map.get(k, Decimal(0))
                dv = av - bv
                total_delta += dv
                raw_rows.append((k, bv, av, dv))
            rows = [
                [*k, bv, av, dv, (dv / total_delta) if total_delta != 0 else None]
                for k, bv, av, dv in raw_rows
            ]
            cols = [*dims, "before", "after", "delta", "contribution"]
            comp_table = Table(columns=cols, rows=rows)
            payload = {
                "table": comp_table,
                "sources": [obj.before, obj.after],
                "plan": {"before": b_plan, "after": a_plan},
                "semantic_hash": self.catalog.hash,
                "engine": self.db.dialect,
                "data_identity": self.db.identity(),
                "checks": [{"name": "additive_contribution", "status": "passed", "detail": f"总差额={total_delta}"}],
                "row_scope": {"limit": None, "order": []},
                "output_bindings": bindings,
            }
            aid = self.store.put(state, "comparison", payload)
            return {"artifact": aid, "columns": cols, "preview": rows[:20], "row_count": len(rows), "total_delta": total_delta}
        if name == "finalize_analysis":
            validate_bindings(state.output_plan, obj.bindings)
            item = self.current_artifact(state, obj.artifact)
            item_sanity = item.get("sanity_warnings") or []
            reviewed = state.workflow_data.setdefault("sanity_reviewed_artifacts", [])
            if (
                item_sanity
                and self.guardrail_mode in {"standard", "strict"}
                and not state.workflow_data.get("final_step_wrapup")
                and obj.artifact not in reviewed
            ):
                reviewed.append(obj.artifact)
                state.workflow_data["pending_sanity_repairs"] = [w["kind"] for w in item_sanity]
                METRICS.inc("chatbi_guardrail_rejections_total", reason="sanity_gate")
                summary = "; ".join(f"{w['kind']}: {w['detail']}" for w in item_sanity)
                raise ValueError(
                    f"sanity_gate: 交付产物 {obj.artifact} 触发高风险结果合理性警告（{summary}）。"
                    "请先重新核查并修正 SQL；若确认业务数据确实如此，再次调用 finalize_analysis 提交即可放行。"
                )
            if not item_sanity and state.workflow_data.get("pending_sanity_repairs"):
                for kind in state.workflow_data.pop("pending_sanity_repairs"):
                    METRICS.inc("chatbi_guardrail_repairs_total", rule=f"sanity:{kind}")
            delivered_id = obj.artifact
            out_table = Table.model_validate(item["table"])
            out_meta = None
            supporting = None
            if self.enforce_output and state.output_plan is not None:
                source_table = item["table"]
                d_plan = delivery_plan(state.output_plan, item, obj.bindings)
                out_table, out_meta = deliver(d_plan, item, self.catalog.metrics, self.catalog.dimension_ids)
                kept_src = set((out_meta or {}).get("source_columns") or out_table.columns)
                omitted = list((out_meta or {}).get("omitted_columns") or [c for c in source_table["columns"] if c not in kept_src])
                if omitted:
                    supporting = {
                        "source_artifact": obj.artifact,
                        "omitted_columns": omitted,
                        "preview_columns": list(source_table["columns"]),
                        "preview": source_table["rows"][:20],
                        "row_count": len(source_table["rows"]),
                        "note": "主交付表仅含目标列；分母、样本量或筛选支撑列保存在完整分析产物中，供核对。",
                    }
                delivered_id = self.store.put(
                    state,
                    "delivery",
                    {
                        "table": out_table,
                        "sources": [obj.artifact],
                        "sql": item.get("sql"),
                        "plan": item.get("plan"),
                        "checks": item.get("checks", []),
                        "semantic_hash": self.catalog.hash,
                        "engine": self.db.dialect,
                        "data_identity": self.db.identity(),
                        "output_plan": d_plan.model_dump(),
                        "output_origin": state.output_origin,
                        "delivery": out_meta,
                        **({"supporting_evidence": supporting} if supporting else {}),
                    },
                )
            state.final = {
                "artifact": delivered_id,
                "source_artifact": obj.artifact,
                "columns": out_table.columns,
                "row_count": len(out_table.rows),
                "preview": out_table.rows[:20],
                "sql": item.get("sql"),
                "plan": item.get("plan"),
                "checks": item.get("checks", []),
                "rag_citations": state.rag_citations,
                "source_citations": item.get("source_citations", []),
                "cache_hits": state.cache_hits,
                "output_plan": state.output_plan.model_dump() if state.output_plan else None,
                "unverified_note": obj.note,
                **({"supporting_evidence": supporting} if supporting else {}),
            }
            state.status = Status.COMPLETED
            return {"delivered": delivered_id, "columns": out_table.columns, "row_count": len(out_table.rows)}
        raise ValueError(f"未知工具: {name}")
