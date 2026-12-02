"""User-bound output delivery contracts decoupling raw query artifacts from final column/rank shapes."""
from __future__ import annotations

import re
from decimal import Decimal
from functools import cmp_to_key

import sqlglot
from sqlglot import exp

from chatbi.contracts import OutputColumn, OutputOrder, OutputPlan, Table

DIMENSIONS = ({"buyer_state", "customer_state"}, {"category", "product_category_name"})
DIMENSION_IDS = {
    "buyer_state": "buyer_state",
    "customer_state": "buyer_state",
    "seller_state": "seller_state",
    "category": "category",
    "product_category_name": "category",
    "month": "month",
}


def explicit_output(question: str) -> OutputPlan | None:
    """Extract explicit ASCII column, sort, and Top-N requirements stated in the user prompt."""
    match = re.search(r"返回\s*(?:(?:一|两|二|三|四|\d+)\s*列\s*[：:]?\s*|列\s*[：:]\s*|[：:]\s*)(.+)", question)
    if not match:
        match = re.search(r"返回\s*(?=[`A-Za-z_])(.+)", question)
    if not match:
        return None
    body = match.group(1)
    names: list[str] = []
    offset = 0
    while True:
        token = re.match(r"\s*`?([A-Za-z_][A-Za-z0-9_]*)`?", body[offset:])
        if not token:
            break
        names.append(token.group(1))
        offset += token.end()
        annotation = re.match(r"\s*[（(][^（）()]*[）)]", body[offset:])
        if annotation:
            offset += annotation.end()
        separator = re.match(r"\s*[、,，]\s*(?=[`A-Za-z_])", body[offset:])
        if not separator:
            break
        offset += separator.end()
    if not names or len(names) != len(set(names)):
        return None
    orders: list[OutputOrder] = []
    for order in re.finditer(r"按\s*`?([A-Za-z_][A-Za-z0-9_]*)`?\s*(降序|升序|DESC|ASC)", question, re.I):
        name = order.group(1)
        if name in names:
            orders.append(OutputOrder(column=name, descending=order.group(2).lower() in {"降序", "desc"}))
    top = re.search(r"(?:前\s*(\d+)\s*(?:名|个|位|行)|\btop\s*(\d+)\b)", question, re.I)
    limit = int(next(g for g in top.groups() if g)) if top else None
    if limit and not 1 <= limit <= 1000:
        return None
    return OutputPlan(
        columns=[OutputColumn(name=n) for n in names],
        order_by=orders,
        limit=limit,
        evidence=question[match.start() : match.start() + 500],
    )


def validate_plan(plan: OutputPlan) -> None:
    names = [c.name for c in plan.columns]
    if len(set(names)) != len(names) or any(not n.strip() for n in names):
        raise ValueError("output_contract: 输出列名必须非空且唯一")
    if any(o.column not in names for o in plan.order_by):
        raise ValueError("output_contract: 排序必须引用最终输出列")
    if len({o.column for o in plan.order_by}) != len(plan.order_by):
        raise ValueError("output_contract: 排序列不能重复")


def requirements(plan: OutputPlan) -> OutputPlan:
    return plan.model_copy(update={"columns": [c.model_copy(update={"source": None}) for c in plan.columns]})


def requirement_signature(plan: OutputPlan) -> dict:
    return {
        "columns": [c.name for c in plan.columns],
        "order_by": [o.model_dump() for o in plan.order_by],
        "limit": plan.limit,
    }


def bind_plan(state, proposed: OutputPlan | None) -> None:
    if proposed is None:
        return
    validate_plan(proposed)
    if not proposed.evidence.strip() or proposed.evidence not in state.question:
        raise ValueError("output_contract: evidence 必须是当前用户问题中的原文")
    if state.output_plan == proposed:
        return
    if state.output_plan and state.output_origin == "explicit_user":
        current = state.output_plan
        if (
            [c.name for c in current.columns] != [c.name for c in proposed.columns]
            or (current.order_by and current.order_by != proposed.order_by)
            or (current.limit is not None and current.limit != proposed.limit)
        ):
            raise ValueError(
                "output_contract: 声明不能覆盖用户明确的列、排序或 Top N。"
                "若当前为中间步骤查询，请直接省略 output 参数（仅传 plan 或 sql）。"
            )
    if state.workflow_data.get("output_locked"):
        raise ValueError("output_contract: 查询前的交付计划已锁定；请修复查询，不能事后更改交付要求")
    state.output_plan = proposed
    state.output_origin = state.output_origin or "model_declared"


def bind_requirements(state, proposed: OutputPlan | None) -> None:
    if proposed is None:
        return
    validate_plan(proposed)
    current = state.output_plan
    if current and requirement_signature(current) == requirement_signature(proposed):
        state.output_plan = requirements(current)
        return
    # Allow completing missing order_by for a locked Top-N contract when columns & limit remain identical (prevents deadlock)
    completing_missing_order = bool(
        current
        and current.limit is not None
        and not current.order_by
        and proposed.order_by
        and [c.name for c in current.columns] == [c.name for c in proposed.columns]
        and current.limit == proposed.limit
    )
    if state.workflow_data.get("output_locked") and not completing_missing_order:
        raise ValueError(
            "output_contract: 最终列、排序或 Top N 已锁定，不能通过来源映射修改要求。"
            "若只需查询数据请省略 output 参数。"
        )
    if current and state.output_origin == "explicit_user":
        if (
            [c.name for c in current.columns] != [c.name for c in proposed.columns]
            or (current.order_by and current.order_by != proposed.order_by)
            or (current.limit is not None and current.limit != proposed.limit)
        ):
            raise ValueError(
                "output_contract: 声明不能覆盖用户明确的列、排序或 Top N。"
                "若当前为中间步骤查询，请直接省略 output 参数（仅传 plan 或 sql）。"
            )
    if not completing_missing_order and (not proposed.evidence.strip() or proposed.evidence not in state.question):
        raise ValueError(
            "output_contract: 新的交付要求必须引用当前用户原文。"
            "请在 output.evidence 中原样摘录用户问题片段，或直接省略 output 参数使用系统已绑定的输出契约。"
        )
    state.output_plan = requirements(proposed)
    state.output_origin = state.output_origin or "model_declared"


def validate_bindings(plan: OutputPlan | None, bindings: dict[str, str]) -> None:
    if not bindings:
        return
    if plan is None or set(bindings) - {c.name for c in plan.columns}:
        raise ValueError("output_contract: 来源映射只能引用已绑定的最终列")
    if any(not v.strip() for v in bindings.values()):
        raise ValueError("output_contract: 来源列名不能为空")


def proposed_bindings(state, proposed: OutputPlan | None, bindings: dict[str, str]) -> dict[str, str]:
    hints = {c.name: c.source for c in proposed.columns if c.source} if proposed else {}
    if any(k in hints and hints[k] != value for k, value in bindings.items()):
        raise ValueError("output_contract: 同次请求的 output.source 和 bindings 冲突")
    merged = {**state.workflow_data.get("default_output_bindings", {}), **hints, **bindings}
    validate_bindings(state.output_plan, merged)
    return merged


def delivery_plan(requirement: OutputPlan, item: dict, bindings: dict[str, str]) -> OutputPlan:
    validate_bindings(requirement, bindings)
    names = {c.name for c in requirement.columns}
    merged = {**{k: v for k, v in item.get("output_bindings", {}).items() if k in names}, **bindings}
    validate_bindings(requirement, merged)
    comparison = (item.get("plan") or {}).get("comparison")
    if (item.get("plan") or {}).get("cross_source") and any(k != v for k, v in merged.items()):
        raise ValueError("output_contract: 跨源结果已经使用规范列名，不能交换规则角色")
    if comparison:
        expected = [c["name"] for c in comparison["columns"]]
        if [c.name for c in requirement.columns] != expected or any(k != v for k, v in merged.items()):
            raise ValueError("output_contract: 比较编译结果已使用最终列名，不能交换冻结计算角色")
    return requirement.model_copy(
        update={"columns": [c.model_copy(update={"source": merged.get(c.name)}) for c in requirement.columns]}
    )


def metric_identity(name: str, metrics) -> str | None:
    for metric in sorted(metrics, key=len, reverse=True):
        if name == metric or name.startswith(metric + "_"):
            return metric
    return None


def source_columns(plan: OutputPlan, item: dict, metrics, dimension_ids: dict[str, str] | None = None) -> list[int]:
    dimensions = {**DIMENSION_IDS, **(dimension_ids or {})}
    raw_tbl = item["table"]
    columns = raw_tbl.columns if isinstance(raw_tbl, Table) else raw_tbl["columns"]
    indexes: list[int] = []
    metric_plan = item.get("plan") or {}
    comparison_metric = metric_plan.get("before", {}).get("metric") if "before" in metric_plan else None
    for col in plan.columns:
        candidates = [col.source] if col.source else [col.name]
        if col.source and col.source not in columns:
            compiled_alias = metric_plan.get("aliases", {}).get(col.source)
            if compiled_alias in columns:
                candidates = [compiled_alias]
            elif col.source in dimensions:
                candidates = [
                    metric_plan.get("aliases", {}).get(d, d)
                    for d in metric_plan.get("dimensions", [])
                    if dimensions.get(d) == dimensions[col.source]
                    and metric_plan.get("aliases", {}).get(d, d) in columns
                ]
        if not col.source and col.name not in columns:
            for group in DIMENSIONS:
                if col.name in group:
                    candidates = sorted(group & set(columns))
            for canonical in [*metric_plan.get("dimensions", []), *([metric_plan["metric"]] if metric_plan.get("metric") else [])]:
                if col.name == canonical or dimensions.get(col.name, col.name) == dimensions.get(canonical, canonical):
                    alias = metric_plan.get("aliases", {}).get(canonical, canonical)
                    if alias in columns:
                        candidates = [alias]
        found = [name for name in candidates if name in columns]
        if len(found) != 1:
            raise ValueError(f"output_contract: 缺少或无法唯一映射列 {col.name}；现有列 {columns}")
        source = found[0]
        measure = metric_plan.get("metric")
        measure_column = metric_plan.get("aliases", {}).get(measure, measure)
        left = (
            comparison_metric
            if source in {"before", "after", "delta"} and comparison_metric
            else (measure if measure and source == measure_column else metric_identity(source, metrics))
        )
        right = metric_identity(col.name, metrics)
        if comparison_metric and source == "contribution" and right:
            raise ValueError("output_contract: 贡献率不能重命名为金额指标")
        if left and right and left != right:
            raise ValueError("output_contract: 不能通过重命名改变指标口径")
        canonical_source = next(
            (d for d in metric_plan.get("dimensions", []) if metric_plan.get("aliases", {}).get(d, d) == source),
            source,
        )
        source_dim, target_dim = dimensions.get(canonical_source), dimensions.get(col.name)
        if (source_dim and target_dim and source_dim != target_dim) or (source_dim and right) or (left and target_dim):
            raise ValueError("output_contract: 不能重命名改变实体维度")
        indexes.append(columns.index(source))
    if len(set(indexes)) != len(indexes):
        raise ValueError("output_contract: 不允许复制同一来源列冒充不同输出")
    return indexes


def query_scope(sql: str, dialect: str) -> dict:
    tree = sqlglot.parse_one(sql, read=dialect)
    limit = tree.args.get("limit")
    order = tree.args.get("order")
    selections = tree.selects

    def order_column(expression) -> str:
        if isinstance(expression, exp.Column):
            return expression.name
        if isinstance(expression, exp.Literal) and expression.is_int:
            position = int(expression.this) - 1
            if 0 <= position < len(selections):
                return selections[position].alias_or_name or str(expression)
        matches = [
            s.alias_or_name
            for s in selections
            if (s.this if isinstance(s, exp.Alias) else s) == expression
        ]
        return matches[0] if len(matches) == 1 and matches[0] else str(expression)

    return {
        "limit": (
            int(limit.expression.this)
            if limit and isinstance(limit.expression, exp.Literal) and limit.expression.is_int
            else ("unknown" if limit else None)
        ),
        "order": (
            [
                {
                    "column": order_column(e.this),
                    "descending": bool(e.args.get("desc")),
                    "nulls_first": bool(e.args.get("nulls_first")),
                }
                for e in order.expressions
            ]
            if order
            else []
        ),
    }


def _compare_values(a, b, descending: bool) -> int:
    if a is None and b is None:
        return 0
    if a is None:
        return 1
    if b is None:
        return -1
    if isinstance(a, (int, float, Decimal)) and isinstance(b, (int, float, Decimal)) and not isinstance(a, bool) and not isinstance(b, bool):
        da, db = Decimal(str(a)), Decimal(str(b))
        cmp = -1 if da < db else (1 if da > db else 0)
    else:
        sa, sb = str(a), str(b)
        cmp = -1 if sa < sb else (1 if sa > sb else 0)
    return -cmp if descending else cmp


def deliver(plan: OutputPlan, item: dict, metrics, dimension_ids: dict[str, str] | None = None) -> tuple[Table, dict]:
    validate_plan(plan)
    original = Table.model_validate(item["table"])
    if not original.complete:
        raise ValueError("output_contract: 来源结果不完整")
    indexes = source_columns(plan, item, metrics, dimension_ids)
    scope = item.get("row_scope", {})
    limit = scope.get("limit")
    potentially_cut = limit is not None and (limit == "unknown" or len(original.rows) >= limit)
    if potentially_cut and plan.limit and (limit == "unknown" or plan.limit > limit):
        raise ValueError("output_contract: 来源候选集可能已截断，不能扩展 Top N，请重查")
    desired_order = [
        {
            "column": original.columns[indexes[[c.name for c in plan.columns].index(o.column)]],
            "descending": o.descending,
            "nulls_first": False,
        }
        for o in plan.order_by
    ]
    if potentially_cut and plan.order_by and scope.get("order", [])[: len(desired_order)] != desired_order:
        raise ValueError("output_contract: 来源已 LIMIT 且排序不同，禁止在不完整候选集上二次重排；请重查")
    if plan.limit and not plan.order_by:
        raise ValueError(
            "output_contract: Top N 交付必须声明明确排序。"
            "请调用 execute_sql 并传入与已锁定列/limit 一致的 output（补充 order_by 排序列与方向）后再 finalize_analysis。"
        )

    projected = [[row[i] for i in indexes] for row in original.rows]
    out_names = [c.name for c in plan.columns]
    if plan.order_by:
        order_specs = [(out_names.index(o.column), o.descending) for o in plan.order_by]

        def row_cmp(r1: list, r2: list) -> int:
            for idx, desc in order_specs:
                c = _compare_values(r1[idx], r2[idx], desc)
                if c != 0:
                    return c
            return 0

        projected.sort(key=cmp_to_key(row_cmp))
    if plan.limit is not None:
        projected = projected[: plan.limit]
    out_types = [original.types[i] for i in indexes] if len(original.types) == len(original.columns) else []
    meta = {
        "source_artifact": item.get("id"),
        "source_columns": [original.columns[i] for i in indexes],
        "output_columns": out_names,
        "order_by": [o.model_dump() for o in plan.order_by],
        "limit": plan.limit,
    }
    return Table(columns=out_names, rows=projected, types=out_types, complete=True), meta
