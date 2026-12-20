"""Two-period comparison plan compiler with FULL OUTER JOIN, growth, and share-of-delta."""
from __future__ import annotations

from datetime import date, timedelta

from sqlglot import exp

from chatbi.contracts import ComparisonPlan, OutputColumn, OutputOrder, OutputPlan, Plan
from chatbi.guardrails.output import metric_identity, validate_plan

MEASURES = {"before", "after", "delta", "growth", "contribution"}
_WEEKDAY_ZH = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def _period_label(start_str: str, end_str: str) -> str:
    s = date.fromisoformat(start_str)
    e_incl = date.fromisoformat(end_str) - timedelta(days=1)
    days = (date.fromisoformat(end_str) - s).days
    return f"{s}({_WEEKDAY_ZH[s.weekday()]})~{e_incl}({_WEEKDAY_ZH[e_incl.weekday()]})[{days}天]"


def compile_comparison(catalog, plan: ComparisonPlan, *, time_resolution: dict | None = None):
    plan = catalog.normalize(plan)
    if plan.before is None or plan.after is None:
        raise ValueError("comparison_plan: 未解析 before/after 时间窗口；请先通过 resolve_comparison_preset 解析 time_preset")
    if plan.metric not in catalog.additive_metrics:
        raise ValueError("comparison_coverage: 仅支持可加指标，去重、均值和比率不能直接做分组差额贡献")
    roles = [c.role for c in plan.columns]
    if set(plan.dimensions) - set(catalog.compiler["comparison_dimensions"]):
        raise ValueError("comparison_plan: 未登记的比较维度")
    if len(set(roles)) != len(roles) or len(set(plan.dimensions)) != len(plan.dimensions):
        raise ValueError("comparison_plan: 角色和维度不能重复")
    if any(r not in MEASURES and r not in plan.dimensions for r in roles):
        raise ValueError("comparison_plan: 输出维度必须在分组计划中")
    if set(plan.exclude_nulls) - set(plan.dimensions):
        raise ValueError("comparison_plan: 只能排除已声明维度的 NULL 组")
    if any(o.role not in roles for o in plan.order_by):
        raise ValueError("comparison_plan: 排序角色必须出现在最终列中")
    if plan.limit and not plan.order_by:
        raise ValueError("comparison_plan: Top N 必须在执行前明确排序角色")
    if plan.minimum_before is not None and not plan.minimum_before.is_finite():
        raise ValueError("comparison_plan: 基期阈值必须有限")
    if plan.minimum_before is not None and "contribution" in roles:
        raise ValueError("comparison_coverage: 基期筛选后的贡献分母未定义，请先澄清")

    for col in plan.columns:
        if col.name in MEASURES and col.name != col.role:
            raise ValueError("comparison_plan: 不能交换已知 before/after/delta 等角色标题")
        target_metric = metric_identity(col.name, catalog.metrics)
        target_dimension = catalog.dimension_ids.get(col.name)
        if col.role in {"growth", "contribution"} and (target_metric or target_dimension):
            raise ValueError("comparison_plan: 比率角色不能冒充金额或实体维度")
        if col.role in {"before", "after", "delta"} and ((target_metric and target_metric != plan.metric) or target_dimension):
            raise ValueError("comparison_plan: 金额角色不能改成其他指标或实体")
        if col.role in plan.dimensions and ((target_dimension and target_dimension != col.role) or target_metric):
            raise ValueError("comparison_plan: 不能交换买卖家等已知实体维度")

    names = {c.role: c.name for c in plan.columns}
    output = OutputPlan(
        columns=[OutputColumn(name=c.name) for c in plan.columns],
        order_by=[OutputOrder(column=names[o.role], descending=o.descending) for o in plan.order_by],
        limit=plan.limit,
        evidence=plan.evidence,
    )
    validate_plan(output)

    periods, checks, queries = [], [], []
    for window in (plan.before, plan.after):
        single = Plan(
            metric=plan.metric,
            start=window.start,
            end=window.end,
            dimensions=plan.dimensions,
            filters=plan.filters,
            version=plan.version,
        )
        sql, verified = catalog.compile(single)
        periods.append(single.model_dump())
        queries.append(sql)
        checks.extend(c.model_dump() for c in verified)

    def q(name: str) -> str:
        return exp.Identifier(this=name, quoted=True).sql()

    dims = plan.dimensions
    keys = [f"COALESCE(b.{q(d)}, a.{q(d)}) AS {q(d)}" for d in dims]
    joins = " AND ".join(f"b.{q(d)} IS NOT DISTINCT FROM a.{q(d)}" for d in dims) or "TRUE"
    measures = [f"COALESCE(b.{q(plan.metric)}, 0) AS {q('before')}", f"COALESCE(a.{q(plan.metric)}, 0) AS {q('after')}"]
    predicates = [f"{q(d)} IS NOT NULL" for d in plan.exclude_nulls]
    if plan.minimum_before is not None:
        predicates.append(f"{q('before')} >= {plan.minimum_before}")
    where = (" WHERE " + " AND ".join(predicates)) if predicates else ""

    sql = (
        f"WITH b AS ({queries[0]}), a AS ({queries[1]}), "
        f"combined AS (SELECT {', '.join(keys + measures)} FROM b FULL OUTER JOIN a ON {joins}), "
        f"eligible AS (SELECT * FROM combined{where}), "
        f"differences AS (SELECT *, {q('after')} - {q('before')} AS delta FROM eligible), "
        f"derived AS (SELECT *, "
        f"CASE WHEN {q('before')} = 0 THEN NULL ELSE delta / {q('before')} END AS growth, "
        f"CASE WHEN SUM(delta) OVER () = 0 THEN NULL ELSE delta / SUM(delta) OVER () END AS contribution "
        f"FROM differences) "
        f"SELECT {', '.join(f'{q(c.role)} AS {q(c.name)}' for c in plan.columns)} FROM derived"
    )
    if plan.order_by:
        sql += " ORDER BY " + ", ".join(
            f"{q(names[o.role])} {'DESC' if o.descending else 'ASC'} NULLS LAST" for o in plan.order_by
        )
    if plan.limit:
        sql += f" LIMIT {plan.limit}"

    before_lbl = _period_label(plan.before.start, plan.before.end)
    after_lbl = _period_label(plan.after.start, plan.after.end)
    checks.append(
        {
            "name": "comparison_plan",
            "status": "passed",
            "detail": (
                f"同指标两期完整对比（before={before_lbl}, after={after_lbl}）；"
                "缺失组按 0 处理，基期 0 增长率为 NULL，排序与 Top N 在完整候选集执行。"
            ),
        }
    )
    if time_resolution:
        checks.append(
            {
                "name": "deterministic_time_preset",
                "status": "passed",
                "detail": (
                    f"由脚本按数仓水位线 {time_resolution.get('watermark_date')} 确定性解析 "
                    f"preset={time_resolution.get('preset')}：before={before_lbl}，after={after_lbl}"
                ),
            }
        )
    meta = {
        "before": periods[0],
        "after": periods[1],
        "comparison": plan.model_dump(mode="json"),
        **({"time_resolution": time_resolution} if time_resolution else {}),
    }
    return sql, output, meta, checks
