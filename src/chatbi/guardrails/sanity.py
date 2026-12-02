"""Zero-token Post-Execution Result Sanity Check (empty string-filter, all-NULL agg, ratio bounds)."""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

import sqlglot
from sqlglot import exp

from chatbi.contracts import Table

_RATIO_COL_RE = re.compile(r"(?:^|_)(rate|ratio|share|proportion)(?:$|_)|(占比|比率|比例|送达率|取消率|复购率|好评率|延迟率)", re.I)
_GROWTH_EXEMPT_RE = re.compile(r"(growth|change|delta|diff|yoy|mom|wow|增长|变化|环比|同比|涨幅|降幅)", re.I)


def _has_string_equality_filter(sql: str, dialect: str = "duckdb") -> bool:
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return False
    for where in tree.find_all(exp.Where):
        for eq in where.find_all(exp.EQ):
            if any(isinstance(side, exp.Literal) and side.is_string for side in (eq.this, eq.expression)):
                return True
        for in_expr in where.find_all(exp.In):
            if any(isinstance(v, exp.Literal) and v.is_string for v in (in_expr.expressions or [])):
                return True
    return False


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, Decimal)):
        f = float(val)
        return f if f == f else None
    return None


def audit_execution_result(sql: str, table: Table, dialect: str = "duckdb") -> list[dict[str, str]]:
    """Run deterministic 0-token sanity checks on query output to catch silent semantic errors early."""
    warnings: list[dict[str, str]] = []

    # 1. Empty result with string equality filter -> likely enum/case/language mismatch
    if len(table.rows) == 0 and _has_string_equality_filter(sql, dialect):
        warnings.append(
            {
                "kind": "empty_with_string_filter",
                "detail": (
                    "查询返回 0 行且 WHERE 中包含字符串等值过滤，疑似枚举值拼写、大小写或语言不匹配；"
                    "请对照 value_profiles 枚举样例核实筛选值，或使用 LOWER() 匹配。"
                ),
            }
        )

    # 2. Single-row all-NULL aggregation -> empty input set under SUM/AVG
    if len(table.rows) == 1 and table.rows[0] and all(v is None for v in table.rows[0]):
        warnings.append(
            {
                "kind": "all_null_aggregation",
                "detail": "聚合结果整行为 NULL，通常因时间窗口无命中数据或 JOIN 条件过严导致空集，请核查筛选边界。",
            }
        )

    # 3. Bounded ratio/share columns outside [0, 1] -> likely 1:N fan-out or missing DISTINCT in denominator
    for col_idx, col_name in enumerate(table.columns):
        if not _RATIO_COL_RE.search(col_name) or _GROWTH_EXEMPT_RE.search(col_name):
            continue
        bad_vals: list[float] = []
        for row in table.rows[:200]:
            if col_idx >= len(row):
                continue
            num = _to_float(row[col_idx])
            if num is not None and (num < -1e-6 or num > 1.0001):
                bad_vals.append(round(num, 4))
                if len(bad_vals) >= 3:
                    break
        if bad_vals:
            warnings.append(
                {
                    "kind": "ratio_out_of_bounds",
                    "detail": (
                        f"比率类列 `{col_name}` 出现超出 [0, 1] 合理区间的数值（样例：{bad_vals}），"
                        "请检查分母是否漏加 DISTINCT、是否发生 1:N 连接放大或是否误乘了 100。"
                    ),
                }
            )

    return warnings
