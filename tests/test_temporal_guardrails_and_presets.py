"""Tests for Meituan-aligned deterministic time presets, ComparisonPlan guards, and cross-year SQL AST checks."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pytest
from pydantic import ValidationError

from chatbi.contracts import ComparisonPlan, Period, State
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog, CustomerSpec
from chatbi.guardrails.sql_ast import inspect_sql_semantics
from chatbi.orchestration.runtime import Runtime
from chatbi.orchestration.skills import SkillRunParams, execute_skill, extract_skill_from_session
from chatbi.orchestration.tools import Tools
from chatbi.proactive.watermark import resolve_comparison_preset


def _base_columns():
    return [
        {"name": "buyer_state", "role": "buyer_state"},
        {"name": "before", "role": "before"},
        {"name": "after", "role": "after"},
        {"name": "delta", "role": "delta"},
        {"name": "growth", "role": "growth"},
    ]


def test_comparison_plan_blocks_reversed_overlapping_and_unequal_yoy_windows():
    # 1. Reversed: this year (2018) placed in before, last year (2017) in after -> rejected!
    with pytest.raises(ValidationError, match="请勿将今年与去年填反"):
        ComparisonPlan(
            metric="gmv",
            before=Period(start="2018-01-01", end="2018-09-01"),
            after=Period(start="2017-01-01", end="2017-09-01"),
            dimensions=["buyer_state"],
            columns=_base_columns(),
            evidence="今年比去年",
        )

    # 2. Overlapping periods -> rejected!
    with pytest.raises(ValidationError, match="时间先后排列且不重叠"):
        ComparisonPlan(
            metric="gmv",
            before=Period(start="2017-01-01", end="2018-03-01"),
            after=Period(start="2018-01-01", end="2018-09-01"),
            dimensions=["buyer_state"],
            columns=_base_columns(),
            evidence="同比",
        )

    # 3. Unequal span (2017 full year 365d vs 2018 YTD 243d) -> rejected by default!
    with pytest.raises(ValidationError, match="两期跨度不等长"):
        ComparisonPlan(
            metric="gmv",
            before=Period(start="2017-01-01", end="2018-01-01"),
            after=Period(start="2018-01-01", end="2018-09-01"),
            dimensions=["buyer_state"],
            columns=_base_columns(),
            evidence="今年对比去年",
        )

    # 4. Mutually exclusive time_preset vs manual before/after -> rejected!
    with pytest.raises(ValidationError, match="不可同时传入"):
        ComparisonPlan(
            metric="gmv",
            time_preset="yoy_ytd",
            before=Period(start="2017-01-01", end="2017-09-01"),
            after=Period(start="2018-01-01", end="2018-09-01"),
            dimensions=["buyer_state"],
            columns=_base_columns(),
            evidence="今年对比去年",
        )

    # 5. Valid equal-ish calendar months (Jan 31d vs Feb 28d -> diff=3d) -> allowed!
    ok_mom = ComparisonPlan(
        metric="gmv",
        before=Period(start="2018-01-01", end="2018-02-01"),
        after=Period(start="2018-02-01", end="2018-03-01"),
        dimensions=["buyer_state"],
        columns=_base_columns(),
        evidence="2月环比1月",
    )
    assert ok_mom.before is not None and ok_mom.after is not None

    # 6. Explicit opt-in allow_unequal_span=True -> allowed!
    ok_opt = ComparisonPlan(
        metric="gmv",
        before=Period(start="2017-01-01", end="2018-01-01"),
        after=Period(start="2018-01-01", end="2018-09-01"),
        allow_unequal_span=True,
        dimensions=["buyer_state"],
        columns=_base_columns(),
        evidence="今年对比去年全年",
    )
    assert ok_opt.allow_unequal_span is True


def test_deterministic_yoy_ytd_preset_executes_and_replays_as_skill(sample_warehouse: str, tmp_path: Path):
    # Add a 2017 order inside the same YTD window (up to July 18) and one AFTER July 18 (must be excluded by YTD!)
    with duckdb.connect(sample_warehouse) as c:
        c.execute(
            """
            INSERT INTO orders VALUES
                ('o_2017_in',  'c1', 'delivered', '2017-06-10 10:00:00', '2017-06-10 10:05:00', '2017-06-11 10:00:00', '2017-06-15 10:00:00', '2017-06-20 00:00:00'),
                ('o_2017_out', 'c1', 'delivered', '2017-10-10 10:00:00', '2017-10-10 10:05:00', '2017-10-11 10:00:00', '2017-10-15 10:00:00', '2017-10-20 00:00:00');
            INSERT INTO order_items VALUES
                ('o_2017_in',  1, 'p_beauty', 's_sp', '2017-06-12 00:00:00', 100.00, 10.00),
                ('o_2017_out', 1, 'p_beauty', 's_sp', '2017-10-12 00:00:00', 500.00, 50.00);
            """
        )

    db = Database(sample_warehouse)
    cat = Catalog()
    before, after, meta = resolve_comparison_preset(db, cat, "yoy_ytd")
    # Latest valid order in sample_warehouse is 2018-07-18 -> exclusive end 2018-07-19, aligned 2017 YTD 2017-01-01~2017-07-19
    assert meta["watermark_date"] == "2018-07-18"
    assert before == Period(start="2017-01-01", end="2017-07-19")
    assert after == Period(start="2018-01-01", end="2018-07-19")
    assert meta["before_calendar"]["days"] == meta["after_calendar"]["days"]
    assert meta["after_calendar"]["end_weekday"] == "周三"

    store = Store(tmp_path / "state.sqlite")
    tools = Tools(db, cat, store, policy="cached_planned", enable_cache=False)
    state = State(session_id="sess_yoy", question="今年比去年同期各州GMV增长情况")

    obs = tools.call(
        state,
        "execute_comparison",
        {
            "comparison": {
                "metric": "gmv",
                "time_preset": "yoy_ytd",
                "dimensions": ["buyer_state"],
                "columns": _base_columns(),
                "order_by": [{"role": "delta", "descending": True}],
                "evidence": "今年比去年同期各州GMV增长情况",
            }
        },
    )
    assert obs["time_resolution"]["preset"] == "yoy_ytd"
    assert any(c["name"] == "deterministic_time_preset" and c["status"] == "passed" for c in obs["checks"])

    # Verify SP before = 110.00 (o_2017_out=550 in Oct 2017 is strictly excluded!), after = 165 + 330 = 495.00
    sp_row = next(r for r in obs["preview"] if r[0] == "SP")
    assert float(sp_row[1]) == pytest.approx(110.0)
    assert float(sp_row[2]) == pytest.approx(495.0)
    assert float(sp_row[3]) == pytest.approx(385.0)

    # Finalize and distill into a zero-LLM rolling Skill that preserves time_preset="yoy_ytd"
    tools.call(state, "finalize_analysis", {"artifact": obs["artifact"]})
    store.save(state)

    skill = extract_skill_from_session(store, state.session_id, name="年度YTD同比复盘")
    assert skill["kind"] == "comparison_plan"
    assert skill["blueprint"]["comparison"]["time_preset"] == "yoy_ytd"
    assert skill["blueprint"]["comparison"]["before"] is None

    replayed = execute_skill(skill, SkillRunParams(), tools, store)
    assert replayed["llm_calls"] == 0
    replayed_sp = next(r for r in replayed["result"]["preview"] if r[0] == "SP")
    assert float(replayed_sp[1]) == pytest.approx(110.0)
    assert float(replayed_sp[2]) == pytest.approx(495.0)


def test_sql_ast_blocks_volatile_clock_cross_year_month_and_between_tail():
    cat = Catalog()

    # 1. Volatile system clock functions -> hard fail
    sql_clock = """
        SELECT COUNT(*) FROM orders
        WHERE order_purchase_timestamp >= CURRENT_DATE - INTERVAL '30 days'
    """
    res_clk = inspect_sql_semantics(sql_clock, "最近30天订单", [], catalog=cat)
    assert any(c["name"] == "volatile_clock_function" and c["status"] == "failed" and c["severity"] == "hard" for c in res_clk)

    sql_now = "SELECT COUNT(*) FROM orders WHERE order_purchase_timestamp >= NOW()"
    res_now = inspect_sql_semantics(sql_now, "最新订单", [], catalog=cat)
    assert any(c["name"] == "volatile_clock_function" and c["status"] == "failed" for c in res_now)

    # 2. Cross-year grouping by bare MONTH() / '%m' without year filter -> hard fail
    sql_cross_month = """
        SELECT EXTRACT(MONTH FROM order_purchase_timestamp) AS m, COUNT(*)
        FROM orders
        WHERE order_purchase_timestamp >= '2017-01-01' AND order_purchase_timestamp < '2018-09-01'
        GROUP BY 1
    """
    res_cm = inspect_sql_semantics(sql_cross_month, "各月订单量", [], catalog=cat)
    assert any(c["name"] == "cross_year_month_collision" and c["status"] == "failed" and c["severity"] == "hard" for c in res_cm)

    sql_cross_strftime = """
        SELECT strftime(order_purchase_timestamp, '%m') AS m, COUNT(*)
        FROM orders
        GROUP BY m
    """
    res_cs = inspect_sql_semantics(sql_cross_strftime, "各月订单量", [], catalog=cat)
    assert any(c["name"] == "cross_year_month_collision" and c["status"] == "failed" for c in res_cs)

    # 2b. Safe: single calendar year filter with bare MONTH() -> passes!
    sql_single_year = """
        SELECT EXTRACT(MONTH FROM order_purchase_timestamp) AS m, COUNT(*)
        FROM orders
        WHERE order_purchase_timestamp >= '2018-01-01' AND order_purchase_timestamp < '2019-01-01'
        GROUP BY 1
    """
    res_sy = inspect_sql_semantics(sql_single_year, "2018年各月订单量", [], catalog=cat)
    assert not any(c["name"] == "cross_year_month_collision" for c in res_sy)

    # 2c. Safe: grouping by YYYY-MM or (YEAR, MONTH) across years -> passes!
    sql_ym = """
        SELECT strftime(order_purchase_timestamp, '%Y-%m') AS ym, COUNT(*)
        FROM orders
        WHERE order_purchase_timestamp >= '2017-01-01' AND order_purchase_timestamp < '2018-09-01'
        GROUP BY 1
    """
    res_ym = inspect_sql_semantics(sql_ym, "各月订单量", [], catalog=cat)
    assert not any(c["name"] == "cross_year_month_collision" for c in res_ym)

    sql_y_and_m = """
        SELECT EXTRACT(YEAR FROM order_purchase_timestamp) AS y,
               EXTRACT(MONTH FROM order_purchase_timestamp) AS m,
               COUNT(*)
        FROM orders
        GROUP BY 1, 2
    """
    res_y_and_m = inspect_sql_semantics(sql_y_and_m, "各年各月订单量", [], catalog=cat)
    assert not any(c["name"] == "cross_year_month_collision" for c in res_y_and_m)

    # 3. BETWEEN with date-only literals on timestamp column -> soft fail; CAST(... AS DATE) -> passes!
    sql_between = """
        SELECT COUNT(*) FROM orders
        WHERE order_purchase_timestamp BETWEEN '2018-01-01' AND '2018-08-31'
    """
    res_bt = inspect_sql_semantics(sql_between, "2018年订单", [], catalog=cat)
    assert any(c["name"] == "date_between_tail_truncation" and c["status"] == "failed" and c["severity"] == "soft" for c in res_bt)

    sql_between_date = """
        SELECT COUNT(*) FROM orders
        WHERE CAST(order_purchase_timestamp AS DATE) BETWEEN '2018-01-01' AND '2018-08-31'
    """
    res_btd = inspect_sql_semantics(sql_between_date, "2018年订单", [], catalog=cat)
    assert not any(c["name"] == "date_between_tail_truncation" for c in res_btd)


def test_runtime_system_prompt_uses_dynamic_catalog_cutoff(sample_warehouse: str, tmp_path: Path):
    db = Database(sample_warehouse)
    cat = Catalog()
    cat.spec = CustomerSpec(
        id="custom_demo",
        name="Custom Rolling Warehouse",
        currency="CNY",
        start=date(2024, 1, 1),
        end=date(2026, 4, 1),
    )
    store = Store(tmp_path / "state.sqlite")
    tools = Tools(db, cat, store, enable_cache=False)
    rt = Runtime(model=None, tools=tools, store=store)  # type: ignore[arg-type]
    prompt = rt.system_prompt()
    assert "2026-03-31" in prompt
    assert "2018-08-31" not in prompt
