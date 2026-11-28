"""Declarative sqlglot AST Guardrail & OutputContract truncation safety tests."""
from __future__ import annotations

import inspect

import pytest

from chatbi.contracts import OutputColumn, OutputOrder, OutputPlan, Plan, Table
from chatbi.guardrails import sql_ast
from chatbi.guardrails.output import deliver, query_scope
from chatbi.guardrails.semantics import Catalog
from chatbi.guardrails.sql_ast import inspect_sql_semantics


def test_sql_ast_has_no_benchmark_specific_hardcoding():
    src = inspect.getsource(sql_ast)
    assert "shipping_limit_date" not in src
    assert "OL052" not in src


def test_chasm_trap_fanout_rejected_on_flat_and_unaggregated_cte():
    cat = Catalog()
    schema = []

    # 1. Direct flat join of two 1:N facts (order_items + order_payments) with SUM -> rejected!
    bad_flat = """
        SELECT SUM(i.price), SUM(p.payment_value)
        FROM orders o
        JOIN order_items i ON i.order_id = o.order_id
        JOIN order_payments p ON p.order_id = o.order_id
        WHERE o.order_status NOT IN ('canceled', 'unavailable')
    """
    res1 = inspect_sql_semantics(bad_flat, "统计有效订单商品额与支付额", schema, catalog=cat)
    assert any(c["name"] == "join_fanout" and c["status"] == "failed" for c in res1)

    # 2. Wrapping unaggregated 1:N fact in CTE then joining another 1:N fact -> ALSO caught!
    bad_cte = """
        WITH raw_items AS (
            SELECT order_id, price FROM order_items
        )
        SELECT SUM(ri.price + p.payment_value)
        FROM raw_items ri
        JOIN order_payments p ON p.order_id = ri.order_id
    """
    res2 = inspect_sql_semantics(bad_cte, "统计总额", schema, catalog=cat)
    assert any(c["name"] == "join_fanout" and c["status"] == "failed" for c in res2)

    # 2b. Plain SELECT DISTINCT * on a 1:N table does NOT deduplicate to order_id grain -> still caught!
    bad_distinct_cte = """
        WITH distinct_items AS (
            SELECT DISTINCT order_id, order_item_id, price FROM order_items
        )
        SELECT SUM(di.price + p.payment_value)
        FROM distinct_items di
        JOIN order_payments p ON p.order_id = di.order_id
    """
    res2b = inspect_sql_semantics(bad_distinct_cte, "统计总额", schema, catalog=cat)
    assert any(c["name"] == "join_fanout" and c["status"] == "failed" for c in res2b)

    # 2c. DISTINCT ON (order_id) genuinely deduplicates to 1 row per order_id -> passes!
    good_distinct_on = """
        WITH latest_review AS (
            SELECT DISTINCT ON (order_id) order_id, review_score
            FROM order_reviews
            ORDER BY order_id, review_creation_date DESC
        ),
        item_agg AS (
            SELECT order_id, SUM(price) AS item_total FROM order_items GROUP BY order_id
        )
        SELECT AVG(lr.review_score), SUM(ia.item_total)
        FROM orders o
        JOIN latest_review lr ON lr.order_id = o.order_id
        JOIN item_agg ia ON ia.order_id = o.order_id
        WHERE o.order_status NOT IN ('canceled', 'unavailable')
    """
    res2c = inspect_sql_semantics(good_distinct_on, "统计有效订单评分与商品额", schema, catalog=cat)
    assert any(c["name"] == "join_fanout" and c["status"] == "passed" for c in res2c)

    # 3. Pre-aggregating both 1:N facts to order_id grain in CTEs -> safely passes!
    good_cte = """
        WITH item_agg AS (
            SELECT order_id, SUM(price) AS item_total FROM order_items GROUP BY order_id
        ),
        pay_agg AS (
            SELECT order_id, SUM(payment_value) AS pay_total FROM order_payments GROUP BY order_id
        )
        SELECT SUM(ia.item_total), SUM(pa.pay_total)
        FROM orders o
        JOIN item_agg ia ON ia.order_id = o.order_id
        JOIN pay_agg pa ON pa.order_id = o.order_id
        WHERE o.order_status NOT IN ('canceled', 'unavailable')
    """
    res3 = inspect_sql_semantics(good_cte, "统计有效订单商品额与支付额", schema, catalog=cat)
    assert any(c["name"] == "join_fanout" and c["status"] == "passed" for c in res3)
    assert any(c["name"] == "mandatory_entity_filter" and c["status"] == "passed" for c in res3)


def test_mandatory_valid_order_filter_and_time_column_checked_across_ctes():
    cat = Catalog()
    missing_status_cte = """
        WITH monthly AS (
            SELECT strftime(o.order_purchase_timestamp, '%Y-%m') AS m, SUM(i.price) AS amt
            FROM orders o JOIN order_items i ON i.order_id = o.order_id
            GROUP BY 1
        )
        SELECT * FROM monthly
    """
    res = inspect_sql_semantics(missing_status_cte, "按月统计有效订单的商品金额", [], catalog=cat)
    assert any(c["name"] == "mandatory_entity_filter" and c["status"] == "failed" for c in res)

    wrong_time_sql = """
        SELECT SUM(i.price + i.freight_value) AS gmv
        FROM orders o JOIN order_items i ON i.order_id = o.order_id
        WHERE o.order_status NOT IN ('canceled', 'unavailable')
          AND o.order_delivered_customer_date >= '2018-07-01'
          AND o.order_delivered_customer_date < '2018-08-01'
    """
    contract = Plan(metric="gmv", start="2018-07-01", end="2018-08-01")
    res_time = inspect_sql_semantics(wrong_time_sql, "7月GMV", [], contract=contract, catalog=cat)
    assert any(c["name"] == "contract_time_column" and c["status"] == "failed" for c in res_time)


def test_output_contract_rejects_resorting_limit_truncated_table():
    cat = Catalog()
    cut_sql = "SELECT customer_state, gmv FROM t ORDER BY customer_state ASC LIMIT 2"
    item = {
        "id": "q1",
        "table": Table(columns=["customer_state", "gmv"], rows=[["AC", 10], ["AL", 20]]),
        "row_scope": query_scope(cut_sql, "duckdb"),
    }
    plan = OutputPlan(
        columns=[OutputColumn(name="customer_state"), OutputColumn(name="gmv")],
        order_by=[OutputOrder(column="gmv", descending=True)],
        limit=2,
        evidence="返回 customer_state, gmv 按 gmv 降序 前 2 名",
    )
    with pytest.raises(ValueError, match="禁止在不完整候选集上二次重排"):
        deliver(plan, item, cat.metrics, cat.dimension_ids)
