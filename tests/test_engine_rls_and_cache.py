"""Engine tests: SQLite WAL mode, zero-copy AST Row-Level Security, and deterministic ExecutionCache."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from chatbi.contracts import Plan, State, TenantScope
from chatbi.engine.database import Database, SQLRejected, enforce_detail_limit
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog
from chatbi.orchestration.tools import Tools


def test_sqlite_store_enables_wal_mode(tmp_path: Path):
    store = Store(tmp_path / "state.sqlite")
    assert store.journal_mode() == "wal"


def test_ast_rls_isolates_tenants_on_single_shared_duckdb(sample_warehouse: str):
    cat = Catalog()
    sql, _ = cat.compile(Plan(metric="item_sales", start="2018-06-01", end="2018-08-01"))

    hq_db = Database(sample_warehouse, tenant_scope=TenantScope(), rls_policies=cat.rls_policies)
    sp_rj_db = Database(
        sample_warehouse,
        tenant_scope=TenantScope(principal="se", department="se", dimension="buyer_state", allowed_values=["SP", "RJ"]),
        rls_policies=cat.rls_policies,
    )
    sp_only_db = Database(
        sample_warehouse,
        tenant_scope=TenantScope(principal="sp", department="sp", dimension="buyer_state", allowed_values=["SP"]),
        rls_policies=cat.rls_policies,
    )

    # Allvalid orders item_sales: SP(150+300=450) + RJ(200) + MG(80) = 730 (canceled 999 excluded!)
    assert Decimal(str(hq_db.execute(sql).rows[0][0])) == Decimal("730.00")
    # SP + RJ: 450 + 200 = 650
    assert Decimal(str(sp_rj_db.execute(sql).rows[0][0])) == Decimal("650.00")
    # SP only: 450
    assert Decimal(str(sp_only_db.execute(sql).rows[0][0])) == Decimal("450.00")

    # Empty allowed_values must fail closed
    empty_db = Database(
        sample_warehouse,
        tenant_scope=TenantScope(principal="none", department="none", dimension="buyer_state", allowed_values=[]),
        rls_policies=cat.rls_policies,
    )
    with pytest.raises(SQLRejected):
        empty_db.execute(sql)


def test_deterministic_execution_cache_hits_and_invalidates_on_snapshot_change(sample_warehouse: str, tmp_path: Path):
    cat = Catalog()
    store = Store(tmp_path / "state.sqlite")
    db = Database(sample_warehouse, rls_policies=cat.rls_policies)
    tools = Tools(db, cat, store)
    state = State(session_id="s1", question="2018年6月至7月商品金额")

    obs1 = tools.call(state, "execute_sql", {"plan": {"metric": "item_sales", "start": "2018-06-01", "end": "2018-08-01"}})
    assert obs1["cache_hit"] is False
    assert state.cache_hits == 0

    # Identical plan hits ExecutionCache without touching DuckDB again
    obs2 = tools.call(state, "execute_sql", {"plan": {"metric": "item_sales", "start": "2018-06-01", "end": "2018-08-01"}})
    assert obs2["cache_hit"] is True
    assert state.cache_hits == 1
    assert obs2["preview"] == obs1["preview"]

    # Different tenant RLS scope must NOT collide with global cache key
    sp_db = db.with_scope(TenantScope(principal="sp", department="sp", dimension="buyer_state", allowed_values=["SP"]))
    sp_tools = Tools(sp_db, cat, store)
    obs_sp = sp_tools.call(state, "execute_sql", {"plan": {"metric": "item_sales", "start": "2018-06-01", "end": "2018-08-01"}})
    assert obs_sp["cache_hit"] is False
    assert Decimal(str(obs_sp["preview"][0][0])) == Decimal("450.00")

    # Mutating warehouse snapshot invalidates cache key automatically
    with duckdb.connect(sample_warehouse) as conn:
        conn.execute(
            "INSERT INTO order_items VALUES ('o3', 2, 'p_tech', 's_sp', '2018-07-13 00:00:00', 25.00, 0.00)"
        )
    obs3 = tools.call(state, "execute_sql", {"plan": {"metric": "item_sales", "start": "2018-06-01", "end": "2018-08-01"}})
    assert obs3["cache_hit"] is False
    assert Decimal(str(obs3["preview"][0][0])) == Decimal("755.00")


def test_column_rbac_and_detail_limit_guardrails(sample_warehouse: str):
    cat = Catalog()
    # Non-aggregated detail query automatically gets LIMIT injected; aggregate query stays untouched
    bounded = enforce_detail_limit("SELECT order_id, order_status FROM orders", detail_limit=2)
    assert "LIMIT 2" in bounded.upper()
    agg_sql = enforce_detail_limit("SELECT COUNT(*) FROM orders", detail_limit=2)
    assert "LIMIT" not in agg_sql.upper()

    # Restricted tenant is blocked from reading restricted PII columns or SELECT * on protected tables
    sp_db = Database(
        sample_warehouse,
        tenant_scope=TenantScope(principal="sp", department="sp", dimension="buyer_state", allowed_values=["SP"]),
        rls_policies=cat.rls_policies,
        restricted_columns=cat.restricted_columns,
        detail_limit=2,
    )
    with pytest.raises(SQLRejected, match="column_rbac"):
        sp_db.execute("SELECT customer_id, customer_zip_code_prefix FROM customers")
    with pytest.raises(SQLRejected, match="column_rbac"):
        sp_db.execute("SELECT * FROM customers")

    # Allowed non-sensitive detail query succeeds and obeys detail_limit=2
    tbl = sp_db.execute("SELECT order_id, order_status FROM orders")
    assert len(tbl.rows) <= 2

    # HQ unrestricted principal can still read full columns
    hq_db = Database(sample_warehouse, tenant_scope=TenantScope(), restricted_columns=cat.restricted_columns)
    assert len(hq_db.execute("SELECT customer_zip_code_prefix FROM customers").rows) == 4


def test_adversarial_rls_and_column_rbac_bypass_attempts_blocked(sample_warehouse: str):
    """Red-team regression tests against CTE shadowing, DuckDB whole-row struct projection, and COLUMNS()."""
    cat = Catalog()
    sp_db = Database(
        sample_warehouse,
        tenant_scope=TenantScope(principal="sp", department="sp", dimension="buyer_state", allowed_values=["SP"]),
        rls_policies=cat.rls_policies,
        restricted_columns=cat.restricted_columns,
    )

    # 1. CTE shadowing base protected table (`WITH orders AS (SELECT * FROM orders) ...`) must be rejected!
    with pytest.raises(SQLRejected):
        sp_db.execute("WITH orders AS (SELECT order_id FROM orders) SELECT count(*) FROM orders")

    # 2. Reserved `__rls_` CTE prefix injection must be rejected!
    with pytest.raises(SQLRejected):
        sp_db.execute("WITH __rls_orders AS (SELECT 'x' AS order_id) SELECT count(*) FROM orders")

    # 3. DuckDB whole-row struct projection (`SELECT c FROM customers c` / `SELECT customers FROM customers`)
    with pytest.raises(SQLRejected, match="column_rbac"):
        sp_db.execute("SELECT c FROM customers c LIMIT 1")
    with pytest.raises(SQLRejected, match="column_rbac"):
        sp_db.execute("SELECT CAST(c AS VARCHAR) FROM customers c LIMIT 1")
    with pytest.raises(SQLRejected, match="column_rbac"):
        sp_db.execute("SELECT customers FROM customers LIMIT 1")

    # 4. DuckDB dynamic COLUMNS('.*') wildcard expression
    with pytest.raises(SQLRejected, match="column_rbac"):
        sp_db.execute("SELECT COLUMNS('.*') FROM customers LIMIT 1")

    # 5. DuckDB `TABLE customers` / `FROM customers` shorthand
    with pytest.raises(SQLRejected, match="column_rbac"):
        sp_db.execute("TABLE customers")
