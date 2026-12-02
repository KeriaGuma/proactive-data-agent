"""Tests for PII-safe tenant-scoped schema value profiling cache and 0-token post-execution sanity checks."""
from __future__ import annotations

from pathlib import Path

from chatbi.contracts import State, Table, TenantScope
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.sanity import audit_execution_result
from chatbi.guardrails.semantics import Catalog
from chatbi.observability import METRICS
from chatbi.orchestration.tools import Tools


def test_pii_safe_and_rls_isolated_schema_profiling(sample_warehouse: Path):
    cat = Catalog()

    # 1. Global analyst sees multiple states and order_status enums, but never IDs/zip/messages
    db_global = Database(
        str(sample_warehouse),
        tenant_scope=TenantScope(principal="hq_analyst"),
        rls_policies=cat.rls_policies,
        restricted_columns=cat.restricted_columns,
    )
    prof_global = db_global.profile_schema()
    assert "orders" in prof_global and "order_status" in prof_global["orders"]
    assert "delivered" in prof_global["orders"]["order_status"]
    assert "customers" in prof_global and len(prof_global["customers"]["customer_state"]) >= 2
    for tbl, cols in prof_global.items():
        for col in cols:
            assert not col.lower().endswith("_id")
            assert "zip" not in col.lower()
            assert "message" not in col.lower()

    # 2. Regional manager (SP only) must ONLY see SP in customer_state and zero restricted PII columns
    sp_scope = TenantScope(principal="sp_manager", department="east_sp", dimension="buyer_state", allowed_values=["SP"])
    db_sp = Database(
        str(sample_warehouse),
        tenant_scope=sp_scope,
        rls_policies=cat.rls_policies,
        restricted_columns=cat.restricted_columns,
    )
    prof_sp = db_sp.profile_schema()
    assert prof_sp["customers"]["customer_state"] == ["SP"]
    # Restricted PII column customer_city must be skipped for non-global scope
    assert "customer_city" not in prof_sp.get("customers", {})


def test_post_execution_sanity_checks_and_tool_integration(tmp_path: Path, sample_warehouse: Path):
    METRICS.reset()

    # 1. Empty result with string equality filter
    w_empty = audit_execution_result(
        "SELECT order_id FROM orders WHERE order_status = 'DELIVERED'",
        Table(columns=["order_id"], rows=[]),
    )
    assert any(w["kind"] == "empty_with_string_filter" for w in w_empty)

    # 2. All-NULL single-row aggregation
    w_null = audit_execution_result(
        "SELECT SUM(price) AS total_price FROM order_items WHERE 1=0",
        Table(columns=["total_price"], rows=[[None]]),
    )
    assert any(w["kind"] == "all_null_aggregation" for w in w_null)

    # 3. Out-of-bounds ratio column triggers warning, while growth_rate is exempt
    w_ratio = audit_execution_result(
        "SELECT 1.45 AS on_time_rate, 1.45 AS gmv_growth_rate",
        Table(columns=["on_time_rate", "gmv_growth_rate"], rows=[[1.45, 1.45]]),
    )
    kinds = [w["kind"] for w in w_ratio]
    assert kinds == ["ratio_out_of_bounds"]
    assert "on_time_rate" in w_ratio[0]["detail"]

    # 4. End-to-end via Tools.execute_sql: wrong-case enum yields sanity_warnings + Prometheus metric
    store = Store(tmp_path / "sanity.sqlite")
    cat = Catalog()
    db = Database(str(sample_warehouse))
    tools = Tools(db, cat, store)
    st = State(session_id="s_sanity", question="查已送达订单")
    obs = tools.call(
        st,
        "execute_sql",
        {"sql": "SELECT order_id FROM orders WHERE order_status = 'DELIVERED' LIMIT 5"},
    )
    assert obs["row_count"] == 0
    assert "sanity_warnings" in obs
    assert obs["sanity_warnings"][0]["kind"] == "empty_with_string_filter"
    assert "chatbi_sanity_warnings_total" in METRICS.render_prometheus()


def test_sanity_rejection_gate_modes_confirmation_and_wrapup_exemption(tmp_path: Path, sample_warehouse: Path):
    """Verify Sanity Rejection Gate integrates with observe/strict modes, second-attempt confirmation, and final-step wrap-up."""
    import pytest

    cat = Catalog()
    db = Database(str(sample_warehouse))
    bad_sql = "SELECT order_id FROM orders WHERE order_status = 'DELIVERED' LIMIT 5"

    # 1. strict mode: first finalize_analysis is hard-rejected; second confirmation succeeds (no deadlock)
    strict_tools = Tools(db, cat, Store(tmp_path / "strict.sqlite"), guardrail_mode="strict")
    st1 = State(session_id="s_gate_strict", question="查已送达订单")
    obs1 = strict_tools.call(st1, "execute_sql", {"sql": bad_sql})
    with pytest.raises(ValueError, match="sanity_gate"):
        strict_tools.call(st1, "finalize_analysis", {"artifact": obs1["artifact"]})
    # Second confirmation on same artifact is allowed
    strict_tools.call(st1, "finalize_analysis", {"artifact": obs1["artifact"]})
    assert st1.final is not None and st1.final["artifact"] == obs1["artifact"]

    # 2. observe mode: does NOT block finalize_analysis
    obs_tools = Tools(db, cat, Store(tmp_path / "obs.sqlite"), guardrail_mode="observe")
    st2 = State(session_id="s_gate_obs", question="查已送达订单")
    obs2 = obs_tools.call(st2, "execute_sql", {"sql": bad_sql})
    obs_tools.call(st2, "finalize_analysis", {"artifact": obs2["artifact"]})
    assert st2.final is not None and st2.final["artifact"] == obs2["artifact"]

    # 3. Final-step wrap-up exemption: does not block when final_step_wrapup=True (compatible with Tool Masking)
    st3 = State(session_id="s_gate_wrapup", question="查已送达订单")
    obs3 = strict_tools.call(st3, "execute_sql", {"sql": bad_sql})
    st3.workflow_data["final_step_wrapup"] = True
    strict_tools.call(st3, "finalize_analysis", {"artifact": obs3["artifact"]})
    assert st3.final is not None and st3.final["artifact"] == obs3["artifact"]
