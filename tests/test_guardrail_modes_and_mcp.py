"""Unit tests for A1 (AST line/scope diagnostics & repair metric), A2 (observe/standard/strict modes), and A3 (MCP validate_sql firewall)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from chatbi.contracts import Plan, State, TenantScope
from chatbi.engine.database import Database, SQLRejected
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog
from chatbi.guardrails.sql_ast import inspect_sql_semantics
from chatbi.mcp_server import build_mcp_server_for_scope
from chatbi.observability import METRICS
from chatbi.orchestration.tools import Tools


def _make_tools(
    sample_warehouse: str,
    tmp_path: Path,
    *,
    guardrail_mode: str = "strict",
    scope: TenantScope | None = None,
) -> Tools:
    cat = Catalog()
    store = Store(tmp_path / f"state_{guardrail_mode}.sqlite")
    db = Database(
        sample_warehouse,
        tenant_scope=scope or TenantScope(),
        rls_policies=cat.rls_policies,
        restricted_columns=cat.restricted_columns,
    )
    return Tools(db, cat, store, guardrail_mode=guardrail_mode)


def test_a1_ast_location_and_suggested_fix_for_chasm_trap_and_status(sample_warehouse: str):
    cat = Catalog()
    db = Database(sample_warehouse)
    fanout_sql = (
        "WITH raw_join AS (\n"
        "  SELECT o.order_id, oi.price, op.payment_value\n"
        "  FROM orders o\n"
        "  JOIN order_items oi ON o.order_id = oi.order_id\n"
        "  JOIN order_payments op ON o.order_id = op.order_id\n"
        ")\n"
        "SELECT SUM(price) AS total_price FROM raw_join"
    )
    checks = inspect_sql_semantics(fanout_sql, "统计有效订单销售额", db.schema(), None, cat)
    fanout = next(c for c in checks if c["name"] == "join_fanout")
    assert fanout["status"] == "failed"
    assert fanout["severity"] == "hard"
    assert fanout["location"]["scope"] == "raw_join"
    assert fanout["location"]["line"] >= 1
    assert set(fanout["location"]["tables"]) == {"order_items", "order_payments"}
    assert "GROUP BY" in fanout["suggested_fix"]

    status_chk = next(c for c in checks if c["name"] == "mandatory_entity_filter")
    assert status_chk["status"] == "failed"
    assert status_chk["severity"] == "soft"
    assert status_chk["location"]["tables"] == ["orders"]
    assert "NOT IN" in status_chk["suggested_fix"]


def test_a1_contract_time_column_location_and_fix(sample_warehouse: str):
    cat = Catalog()
    db = Database(sample_warehouse)
    bad_time_sql = (
        "SELECT COUNT(*) AS cnt\n"
        "FROM orders\n"
        "WHERE order_status NOT IN ('canceled', 'unavailable')\n"
        "  AND order_delivered_customer_date >= '2018-06-01'"
    )
    contract = Plan(metric="orders", start="2018-06-01", end="2018-08-01")
    checks = inspect_sql_semantics(bad_time_sql, "有效订单数", db.schema(), contract, cat)
    time_chk = next(c for c in checks if c["name"] == "contract_time_column")
    assert time_chk["status"] == "failed"
    assert time_chk["severity"] == "hard"
    assert time_chk["location"]["line"] == 4
    assert "order_purchase_timestamp" in time_chk["suggested_fix"]


def test_a1_self_repair_tracking_after_block(sample_warehouse: str, tmp_path: Path):
    tools = _make_tools(sample_warehouse, tmp_path, guardrail_mode="strict")
    state = State(session_id="sess_repair", question="统计有效订单总金额")

    bad_sql = (
        "SELECT SUM(oi.price) AS total_price\n"
        "FROM orders o\n"
        "JOIN order_items oi ON o.order_id = oi.order_id\n"
        "JOIN order_payments op ON o.order_id = op.order_id\n"
        "WHERE o.order_status NOT IN ('canceled', 'unavailable')"
    )
    with pytest.raises(ValueError, match="建议修复"):
        tools.call(state, "execute_sql", {"sql": bad_sql})

    fixed_sql = (
        "SELECT SUM(oi.price) AS total_price\n"
        "FROM orders o\n"
        "JOIN order_items oi ON o.order_id = oi.order_id\n"
        "WHERE o.order_status NOT IN ('canceled', 'unavailable')"
    )
    obs = tools.call(state, "execute_sql", {"sql": fixed_sql})
    assert obs["guardrail_repaired"] == ["join_fanout"]
    snap = METRICS.snapshot()
    assert any("chatbi_guardrail_repairs_total" in k for k in snap["counters"])


def test_a2_three_tier_modes_and_unbypassable_security_boundary(sample_warehouse: str, tmp_path: Path):
    soft_sql = "SELECT COUNT(*) AS cnt FROM orders"
    hard_sql = (
        "SELECT SUM(oi.price) AS total_price\n"
        "FROM orders o\n"
        "JOIN order_items oi ON o.order_id = oi.order_id\n"
        "JOIN order_payments op ON o.order_id = op.order_id\n"
        "WHERE o.order_status NOT IN ('canceled', 'unavailable')"
    )

    # 1. strict blocks both soft and hard
    strict_tools = _make_tools(sample_warehouse, tmp_path, guardrail_mode="strict")
    with pytest.raises(ValueError, match="mandatory_entity_filter"):
        strict_tools.call(State(session_id="s1", question="统计有效订单数"), "execute_sql", {"sql": soft_sql})
    with pytest.raises(ValueError, match="join_fanout"):
        strict_tools.call(State(session_id="s2", question="统计有效订单金额"), "execute_sql", {"sql": hard_sql})

    # 2. standard allows soft with warning, blocks hard
    std_tools = _make_tools(sample_warehouse, tmp_path, guardrail_mode="standard")
    soft_res = std_tools.call(State(session_id="s3", question="统计有效订单数"), "execute_sql", {"sql": soft_sql})
    assert soft_res["guardrail_mode"] == "standard"
    assert any(w["name"] == "mandatory_entity_filter" for w in soft_res["guardrail_warnings"])
    with pytest.raises(ValueError, match="join_fanout"):
        std_tools.call(State(session_id="s4", question="统计有效订单金额"), "execute_sql", {"sql": hard_sql})

    # 3. observe allows semantic fan-out with warning, but STILL enforces Column RBAC & AST RLS!
    sp_scope = TenantScope(principal="sp_mgr", department="SP", dimension="buyer_state", allowed_values=["SP"])
    obs_tools = _make_tools(sample_warehouse, tmp_path, guardrail_mode="observe", scope=sp_scope)
    obs_res = obs_tools.call(State(session_id="s5", question="统计有效订单金额"), "execute_sql", {"sql": hard_sql})
    assert obs_res["guardrail_mode"] == "observe"
    assert any(w["name"] == "join_fanout" for w in obs_res["guardrail_warnings"])

    # Column RBAC PII column MUST still be rejected in observe mode
    with pytest.raises(SQLRejected):
        obs_tools.call(
            State(session_id="s6", question="查客户邮编"),
            "execute_sql",
            {"sql": "SELECT customer_zip_code_prefix FROM customers LIMIT 5"},
        )

    # AST RLS MUST still isolate regional tenant to SP only in observe mode
    rls_res = obs_tools.call(
        State(session_id="s7", question="按州统计客户"),
        "execute_sql",
        {"sql": "SELECT customer_state, COUNT(*) AS cnt FROM customers GROUP BY customer_state"},
    )
    states_returned = {row[0] for row in rls_res["preview"]}
    assert states_returned == {"SP"}


def test_a3_mcp_validate_sql_firewall_and_no_downgrade(sample_warehouse: str, tmp_path: Path):
    sp_scope = TenantScope(principal="sp_mgr", department="SP", dimension="buyer_state", allowed_values=["SP"])
    server = build_mcp_server_for_scope(
        database_path=sample_warehouse,
        state_db_path=tmp_path / "mcp_state.sqlite",
        tenant_scope=sp_scope,
        guardrail_mode="strict",
    )

    tool_names = {t["name"] for t in server.list_tools()}
    assert "validate_sql" in tool_names

    # 1. Dry-run catches Chasm Trap with line & fix, and refuses client downgrade to observe
    fanout_sql = (
        "SELECT SUM(oi.price) AS total_price\n"
        "FROM orders o\n"
        "JOIN order_items oi ON o.order_id = oi.order_id\n"
        "JOIN order_payments op ON o.order_id = op.order_id"
    )
    resp = server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "validate_sql",
                "arguments": {"sql": fanout_sql, "mode": "observe"},
            },
        }
    )
    body = json.loads(resp["result"]["content"][0]["text"])
    assert body["mode"] == "strict"  # Cannot downgrade server strict policy!
    assert body["allowed"] is False
    assert body["security_passed"] is True
    assert body["rls_rewritten"] is True
    assert body["blocking"][0]["name"] == "join_fanout"
    assert body["blocking"][0]["location"]["line"] >= 1
    assert body["blocking"][0]["suggested_fix"]

    # 2. Dry-run catches PII Column RBAC security violation
    pii_resp = server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "validate_sql",
                "arguments": {"sql": "SELECT customer_zip_code_prefix FROM customers LIMIT 5"},
            },
        }
    )
    pii_body = json.loads(pii_resp["result"]["content"][0]["text"])
    assert pii_body["allowed"] is False
    assert pii_body["security_passed"] is False
    assert "SQLRejected" in pii_body["security_error"]

    # 3. Valid SQL passes dry-run with RLS rewritten preview
    ok_resp = server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "validate_sql",
                "arguments": {
                    "sql": "SELECT COUNT(*) AS cnt FROM orders WHERE order_status NOT IN ('canceled', 'unavailable')",
                    "question": "有效订单数",
                },
            },
        }
    )
    ok_body = json.loads(ok_resp["result"]["content"][0]["text"])
    assert ok_body["allowed"] is True
    assert ok_body["security_passed"] is True
    assert ok_body["rls_rewritten"] is True
    assert "__rls_" in ok_body["effective_sql"]


def test_workbench_ui_guardrail_mode_and_mcp_endpoint(sample_warehouse, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from chatbi.api.app import create_app

    monkeypatch.setenv("CHATBI_GUARDRAIL_MODE", "strict")
    app = create_app(database_path=sample_warehouse, state_db_path=str(tmp_path / "wb_state.sqlite"))
    client = TestClient(app)

    # 1. Workbench HTML includes v0.5 guardrail mode selector, Trace waterfall, Resume & MCP sandbox
    html = client.get("/").text
    assert "guardrailModeSelect" in html
    assert "traceWaterfall" in html
    assert "resumeRunBtn" in html
    assert "mcpValidateBtn" in html

    # 2. Catalog exposes default_guardrail_mode
    cat_resp = client.get("/api/v1/catalog").json()
    assert cat_resp["default_guardrail_mode"] == "strict"

    # 3. MCP validate_sql under strict server floor: cannot downgrade to observe
    chasm_sql = (
        "SELECT SUM(oi.price) FROM orders o "
        "JOIN order_items oi ON o.order_id = oi.order_id "
        "JOIN order_payments op ON o.order_id = op.order_id"
    )
    strict_rpc = client.post(
        "/api/v1/mcp",
        headers={"X-Tenant-Principal": "sp_manager"},
        json={
            "jsonrpc": "2.0",
            "id": "ui-1",
            "method": "tools/call",
            "params": {"name": "validate_sql", "arguments": {"sql": chasm_sql, "mode": "observe"}},
        },
    ).json()
    strict_body = json.loads(strict_rpc["result"]["content"][0]["text"])
    assert strict_body["mode"] == "strict"
    assert strict_body["allowed"] is False
    assert strict_body["rls_rewritten"] is True
    assert strict_body["blocking"][0]["suggested_fix"]

    # 4. Under observe rollout floor: observe warns & allows, while strict tightens & blocks
    monkeypatch.setenv("CHATBI_GUARDRAIL_MODE", "observe")
    observe_rpc = client.post(
        "/api/v1/mcp",
        headers={"X-Tenant-Principal": "sp_manager"},
        json={
            "jsonrpc": "2.0",
            "id": "ui-2",
            "method": "tools/call",
            "params": {"name": "validate_sql", "arguments": {"sql": chasm_sql, "mode": "observe"}},
        },
    ).json()
    observe_body = json.loads(observe_rpc["result"]["content"][0]["text"])
    assert observe_body["mode"] == "observe"
    assert observe_body["allowed"] is True
    assert len(observe_body["warnings"]) >= 1
