"""Phase 2 tests: ModelCapabilityCatalog, Pydantic Discriminated Union, RoutedModel fallback, and MCP Server with AST RLS."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from chatbi.api.app import create_app
from chatbi.model_router import (
    CircuitBreaker,
    ModelCapabilityCatalog,
    RoutedModel,
    build_validated_payload,
)
from chatbi.models import Reply
from chatbi.observability import METRICS


def test_model_catalog_selection_and_discriminated_union():
    cat = ModelCapabilityCatalog()
    fast_list = cat.select(tier="fast", min_context=64000, require_tools=True, prefer_low_cost=True)
    assert len(fast_list) >= 2
    assert fast_list[0].id == "qwen-turbo"

    # Valid deepseek payload disables thinking by default
    ds_payload = build_validated_payload(
        provider="deepseek",
        model="deepseek-chat",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "execute_sql"}}],
        max_tokens=1024,
        tool_choice="required",
    )
    assert ds_payload["thinking"] == {"type": "disabled"}

    # deepseek-reasoner rejects tool_choice='required' locally before network I/O
    with pytest.raises(ValidationError, match="deepseek-reasoner"):
        build_validated_payload(
            provider="deepseek",
            model="deepseek-reasoner",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "execute_sql"}}],
            max_tokens=1024,
            tool_choice="required",
        )

    # max_tokens out of range rejected locally
    with pytest.raises(ValidationError):
        build_validated_payload(
            provider="qwen",
            model="qwen-plus",
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            max_tokens=999999,
        )


def test_routed_model_escalation_and_circuit_breaker_fallback():
    METRICS.reset()

    class StubModel:
        def __init__(self, tag: str, *, fail: bool = False):
            self.tag = tag
            self.fail = fail
            self.calls = 0

        def complete(self, messages, tools, max_tokens, timeout) -> Reply:
            self.calls += 1
            if self.fail:
                raise RuntimeError(f"{self.tag} timeout")
            return Reply(message={"role": "assistant", "content": self.tag}, tokens=10)

    fast = StubModel("fast")
    strong = StubModel("strong")
    router = RoutedModel(fast_model=fast, strong_model=strong, fast_name="fast", strong_name="strong")

    # 1. Standard first step -> fast tier
    r1 = router.complete([{"role": "user", "content": "q"}], [], 256, 5.0)
    assert r1.message["content"] == "fast"
    assert router.routing_log[-1]["escalated"] is False

    # 2. Previous tool error -> escalate to strong tier
    r2 = router.complete(
        [{"role": "user", "content": "q"}, {"role": "tool", "content": json.dumps({"error": "chasm_trap"})}],
        [],
        256,
        5.0,
    )
    assert r2.message["content"] == "strong"
    assert router.routing_log[-1]["escalated"] is True

    # 3. Primary failing triggers circuit breaker and falls back to fallback_0
    failing_fast = StubModel("broken_fast", fail=True)
    backup = StubModel("backup_ok")
    breaker = CircuitBreaker(failure_threshold=1, cooldown_seconds=60.0)
    router_fb = RoutedModel(
        fast_model=failing_fast,
        strong_model=failing_fast,
        fallback_models=[backup],
        fast_name="broken",
        strong_name="broken",
        breaker=breaker,
    )
    r3 = router_fb.complete([{"role": "user", "content": "q"}], [], 256, 5.0)
    assert r3.message["content"] == "backup_ok"
    assert breaker.is_open("broken") is True
    assert "chatbi_model_fallback_total" in METRICS.render_prometheus()


def test_mcp_http_endpoint_and_ast_security_guardrails(tmp_path: Path, sample_warehouse: Path):
    app = create_app(database_path=str(sample_warehouse), state_db_path=str(tmp_path / "mcp.sqlite"))
    client = TestClient(app)

    # 1. initialize & tools/list
    init_resp = client.post("/api/v1/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp.status_code == 200
    assert init_resp.json()["result"]["serverInfo"]["name"] == "chatbi-data-agent"

    tools_resp = client.post("/api/v1/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in tools_resp.json()["result"]["tools"]}
    assert {"query_semantic_metric", "execute_readonly_sql", "search_business_knowledge", "run_proactive_scan"} <= tool_names

    # 2. resources/read
    res_resp = client.post(
        "/api/v1/mcp",
        json={"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "chatbi://semantics/catalog"}},
    )
    assert res_resp.status_code == 200
    cat_json = json.loads(res_resp.json()["result"]["contents"][0]["text"])
    assert len(cat_json["metrics"]) > 0

    # 3. query_semantic_metric works cleanly
    q_resp = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "query_semantic_metric",
                "arguments": {"metric": "gmv", "start": "2018-01-01", "end": "2018-09-01"},
            },
        },
    )
    assert q_resp.json()["result"]["isError"] is False

    # 4. Security check: switch to restricted regional principal (sp_manager) and try reading PII / Chasm Trap via MCP
    sw = client.post("/api/v1/auth/demo-switch", json={"principal": "sp_manager"})
    assert sw.status_code == 200

    # Chasm trap 1:N bare join must be blocked via MCP too
    chasm_sql = (
        "SELECT SUM(oi.price) FROM orders o "
        "JOIN order_items oi ON o.order_id = oi.order_id "
        "JOIN order_payments op ON o.order_id = op.order_id"
    )
    bad_resp = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "execute_readonly_sql", "arguments": {"sql": chasm_sql}},
        },
    )
    assert bad_resp.json()["result"]["isError"] is True
