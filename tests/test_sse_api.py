"""FastAPI SSE streaming endpoint and multi-tenant RLS boundary tests."""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from chatbi.api.app import create_app
from chatbi.models import ScriptedModel


def test_sse_stream_and_tenant_rls_isolation(sample_warehouse: str, tmp_path: Path):
    def make_model():
        return ScriptedModel(
            [
                ("execute_sql", {"plan": {"metric": "item_sales", "start": "2018-06-01", "end": "2018-08-01"}}),
                ("finalize_analysis", {"artifact": "$last"}),
            ]
        )

    app = create_app(
        database_path=sample_warehouse,
        state_db_path=str(tmp_path / "api.sqlite"),
        model_factory=make_model,
    )
    client = TestClient(app)

    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok"
    assert health["sqlite_journal_mode"] == "wal"
    assert health["hybrid_rag_corpus"]["knowledge_chunks"] >= 4

    # Stream SSE chat as SP-only branch manager
    events: list[tuple[str, dict]] = []
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        headers={"X-Tenant-Principal": "sp_manager"},
        json={"session_id": "shared_name", "message": "2018年6月至7月有效订单的商品金额是多少？返回一列：item_sales"},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        raw_body = "".join(resp.iter_text())

    for frame in raw_body.strip().split("\n\n"):
        lines = frame.splitlines()
        ev_name = lines[0].removeprefix("event: ").strip()
        ev_data = json.loads(lines[1].removeprefix("data: "))
        events.append((ev_name, ev_data))

    ev_names = [e[0] for e in events]
    assert "route_selected" in ev_names
    assert "context_retrieved" in ev_names
    assert "model_step" in ev_names
    assert "completed" in ev_names

    completed_payload = next(d["data"] for n, d in events if n == "completed")
    # SP-only RLS enforced: 150 (June) + 300 (July) = 450.00 (excludes RJ 200 and MG 80!)
    assert Decimal(str(completed_payload["preview"][0][0])) == Decimal("450.00")
    artifact_id = completed_payload["artifact"]

    # Owner principal can read its artifact
    ok_art = client.get(
        f"/api/v1/sessions/shared_name/artifacts/{artifact_id}",
        headers={"X-Tenant-Principal": "sp_manager"},
    )
    assert ok_art.status_code == 200

    # Different principal with the same raw session_id gets 404 (strict tenant namespace isolation)
    denied_art = client.get(
        f"/api/v1/sessions/shared_name/artifacts/{artifact_id}",
        headers={"X-Tenant-Principal": "southeast_lead"},
    )
    assert denied_art.status_code == 404


def test_badcase_feedback_flywheel_updates_hybrid_rag(sample_warehouse: str, tmp_path: Path):
    def make_model():
        return ScriptedModel(
            [
                ("execute_sql", {"plan": {"metric": "paid_amount", "start": "2018-06-01", "end": "2018-07-01"}}),
                ("finalize_analysis", {"artifact": "$last"}),
            ]
        )

    app = create_app(
        database_path=sample_warehouse,
        state_db_path=str(tmp_path / "fb.sqlite"),
        model_factory=make_model,
    )
    client = TestClient(app)

    # Reject write SQL injected into feedback endpoint
    bad_fb = client.post(
        "/api/v1/feedback",
        json={"question": "坏SQL", "corrected_sql": "DROP TABLE orders", "note": "bad"},
    )
    assert bad_fb.status_code == 400

    # Submit valid corrected SQL into Badcase flywheel
    good_sql = "SELECT SUM(p.payment_value) AS cash_paid FROM order_payments p JOIN orders o USING (order_id) WHERE p.payment_type <> 'voucher'"
    ok_fb = client.post(
        "/api/v1/feedback",
        json={"question": "剔除代金券后的现金实付金额是多少？", "corrected_sql": good_sql, "note": "排除 voucher 支付方式"},
    )
    assert ok_fb.status_code == 200
    assert ok_fb.json()["few_shot_corpus_size"] == 1

    # Health & subsequent SSE stream immediately reflect the newly indexed Few-shot example!
    assert client.get("/api/v1/health").json()["hybrid_rag_corpus"]["few_shots"] == 1
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"session_id": "fb_check", "message": "剔除代金券后的现金实付金额是多少？"},
    ) as resp:
        body = "".join(resp.iter_text())
    assert "few_shots_fused" in body
    assert ok_fb.json()["feedback"]["id"] in body


def test_signed_auth_strict_mode_anti_poisoning_and_admin_rbac(sample_warehouse: str, tmp_path: Path):
    """Verify scrypt login, HMAC session enforcement, RAG anti-poisoning gate, CSP headers, and admin RBAC."""
    strict_app = create_app(
        database_path=sample_warehouse,
        state_db_path=str(tmp_path / "strict.sqlite"),
        require_signed_auth=True,
    )
    client = TestClient(strict_app)

    # 1. Index route emits strict Content-Security-Policy & nosniff headers
    idx = client.get("/")
    assert idx.status_code == 200
    assert "Content-Security-Policy" in idx.headers
    assert idx.headers["X-Content-Type-Options"] == "nosniff"

    # 2. In strict auth mode, spoofed X-Tenant-Principal header without signed session token is rejected (401)
    unauth = client.post(
        "/api/v1/query/plan",
        headers={"X-Tenant-Principal": "hq_analyst"},
        json={"plan": {"metric": "item_sales", "start": "2018-06-01", "end": "2018-08-01"}},
    )
    assert unauth.status_code == 401
    assert client.post("/api/v1/auth/demo-switch", json={"principal": "hq_analyst"}).status_code == 403

    # 3. Wrong password fails scrypt check; valid scrypt login issues signed token
    bad_login = client.post("/api/v1/auth/login", json={"username": "sp_manager", "password": "wrong-password"})
    assert bad_login.status_code == 401

    sp_login = client.post("/api/v1/auth/login", json={"username": "sp_manager", "password": "chatbi-sp-2026"})
    assert sp_login.status_code == 200
    sp_token = sp_login.json()["token"]
    sp_headers = {"Authorization": f"Bearer {sp_token}"}

    # 4. Anti-poisoning gate: regional analyst feedback lands in pending_review, NOT global RAG corpus
    good_sql = "SELECT SUM(i.price) AS item_sales FROM orders o JOIN order_items i USING (order_id)"
    fb_resp = client.post(
        "/api/v1/feedback",
        headers=sp_headers,
        json={"question": "区域自定义口径", "corrected_sql": good_sql, "note": "待审样本"},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["feedback"]["status"] == "pending_review"
    assert fb_resp.json()["few_shot_corpus_size"] == 0
    fb_id = fb_resp.json()["feedback"]["id"]

    # 5. Non-admin cannot approve feedback, inject global ontology events, or stop daemon
    assert client.post(f"/api/v1/feedback/{fb_id}/approve", headers=sp_headers).status_code == 403
    assert client.post(
        "/api/v1/ontology/events",
        headers=sp_headers,
        json={"name": "伪造全局静默", "start": "2018-07-01", "end": "2018-09-01"},
    ).status_code == 403
    assert client.post("/api/v1/proactive/daemon", headers=sp_headers, json={"action": "stop"}).status_code == 403

    # 6. Admin login can approve pending feedback into Hybrid RAG corpus
    hq_client = TestClient(strict_app)
    hq_login = hq_client.post("/api/v1/auth/login", json={"username": "hq_analyst", "password": "chatbi-hq-2026"})
    assert hq_login.status_code == 200
    hq_headers = {"Authorization": f"Bearer {hq_login.json()['token']}"}
    approved = hq_client.post(f"/api/v1/feedback/{fb_id}/approve", headers=hq_headers)
    assert approved.status_code == 200
    assert approved.json()["few_shot_corpus_size"] == 1
