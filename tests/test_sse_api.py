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
