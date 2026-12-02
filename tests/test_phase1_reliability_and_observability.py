"""Phase 1 tests: Per-step checkpoints, resume after crash/cancel, tool idempotency, and OTel/Prometheus observability."""
from __future__ import annotations

import threading
from pathlib import Path

from fastapi.testclient import TestClient

from chatbi.api.app import create_app
from chatbi.contracts import Status
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog
from chatbi.models import ScriptedModel
from chatbi.observability import METRICS
from chatbi.orchestration.runtime import Runtime
from chatbi.orchestration.tools import Tools


def _setup_runtime(tmp_path: Path, sample_warehouse: Path, model, *, cancel_event=None):
    store = Store(tmp_path / "state.sqlite")
    db = Database(sample_warehouse)
    cat = Catalog()
    tools = Tools(db, cat, store)
    rt = Runtime(model, tools, store, context_mode="none", ambiguity_gate=False, cancel_event=cancel_event)
    return rt, store, tools


def test_checkpoint_resume_after_mid_run_failure(tmp_path: Path, sample_warehouse: Path):
    """Simulate a crash after step 1 succeeds, then resume cleanly from persisted checkpoint."""
    plan = {"metric": "gmv", "start": "2018-01-01", "end": "2018-09-01"}

    class CrashOnStep2(ScriptedModel):
        def complete(self, messages, tools, max_tokens, timeout):
            if self.index == 1:
                raise RuntimeError("simulated upstream 502 crash")
            return super().complete(messages, tools, max_tokens, timeout)

    crashing = CrashOnStep2([("execute_sql", {"plan": plan})])
    rt1, store, _ = _setup_runtime(tmp_path, sample_warehouse, crashing)
    state1 = rt1.turn("sess_crash", "2018年1月至8月GMV是多少")
    assert state1.status == Status.FAILED
    assert len(state1.artifacts) == 1
    ckpts = store.list_checkpoints("sess_crash")
    assert len(ckpts) >= 2

    # Resume with healthy model that only needs finalize_analysis
    healthy = ScriptedModel([("finalize_analysis", {"artifact": "$last"})])
    rt2, _, _ = _setup_runtime(tmp_path, sample_warehouse, healthy)
    state2 = rt2.resume("sess_crash")
    assert state2.status == Status.COMPLETED
    assert state2.final is not None
    assert state2.final["artifact"] == state1.artifacts[0]

    spans = store.list_spans(session_id="sess_crash")
    span_names = {s["name"] for s in spans}
    assert "agent.turn" in span_names
    assert "agent.resume" in span_names
    assert "tool.execute_sql" in span_names


def test_cancel_event_stops_run_and_allows_resume(tmp_path: Path, sample_warehouse: Path):
    """Trigger cancel_event after step 1; run halts as CANCELLED and resumes cleanly later."""
    plan = {"metric": "gmv", "start": "2018-01-01", "end": "2018-09-01"}
    cancel_ev = threading.Event()

    class CancelAfterStep1(ScriptedModel):
        def complete(self, messages, tools, max_tokens, timeout):
            reply = super().complete(messages, tools, max_tokens, timeout)
            if self.index == 1:
                # Set cancel right after first model step returns
                pass
            return reply

    model = CancelAfterStep1([
        ("execute_sql", {"plan": plan}),
        ("finalize_analysis", {"artifact": "$last"}),
    ])

    def on_ev(ev):
        if ev.event == "tool_result":
            cancel_ev.set()

    store = Store(tmp_path / "cancel.sqlite")
    db = Database(sample_warehouse)
    cat = Catalog()
    tools = Tools(db, cat, store, on_event=on_ev)
    rt = Runtime(model, tools, store, context_mode="none", ambiguity_gate=False, cancel_event=cancel_ev, on_event=on_ev)
    st = rt.turn("sess_cancel", "查询2018年GMV")
    assert st.status == Status.CANCELLED
    assert len(st.artifacts) == 1

    # Resume without cancel_event set
    healthy = ScriptedModel([("finalize_analysis", {"artifact": "$last"})])
    rt2 = Runtime(healthy, Tools(db, cat, store), store, context_mode="none", ambiguity_gate=False)
    resumed = rt2.resume("sess_cancel")
    assert resumed.status == Status.COMPLETED
    assert resumed.final["artifact"] == st.artifacts[0]


def test_api_metrics_checkpoints_traces_and_idempotent_request(tmp_path: Path, sample_warehouse: Path):
    METRICS.reset()
    plan = {"metric": "gmv", "start": "2018-01-01", "end": "2018-09-01"}
    calls = {"count": 0}

    def model_factory():
        calls["count"] += 1
        return ScriptedModel([
            ("execute_sql", {"plan": plan}),
            ("finalize_analysis", {"artifact": "$last"}),
        ])

    app = create_app(database_path=str(sample_warehouse), state_db_path=str(tmp_path / "api.sqlite"), model_factory=model_factory)
    client = TestClient(app)

    # First SSE stream request with explicit request_id
    r1 = client.post(
        "/api/v1/chat/stream",
        json={"session_id": "s_obs", "message": "2018年GMV", "request_id": "req_idem_001"},
    )
    assert r1.status_code == 200
    assert "event: completed" in r1.text
    assert "X-Trace-Id" in r1.headers
    assert calls["count"] == 1

    # Duplicate request_id should replay without invoking LLM again
    r2 = client.post(
        "/api/v1/chat/stream",
        json={"session_id": "s_obs", "message": "2018年GMV", "request_id": "req_idem_001"},
    )
    assert r2.status_code == 200
    assert "idempotent_replay" in r2.text
    assert calls["count"] == 1

    # Checkpoints & Traces endpoints
    ck = client.get("/api/v1/sessions/s_obs/checkpoints")
    assert ck.status_code == 200
    assert len(ck.json()["checkpoints"]) >= 2

    tr = client.get("/api/v1/sessions/s_obs/traces")
    assert tr.status_code == 200
    assert len(tr.json()["spans"]) >= 2

    # Prometheus metrics endpoint
    m = client.get("/api/v1/metrics")
    assert m.status_code == 200
    assert "chatbi_runs_total" in m.text
    assert "chatbi_tool_calls_total" in m.text


def test_dual_watermark_tool_masking_on_final_step(tmp_path: Path, sample_warehouse: Path):
    """Verify Soft Wrap-up warning + Final-Step Tool Masking without weakening hard step limit."""
    from chatbi.orchestration.runtime import Limits

    plan = {"metric": "gmv", "start": "2018-01-01", "end": "2018-09-01"}
    observed_tool_names: list[list[str]] = []

    class InspectingScriptedModel(ScriptedModel):
        def complete(self, messages, tools, max_tokens, timeout):
            observed_tool_names.append([t["function"]["name"] for t in tools])
            return super().complete(messages, tools, max_tokens, timeout)

    # limits.steps = 3: step 1 execute_sql (creates artifact), step 2 execute_sql (soft wrap-up), step 3 masked to finalize_analysis
    model = InspectingScriptedModel([
        ("execute_sql", {"plan": plan}),
        ("execute_sql", {"plan": {"metric": "orders", "start": "2018-01-01", "end": "2018-09-01"}}),
        ("finalize_analysis", {"artifact": "$last"}),
    ])
    store = Store(tmp_path / "wrapup.sqlite")
    db = Database(str(sample_warehouse))
    cat = Catalog()
    tools = Tools(db, cat, store)
    rt = Runtime(model, tools, store, limits=Limits(steps=3, tokens=60_000, seconds=60.0), context_mode="none", ambiguity_gate=False)
    st = rt.turn("sess_wrapup", "查询2018年GMV和订单数")
    assert st.status == Status.COMPLETED
    assert len(observed_tool_names) == 3
    assert len(observed_tool_names[0]) > 1
    # On final step (step 3 of 3), tools must be masked exclusively to finalize_analysis
    assert observed_tool_names[2] == ["finalize_analysis"]
