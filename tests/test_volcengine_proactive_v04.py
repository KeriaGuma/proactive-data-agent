"""Tests for v0.4 Volcengine-aligned Proactive Data Agent:
- Dynamic watermark rolling windows, historical Z-Score, and Subspace Spotlight
- Cross-metric + privacy-safe unstructured review fusion Deep Research
- Scheduled Executive Briefings with Dual Share Scope (executive vs full_trace) & RLS
- Bidirectional Feishu Bot card callbacks, challenge handshake, and Thread ChatOps
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from chatbi.api.app import create_app
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import PROJECT_ROOT, Catalog
from chatbi.ontology.model import MonitorRule, load_ontology
from chatbi.proactive.sentinel import ProactiveSentinel
from chatbi.proactive.watermark import resolve_monitor_periods

_seed_spec = importlib.util.spec_from_file_location("seed_demo", PROJECT_ROOT / "scripts/seed_demo.py")
assert _seed_spec and _seed_spec.loader
_seed_mod = importlib.util.module_from_spec(_seed_spec)
_seed_spec.loader.exec_module(_seed_mod)
seed_demo_warehouse = _seed_mod.seed_demo_warehouse


def test_dynamic_watermark_zscore_and_subspace_spotlight(tmp_path: Path):
    db_file = tmp_path / "demo_v04.duckdb"
    seed_demo_warehouse(db_file, overwrite=True)
    store = Store(tmp_path / "s_v04.sqlite")
    cat = Catalog()
    ont = load_ontology()

    # 1. Verify rolling_mom and rolling_7d_wow dynamic watermark period resolution
    db = Database(str(db_file), rls_policies=cat.rls_policies, restricted_columns=cat.restricted_columns)
    mom_rule = MonitorRule(id="r_mom", name="动态月度", metric="gmv", window_policy="rolling_mom", min_observed_days=25)
    b_mom, a_mom, meta_mom = resolve_monitor_periods(db, mom_rule)
    assert b_mom.start == "2018-07-01" and a_mom.start == "2018-08-01"
    assert meta_mom["watermark_date"] == "2018-08-29"

    wow_rule = MonitorRule(id="r_wow", name="动态周度", metric="gmv", window_policy="rolling_7d_wow", min_observed_days=5)
    b_wow, a_wow, _ = resolve_monitor_periods(db, wow_rule)
    assert a_wow.end == "2018-08-30" and b_wow.end == a_wow.start

    # 2. Scan all ontology monitors: verify Subspace Spotlight catches masked RJ crash in 2018-06!
    sentinel = ProactiveSentinel(database_path=db_file, store=store, catalog=cat, ontology=ont)
    summary = sentinel.scan_all(force=False)
    assert summary["monitors_scanned"] >= 6

    alerts = {a["monitor_id"]: a for a in store.list_alerts(principal="hq_analyst")}
    assert "mon_hq_watermark_rolling_mom" in alerts
    rolling_alert = alerts["mon_hq_watermark_rolling_mom"]
    assert rolling_alert["metrics_snapshot"]["window_policy"] == "rolling_mom"
    assert rolling_alert["metrics_snapshot"]["zscore_baseline"] is not None

    assert "mon_hq_subspace_spotlight" in alerts
    sub_alert = alerts["mon_hq_subspace_spotlight"]
    assert sub_alert["alert_type"] == "masked_subspace_anomaly"
    assert abs(sub_alert["metrics_snapshot"]["pct_change"]) < 0.05  # Headline GMV was calm!
    spot = sub_alert["rca"]["subspace_spotlight"]
    assert spot["dimension"] == "buyer_state" and spot["key"] == "RJ"
    assert spot["pct_change"] < -0.40


def test_deep_research_cross_metric_and_privacy_safe_unstructured_fusion(tmp_path: Path):
    db_file = tmp_path / "demo_dr.duckdb"
    seed_demo_warehouse(db_file, overwrite=True)
    app = create_app(database_path=str(db_file), state_db_path=str(tmp_path / "dr_api.sqlite"))

    with TestClient(app) as client:
        client.post("/api/v1/proactive/scan", json={"force": False})
        alerts = client.get("/api/v1/proactive/alerts", headers={"X-Tenant-Principal": "hq_analyst"}).json()["alerts"]
        hq_p1 = next(a for a in alerts if a["monitor_id"] == "mon_hq_gmv_mom")

        # Cross-tenant RBAC: sp_manager cannot trigger deep research on hq_analyst's alert
        denied = client.post(
            f"/api/v1/proactive/alerts/{hq_p1['id']}/deep-research",
            headers={"X-Tenant-Principal": "sp_manager"},
        )
        assert denied.status_code == 403

        # HQ triggers Plan+ReAct Deep Research (deterministic fusion when no model_factory key is passed in test)
        ok = client.post(
            f"/api/v1/proactive/alerts/{hq_p1['id']}/deep-research",
            headers={"X-Tenant-Principal": "hq_analyst"},
        )
        assert ok.status_code == 200
        dr = ok.json()["deep_research"]
        assert len(dr["execution_plan"]) >= 4
        corr_ids = {m["metric"] for m in dr["correlated_metrics"]}
        assert {"on_time_rate", "avg_review", "cancel_rate"} <= corr_ids

        # Verify unstructured review signals extracted complaint buckets WITHOUT raw PII sentences
        unstruct = dr["unstructured_signals"]
        assert unstruct["available"] is True
        assert unstruct["privacy_guard"] == "aggregated_topic_counts_only_no_raw_pii"
        topics = {t["topic_id"] for t in unstruct["after"]["top_complaint_topics"]}
        assert "logistics_delay" in topics or "package_damage" in topics
        assert len(dr["playbook_citations"]) >= 1
        assert len(dr["recommended_actions"]) >= 2


def test_executive_briefing_dual_share_scope_rls_and_cli(tmp_path: Path):
    db_file = tmp_path / "demo_br.duckdb"
    seed_demo_warehouse(db_file, overwrite=True)
    app = create_app(database_path=str(db_file), state_db_path=str(tmp_path / "br_api.sqlite"))

    with TestClient(app) as client:
        # 1. Generate HQ briefing (executive scope) & SP briefing
        r_hq = client.post(
            "/api/v1/proactive/briefings/generate",
            headers={"X-Tenant-Principal": "hq_analyst"},
            json={"window_policy": "rolling_mom", "share_scope": "executive", "push_feishu": True},
        )
        assert r_hq.status_code == 200
        hq_rep = r_hq.json()["report"]
        assert "sql_audit_trail" not in hq_rep  # Stripped in executive scope!
        assert r_hq.json()["feishu_card"]["msg_type"] == "interactive"

        r_sp = client.post(
            "/api/v1/proactive/briefings/generate",
            headers={"X-Tenant-Principal": "sp_manager"},
            json={"window_policy": "rolling_mom", "share_scope": "executive"},
        )
        assert r_sp.status_code == 200
        sp_rep = r_sp.json()["report"]

        hq_gmv = next(k["after_raw"] for k in hq_rep["kpi_scorecard"] if k["metric"] == "gmv")
        sp_gmv = next(k["after_raw"] for k in sp_rep["kpi_scorecard"] if k["metric"] == "gmv")
        assert hq_gmv > sp_gmv > 0

        # 2. Dual Share Scope switch: full_trace reveals RLS-rewritten SQL & execution trace
        r_trace = client.get(
            f"/api/v1/proactive/briefings/{hq_rep['id']}?scope=full_trace",
            headers={"X-Tenant-Principal": "hq_analyst"},
        )
        assert r_trace.status_code == 200
        full_rep = r_trace.json()["report"]
        assert len(full_rep["execution_trace"]) >= 3
        assert len(full_rep["sql_audit_trail"]) >= 5

        # 3. Cross-tenant IDOR blocked on HQ report
        r_forbid = client.get(
            f"/api/v1/proactive/briefings/{hq_rep['id']}",
            headers={"X-Tenant-Principal": "sp_manager"},
        )
        assert r_forbid.status_code == 403

        # 4. Subscription creation & listing
        r_sub = client.post(
            "/api/v1/proactive/subscriptions",
            headers={"X-Tenant-Principal": "sp_manager"},
            json={"name": "圣保罗周一晨报", "window_policy": "rolling_7d_wow", "share_scope": "executive"},
        )
        assert r_sub.status_code == 200
        subs = client.get("/api/v1/proactive/subscriptions", headers={"X-Tenant-Principal": "sp_manager"}).json()["subscriptions"]
        assert len(subs) == 1 and subs[0]["name"] == "圣保罗周一晨报"

    # 5. Verify CLI `chatbi briefing`
    chatbi_bin = str(Path(sys.executable).parent / "chatbi")
    cp = subprocess.run(
        [chatbi_bin, "briefing", "--database", str(db_file), "--state-db", str(tmp_path / "cli_br.sqlite"), "--scope", "full_trace"],
        capture_output=True,
        text=True,
    )
    assert cp.returncode == 0
    assert "sql_audit_trail" in cp.stdout


def test_feishu_bidirectional_callbacks_challenge_and_thread_chatops(tmp_path: Path):
    db_file = tmp_path / "demo_fs.duckdb"
    seed_demo_warehouse(db_file, overwrite=True)

    # 0. Fail-Closed guard: external /events webhook MUST reject (403) when verification token is unset
    unconfigured_app = create_app(database_path=str(db_file), state_db_path=str(tmp_path / "fs_unconf.sqlite"))
    with TestClient(unconfigured_app) as uc:
        r_fail_closed = uc.post("/api/v1/integrations/feishu/events", json={"type": "url_verification", "challenge": "c1"})
        assert r_fail_closed.status_code == 403

    app = create_app(
        database_path=str(db_file),
        state_db_path=str(tmp_path / "fs_api.sqlite"),
        feishu_verification_token="fs_tok_2026",
        feishu_chat_principals={"oc_hq_group": "hq_analyst", "oc_sp_group": "sp_manager"},
        feishu_rate_limit_per_min=4,
    )

    with TestClient(app) as client:
        # 1. Feishu URL verification challenge handshake (rejects wrong token, accepts valid token)
        r_bad_tok = client.post("/api/v1/integrations/feishu/events", json={"type": "url_verification", "challenge": "x", "token": "wrong"})
        assert r_bad_tok.status_code == 403
        r_chal = client.post("/api/v1/integrations/feishu/events", json={"type": "url_verification", "challenge": "chal_xyz_123", "token": "fs_tok_2026"})
        assert r_chal.status_code == 200 and r_chal.json() == {"challenge": "chal_xyz_123"}

        # 2. Scan and test Feishu interactive card button callback + anti-forward flag (`enable_forward=False`)
        client.post("/api/v1/proactive/scan", json={"force": False})
        sp_alerts = client.get("/api/v1/proactive/alerts", headers={"X-Tenant-Principal": "sp_manager"}).json()["alerts"]
        sp_alert = sp_alerts[0]

        r_cb = client.post(
            "/api/v1/integrations/feishu/card-action",
            headers={"X-Tenant-Principal": "sp_manager"},
            json={"action": {"value": {"alert_id": sp_alert["id"], "action": "acknowledge", "principal": "sp_manager"}}},
        )
        assert r_cb.status_code == 200
        assert r_cb.json()["alert"]["status"] == "acknowledged"
        assert r_cb.json()["card"]["config"]["enable_forward"] is False

        # 3. Spoofed `header` in card-action cannot bypass authenticated principal to act on HQ alert!
        hq_alerts = client.get("/api/v1/proactive/alerts", headers={"X-Tenant-Principal": "hq_analyst"}).json()["alerts"]
        hq_only = next(a for a in hq_alerts if a["principal"] == "hq_analyst")
        r_spoof_cb = client.post(
            "/api/v1/integrations/feishu/card-action",
            headers={"X-Tenant-Principal": "sp_manager"},
            json={
                "header": {"token": "fs_tok_2026"},
                "action": {"value": {"alert_id": hq_only["id"], "action": "acknowledge", "principal": "hq_analyst"}},
            },
        )
        assert r_spoof_cb.status_code == 403

        # 4. Thread-bound follow-up ChatOps: inherits SP tenant RLS & alert period!
        r_thr = client.post(
            "/api/v1/integrations/feishu/thread-ask",
            headers={"X-Tenant-Principal": "sp_manager"},
            json={
                "alert_id": sp_alert["id"],
                "question": "@DataAgent 看下各州GMV是多少？",
            },
        )
        assert r_thr.status_code == 200
        thr_out = r_thr.json()
        assert thr_out["principal"] == "sp_manager"
        states_returned = {row[0] for row in thr_out["rows"]}
        assert states_returned == {"SP"}
        assert thr_out["feishu_reply_card"]["msg_type"] == "interactive"

        # 5. Cross-tenant thread hijack blocked: sp_manager cannot ask inside an HQ-only alert thread
        r_hijack = client.post(
            "/api/v1/integrations/feishu/thread-ask",
            headers={"X-Tenant-Principal": "sp_manager"},
            json={"alert_id": hq_only["id"], "question": "看下全量GMV"},
        )
        assert r_hijack.status_code == 403

        # 6. Least-privilege chat_id whitelist: unmapped Feishu group is rejected (403, never defaults to hq_analyst!)
        r_unknown_chat = client.post(
            "/api/v1/integrations/feishu/events",
            json={
                "header": {"event_id": "evt_stranger_1", "event_type": "im.message.receive_v1", "token": "fs_tok_2026"},
                "event": {"message": {"chat_id": "oc_unregistered_group", "content": '{"text":"@DataAgent 全站GMV多少？"}'}},
            },
        )
        assert r_unknown_chat.status_code == 403

        # 7. Event deduplication & sliding-window rate limit (429) on authorized chat
        ev_payload = {
            "header": {"event_id": "evt_unique_001", "event_type": "im.message.receive_v1", "token": "fs_tok_2026"},
            "alert_id": hq_only["id"],
            "event": {"message": {"chat_id": "oc_hq_group", "thread_id": "omt_real_feishu_1", "content": '{"text":"@_user_1 同期物流准时率是多少？"}'}},
        }
        r_ev1 = client.post("/api/v1/integrations/feishu/events", json=ev_payload)
        r_ev2 = client.post("/api/v1/integrations/feishu/events", json=ev_payload)
        assert r_ev1.status_code == 200 and "reply" in r_ev1.json()
        assert r_ev2.status_code == 200 and r_ev2.json().get("dedup_skipped") is True

        # Exceed rate_limit_per_min=4 on the same thread -> HTTP 429
        statuses = [
            client.post(
                "/api/v1/integrations/feishu/thread-ask",
                headers={"X-Tenant-Principal": "sp_manager"},
                json={"alert_id": sp_alert["id"], "question": f"看下订单量 {i}"},
            ).status_code
            for i in range(4)
        ]
        assert 429 in statuses
