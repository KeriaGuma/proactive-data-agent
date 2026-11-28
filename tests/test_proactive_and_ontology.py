"""End-to-end tests for Lightweight Business Ontology, Proactive Watchdog Sentinel, and Feishu Card Adapter."""
from __future__ import annotations

import duckdb
from fastapi.testclient import TestClient

from chatbi.api.app import create_app
from chatbi.contracts import Period
from chatbi.engine.storage import Store
from chatbi.notifications.base import NotificationHub
from chatbi.notifications.feishu import FeishuNotifier, build_feishu_card, compute_feishu_sign
from chatbi.ontology.model import AlertActionRequest, BusinessEvent, MonitorRule, load_ontology
from chatbi.proactive.sentinel import ProactiveSentinel


def _build_proactive_duckdb(tmp_path):
    """Build a compact Olist-schema DuckDB with 28+ observed days in 2018-07 & 2018-08, plus Black Friday 2017."""
    db_path = tmp_path / "proactive_olist.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute("""
        CREATE TABLE customers (customer_id VARCHAR, customer_unique_id VARCHAR, customer_state VARCHAR, customer_city VARCHAR);
        CREATE TABLE sellers (seller_id VARCHAR, seller_state VARCHAR, seller_city VARCHAR);
        CREATE TABLE products (product_id VARCHAR, product_category_name VARCHAR);
        CREATE TABLE product_category_name_translation (product_category_name VARCHAR, product_category_name_english VARCHAR);
        CREATE TABLE orders (
            order_id VARCHAR, customer_id VARCHAR, order_status VARCHAR,
            order_purchase_timestamp TIMESTAMP, order_approved_at TIMESTAMP,
            order_delivered_carrier_date TIMESTAMP, order_delivered_customer_date TIMESTAMP,
            order_estimated_delivery_date TIMESTAMP
        );
        CREATE TABLE order_items (
            order_id VARCHAR, order_item_id INTEGER, product_id VARCHAR, seller_id VARCHAR,
            shipping_limit_date TIMESTAMP, price DOUBLE, freight_value DOUBLE
        );
        CREATE TABLE order_payments (order_id VARCHAR, payment_sequential INTEGER, payment_type VARCHAR, payment_installments INTEGER, payment_value DOUBLE);
        CREATE TABLE order_reviews (review_id VARCHAR, order_id VARCHAR, review_score INTEGER, review_creation_date TIMESTAMP, review_answer_timestamp TIMESTAMP);
    """)
    con.execute("""
        INSERT INTO sellers VALUES ('s_sp', 'SP', 'sao paulo'), ('s_rj', 'RJ', 'rio');
        INSERT INTO products VALUES ('p_gift', 'gifts'), ('p_tech', 'electronics');
        INSERT INTO product_category_name_translation VALUES ('gifts', 'gifts'), ('electronics', 'electronics');
        INSERT INTO customers VALUES
            ('c_sp', 'u_sp', 'SP', 'sao paulo'),
            ('c_rj', 'u_rj', 'RJ', 'rio'),
            ('c_mg', 'u_mg', 'MG', 'bh');
    """)

    # Populate 29 days of orders for 2018-07 (higher) and 2018-08 (sharp drop in SP gifts from s_sp)
    for day in range(1, 30):
        d_str = f"{day:02d}"
        # 2018-07: SP gifts=1500/day, RJ tech=500/day => total GMV/day ~ 2020
        con.execute(
            f"INSERT INTO orders VALUES ('o_jul_sp_{d_str}', 'c_sp', 'delivered', TIMESTAMP '2018-07-{d_str} 10:00:00', TIMESTAMP '2018-07-{d_str} 10:05:00', TIMESTAMP '2018-07-{d_str} 12:00:00', TIMESTAMP '2018-07-{d_str} 15:00:00', TIMESTAMP '2018-07-{d_str} 18:00:00')"
        )
        con.execute(
            f"INSERT INTO order_items VALUES ('o_jul_sp_{d_str}', 1, 'p_gift', 's_sp', TIMESTAMP '2018-07-{d_str} 18:00:00', 1500.0, 20.0)"
        )
        con.execute(
            f"INSERT INTO orders VALUES ('o_jul_rj_{d_str}', 'c_rj', 'delivered', TIMESTAMP '2018-07-{d_str} 10:00:00', TIMESTAMP '2018-07-{d_str} 10:05:00', TIMESTAMP '2018-07-{d_str} 12:00:00', TIMESTAMP '2018-07-{d_str} 15:00:00', TIMESTAMP '2018-07-{d_str} 18:00:00')"
        )
        con.execute(
            f"INSERT INTO order_items VALUES ('o_jul_rj_{d_str}', 1, 'p_tech', 's_rj', TIMESTAMP '2018-07-{d_str} 18:00:00', 500.0, 10.0)"
        )

        # 2018-08: SP gifts drops to 700/day, RJ tech stays 500/day => clear anomaly!
        con.execute(
            f"INSERT INTO orders VALUES ('o_aug_sp_{d_str}', 'c_sp', 'delivered', TIMESTAMP '2018-08-{d_str} 10:00:00', TIMESTAMP '2018-08-{d_str} 10:05:00', TIMESTAMP '2018-08-{d_str} 12:00:00', TIMESTAMP '2018-08-{d_str} 15:00:00', TIMESTAMP '2018-08-{d_str} 18:00:00')"
        )
        con.execute(
            f"INSERT INTO order_items VALUES ('o_aug_sp_{d_str}', 1, 'p_gift', 's_sp', TIMESTAMP '2018-08-{d_str} 18:00:00', 700.0, 20.0)"
        )
        con.execute(
            f"INSERT INTO orders VALUES ('o_aug_rj_{d_str}', 'c_rj', 'delivered', TIMESTAMP '2018-08-{d_str} 10:00:00', TIMESTAMP '2018-08-{d_str} 10:05:00', TIMESTAMP '2018-08-{d_str} 12:00:00', TIMESTAMP '2018-08-{d_str} 15:00:00', TIMESTAMP '2018-08-{d_str} 18:00:00')"
        )
        con.execute(
            f"INSERT INTO order_items VALUES ('o_aug_rj_{d_str}', 1, 'p_tech', 's_rj', TIMESTAMP '2018-08-{d_str} 18:00:00', 500.0, 10.0)"
        )

        # 2017-11 vs 2017-12 (Black Friday promo drop -> should be suppressed by ontology event!)
        con.execute(
            f"INSERT INTO orders VALUES ('o_nov_{d_str}', 'c_sp', 'delivered', TIMESTAMP '2017-11-{d_str} 10:00:00', TIMESTAMP '2017-11-{d_str} 10:05:00', TIMESTAMP '2017-11-{d_str} 12:00:00', TIMESTAMP '2017-11-{d_str} 15:00:00', TIMESTAMP '2017-11-{d_str} 18:00:00')"
        )
        con.execute(
            f"INSERT INTO order_items VALUES ('o_nov_{d_str}', 1, 'p_gift', 's_sp', TIMESTAMP '2017-11-{d_str} 18:00:00', 4000.0, 50.0)"
        )
        con.execute(
            f"INSERT INTO orders VALUES ('o_dec_{d_str}', 'c_sp', 'delivered', TIMESTAMP '2017-12-{d_str} 10:00:00', TIMESTAMP '2017-12-{d_str} 10:05:00', TIMESTAMP '2017-12-{d_str} 12:00:00', TIMESTAMP '2017-12-{d_str} 15:00:00', TIMESTAMP '2017-12-{d_str} 18:00:00')"
        )
        con.execute(
            f"INSERT INTO order_items VALUES ('o_dec_{d_str}', 1, 'p_gift', 's_sp', TIMESTAMP '2017-12-{d_str} 18:00:00', 2000.0, 50.0)"
        )

    # Sparse month 2018-06 (only 3 days) to test Data Health Gate
    for day in range(1, 4):
        d_str = f"{day:02d}"
        con.execute(
            f"INSERT INTO orders VALUES ('o_jun_{d_str}', 'c_sp', 'delivered', TIMESTAMP '2018-06-{d_str} 10:00:00', TIMESTAMP '2018-06-{d_str} 10:05:00', TIMESTAMP '2018-06-{d_str} 12:00:00', TIMESTAMP '2018-06-{d_str} 15:00:00', TIMESTAMP '2018-06-{d_str} 18:00:00')"
        )
        con.execute(
            f"INSERT INTO order_items VALUES ('o_jun_{d_str}', 1, 'p_gift', 's_sp', TIMESTAMP '2018-06-{d_str} 18:00:00', 1000.0, 20.0)"
        )

    con.close()
    return db_path


def test_ontology_loading_and_feishu_signature():
    ont = load_ontology()
    assert ont.id == "olist-business-ontology-v1"
    assert "buyer_state" in ont.entities
    assert ont.get_orthogonal_dimension("gmv", "buyer_state") == "category"
    assert ont.resolve_channel(["SP"]) == "feishu_ops_sp"
    assert ont.resolve_channel([]) == "feishu_ops_hq"

    sig = compute_feishu_sign("1700000000", "test_secret")
    assert isinstance(sig, str) and len(sig) > 20


def test_proactive_sentinel_rca_suppression_dedup_and_feedback(tmp_path):
    db_path = _build_proactive_duckdb(tmp_path)
    store = Store(tmp_path / "state.sqlite")
    sentinel = ProactiveSentinel(
        database_path=db_path,
        store=store,
        hub=NotificationHub([FeishuNotifier(webhook_url="", webhook_secret="demo_secret")]),
    )

    # 1. Run full scan: should trigger HQ/Southeast GMV drop with 2nd-order RCA, and suppress Black Friday 2017
    summary = sentinel.scan_all(trigger="pytest")
    assert summary["monitors_scanned"] >= 3
    assert summary["triggered_open"] >= 1
    assert summary["suppressed_by_ontology"] >= 1

    alerts = store.list_alerts(principal="hq_analyst")
    by_monitor = {a["monitor_id"]: a for a in alerts}

    # Check HQ GMV anomaly has 2-factor decomposition + 1st & 2nd order drilldown + 0 LLM calls
    hq = by_monitor["mon_hq_gmv_mom"]
    assert hq["alert_type"] == "business_anomaly"
    assert hq["severity"] == "P1"
    assert hq["status"] == "open"
    assert hq["audit"]["llm_calls"] == 0
    assert hq["audit"]["ast_guardrail"] == "PASSED"
    assert hq["rca"]["two_factor"] is not None
    assert len(hq["rca"]["top_drivers"]) >= 1
    assert hq["rca"]["top_drivers"][0]["key"] == "SP"
    assert len(hq["rca"]["second_order_drivers"]) >= 1
    assert hq["rca"]["second_order_drivers"][0]["key"] == "gifts"

    # Check Feishu dry-run outbox recorded signed Interactive Card for HQ alert
    outbox = store.list_outbox(alert_id=hq["id"])
    feishu_rec = next(r for r in outbox if r["channel"] == "feishu")
    assert feishu_rec["mode"] == "dry_run"
    assert feishu_rec["status"] == "dry_run_recorded"
    assert feishu_rec["payload"]["msg_type"] == "interactive"
    assert feishu_rec["payload"]["card"]["header"]["template"] == "red"
    assert "sign" in feishu_rec["payload"]

    # Check Black Friday monitor was suppressed by ontology event & did NOT spam Feishu
    bf = by_monitor["mon_hq_black_friday_suppressed"]
    assert bf["alert_type"] == "suppressed_digest"
    assert bf["status"] == "suppressed"
    assert bf["severity"] == "INFO"
    bf_outbox = store.list_outbox(alert_id=bf["id"])
    assert all(r["channel"] != "feishu" for r in bf_outbox)

    # 2. Deduplication: second scan without force skips all already-alerted monitors
    summary2 = sentinel.scan_all(trigger="pytest_dedup", force=False)
    assert summary2["dedup_skipped"] >= 2
    assert summary2["triggered_open"] == 0

    # 3. Data Health Gate: monitor targeting sparse 2018-06 (3 observed days < 28) emits data_quality alert
    dq_rule = MonitorRule(
        id="mon_dq_test",
        name="稀疏月完整性测试",
        metric="gmv",
        principal="hq_analyst",
        before=Period(start="2017-12-01", end="2018-01-01"),
        after=Period(start="2018-06-01", end="2018-07-01"),
        min_observed_days=28,
    )
    dq_res = sentinel.evaluate_monitor(dq_rule, run_id="scan_dq", force=True)
    assert dq_res["alert_type"] == "data_quality"

    # 4. Human Feedback -> Business Ontology Flywheel:
    # Marking HQ alert as false_positive registers a dynamic BusinessEvent; forced re-scan now suppresses it!
    act_res = sentinel.apply_action(
        hq["id"],
        AlertActionRequest(
            action="false_positive",
            note="8月测试期已知下架调整",
            register_event_name="2018-08 已知下架调整",
            suppress_future=True,
        ),
        actor_principal="hq_analyst",
    )
    assert act_res["ontology_event_created"] is not None
    rescan = sentinel.scan_all(trigger="pytest_post_feedback", force=True, monitor_ids=["mon_hq_gmv_mom"])
    assert rescan["suppressed_by_ontology"] == 1
    assert rescan["triggered_open"] == 0


def test_proactive_api_endpoints_and_rls_isolation(tmp_path):
    db_path = _build_proactive_duckdb(tmp_path)
    app = create_app(
        database_path=str(db_path),
        state_db_path=str(tmp_path / "api_state.sqlite"),
        feishu_webhook_url="",
    )
    client = TestClient(app)

    # Inspect 4-layer Business Ontology
    ont_resp = client.get("/api/v1/ontology")
    assert ont_resp.status_code == 200
    assert len(ont_resp.json()["monitors"]) >= 3

    # Trigger scan via API
    scan_resp = client.post("/api/v1/proactive/scan", json={"force": False})
    assert scan_resp.status_code == 200
    assert scan_resp.json()["triggered_open"] >= 1

    # RLS isolation: sp_manager only sees sp_manager alerts, cannot act on hq_analyst alert
    hq_alerts = client.get("/api/v1/proactive/alerts", headers={"X-Tenant-Principal": "hq_analyst"}).json()["alerts"]
    sp_alerts = client.get("/api/v1/proactive/alerts", headers={"X-Tenant-Principal": "sp_manager"}).json()["alerts"]
    assert all(a["principal"] == "sp_manager" for a in sp_alerts)

    hq_only = next(a for a in hq_alerts if a["principal"] == "hq_analyst" and a["status"] == "open")
    forbid = client.post(
        f"/api/v1/proactive/alerts/{hq_only['id']}/action",
        headers={"X-Tenant-Principal": "sp_manager"},
        json={"action": "acknowledge"},
    )
    assert forbid.status_code == 403

    # HQ can acknowledge and view Feishu outbox
    ok_ack = client.post(
        f"/api/v1/proactive/alerts/{hq_only['id']}/action",
        headers={"X-Tenant-Principal": "hq_analyst"},
        json={"action": "acknowledge", "note": "已安排区域排查"},
    )
    assert ok_ack.status_code == 200
    assert ok_ack.json()["alert"]["status"] == "acknowledged"

    outbox = client.get(f"/api/v1/proactive/outbox?alert_id={hq_only['id']}").json()["receipts"]
    assert any(r["channel"] == "feishu" for r in outbox)

    # Daemon start & stop lifecycle
    st_start = client.post("/api/v1/proactive/daemon", json={"action": "start", "interval_seconds": 60}).json()
    assert st_start["daemon_running"] is True
    st_stop = client.post("/api/v1/proactive/daemon", json={"action": "stop"}).json()
    assert st_stop["daemon_running"] is False
