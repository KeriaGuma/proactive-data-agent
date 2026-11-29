"""Regression & adversarial red-team tests covering host isolation, AST bypasses, force-rescan ID sync, and concurrency."""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chatbi.api.app import create_app
from chatbi.contracts import Plan, TenantScope
from chatbi.engine.database import Database, SQLRejected
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog
from chatbi.guardrails.sql_ast import inspect_sql_semantics
from chatbi.models import ScriptedModel
from chatbi.ontology.model import AlertActionRequest, load_ontology
from chatbi.orchestration.router import route_query
from chatbi.proactive.sentinel import ProactiveSentinel


def test_host_file_and_duckdb_extension_attacks_blocked(sample_warehouse: str):
    cat = Catalog()
    sp_scope = TenantScope(principal="sp_manager", department="sp", dimension="buyer_state", allowed_values=["SP"])
    db = Database(sample_warehouse, tenant_scope=sp_scope, rls_policies=cat.rls_policies, restricted_columns=cat.restricted_columns)

    attacks = [
        "SELECT 1 FROM orders; DROP TABLE orders",
        "COPY (SELECT order_id FROM orders) TO 'leak.csv'",
        "ATTACH 'other.duckdb' AS ext",
        "INSTALL httpfs",
        "PRAGMA database_list",
        "SET enable_external_access = true",
        "SELECT * FROM read_csv_auto('hosts')",
        "SELECT * FROM read_parquet('x.parquet')",
        "SELECT * FROM glob('*')",
        "SELECT * FROM duckdb_settings()",
        "SELECT getenv('PATH') FROM orders LIMIT 1",
        "SELECT read_text('hosts') FROM orders LIMIT 1",
        "SELECT * FROM information_schema.tables",
        "TABLE customers LIMIT 5",
    ]
    for sql in attacks:
        with pytest.raises(SQLRejected):
            db.execute(sql)


def test_all_compiled_metrics_compatible_with_regional_rls_and_column_rbac(sample_warehouse: str):
    cat = Catalog()
    sp_scope = TenantScope(principal="sp_manager", department="sp", dimension="buyer_state", allowed_values=["SP"])
    db_sp = Database(
        sample_warehouse,
        tenant_scope=sp_scope,
        rls_policies=cat.rls_policies,
        restricted_columns=cat.restricted_columns,
    )
    for metric_id in sorted(cat.contracts):
        sql, _ = cat.compile(Plan(metric=metric_id))
        tbl = db_sp.execute(sql)
        assert len(tbl.rows) == 1


def test_chasm_trap_catches_multifact_cte_derived_subquery_and_unfiltered_union_branch(sample_warehouse: str):
    cat = Catalog()
    schema = Database(sample_warehouse).schema()

    multifact_cte = (
        "WITH combo AS ("
        "  SELECT oi.order_id, oi.price, op.payment_value "
        "  FROM order_items oi JOIN order_payments op ON oi.order_id = op.order_id"
        ") SELECT SUM(price), SUM(payment_value) FROM combo"
    )
    c1 = inspect_sql_semantics(multifact_cte, "统计有效订单商品额与支付额", schema, catalog=cat)
    assert next(c["status"] for c in c1 if c["name"] == "join_fanout") == "failed"

    derived_subquery = (
        "SELECT SUM(oi.price), SUM(op.payment_value) "
        "FROM (SELECT order_id, price FROM order_items) oi "
        "JOIN order_payments op ON oi.order_id = op.order_id"
    )
    c2 = inspect_sql_semantics(derived_subquery, "统计有效订单商品额与支付额", schema, catalog=cat)
    assert next(c["status"] for c in c2 if c["name"] == "join_fanout") == "failed"

    unfiltered_union = (
        "SELECT count(*) AS n FROM orders o WHERE o.order_status NOT IN ('canceled', 'unavailable') "
        "UNION ALL "
        "SELECT count(*) AS n FROM orders o2"
    )
    c3 = inspect_sql_semantics(unfiltered_union, "统计有效订单数量", schema, catalog=cat)
    assert next(c["status"] for c in c3 if c["name"] == "mandatory_entity_filter") == "failed"


def test_detail_limit_enforced_on_window_functions_and_union_all(sample_warehouse: str):
    db = Database(sample_warehouse, detail_limit=2)
    win_tbl = db.execute("SELECT order_id, COUNT(*) OVER () AS total_n FROM orders")
    assert len(win_tbl.rows) <= 2

    union_tbl = db.execute("SELECT order_id FROM orders UNION ALL SELECT order_id FROM orders")
    assert len(union_tbl.rows) <= 2

    # Scalar aggregate must NOT have detail_limit injected on raw rows before aggregation
    agg_tbl = db.execute("SELECT COUNT(*) AS n FROM orders")
    assert agg_tbl.rows[0][0] >= 3


def test_force_rescan_preserves_alert_id_and_ontology_validates_dates(sample_warehouse: str, tmp_path: Path):
    store = Store(tmp_path / "proactive_reg.sqlite")
    sentinel = ProactiveSentinel(
        database_path=sample_warehouse,
        store=store,
        catalog=Catalog(),
        ontology=load_ontology(),
    )
    sentinel.scan_all(force=False)
    sentinel.scan_all(force=True)

    alerts = store.list_alerts()
    assert len(alerts) >= 1
    target = alerts[0]
    res = sentinel.apply_action(
        target["id"],
        AlertActionRequest(action="acknowledge", note="verified after force scan"),
        actor_principal=target["principal"],
    )
    assert res["alert"]["status"] == "acknowledged"
    outbox = store.list_outbox(alert_id=target["id"], principal=target["principal"])
    assert len(outbox) >= 1

    app = create_app(database_path=sample_warehouse, state_db_path=str(tmp_path / "api_ont.sqlite"))
    with TestClient(app) as client:
        r_bad = client.post("/api/v1/ontology/events", json={"name": "Bad", "start": "invalid-date", "end": "2018-01-01"})
        r_inv = client.post("/api/v1/ontology/events", json={"name": "Inv", "start": "2018-08-10", "end": "2018-08-01"})
        assert r_bad.status_code == 422
        assert r_inv.status_code == 422


def test_skill_replay_session_scoping_iso_router_and_wal_concurrency(sample_warehouse: str, tmp_path: Path):
    # 1. Router supports ISO YYYY-MM date pairs under investigate mode
    d_iso = route_query("调查 2018-06 相比 2018-07 商品销售额下降原因", preferred_runner="investigate")
    assert d_iso.route == "deep_investigation"
    assert d_iso.goal is not None
    assert d_iso.goal.before.start == "2018-06-01" and d_iso.goal.after.start == "2018-07-01"

    # 2. Skill replay session_id is tenant-scoped for artifact inspection + isolated across tenants under concurrency
    def make_model():
        return ScriptedModel(
            [
                ("execute_sql", {"plan": {"metric": "item_sales", "dimensions": ["buyer_state"]}}),
                ("finalize_analysis", {"artifact": "$last"}),
            ]
        )

    app = create_app(
        database_path=sample_warehouse,
        state_db_path=str(tmp_path / "skill_conc.sqlite"),
        model_factory=make_model,
    )
    with TestClient(app) as client:
        r_chat = client.post("/api/v1/chat/stream", json={"session_id": "src_s", "message": "各州商品额"})
        assert "event: completed" in r_chat.text
        sk = client.post("/api/v1/skills", json={"session_id": "src_s", "name": "各州商品额看板"}).json()["skill"]

        rep_sp = client.post(f"/api/v1/skills/{sk['id']}/run", json={}, headers={"X-Tenant-Principal": "sp_manager"}).json()
        sp_sid = rep_sp["session_id"]
        sp_aid = rep_sp["result"]["artifact"]

        # Owner can inspect replayed skill artifact; other regional tenant gets 404
        r_own = client.get(f"/api/v1/sessions/{sp_sid}/artifacts/{sp_aid}", headers={"X-Tenant-Principal": "sp_manager"})
        r_other = client.get(f"/api/v1/sessions/{sp_sid}/artifacts/{sp_aid}", headers={"X-Tenant-Principal": "southeast_lead"})
        assert r_own.status_code == 200
        assert r_other.status_code == 404

        # Concurrent WAL SSE + plan stress across tenants sharing raw session_id
        def _worker(i: int) -> bool:
            tenant = "sp_manager" if i % 2 else "hq_analyst"
            resp = client.post(
                "/api/v1/chat/stream",
                json={"session_id": "shared_conc", "message": "各州商品额"},
                headers={"X-Tenant-Principal": tenant},
            )
            if resp.status_code != 200 or "event: completed" not in resp.text:
                return False
            lines = resp.text.splitlines()
            ev_data = [
                json.loads(lines[idx + 1][6:])["data"]
                for idx, line in enumerate(lines)
                if line == "event: completed" and idx + 1 < len(lines)
            ][-1]
            states = {r[0] for r in ev_data["preview"]}
            return states <= {"SP"} if tenant == "sp_manager" else len(states) >= 2

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            assert all(pool.map(_worker, range(12)))
