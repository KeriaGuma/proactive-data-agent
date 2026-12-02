"""SQLite WAL state store for checkpoints, immutable artifacts, audit events, and caches."""
from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from chatbi.contracts import State, json_default, uid


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=json_default, allow_nan=False)


def fingerprint(value: Any) -> str:
    canonical = json.dumps(json.loads(dumps(value)), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Store:
    """Atomic session checkpoints, content-addressed artifacts, and WAL-backed caches."""

    _locks: dict[tuple[str, str], threading.RLock] = {}
    _guard = threading.Lock()

    def __init__(self, path: str | Path):
        self.path = str(Path(path).resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions(
                    id TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifacts(
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_artifacts_session ON artifacts(session_id, created);
                CREATE TABLE IF NOT EXISTS events(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, id);
                CREATE TABLE IF NOT EXISTS embeddings_cache(
                    key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS execution_cache(
                    cache_key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback_examples(
                    id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    corrected_sql TEXT NOT NULL,
                    note TEXT NOT NULL,
                    principal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_status ON feedback_examples(status, created);
                CREATE TABLE IF NOT EXISTS analytical_skills(
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    blueprint TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_skills_created ON analytical_skills(created DESC);
                CREATE TABLE IF NOT EXISTS proactive_alerts(
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    monitor_id TEXT NOT NULL,
                    principal TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dedup_key TEXT NOT NULL UNIQUE,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL,
                    updated REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_proactive_alerts_status ON proactive_alerts(status, created DESC);
                CREATE TABLE IF NOT EXISTS proactive_runs(
                    id TEXT PRIMARY KEY,
                    trigger TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ontology_events(
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notification_outbox(
                    id TEXT PRIMARY KEY,
                    alert_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_outbox_created ON notification_outbox(created DESC);
                CREATE TABLE IF NOT EXISTS executive_briefings(
                    id TEXT PRIMARY KEY,
                    principal TEXT NOT NULL,
                    period_label TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_briefings_created ON executive_briefings(principal, created DESC);
                CREATE TABLE IF NOT EXISTS briefing_subscriptions(
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    principal TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feishu_threads(
                    thread_id TEXT PRIMARY KEY,
                    alert_id TEXT,
                    report_id TEXT,
                    principal TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    context TEXT NOT NULL,
                    updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feishu_processed_events(
                    event_id TEXT PRIMARY KEY,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_checkpoints(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    node TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_checkpoints_session_run
                    ON run_checkpoints(session_id, run_id, step DESC, id DESC);
                CREATE TABLE IF NOT EXISTS tool_idempotency(
                    idempotency_key TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_idempotency_run ON tool_idempotency(run_id);
                CREATE TABLE IF NOT EXISTS trace_spans(
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    session_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    attributes TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_spans_session_run ON trace_spans(session_id, run_id, created);
                """
            )

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def journal_mode(self) -> str:
        with self.connect() as c:
            return str(c.execute("PRAGMA journal_mode;").fetchone()[0]).lower()

    @contextlib.contextmanager
    def lock(self, session_id: str):
        with self._guard:
            lock = self._locks.setdefault((self.path, session_id), threading.RLock())
        with lock:
            yield

    def load(self, session_id: str) -> State | None:
        with self.connect() as c:
            row = c.execute("SELECT state FROM sessions WHERE id=?", (session_id,)).fetchone()
        return State.model_validate_json(row[0]) if row else None

    def save(self, state: State) -> None:
        state.revision += 1
        with self.connect() as c:
            c.execute(
                "INSERT INTO sessions(id, state, updated) VALUES(?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET state=excluded.state, updated=excluded.updated",
                (state.session_id, dumps(state), time.time()),
            )

    def put(self, state: State, kind: str, payload: dict) -> str:
        aid = uid(kind)
        with self.connect() as c:
            c.execute(
                "INSERT INTO artifacts(id, session_id, run_id, kind, payload, created) VALUES(?,?,?,?,?,?)",
                (aid, state.session_id, state.run_id, kind, dumps(payload), time.time()),
            )
        state.artifacts.append(aid)
        return aid

    def get(self, session_id: str, artifact_id: str) -> dict:
        with self.connect() as c:
            row = c.execute(
                "SELECT run_id, kind, payload FROM artifacts WHERE id=? AND session_id=?",
                (artifact_id, session_id),
            ).fetchone()
        if not row:
            raise ValueError("结果不存在或不属于该会话")
        return {"id": artifact_id, "run_id": row[0], "kind": row[1], **json.loads(row[2])}

    def event(self, state: State, event: dict) -> int:
        with self.connect() as c:
            cur = c.execute(
                "INSERT INTO events(session_id, run_id, event, created) VALUES(?,?,?,?)",
                (state.session_id, state.run_id, dumps(event), time.time()),
            )
            return int(cur.lastrowid)

    def events(self, session_id: str, after_id: int = 0) -> list[dict]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT id, run_id, event FROM events WHERE session_id=? AND id>? ORDER BY id",
                (session_id, after_id),
            ).fetchall()
        return [{"event_id": r[0], "run_id": r[1], **json.loads(r[2])} for r in rows]

    def add_feedback(
        self,
        *,
        question: str,
        corrected_sql: str,
        note: str = "",
        principal: str = "local_analyst",
        status: str = "approved",
    ) -> dict:
        fid = uid("fb")
        now = time.time()
        with self.connect() as c:
            c.execute(
                "INSERT INTO feedback_examples(id, question, corrected_sql, note, principal, status, created) "
                "VALUES(?,?,?,?,?,?,?)",
                (fid, question.strip(), corrected_sql.strip(), note.strip(), principal, status, now),
            )
        return {
            "id": fid,
            "question": question.strip(),
            "corrected_sql": corrected_sql.strip(),
            "note": note.strip(),
            "principal": principal,
            "status": status,
            "created": now,
        }

    def list_feedback(self, status: str | None = "approved", limit: int = 100) -> list[dict]:
        with self.connect() as c:
            if status:
                rows = c.execute(
                    "SELECT id, question, corrected_sql, note, principal, status, created "
                    "FROM feedback_examples WHERE status=? ORDER BY created DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT id, question, corrected_sql, note, principal, status, created "
                    "FROM feedback_examples ORDER BY created DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "id": r[0],
                "question": r[1],
                "corrected_sql": r[2],
                "note": r[3],
                "principal": r[4],
                "status": r[5],
                "created": r[6],
            }
            for r in rows
        ]

    def approve_feedback(self, feedback_id: str) -> dict | None:
        with self.connect() as c:
            c.execute("UPDATE feedback_examples SET status='approved' WHERE id=?", (feedback_id,))
            row = c.execute(
                "SELECT id, question, corrected_sql, note, principal, status, created FROM feedback_examples WHERE id=?",
                (feedback_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "question": row[1],
            "corrected_sql": row[2],
            "note": row[3],
            "principal": row[4],
            "status": row[5],
            "created": row[6],
        }

    def save_skill(self, *, skill_id: str, name: str, description: str, kind: str, blueprint: dict, owner: str) -> dict:
        now = time.time()
        with self.connect() as c:
            c.execute(
                "INSERT INTO analytical_skills(id, name, description, kind, blueprint, owner, created) VALUES(?,?,?,?,?,?,?)",
                (skill_id, name.strip(), description.strip(), kind, dumps(blueprint), owner, now),
            )
        return {
            "id": skill_id,
            "name": name.strip(),
            "description": description.strip(),
            "kind": kind,
            "blueprint": blueprint,
            "owner": owner,
            "created": now,
        }

    def get_skill(self, skill_id: str) -> dict | None:
        with self.connect() as c:
            row = c.execute(
                "SELECT id, name, description, kind, blueprint, owner, created FROM analytical_skills WHERE id=?",
                (skill_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "name": row[1],
            "description": row[2],
            "kind": row[3],
            "blueprint": json.loads(row[4]),
            "owner": row[5],
            "created": row[6],
        }

    def list_skills(self, limit: int = 50) -> list[dict]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT id, name, description, kind, blueprint, owner, created "
                "FROM analytical_skills ORDER BY created DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "name": r[1],
                "description": r[2],
                "kind": r[3],
                "blueprint": json.loads(r[4]),
                "owner": r[5],
                "created": r[6],
            }
            for r in rows
        ]

    # ── Proactive Sentinel & Business Ontology Persistence ──

    def find_alert_by_dedup(self, dedup_key: str) -> dict | None:
        with self.connect() as c:
            row = c.execute(
                "SELECT payload FROM proactive_alerts WHERE dedup_key=?",
                (dedup_key,),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_alert(self, alert: dict) -> dict:
        with self.connect() as c:
            c.execute(
                "INSERT INTO proactive_alerts(id, run_id, monitor_id, principal, alert_type, severity, status, dedup_key, payload, created, updated) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(dedup_key) DO UPDATE SET "
                "id=excluded.id, run_id=excluded.run_id, alert_type=excluded.alert_type, severity=excluded.severity, "
                "status=excluded.status, payload=excluded.payload, updated=excluded.updated",
                (
                    alert["id"],
                    alert["run_id"],
                    alert["monitor_id"],
                    alert["principal"],
                    alert["alert_type"],
                    alert["severity"],
                    alert["status"],
                    alert["dedup_key"],
                    dumps(alert),
                    alert["created"],
                    alert["updated"],
                ),
            )
        return alert

    def get_alert(self, alert_id: str) -> dict | None:
        with self.connect() as c:
            row = c.execute("SELECT payload FROM proactive_alerts WHERE id=?", (alert_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list_alerts(
        self,
        *,
        principal: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list[Any] = []
        if principal and principal != "hq_analyst":
            clauses.append("principal=?")
            params.append(principal)
        if status:
            clauses.append("status=?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.connect() as c:
            rows = c.execute(
                f"SELECT payload FROM proactive_alerts {where} ORDER BY created DESC LIMIT ?",
                params,
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def record_proactive_run(self, *, run_id: str, trigger: str, status: str, summary: dict) -> dict:
        now = time.time()
        with self.connect() as c:
            c.execute(
                "INSERT INTO proactive_runs(id, trigger, status, summary, created) VALUES(?,?,?,?,?)",
                (run_id, trigger, status, dumps(summary), now),
            )
        return {"id": run_id, "trigger": trigger, "status": status, "summary": summary, "created": now}

    def list_proactive_runs(self, limit: int = 20) -> list[dict]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT id, trigger, status, summary, created FROM proactive_runs ORDER BY created DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"id": r[0], "trigger": r[1], "status": r[2], "summary": json.loads(r[3]), "created": r[4]}
            for r in rows
        ]

    def save_ontology_event(self, event: dict) -> dict:
        now = time.time()
        with self.connect() as c:
            c.execute(
                "INSERT INTO ontology_events(id, name, payload, created) VALUES(?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET name=excluded.name, payload=excluded.payload",
                (event["id"], event["name"], dumps(event), now),
            )
        return event

    def list_ontology_events(self) -> list[dict]:
        with self.connect() as c:
            rows = c.execute("SELECT payload FROM ontology_events ORDER BY created DESC").fetchall()
        return [json.loads(r[0]) for r in rows]

    def save_outbox_receipt(self, receipt: dict) -> dict:
        with self.connect() as c:
            c.execute(
                "INSERT INTO notification_outbox(id, alert_id, channel, status, payload, created) VALUES(?,?,?,?,?,?)",
                (
                    receipt["id"],
                    receipt["alert_id"],
                    receipt["channel"],
                    receipt["status"],
                    dumps(receipt),
                    receipt["created"],
                ),
            )
        return receipt

    def list_outbox(self, *, alert_id: str | None = None, principal: str | None = None, limit: int = 50) -> list[dict]:
        clauses: list[str] = []
        params: list[Any] = []
        if alert_id:
            clauses.append("o.alert_id=?")
            params.append(alert_id)
        if principal and principal != "hq_analyst":
            clauses.append("a.principal=?")
            params.append(principal)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.connect() as c:
            rows = c.execute(
                f"SELECT o.payload FROM notification_outbox o "
                f"LEFT JOIN proactive_alerts a ON a.id = o.alert_id "
                f"{where} ORDER BY o.created DESC LIMIT ?",
                params,
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    # ── Executive Briefings, Subscriptions & Feishu Thread Context ──

    def save_briefing(self, report: dict) -> dict:
        with self.connect() as c:
            c.execute(
                "INSERT INTO executive_briefings(id, principal, period_label, payload, created) "
                "VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                (
                    report["id"],
                    report["principal"],
                    report["period_label"],
                    dumps(report),
                    report["created"],
                ),
            )
        return report

    def get_briefing(self, report_id: str) -> dict | None:
        with self.connect() as c:
            row = c.execute("SELECT payload FROM executive_briefings WHERE id=?", (report_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list_briefings(self, *, principal: str | None = None, limit: int = 30) -> list[dict]:
        clauses: list[str] = []
        params: list[Any] = []
        if principal and principal != "hq_analyst":
            clauses.append("principal=?")
            params.append(principal)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.connect() as c:
            rows = c.execute(
                f"SELECT payload FROM executive_briefings {where} ORDER BY created DESC LIMIT ?",
                params,
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def save_subscription(self, sub: dict) -> dict:
        with self.connect() as c:
            c.execute(
                "INSERT INTO briefing_subscriptions(id, name, principal, payload, created) "
                "VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name, payload=excluded.payload",
                (sub["id"], sub["name"], sub["principal"], dumps(sub), sub["created"]),
            )
        return sub

    def list_subscriptions(self, *, principal: str | None = None) -> list[dict]:
        clauses: list[str] = []
        params: list[Any] = []
        if principal and principal != "hq_analyst":
            clauses.append("principal=?")
            params.append(principal)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as c:
            rows = c.execute(
                f"SELECT payload FROM briefing_subscriptions {where} ORDER BY created DESC",
                params,
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def bind_feishu_thread(
        self,
        *,
        thread_id: str,
        principal: str,
        session_id: str,
        context: dict,
        alert_id: str | None = None,
        report_id: str | None = None,
    ) -> dict:
        now = time.time()
        with self.connect() as c:
            c.execute(
                "INSERT INTO feishu_threads(thread_id, alert_id, report_id, principal, session_id, context, updated) "
                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(thread_id) DO UPDATE SET "
                "context=excluded.context, updated=excluded.updated",
                (thread_id, alert_id, report_id, principal, session_id, dumps(context), now),
            )
        return {
            "thread_id": thread_id,
            "alert_id": alert_id,
            "report_id": report_id,
            "principal": principal,
            "session_id": session_id,
            "context": context,
            "updated": now,
        }

    def get_feishu_thread(self, thread_id: str) -> dict | None:
        with self.connect() as c:
            row = c.execute(
                "SELECT thread_id, alert_id, report_id, principal, session_id, context, updated "
                "FROM feishu_threads WHERE thread_id=?",
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "thread_id": row[0],
            "alert_id": row[1],
            "report_id": row[2],
            "principal": row[3],
            "session_id": row[4],
            "context": json.loads(row[5]),
            "updated": row[6],
        }

    def mark_feishu_event_seen(self, event_id: str) -> bool:
        """Return True if event_id is new and recorded; False if already processed."""
        if not event_id:
            return True
        with self.connect() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO feishu_processed_events(event_id, created) VALUES(?,?)",
                (event_id, time.time()),
            )
            return cur.rowcount == 1

    # --- Phase 1: Per-step Checkpoints, Tool Idempotency & Trace Spans ---

    def save_checkpoint(self, state: State, node: str = "step") -> int:
        now = time.time()
        with self.connect() as c:
            cur = c.execute(
                "INSERT INTO run_checkpoints(run_id, session_id, step, node, status, state, created) "
                "VALUES(?,?,?,?,?,?,?)",
                (state.run_id, state.session_id, state.steps, node, str(state.status), dumps(state), now),
            )
            return int(cur.lastrowid)

    def latest_checkpoint(self, session_id: str, run_id: str | None = None) -> tuple[State, dict] | None:
        with self.connect() as c:
            if run_id:
                row = c.execute(
                    "SELECT id, run_id, step, node, status, state, created FROM run_checkpoints "
                    "WHERE session_id=? AND run_id=? ORDER BY step DESC, id DESC LIMIT 1",
                    (session_id, run_id),
                ).fetchone()
            else:
                row = c.execute(
                    "SELECT id, run_id, step, node, status, state, created FROM run_checkpoints "
                    "WHERE session_id=? ORDER BY id DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
        if not row:
            return None
        meta = {
            "checkpoint_id": row[0],
            "run_id": row[1],
            "step": row[2],
            "node": row[3],
            "status": row[4],
            "created": row[6],
        }
        return State.model_validate_json(row[5]), meta

    def list_checkpoints(self, session_id: str, run_id: str | None = None, limit: int = 50) -> list[dict]:
        with self.connect() as c:
            if run_id:
                rows = c.execute(
                    "SELECT id, run_id, step, node, status, created FROM run_checkpoints "
                    "WHERE session_id=? AND run_id=? ORDER BY id DESC LIMIT ?",
                    (session_id, run_id, limit),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT id, run_id, step, node, status, created FROM run_checkpoints "
                    "WHERE session_id=? ORDER BY id DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
        return [
            {
                "checkpoint_id": r[0],
                "run_id": r[1],
                "step": r[2],
                "node": r[3],
                "status": r[4],
                "created": r[5],
            }
            for r in rows
        ]

    def get_idempotent_result(self, idempotency_key: str) -> dict | None:
        with self.connect() as c:
            row = c.execute(
                "SELECT payload FROM tool_idempotency WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put_idempotent_result(
        self,
        idempotency_key: str,
        *,
        session_id: str,
        run_id: str,
        tool_name: str,
        payload: dict,
    ) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT OR IGNORE INTO tool_idempotency(idempotency_key, session_id, run_id, tool_name, payload, created) "
                "VALUES(?,?,?,?,?,?)",
                (idempotency_key, session_id, run_id, tool_name, dumps(payload), time.time()),
            )

    def record_span(self, span: dict) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO trace_spans("
                "span_id, trace_id, parent_span_id, session_id, run_id, name, status, duration_ms, attributes, created"
                ") VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    span["span_id"],
                    span["trace_id"],
                    span.get("parent_span_id"),
                    span["session_id"],
                    span["run_id"],
                    span["name"],
                    span.get("status", "ok"),
                    float(span.get("duration_ms", 0.0)),
                    dumps(span.get("attributes") or {}),
                    float(span.get("created", time.time())),
                ),
            )

    def list_spans(
        self,
        *,
        session_id: str | None = None,
        run_id: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id=?")
            params.append(session_id)
        if run_id:
            clauses.append("run_id=?")
            params.append(run_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        with self.connect() as c:
            rows = c.execute(
                f"SELECT span_id, trace_id, parent_span_id, session_id, run_id, name, status, duration_ms, attributes, created "
                f"FROM trace_spans {where} ORDER BY created ASC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [
            {
                "span_id": r[0],
                "trace_id": r[1],
                "parent_span_id": r[2],
                "session_id": r[3],
                "run_id": r[4],
                "name": r[5],
                "status": r[6],
                "duration_ms": r[7],
                "attributes": json.loads(r[8]),
                "created": r[9],
            }
            for r in rows
        ]
