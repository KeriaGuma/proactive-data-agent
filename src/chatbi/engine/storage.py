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
