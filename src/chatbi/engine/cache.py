"""Deterministic execution-layer memoization keyed by normalized plan/AST, snapshot, and tenant scope."""
from __future__ import annotations

import json
import time

import sqlglot

from chatbi.contracts import TenantScope
from chatbi.engine.storage import Store, dumps, fingerprint


def canonicalize_sql(sql: str, dialect: str = "duckdb") -> str:
    try:
        return sqlglot.parse_one(sql, read=dialect).sql(dialect=dialect, normalize=True)
    except Exception:
        return " ".join(sql.split())


class ExecutionCache:
    """Content-addressed SQL/Plan cache invalidated automatically when data, semantics, or RLS scope changes."""

    def __init__(self, store: Store):
        self.store = store

    def make_key(
        self,
        *,
        kind: str,
        spec: dict | str,
        semantic_hash: str,
        data_identity: str | None,
        scope: TenantScope,
        dialect: str = "duckdb",
    ) -> str | None:
        if data_identity is None:
            return None  # Live warehouses without snapshot identity bypass cross-run caching.
        normalized = canonicalize_sql(spec, dialect) if isinstance(spec, str) else spec
        return fingerprint(
            {
                "kind": kind,
                "spec": normalized,
                "semantic_hash": semantic_hash,
                "data_identity": data_identity,
                "scope": {
                    "dimension": scope.dimension,
                    "allowed_values": sorted(set(scope.allowed_values)) if not scope.unrestricted else None,
                },
            }
        )

    def lookup(self, cache_key: str | None) -> dict | None:
        if not cache_key:
            return None
        with self.store.connect() as c:
            row = c.execute("SELECT payload FROM execution_cache WHERE cache_key=?", (cache_key,)).fetchone()
        if not row:
            return None
        obj = json.loads(row[0])
        types = obj.get("types") or []
        if types and obj.get("rows"):
            from decimal import Decimal
            dec_cols = {i for i, t in enumerate(types) if "DECIMAL" in t.upper() or "NUMERIC" in t.upper()}
            if dec_cols:
                obj["rows"] = [
                    [Decimal(v) if (idx in dec_cols and isinstance(v, str)) else v for idx, v in enumerate(r)]
                    for r in obj["rows"]
                ]
        return obj

    def put(self, cache_key: str | None, kind: str, payload: dict) -> None:
        if not cache_key:
            return
        with self.store.connect() as c:
            c.execute(
                "INSERT INTO execution_cache(cache_key, kind, payload, created) VALUES(?,?,?,?) "
                "ON CONFLICT(cache_key) DO UPDATE SET payload=excluded.payload, created=excluded.created",
                (cache_key, kind, dumps(payload), time.time()),
            )
