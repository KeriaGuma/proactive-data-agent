"""Verifiable RSI Automated Semantic Layer Bootstrapper (Zero-Leakage).

Inspects ONLY the physical database itself (never questions or gold SQLs) through a 3-stage
grounded loop:
  Stage 1: Deterministic table grain + physical & implicit 1:N / 1:1 foreign-key discovery
           verified by real SQL containment and uniqueness queries.
  Stage 2: Column-level Data Quirks discovery (pseudo-null literals like 'null'/'N/A',
           non-ISO date formats, TEXT-stored numbers or unit-suffixed strings like '25 km',
           and frequency-ranked Top-K enum distributions).
  Stage 3: Controlled RSI synthesis (optional LLM table role summary) + executable
           counter-example verification (rejects M:N cartesian explosions before freezing
           to `auto_semantics.yaml`).
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import yaml

from chatbi.models import Model

_PSEUDO_NULL_TOKENS = ("null", "NULL", "Null", "none", "None", "NONE", "nan", "NaN", "NAN", "n/a", "N/A", "NA")
_PII_COL_RE = re.compile(r"(email|phone|mobile|address|zip|postal|ssn|passport|password|secret|token|message|comment)", re.I)

_DATE_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("ISO_DATETIME", re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?"), "Standard ISO timestamp; use strftime/substr(col,1,10)"),
    ("ISO_DATE", re.compile(r"^\d{4}-\d{2}-\d{2}$"), "Standard ISO date YYYY-MM-DD"),
    ("DMY_SLASH", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}"), "Non-ISO DD/MM/YYYY or MM/DD/YYYY; parse via substr/instr before range compare or ORDER BY"),
    ("DMY_DASH", re.compile(r"^\d{1,2}-\d{1,2}-\d{4}"), "Non-ISO DD-MM-YYYY; convert to YYYY-MM-DD before range compare"),
    ("COMPACT_YMD", re.compile(r"^(?:19|20)\d{6}$"), "Compact YYYYMMDD string/int; parse via substr(col,1,4)||'-'||substr(col,5,2)||'-'||substr(col,7,2)"),
]
_NUMERIC_STR_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_UNIT_NUM_RE = re.compile(r"^(?:[$€£¥]\s*)?-?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:km|m|kg|g|min|mins|minutes|sec|hrs|%|usd|brl|cm|mm|lbs|oz))?$", re.I)
_UNSAFE_EXPR_RE = re.compile(r"(;|--|/\*|\b(select|insert|update|delete|drop|alter|create|pragma|attach|detach|vacuum|reindex|union|with)\b)", re.I)
_ISO_DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _is_safe_sqlite_expr(expr: str) -> bool:
    s = (expr or "").strip()
    return bool(s) and len(s) <= 320 and not _UNSAFE_EXPR_RE.search(s)


def _quote(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _safe_exec(conn: sqlite3.Connection, sql: str, timeout_s: float = 3.0) -> list[tuple]:
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.set_progress_handler(None, 0)


def _norm_key_name(table: str, col: str) -> set[str]:
    """Generate canonical join-key signatures for implicit FK candidate pairing."""
    c = col.lower()
    t = table.lower()
    t_sing = t[:-1] if t.endswith("s") and len(t) > 3 else t
    sigs = {c}
    if c == "id":
        sigs.add(f"{t}_id")
        sigs.add(f"{t_sing}_id")
    elif c.startswith(f"{t}_"):
        sigs.add(c[len(t) + 1 :])
    elif c.startswith(f"{t_sing}_"):
        sigs.add(c[len(t_sing) + 1 :])
    return sigs


class AutoSemanticBootstrapper:
    """Zero-leakage verifiable RSI bootstrapper producing `auto_semantics.yaml` for any SQLite database."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        model: Model | None = None,
        sample_limit: int = 5000,
        fk_containment_threshold: float = 0.85,
        enable_llm_hypotheses: bool = True,
    ):
        self.db_path = Path(db_path)
        self.model = model
        self.sample_limit = sample_limit
        self.fk_containment_threshold = fk_containment_threshold
        self.enable_llm_hypotheses = enable_llm_hypotheses

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=10.0)

    def _discover_tables_and_pks(self, conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
        tbl_rows = _safe_exec(
            conn,
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            timeout_s=5.0,
        )
        tables: dict[str, dict[str, Any]] = {}
        for tname, ddl in tbl_rows:
            cols_info = _safe_exec(conn, f"PRAGMA table_info({_quote(tname)})", timeout_s=3.0)
            fk_info = _safe_exec(conn, f"PRAGMA foreign_key_list({_quote(tname)})", timeout_s=3.0)
            try:
                row_count = int(_safe_exec(conn, f"SELECT COUNT(*) FROM {_quote(tname)}", timeout_s=3.0)[0][0])
            except Exception:
                row_count = 0

            cols = [
                {
                    "name": r[1],
                    "type": str(r[2] or "").upper(),
                    "notnull": bool(r[3]),
                    "pk": bool(r[5]),
                }
                for r in cols_info
            ]
            declared_pks = [c["name"] for c in cols if c["pk"]]
            physical_fks = [
                {
                    "column": r[3],
                    "target_table": r[2],
                    "target_column": r[4],
                    "source": "physical_fk",
                }
                for r in fk_info
                if r[2] and r[3] and r[4]
            ]

            # Empirically verify single-column candidate primary key when none is declared
            verified_pk: list[str] = list(declared_pks)
            if not verified_pk and row_count > 0:
                candidates = [
                    c["name"]
                    for c in cols[:6]
                    if c["name"].lower() == "id"
                    or c["name"].lower().endswith("_id")
                    or c["name"].lower().endswith("id")
                    or c["name"].lower().endswith("_code")
                ]
                for cand in candidates[:4]:
                    try:
                        res = _safe_exec(
                            conn,
                            f"SELECT COUNT({_quote(cand)}), COUNT(DISTINCT {_quote(cand)}) FROM {_quote(tname)}",
                            timeout_s=2.5,
                        )
                        non_null, distinct = int(res[0][0]), int(res[0][1])
                        if non_null == row_count and distinct == row_count:
                            verified_pk = [cand]
                            break
                    except Exception:
                        continue

            tables[tname] = {
                "table": tname,
                "row_count": row_count,
                "ddl": ddl or "",
                "columns": cols,
                "primary_key": verified_pk,
                "physical_fks": physical_fks,
                "implicit_fks": [],
                "data_quirks": [],
                "top_enums": {},
                "sample_rows": [],
            }
        return tables

    def _discover_and_verify_implicit_fks(
        self,
        conn: sqlite3.Connection,
        tables: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Discover implicit FK links via SQL value containment + verify no M:N cartesian explosion."""
        # Index single-column verified unique keys across all tables
        pk_index: list[tuple[str, str, set[str]]] = []
        for tname, meta in tables.items():
            if meta["row_count"] <= 0:
                continue
            if len(meta["primary_key"]) == 1:
                pk_col = meta["primary_key"][0]
                pk_index.append((tname, pk_col, _norm_key_name(tname, pk_col)))

        rejected: list[dict[str, Any]] = []
        for child_name, child_meta in tables.items():
            if child_meta["row_count"] <= 0:
                continue
            existing_pairs = {(fk["column"].lower(), fk["target_table"].lower()) for fk in child_meta["physical_fks"]}
            for col in child_meta["columns"]:
                cname = col["name"]
                low = cname.lower()
                if not (low.endswith("_id") or low.endswith("id") or low.endswith("_code") or low in {"code", "key"}):
                    continue
                child_sigs = _norm_key_name(child_name, cname)
                for parent_name, parent_pk, parent_sigs in pk_index:
                    if parent_name == child_name:
                        continue
                    if (low, parent_name.lower()) in existing_pairs:
                        continue
                    # Require meaningful key name overlap (avoid random cross-joins on generic 'id' <-> 'id')
                    if low == "id" and parent_pk.lower() == "id":
                        continue
                    if not (child_sigs & parent_sigs):
                        continue

                    try:
                        # 1. Sampled SQL value containment & cardinality probe
                        probe_sql = (
                            f"WITH sample_c AS ("
                            f"  SELECT {_quote(cname)} AS k FROM {_quote(child_name)} "
                            f"  WHERE {_quote(cname)} IS NOT NULL LIMIT {self.sample_limit}"
                            f") "
                            f"SELECT COUNT(*) AS n_sample, "
                            f"       COUNT(DISTINCT s.k) AS n_distinct_c, "
                            f"       SUM(CASE WHEN p.{_quote(parent_pk)} IS NOT NULL THEN 1 ELSE 0 END) AS n_matched "
                            f"FROM sample_c s "
                            f"LEFT JOIN {_quote(parent_name)} p ON CAST(s.k AS TEXT) = CAST(p.{_quote(parent_pk)} AS TEXT)"
                        )
                        n_sample, n_distinct_c, n_matched = _safe_exec(conn, probe_sql, timeout_s=3.0)[0]
                        n_sample = int(n_sample or 0)
                        n_matched = int(n_matched or 0)
                        n_distinct_c = int(n_distinct_c or 0)
                        if n_sample == 0:
                            continue
                        containment = n_matched / n_sample
                        if containment < self.fk_containment_threshold:
                            continue

                        # 2. Counter-example verification: confirm JOIN does NOT fan out child rows (rejects M:N!)
                        verify_sql = (
                            f"WITH sample_c AS ("
                            f"  SELECT {_quote(cname)} AS k FROM {_quote(child_name)} "
                            f"  WHERE {_quote(cname)} IS NOT NULL LIMIT 1000"
                            f") "
                            f"SELECT (SELECT COUNT(*) FROM sample_c) AS base_cnt, "
                            f"       COUNT(*) AS joined_cnt "
                            f"FROM sample_c s "
                            f"JOIN {_quote(parent_name)} p ON CAST(s.k AS TEXT) = CAST(p.{_quote(parent_pk)} AS TEXT)"
                        )
                        base_cnt, joined_cnt = _safe_exec(conn, verify_sql, timeout_s=3.0)[0]
                        base_cnt, joined_cnt = int(base_cnt or 0), int(joined_cnt or 0)
                        if joined_cnt > base_cnt:
                            rejected.append(
                                {
                                    "from": f"{child_name}.{cname}",
                                    "to": f"{parent_name}.{parent_pk}",
                                    "reason": f"cartesian_fanout_detected({joined_cnt}>{base_cnt})",
                                }
                            )
                            continue

                        cardinality = "1:1" if n_distinct_c == n_sample and child_meta["row_count"] <= tables[parent_name]["row_count"] else "N:1"
                        child_meta["implicit_fks"].append(
                            {
                                "column": cname,
                                "target_table": parent_name,
                                "target_column": parent_pk,
                                "cardinality": cardinality,
                                "containment": round(containment, 3),
                                "source": "verified_implicit_fk",
                            }
                        )
                        existing_pairs.add((low, parent_name.lower()))
                    except Exception:
                        continue
        return rejected

    def _discover_data_quirks(self, conn: sqlite3.Connection, tables: dict[str, dict[str, Any]]) -> None:
        """Stage 2: Empirically detect pseudo-nulls, non-ISO dates, TEXT-stored numbers/units, and top enums."""
        pseudo_sql_list = ", ".join("'" + t.replace("'", "''") + "'" for t in _PSEUDO_NULL_TOKENS)

        for tname, meta in tables.items():
            if meta["row_count"] <= 0:
                continue
            # Grab 2 compact sample rows (skipping PII columns)
            try:
                cur = conn.execute(f"SELECT * FROM {_quote(tname)} LIMIT 2")
                col_names = [d[0] for d in (cur.description or [])]
                meta["sample_rows"] = [
                    {
                        c: ("[REDACTED_PII]" if _PII_COL_RE.search(c) else (str(v)[:60] if v is not None else None))
                        for c, v in zip(col_names, row)
                    }
                    for row in cur.fetchall()
                ]
            except Exception:
                pass

            for col in meta["columns"][:20]:
                cname = col["name"]
                dtype = col["type"]
                low = cname.lower()
                if _PII_COL_RE.search(cname):
                    continue
                is_text = any(tok in dtype for tok in ("CHAR", "TEXT", "CLOB", "STR", "")) or dtype == ""
                if not is_text:
                    continue

                # 2a. Detect pseudo-null string literals ('null', 'NaN', '', 'N/A')
                try:
                    p_cnt = int(
                        _safe_exec(
                            conn,
                            f"SELECT COUNT(*) FROM (SELECT {_quote(cname)} AS v FROM {_quote(tname)} LIMIT {self.sample_limit}) "
                            f"WHERE v IN ({pseudo_sql_list})",
                            timeout_s=2.0,
                        )[0][0]
                    )
                    if p_cnt > 0:
                        meta["data_quirks"].append(
                            {
                                "column": cname,
                                "kind": "pseudo_null_strings",
                                "detail": f"Column `{cname}` contains literal pseudo-null strings (e.g. 'null'/'NaN'/'', {p_cnt} in sample); filter them out explicitly instead of relying only on IS NOT NULL.",
                            }
                        )
                except Exception:
                    pass

                # 2b. Sample up to 30 distinct non-null values for pattern & enum detection
                try:
                    freq_rows = _safe_exec(
                        conn,
                        f"SELECT CAST({_quote(cname)} AS TEXT) AS v, COUNT(*) AS cnt "
                        f"FROM (SELECT {_quote(cname)} FROM {_quote(tname)} WHERE {_quote(cname)} IS NOT NULL LIMIT {self.sample_limit}) "
                        f"GROUP BY 1 ORDER BY cnt DESC LIMIT 25",
                        timeout_s=2.5,
                    )
                except Exception:
                    continue

                non_empty_vals = [(str(r[0]), int(r[1])) for r in freq_rows if r[0] is not None and str(r[0]) not in _PSEUDO_NULL_TOKENS]
                if not non_empty_vals:
                    continue
                sample_strs = [v for v, _ in non_empty_vals]

                # Top frequency-ranked enum distributions for low-cardinality categorical columns
                if not (low.endswith("_id") or low == "id") and len(freq_rows) <= 20 and all(len(v) <= 40 for v in sample_strs[:8]):
                    meta["top_enums"][cname] = [f"{v}({cnt})" for v, cnt in non_empty_vals[:8]]

                # 2c. Detect date formats
                for fmt_name, pat, advice in _DATE_PATTERNS:
                    hits = sum(1 for s in sample_strs[:15] if pat.match(s.strip()))
                    if hits >= max(1, int(0.7 * min(15, len(sample_strs)))):
                        if fmt_name not in {"ISO_DATE", "ISO_DATETIME"}:
                            meta["data_quirks"].append(
                                {
                                    "column": cname,
                                    "kind": f"non_iso_date:{fmt_name}",
                                    "detail": f"Column `{cname}` uses {fmt_name} format (sample: {sample_strs[0]!r}). {advice}.",
                                }
                            )
                        break

                # 2d. Detect TEXT columns storing numbers or unit-suffixed numbers (e.g. '25.5 km', '$12.30')
                if any(tok in dtype for tok in ("CHAR", "TEXT", "STR")) and not (low.endswith("_id") or low == "id" or "date" in low or "time" in low):
                    n_checked = min(15, len(sample_strs))
                    num_hits = sum(1 for s in sample_strs[:n_checked] if _NUMERIC_STR_RE.match(s.strip()))
                    unit_hits = sum(
                        1
                        for s in sample_strs[:n_checked]
                        if not _NUMERIC_STR_RE.match(s.strip()) and _UNIT_NUM_RE.match(s.strip()) and any(ch.isdigit() for ch in s)
                    )
                    if unit_hits >= max(1, int(0.5 * n_checked)):
                        meta["data_quirks"].append(
                            {
                                "column": cname,
                                "kind": "unit_suffixed_numeric_text",
                                "detail": f"TEXT column `{cname}` stores numbers with units/symbols (samples: {sample_strs[:3]}); strip units via REPLACE/SUBSTR and CAST(... AS REAL) before arithmetic or ORDER BY.",
                            }
                        )
                    elif num_hits >= max(1, int(0.8 * n_checked)):
                        meta["data_quirks"].append(
                            {
                                "column": cname,
                                "kind": "numeric_stored_as_text",
                                "detail": f"TEXT column `{cname}` stores numeric values as strings (samples: {sample_strs[:3]}); CAST(... AS REAL) before SUM/AVG/ORDER BY to avoid lexicographical sorting.",
                            }
                        )

    def _verify_composite_join(
        self,
        conn: sqlite3.Connection,
        tables: dict[str, dict[str, Any]],
        item: dict[str, Any],
        rejected: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        lt = str(item.get("left_table", "")).strip()
        rt = str(item.get("right_table", "")).strip()
        lcols = [str(c).strip() for c in (item.get("left_cols") or []) if str(c).strip()]
        rcols = [str(c).strip() for c in (item.get("right_cols") or []) if str(c).strip()]
        if lt not in tables or rt not in tables or lt == rt:
            rejected.append({"kind": "composite_join", "hypothesis": item, "reason": "unknown_or_same_table"})
            return None
        if len(lcols) < 2 or len(lcols) > 5 or len(lcols) != len(rcols):
            rejected.append({"kind": "composite_join", "hypothesis": item, "reason": "invalid_column_arity"})
            return None
        lvalid = {c["name"] for c in tables[lt]["columns"]}
        rvalid = {c["name"] for c in tables[rt]["columns"]}
        if not set(lcols).issubset(lvalid) or not set(rcols).issubset(rvalid):
            rejected.append({"kind": "composite_join", "hypothesis": item, "reason": "unknown_column"})
            return None

        sel_l = ", ".join(f"{_quote(c)} AS k{i}" for i, c in enumerate(lcols))
        not_null = " AND ".join(f"{_quote(c)} IS NOT NULL" for c in lcols)
        on_clause = " AND ".join(f"CAST(s.k{i} AS TEXT) = CAST(r.{_quote(rc)} AS TEXT)" for i, rc in enumerate(rcols))
        try:
            probe_sql = (
                f"WITH sample_l AS (SELECT {sel_l} FROM {_quote(lt)} WHERE {not_null} LIMIT 2000) "
                f"SELECT COUNT(*), SUM(CASE WHEN r.{_quote(rcols[0])} IS NOT NULL THEN 1 ELSE 0 END) "
                f"FROM sample_l s LEFT JOIN {_quote(rt)} r ON {on_clause}"
            )
            n_sample, n_matched = _safe_exec(conn, probe_sql, timeout_s=4.0)[0]
            n_sample, n_matched = int(n_sample or 0), int(n_matched or 0)
            if n_sample == 0:
                rejected.append({"kind": "composite_join", "hypothesis": item, "reason": "empty_sample"})
                return None
            containment = n_matched / n_sample
            if containment < 0.80:
                rejected.append({"kind": "composite_join", "hypothesis": item, "reason": f"low_containment({containment:.2f})"})
                return None

            fan_sql = (
                f"WITH sample_l AS (SELECT {sel_l} FROM {_quote(lt)} WHERE {not_null} LIMIT 1000) "
                f"SELECT (SELECT COUNT(*) FROM sample_l), COUNT(*) FROM sample_l s JOIN {_quote(rt)} r ON {on_clause}"
            )
            base_cnt, joined_cnt = _safe_exec(conn, fan_sql, timeout_s=4.0)[0]
            base_cnt, joined_cnt = int(base_cnt or 0), int(joined_cnt or 0)
            if base_cnt > 0 and joined_cnt > int(base_cnt * 1.05):
                rejected.append({"kind": "composite_join", "hypothesis": item, "reason": f"cartesian_fanout({joined_cnt}>{base_cnt})"})
                return None
        except Exception as exc:
            rejected.append({"kind": "composite_join", "hypothesis": item, "reason": f"sql_error:{type(exc).__name__}"})
            return None

        return {
            "left_table": lt,
            "left_cols": lcols,
            "right_table": rt,
            "right_cols": rcols,
            "containment": round(containment, 3),
            "note": str(item.get("note", ""))[:120],
            "source": "llm_proposed_sql_verified",
        }

    def _verify_grain_rule(
        self,
        conn: sqlite3.Connection,
        tables: dict[str, dict[str, Any]],
        item: dict[str, Any],
        rejected: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]] | None:
        kind = str(item.get("kind", "")).strip()
        guidance = str(item.get("guidance", "")).strip()[:160]
        if kind == "surrogate_vs_business_key":
            t = str(item.get("table", "")).strip()
            sc = str(item.get("surrogate_col", "")).strip()
            bc = str(item.get("business_col", "")).strip()
            if t not in tables or sc == bc:
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": "invalid_table_or_same_col"})
                return None
            valid = {c["name"] for c in tables[t]["columns"]}
            if sc not in valid or bc not in valid:
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": "unknown_column"})
                return None
            try:
                ds, db = _safe_exec(
                    conn,
                    f"SELECT COUNT(DISTINCT {_quote(sc)}), COUNT(DISTINCT {_quote(bc)}) FROM {_quote(t)} "
                    f"WHERE {_quote(sc)} IS NOT NULL AND {_quote(bc)} IS NOT NULL",
                    timeout_s=3.5,
                )[0]
                ds, db = int(ds or 0), int(db or 0)
            except Exception as exc:
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": f"sql_error:{type(exc).__name__}"})
                return None
            if not (ds > db > 0):
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": f"not_finer_grain({ds}<={db})"})
                return None
            return t, {
                "kind": kind,
                "surrogate_col": sc,
                "business_col": bc,
                "distinct_surrogate": ds,
                "distinct_business": db,
                "ratio": round(ds / db, 3),
                "guidance": guidance or f"Use `{bc}` (distinct={db}) for unique entity counts, NOT per-event surrogate `{sc}` (distinct={ds}).",
            }

        if kind == "multi_row_per_entity":
            t = str(item.get("table", "")).strip()
            ec = str(item.get("entity_col", "")).strip()
            if t not in tables:
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": "unknown_table"})
                return None
            valid = {c["name"] for c in tables[t]["columns"]}
            if ec not in valid:
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": "unknown_column"})
                return None
            try:
                tot, dist = _safe_exec(
                    conn,
                    f"SELECT COUNT(*), COUNT(DISTINCT {_quote(ec)}) FROM {_quote(t)} WHERE {_quote(ec)} IS NOT NULL",
                    timeout_s=3.5,
                )[0]
                tot, dist = int(tot or 0), int(dist or 0)
            except Exception as exc:
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": f"sql_error:{type(exc).__name__}"})
                return None
            if not (dist > 0 and tot > int(dist * 1.15)):
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": f"mostly_unique({tot}/{dist})"})
                return None
            return t, {
                "kind": kind,
                "entity_col": ec,
                "rows": tot,
                "distinct_entities": dist,
                "avg_rows_per_entity": round(tot / dist, 2),
                "guidance": guidance or f"`{t}` has ~{tot / dist:.1f} rows per `{ec}`; aggregate with SUM/COUNT GROUP BY `{ec}` for entity-level totals.",
            }

        if kind == "one_to_many_fanout":
            pt = str(item.get("parent_table", "")).strip()
            ct = str(item.get("child_table", "")).strip()
            kp = str(item.get("join_col_parent", "")).strip()
            kc = str(item.get("join_col_child", "")).strip()
            if pt not in tables or ct not in tables or pt == ct:
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": "invalid_parent_or_child_table"})
                return None
            pvalid = {c["name"] for c in tables[pt]["columns"]}
            cvalid = {c["name"] for c in tables[ct]["columns"]}
            if kp not in pvalid or kc not in cvalid:
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": "unknown_join_col"})
                return None
            try:
                tot_c, dist_c, max_c = _safe_exec(
                    conn,
                    f"SELECT SUM(cnt), COUNT(*), MAX(cnt) FROM ("
                    f"  SELECT {_quote(kc)} AS k, COUNT(*) AS cnt FROM {_quote(ct)} WHERE {_quote(kc)} IS NOT NULL GROUP BY {_quote(kc)}"
                    f")",
                    timeout_s=3.5,
                )[0]
                tot_c, dist_c, max_c = int(tot_c or 0), int(dist_c or 0), int(max_c or 0)
                if max_c <= 1 or dist_c == 0:
                    rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": f"no_fanout(max={max_c})"})
                    return None
                n_s, n_m = _safe_exec(
                    conn,
                    f"WITH s AS (SELECT {_quote(kc)} AS k FROM {_quote(ct)} WHERE {_quote(kc)} IS NOT NULL LIMIT 1000) "
                    f"SELECT COUNT(*), SUM(CASE WHEN p.{_quote(kp)} IS NOT NULL THEN 1 ELSE 0 END) "
                    f"FROM s LEFT JOIN {_quote(pt)} p ON CAST(s.k AS TEXT) = CAST(p.{_quote(kp)} AS TEXT)",
                    timeout_s=3.5,
                )[0]
                containment = int(n_m or 0) / max(1, int(n_s or 0))
                if containment < 0.80:
                    rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": f"low_parent_containment({containment:.2f})"})
                    return None
            except Exception as exc:
                rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": f"sql_error:{type(exc).__name__}"})
                return None
            return ct, {
                "kind": kind,
                "parent_table": pt,
                "child_table": ct,
                "join": f"{ct}.{kc} -> {pt}.{kp}",
                "avg_per_parent": round(tot_c / dist_c, 2),
                "max_per_parent": max_c,
                "guidance": guidance or f"1:N fanout ({ct}.{kc} has up to {max_c} rows per {pt}.{kp}); pre-aggregate `{ct}` by `{kc}` before joining `{pt}`.",
            }

        rejected.append({"kind": "grain_rule", "hypothesis": item, "reason": f"unsupported_kind:{kind}"})
        return None

    def _verify_cleaning_recipe(
        self,
        conn: sqlite3.Connection,
        tables: dict[str, dict[str, Any]],
        item: dict[str, Any],
        rejected: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]] | None:
        t = str(item.get("table", "")).strip()
        col = str(item.get("column", "")).strip()
        target_type = str(item.get("target_type", "numeric")).strip().lower()
        expr = str(item.get("sql_expr", "")).strip()
        if t not in tables or col not in {c["name"] for c in tables[t]["columns"]}:
            rejected.append({"kind": "cleaning_recipe", "hypothesis": item, "reason": "unknown_table_or_col"})
            return None
        if not _is_safe_sqlite_expr(expr):
            rejected.append({"kind": "cleaning_recipe", "hypothesis": item, "reason": "unsafe_or_empty_sql_expr"})
            return None

        pseudo_sql_list = ", ".join("'" + tok.replace("'", "''") + "'" for tok in _PSEUDO_NULL_TOKENS + ("",))
        try:
            rows = _safe_exec(
                conn,
                f"SELECT {_quote(col)} AS raw_v, ({expr}) AS parsed_v FROM {_quote(t)} "
                f"WHERE {_quote(col)} IS NOT NULL AND TRIM(CAST({_quote(col)} AS TEXT)) NOT IN ({pseudo_sql_list}) LIMIT 200",
                timeout_s=2.5,
            )
        except Exception as exc:
            rejected.append({"kind": "cleaning_recipe", "hypothesis": item, "reason": f"exec_error:{type(exc).__name__}"})
            return None
        if not rows:
            rejected.append({"kind": "cleaning_recipe", "hypothesis": item, "reason": "empty_non_null_sample"})
            return None

        valid_cnt = 0
        nonzero_raw_digits = 0
        nonzero_parsed = 0
        examples: list[str] = []
        seen_raw: set[str] = set()
        for raw_v, parsed_v in rows:
            raw_s = str(raw_v)
            if re.search(r"[1-9]", raw_s):
                nonzero_raw_digits += 1
            ok = False
            if parsed_v is not None:
                if target_type == "numeric":
                    if isinstance(parsed_v, (int, float)) and not isinstance(parsed_v, bool):
                        ok = True
                        if float(parsed_v) != 0.0:
                            nonzero_parsed += 1
                elif target_type == "date":
                    ok = bool(_ISO_DATE_PREFIX_RE.match(str(parsed_v).strip()))
                else:
                    ok = bool(str(parsed_v).strip())
            if ok:
                valid_cnt += 1
                if len(examples) < 2 and raw_s not in seen_raw:
                    seen_raw.add(raw_s)
                    examples.append(f"{raw_s!r} -> {parsed_v!r}")

        rate = valid_cnt / len(rows)
        if rate < 0.80:
            rejected.append({"kind": "cleaning_recipe", "hypothesis": item, "reason": f"low_parse_rate({rate:.2f})"})
            return None
        if target_type == "numeric" and nonzero_raw_digits >= 5 and nonzero_parsed == 0:
            rejected.append({"kind": "cleaning_recipe", "hypothesis": item, "reason": "cast_collapsed_to_zero"})
            return None

        return t, {
            "column": col,
            "target_type": target_type,
            "sql_expr": expr,
            "parse_rate": round(rate, 3),
            "verified_examples": examples,
            "guidance": str(item.get("guidance", "")).strip()[:140],
        }

    def _verify_value_semantics(
        self,
        conn: sqlite3.Connection,
        tables: dict[str, dict[str, Any]],
        item: dict[str, Any],
        rejected: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]] | None:
        t = str(item.get("table", "")).strip()
        col = str(item.get("column", "")).strip()
        claimed = [str(v) for v in (item.get("verified_values") or []) if v is not None][:8]
        guidance = str(item.get("guidance", "")).strip()[:160]
        if t not in tables or col not in {c["name"] for c in tables[t]["columns"]} or not claimed or not guidance:
            rejected.append({"kind": "value_semantics", "hypothesis": item, "reason": "invalid_spec"})
            return None
        present: list[str] = []
        for val in claimed:
            try:
                esc = val.replace("'", "''")
                c = _safe_exec(
                    conn,
                    f"SELECT 1 FROM {_quote(t)} WHERE CAST({_quote(col)} AS TEXT) = '{esc}' LIMIT 1",
                    timeout_s=1.5,
                )
                if c:
                    present.append(val)
            except Exception:
                continue
        if not present:
            rejected.append({"kind": "value_semantics", "hypothesis": item, "reason": "no_claimed_values_found_in_db"})
            return None
        return t, {"column": col, "verified_values": present, "guidance": guidance}

    def _propose_and_verify_llm_hypotheses(
        self,
        conn: sqlite3.Connection,
        tables: dict[str, dict[str, Any]],
        rejected: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Stage 3b (RSI v2): Flagship LLM proposes high-signal semantic hypotheses; SQLite executes & falsifies every one."""
        empty = {"composite_joins": [], "grain_rules": {}, "cleaning_recipes": {}, "value_semantics": {}}
        if self.model is None or not self.enable_llm_hypotheses or not tables:
            return empty

        compact_db: dict[str, Any] = {}
        for t, m in list(tables.items())[:35]:
            compact_db[t] = {
                "rows": m["row_count"],
                "pk": m["primary_key"],
                "cols": [f"{c['name']}:{c['type'] or 'ANY'}" for c in m["columns"][:18]],
                "fks": [f"{fk['column']}->{fk['target_table']}.{fk['target_column']}" for fk in (m["physical_fks"] + m["implicit_fks"])[:6]],
                "quirks": [f"{q['column']}:{q['kind']}" for q in m["data_quirks"][:5]],
                "enums": dict(list((m.get("top_enums") or {}).items())[:5]),
                "samples": (m.get("sample_rows") or [])[:2],
            }

        prompt = (
            "You are an autonomous data warehouse auditor performing Verifiable Recursive Self-Improvement (RSI).\n"
            "Inspect ONLY the empirical SQLite schema, sample rows, and stats below. Propose ONLY non-obvious, "
            "HIGH-SIGNAL semantic rules that an SQL agent would otherwise get wrong. Every proposal will be tested "
            "by live SQLite queries and REJECTED if inaccurate.\n"
            "Return STRICT JSON with keys:\n"
            "1. `composite_joins`: list (max 6) of multi-column joins (2..4 cols) not covered by single-col FKs:\n"
            "   {\"left_table\": str, \"left_cols\": [str,...], \"right_table\": str, \"right_cols\": [str,...], \"note\": str}\n"
            "2. `grain_rules`: list (max 8) of entity grain / 1:N fanout traps:\n"
            "   - {\"kind\": \"surrogate_vs_business_key\", \"table\": str, \"surrogate_col\": str, \"business_col\": str, \"guidance\": str}\n"
            "   - {\"kind\": \"multi_row_per_entity\", \"table\": str, \"entity_col\": str, \"guidance\": str}\n"
            "   - {\"kind\": \"one_to_many_fanout\", \"parent_table\": str, \"child_table\": str, \"join_col_parent\": str, \"join_col_child\": str, \"guidance\": str}\n"
            "3. `cleaning_recipes`: list (max 6) of SQLite scalar expressions for genuinely dirty columns (non-ISO dates -> YYYY-MM-DD, unit-suffixed numbers/durations -> numeric):\n"
            "   {\"table\": str, \"column\": str, \"target_type\": \"numeric\"|\"date\"|\"clean_text\", \"sql_expr\": str, \"guidance\": str}\n"
            "   (sql_expr must be a pure SQLite expression referencing the column name directly, NO SELECT/subqueries.)\n"
            "4. `value_semantics`: list (max 6) of tricky status/code/flag columns (only if non-obvious):\n"
            "   {\"table\": str, \"column\": str, \"verified_values\": [str,...], \"guidance\": str}\n"
            "Keep lists sparse, surgical, and concise (each `note`/`guidance` <= 25 words). Omit obvious single-col joins or clean columns. Return ONLY valid raw JSON (no markdown fences).\n\n"
            + json.dumps(compact_db, ensure_ascii=False)
        )
        try:
            rep = self.model.complete([{"role": "user", "content": prompt}], [], max_tokens=4096, timeout=90.0)
            raw = str((rep.message or {}).get("content", "")).strip()
            m = re.search(r"\{[\s\S]*\}", raw)
            if not m:
                return empty
            parsed = json.loads(m.group(0))
            if not isinstance(parsed, dict):
                return empty
        except Exception as exc:
            rejected.append({"kind": "llm_proposal", "reason": f"proposal_failed:{type(exc).__name__}"})
            return empty

        out_comp: list[dict[str, Any]] = []
        seen_comp: set[tuple[str, tuple[str, ...], str, tuple[str, ...]]] = set()
        for item in (parsed.get("composite_joins") or [])[:8]:
            if not isinstance(item, dict):
                continue
            v = self._verify_composite_join(conn, tables, item, rejected)
            if v:
                sig = (v["left_table"], tuple(v["left_cols"]), v["right_table"], tuple(v["right_cols"]))
                if sig not in seen_comp:
                    seen_comp.add(sig)
                    out_comp.append(v)

        out_grain: dict[str, list[dict[str, Any]]] = {}
        for item in (parsed.get("grain_rules") or [])[:10]:
            if not isinstance(item, dict):
                continue
            res = self._verify_grain_rule(conn, tables, item, rejected)
            if res:
                tname, rule = res
                out_grain.setdefault(tname, []).append(rule)

        out_clean: dict[str, list[dict[str, Any]]] = {}
        for item in (parsed.get("cleaning_recipes") or [])[:8]:
            if not isinstance(item, dict):
                continue
            res = self._verify_cleaning_recipe(conn, tables, item, rejected)
            if res:
                tname, rec = res
                out_clean.setdefault(tname, []).append(rec)

        out_val: dict[str, list[dict[str, Any]]] = {}
        for item in (parsed.get("value_semantics") or [])[:8]:
            if not isinstance(item, dict):
                continue
            res = self._verify_value_semantics(conn, tables, item, rejected)
            if res:
                tname, sem = res
                out_val.setdefault(tname, []).append(sem)

        return {
            "composite_joins": out_comp,
            "grain_rules": out_grain,
            "cleaning_recipes": out_clean,
            "value_semantics": out_val,
        }

    def bootstrap(self, *, save_yaml: Path | None = None) -> dict[str, Any]:
        """Run full 3-stage verifiable RSI semantic bootstrapping on the SQLite database."""
        t0 = time.monotonic()
        conn = self._connect()
        try:
            tables = self._discover_tables_and_pks(conn)
            rejected_hypotheses = self._discover_and_verify_implicit_fks(conn, tables)
            self._discover_data_quirks(conn, tables)
            llm_verified = self._propose_and_verify_llm_hypotheses(conn, tables, rejected_hypotheses)
        finally:
            conn.close()

        entities: dict[str, Any] = {}
        total_implicit_fks = 0
        total_quirks = 0
        total_grain = 0
        total_recipes = 0
        total_val_sem = 0
        for tname, m in tables.items():
            all_fks = m["physical_fks"] + m["implicit_fks"]
            total_implicit_fks += len(m["implicit_fks"])
            total_quirks += len(m["data_quirks"])
            g_rules = llm_verified["grain_rules"].get(tname, [])
            c_recipes = llm_verified["cleaning_recipes"].get(tname, [])
            v_sems = llm_verified["value_semantics"].get(tname, [])
            total_grain += len(g_rules)
            total_recipes += len(c_recipes)
            total_val_sem += len(v_sems)
            has_many_to_one = any(fk.get("cardinality") == "N:1" or fk.get("source") == "physical_fk" for fk in all_fks)
            entities[tname] = {
                "table": tname,
                "row_count": m["row_count"],
                "role": "one_to_many_fact" if has_many_to_one else "dimension_or_root",
                "primary_key": m["primary_key"],
                "foreign_keys": all_fks,
                "data_quirks": m["data_quirks"],
                "grain_rules": g_rules,
                "cleaning_recipes": c_recipes,
                "value_semantics": v_sems,
                "top_enums": m["top_enums"],
                "sample_rows": m["sample_rows"],
            }

        version = "auto-rsi-v2" if (self.model is not None and self.enable_llm_hypotheses) else "auto-rsi-v1"
        result = {
            "version": version,
            "database": self.db_path.stem,
            "stats": {
                "table_count": len(entities),
                "verified_implicit_fks": total_implicit_fks,
                "verified_composite_joins": len(llm_verified["composite_joins"]),
                "verified_grain_rules": total_grain,
                "verified_cleaning_recipes": total_recipes,
                "verified_value_semantics": total_val_sem,
                "rejected_hypotheses_count": len(rejected_hypotheses),
                "detected_data_quirks": total_quirks,
                "elapsed_s": round(time.monotonic() - t0, 2),
            },
            "composite_joins": llm_verified["composite_joins"],
            "rejected_hypotheses": rejected_hypotheses,
            "entities": entities,
        }
        if save_yaml is not None:
            save_yaml.parent.mkdir(parents=True, exist_ok=True)
            save_yaml.write_text(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return result


def render_semantic_cards_for_prompt(semantic_doc: dict[str, Any], table_names: list[str]) -> str:
    """Format verified auto_semantics.yaml cards surgically & concisely (high signal, zero context bloat)."""
    entities = semantic_doc.get("entities", {})
    by_lower = {k.lower(): v for k, v in entities.items()}
    selected_lower = {t.lower() for t in table_names}
    is_v2 = str(semantic_doc.get("version", "")).startswith("auto-rsi-v2")
    lines: list[str] = []

    # 1. Cross-table verified composite joins strictly within the retrieved table set
    comp_joins = [
        cj
        for cj in (semantic_doc.get("composite_joins") or [])
        if str(cj.get("left_table", "")).lower() in selected_lower
        and str(cj.get("right_table", "")).lower() in selected_lower
    ]
    if comp_joins:
        cj_strs = [
            f"{cj['left_table']}({','.join(cj['left_cols'])}) = {cj['right_table']}({','.join(cj['right_cols'])})"
            + (f" [{cj['note']}]" if cj.get("note") else "")
            for cj in comp_joins[:5]
        ]
        lines.append("- VERIFIED_COMPOSITE_JOINS: " + " | ".join(cj_strs))

    # 2. Per-table surgical cards
    for tname in table_names:
        ent = entities.get(tname) or by_lower.get(tname.lower())
        if not ent:
            continue
        pk = ", ".join(ent.get("primary_key") or []) or "none"
        raw_fks = ent.get("foreign_keys") or []
        # In v2 surgical mode, prioritize non-obvious joins (different col names) and cap at 4 to prevent bloat
        if is_v2:
            fks_filtered = [
                fk for fk in raw_fks
                if fk.get("target_table", "").lower() in selected_lower
                and (fk.get("column", "").lower() != fk.get("target_column", "").lower() or len(raw_fks) <= 3)
            ][:4]
        else:
            fks_filtered = raw_fks[:4]
        fks = [
            f"{fk['column']}->{fk['target_table']}.{fk['target_column']}({fk.get('cardinality', 'FK')})"
            for fk in fks_filtered
        ]
        lines.append(f"- Table `{ent['table']}` (rows={ent['row_count']}, pk=[{pk}]):")
        if fks:
            lines.append(f"  verified_joins: {'; '.join(fks)}")
        if ent.get("grain_rules"):
            g_strs = [g.get("guidance", "") for g in ent["grain_rules"][:3] if g.get("guidance")]
            if g_strs:
                lines.append("  VERIFIED_GRAIN_TRAPS: " + " | ".join(g_strs))
        if ent.get("cleaning_recipes"):
            r_strs = [
                f"`{r['column']}` -> `{r['sql_expr']}` (proof: {', '.join(r.get('verified_examples') or [])})"
                for r in ent["cleaning_recipes"][:3]
            ]
            lines.append("  VERIFIED_SQL_RECIPES: " + " | ".join(r_strs))
        if ent.get("value_semantics"):
            v_strs = [
                f"`{v['column']}` vals={v.get('verified_values')}: {v.get('guidance')}"
                for v in ent["value_semantics"][:3]
            ]
            lines.append("  VERIFIED_VALUE_SEMANTICS: " + " | ".join(v_strs))
        # Suppress deterministic quirks already covered by a verified SQL recipe on the same column
        recipe_cols = {r["column"] for r in (ent.get("cleaning_recipes") or [])}
        quirks = [q for q in (ent.get("data_quirks") or []) if q.get("column") not in recipe_cols][:4]
        if quirks:
            quirk_strs = [f"[{q['kind']}] `{q['column']}`: {q['detail']}" for q in quirks]
            lines.append("  DATA_QUIRKS_WARNINGS: " + " | ".join(quirk_strs))
        if ent.get("top_enums"):
            lines.append("  top_enums: " + json.dumps(ent["top_enums"], ensure_ascii=False))
        if ent.get("sample_rows"):
            lines.append("  sample_rows: " + json.dumps(ent["sample_rows"], ensure_ascii=False))
    return "\n".join(lines)


def render_rsi_directory_index(semantic_doc: dict[str, Any], table_names: list[str]) -> str:
    """Render an ultra-compact (~50 token) progressive-disclosure index of available Pull-mode RSI semantics.

    Deliberately omits prose and column names to prevent Context Tax and column anchoring bias; the agent
    pulls exact verified rules only when needed via `lookup_verified_semantics(table, columns)`.
    """
    entities = semantic_doc.get("entities") or {}
    by_lower = {k.lower(): v for k, v in entities.items()}
    comp_joins = semantic_doc.get("composite_joins") or []
    entries: list[str] = []
    for tname in table_names:
        ent = entities.get(tname) or by_lower.get(tname.lower())
        if not ent:
            continue
        real_name = ent["table"]
        low = real_name.lower()
        tags: list[str] = []
        n_cj = sum(
            1
            for cj in comp_joins
            if str(cj.get("left_table", "")).lower() == low or str(cj.get("right_table", "")).lower() == low
        )
        if n_cj:
            tags.append(f"composite_joins:{n_cj}")
        if ent.get("grain_rules"):
            tags.append(f"grain_traps:{len(ent['grain_rules'])}")
        if ent.get("cleaning_recipes"):
            tags.append(f"sql_recipes:{len(ent['cleaning_recipes'])}")
        if ent.get("value_semantics"):
            tags.append(f"value_codes:{len(ent['value_semantics'])}")
        if ent.get("data_quirks"):
            tags.append(f"quirks:{len(ent['data_quirks'])}")
        if tags:
            entries.append(f"{real_name}({', '.join(tags)})")
    if not entries:
        return ""
    return (
        "Optional SQL-verified semantic notes available on demand via `lookup_verified_semantics(table, columns)` "
        "(call ONLY if you suspect a grain/fanout trap, composite join, dirty column format, or opaque code): "
        + "; ".join(entries)
    )


def lookup_verified_semantics(
    semantic_doc: dict[str, Any],
    table: str,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    """Pull-mode deterministic lookup into verified RSI semantics for a single table and optional columns."""
    entities = semantic_doc.get("entities") or {}
    by_lower = {k.lower(): v for k, v in entities.items()}
    ent = entities.get(table) or by_lower.get(str(table or "").strip().lower())
    if not ent:
        return {
            "ok": False,
            "error": f"table `{table}` not found in verified semantics catalog",
            "available_tables": sorted(entities.keys())[:25],
        }

    real_name = ent["table"]
    low_t = real_name.lower()
    col_filter = {str(c).strip().lower() for c in (columns or []) if str(c).strip()}

    def _touches_cols(candidates: list[str]) -> bool:
        if not col_filter:
            return True
        return any(str(c).lower() in col_filter for c in candidates if c)

    comp_joins = [
        {
            "left": f"{cj['left_table']}({','.join(cj['left_cols'])})",
            "right": f"{cj['right_table']}({','.join(cj['right_cols'])})",
            "containment": cj.get("containment"),
            "note": cj.get("note", ""),
        }
        for cj in (semantic_doc.get("composite_joins") or [])
        if (str(cj.get("left_table", "")).lower() == low_t or str(cj.get("right_table", "")).lower() == low_t)
        and _touches_cols((cj.get("left_cols") or []) + (cj.get("right_cols") or []))
    ][:6]

    fks = [
        f"{fk['column']}->{fk['target_table']}.{fk['target_column']}({fk.get('cardinality', 'FK')})"
        for fk in (ent.get("foreign_keys") or [])
        if _touches_cols([fk.get("column", ""), fk.get("target_column", "")])
    ][:8]

    grain_rules = [
        g.get("guidance", "")
        for g in (ent.get("grain_rules") or [])
        if g.get("guidance")
        and _touches_cols(
            [
                g.get("surrogate_col", ""),
                g.get("business_col", ""),
                g.get("entity_col", ""),
                g.get("join_col_parent", ""),
                g.get("join_col_child", ""),
            ]
        )
    ][:6]

    cleaning_recipes = [
        {
            "column": r["column"],
            "target_type": r.get("target_type"),
            "sql_expr": r["sql_expr"],
            "verified_examples": r.get("verified_examples") or [],
            "guidance": r.get("guidance", ""),
        }
        for r in (ent.get("cleaning_recipes") or [])
        if _touches_cols([r.get("column", "")])
    ][:6]

    value_semantics = [
        {
            "column": v["column"],
            "verified_values": v.get("verified_values") or [],
            "guidance": v.get("guidance", ""),
        }
        for v in (ent.get("value_semantics") or [])
        if _touches_cols([v.get("column", "")])
    ][:6]

    recipe_cols = {r["column"].lower() for r in cleaning_recipes}
    quirks = [
        {"column": q["column"], "kind": q["kind"], "detail": q["detail"]}
        for q in (ent.get("data_quirks") or [])
        if _touches_cols([q.get("column", "")]) and q.get("column", "").lower() not in recipe_cols
    ][:6]

    res: dict[str, Any] = {
        "ok": True,
        "table": real_name,
        "row_count": ent.get("row_count"),
        "primary_key": ent.get("primary_key") or [],
    }
    if col_filter:
        res["filtered_columns"] = sorted(col_filter)
    if comp_joins:
        res["verified_composite_joins"] = comp_joins
    if fks:
        res["verified_foreign_keys"] = fks
    if grain_rules:
        res["verified_grain_traps"] = grain_rules
    if cleaning_recipes:
        res["verified_sql_recipes"] = cleaning_recipes
    if value_semantics:
        res["verified_value_semantics"] = value_semantics
    if quirks:
        res["data_quirks"] = quirks
    if len(res) <= (5 if col_filter else 4):
        res["note"] = "No special grain traps, cleaning recipes, or value quirks recorded for this table/columns."
    return res
