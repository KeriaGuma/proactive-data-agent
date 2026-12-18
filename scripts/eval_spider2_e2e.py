"""Spider 2.0-Lite End-to-End SQL Execution Accuracy (EX) Benchmark on Local SQLite Databases.

Pipeline per task:
  1. Hybrid RAG (BM25 + Alibaba Bailian text-embedding-v3 cached + RRF + FK closure) retrieves Top-K table DDLs
     plus any linked external_knowledge markdown document.
  2. Multi-step controlled ReAct loop (up to 5 steps) with read-only SQLite execution & self-repair.
  3. Strict Execution Accuracy (EX): executes both predicted SQL and official Gold SQL against the
     real local .sqlite database and compares result tables with numeric tolerance (column_mode='values').
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import sqlite3
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from chatbi.context.bm25 import BM25Index
from chatbi.context.embeddings import CachedEmbedder, FeatureHashEmbedder, HTTPEmbedder, cosine_similarity
from chatbi.context.hybrid_rag import (
    BailianReranker,
    HierarchicalTableRetriever,
    enrich_schema_graph_with_rsi,
    expand_fk_closure,
    reciprocal_rank_fusion,
)
from chatbi.contracts import Table
from chatbi.engine.storage import Store
from chatbi.guardrails.sanity import audit_execution_result
from chatbi.guardrails.semantics import PROJECT_ROOT
from chatbi.models import HTTPModel
from chatbi.ontology.bootstrapper import (
    lookup_verified_semantics,
    render_rsi_directory_index,
    render_semantic_cards_for_prompt,
)
from chatbi_eval.judge import compare

from eval_spider2_lite import SPIDER2_ROOT, load_spider2_local_schemas

COST_RMB_PER_1M = {
    "qwen-flash": (0.15, 1.50),
    "qwen-plus": (0.80, 2.00),
    "qwen-max": (2.40, 9.60),
    "qwen4-max": (2.40, 9.60),
    "qwen3.8-max": (2.40, 9.60),
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "run_sqlite_query",
            "description": "Execute a read-only SQLite SELECT/WITH query to inspect data or test candidate SQL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "Read-only SQLite SQL query."},
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_final_sql",
            "description": "Submit the final verified read-only SQLite query that directly answers the user's question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "Final read-only SQLite SQL query."},
                },
                "required": ["sql"],
            },
        },
    },
]

LOOKUP_SEMANTICS_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_verified_semantics",
        "description": (
            "Optional on-demand lookup of SQL-verified composite joins, grain/1:N fanout traps, "
            "SQLite cleaning recipes, and value semantics for a specific table (and optional columns). "
            "Call ONLY when you need to verify a tricky join, grain/fanout risk, dirty text format, or opaque code."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "table": {"type": "string", "description": "Exact table name to inspect."},
                "columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of specific column names relevant to your current question.",
                },
            },
            "required": ["table"],
        },
    },
}

GET_TABLE_DDL_TOOL = {
    "type": "function",
    "function": {
        "name": "get_table_ddl",
        "description": (
            "On-demand Tier-2 lookup of full DDL, sample rows, and enum values for a long-tail table "
            "listed in the Database Table Directory that is not yet expanded in context."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "table": {"type": "string", "description": "Exact table name from the database table directory."},
            },
            "required": ["table"],
        },
    },
}

SYS_PROMPT = """You are an enterprise Data Agent solving Spider 2.0-Lite SQLite tasks.
Rules:
1. Only write read-only SQLite SELECT/WITH queries grounded strictly in the provided table DDLs and external knowledge.
2. Call `run_sqlite_query` to test your query, inspect edge cases/column values, and fix any syntax or logic errors.
3. Once verified, immediately call `submit_final_sql` with the exact final SQL returning only the columns/rows requested by the user.
4. Always call exactly one tool per step."""


def _exec_sqlite_readonly(db_path: Path, sql: str, timeout_s: float = 15.0, max_rows: int = 2000) -> Table:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout_s)
    deadline = time.monotonic() + timeout_s

    def _progress_handler() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_progress_handler, 10_000)
    try:
        cur = conn.execute(sql)
        cols = [d[0] for d in (cur.description or [])]
        raw_rows = cur.fetchmany(max_rows + 1)
        complete = len(raw_rows) <= max_rows
        rows = [list(r) for r in raw_rows[:max_rows]]
        return Table(columns=cols, rows=rows, complete=complete)
    finally:
        conn.close()


def _norm_val(val: Any) -> Any:
    if isinstance(val, (float, Decimal)):
        return round(float(val), 2)
    if isinstance(val, int) and not isinstance(val, bool):
        return float(val)
    return val


def _col_vectors_match(pred_col: list[Any], gold_col: list[Any], ignore_order: bool) -> bool:
    """Match official Spider 2.0-Lite evaluate.py compare_pandas_table.vectors_match semantics."""
    if len(pred_col) != len(gold_col):
        return False

    def _official_norm(v: Any) -> Any:
        if v is None:
            return 0.0
        if isinstance(v, float) and math.isnan(v):
            return 0.0
        if isinstance(v, (int, float, Decimal)) and not isinstance(v, bool):
            return float(v)
        return str(v)

    p = [_official_norm(x) for x in pred_col]
    g = [_official_norm(x) for x in gold_col]
    if ignore_order:
        def _key(v: Any):
            if isinstance(v, (int, float)):
                return (0, float(v), "")
            return (1, 0.0, str(v))
        p = sorted(p, key=_key)
        g = sorted(g, key=_key)

    for a, b in zip(p, g):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if not math.isclose(float(a), float(b), abs_tol=1e-2):
                return False
        elif a != b:
            return False
    return True


def _compare_tables_spider2(
    actual: Table,
    expected: Table,
    *,
    condition_cols: list[int] | None = None,
    ignore_order: bool = True,
) -> dict[str, Any]:
    """Compare execution outputs using Spider 2.0 official condition_cols subset-column matching + strict EX."""
    if not actual.columns or not expected.columns:
        return {"passed": False, "strict_passed": False, "reason": "empty_schema"}
    if len(actual.rows) != len(expected.rows):
        return {
            "passed": False,
            "strict_passed": False,
            "reason": f"row_count({len(actual.rows)} vs {len(expected.rows)})",
        }

    # 1. Strict equal-column-count EX
    strict_passed = False
    if len(actual.columns) == len(expected.columns):
        a_norm = Table(columns=actual.columns, rows=[[_norm_val(x) for x in r] for r in actual.rows], complete=actual.complete)
        e_norm = Table(columns=expected.columns, rows=[[_norm_val(x) for x in r] for r in expected.rows], complete=expected.complete)
        strict_passed = bool(compare(a_norm, e_norm, ordered=not ignore_order, column_mode="values")["passed"])
        if strict_passed:
            return {"passed": True, "strict_passed": True, "reason": "matched_strict"}

    # 2. Official Spider 2.0 condition_cols subset-column matching (allows extra context columns in actual)
    flat_cond: list[int] = []
    if condition_cols:
        if isinstance(condition_cols[0], list):
            flat_cond = [int(c) for c in condition_cols[0] if isinstance(c, int) and 0 <= c < len(expected.columns)]
        else:
            flat_cond = [int(c) for c in condition_cols if isinstance(c, int) and 0 <= c < len(expected.columns)]
    target_indices = flat_cond if flat_cond else list(range(len(expected.columns)))

    if len(actual.columns) < len(target_indices):
        return {
            "passed": False,
            "strict_passed": False,
            "reason": f"col_count({len(actual.columns)} < {len(target_indices)})",
        }

    pred_cols = [[r[i] for r in actual.rows] for i in range(len(actual.columns))]
    gold_cols = [[r[i] for r in expected.rows] for i in target_indices]

    # Bipartite / greedy matching of each required gold column to a distinct predicted column
    used: set[int] = set()
    matched_map: list[int] = []
    for gcol in gold_cols:
        found = None
        for pi, pcol in enumerate(pred_cols):
            if pi in used:
                continue
            if _col_vectors_match(pcol, gcol, ignore_order=ignore_order):
                found = pi
                break
        if found is None:
            return {
                "passed": False,
                "strict_passed": False,
                "reason": "values" if len(actual.columns) == len(expected.columns) else f"values_or_col_subset({len(actual.columns)} vs {len(expected.columns)})",
            }
        used.add(found)
        matched_map.append(found)

    # Official Spider 2.0-Lite evaluate.py accepts when every required gold column vector matches a predicted column
    return {"passed": True, "strict_passed": strict_passed, "reason": "matched_official_condition_cols"}


def _retrieve_db_context(
    question: str,
    db_graph: dict[str, Any],
    embedder,
    top_k: int = 8,
) -> tuple[list[str], list[str]]:
    entities = db_graph["entities"]
    if len(entities) <= top_k:
        return [m["ddl"] for m in entities.values()], [m["table"] for m in entities.values()]
    ids = list(entities.keys())
    docs = [f"{entities[i]['table']} {' '.join(entities[i]['columns'])}" for i in ids]
    bm25 = BM25Index(ids, docs)
    b_scored = bm25.search(question, top_k=top_k * 2)
    vecs = embedder.embed(docs)
    qv = embedder.embed([question])[0]
    v_scored = sorted([(i, cosine_similarity(qv, v)) for i, v in zip(ids, vecs)], key=lambda x: (-x[1], x[0]))[: top_k * 2]
    fused = [tid for tid, _ in reciprocal_rank_fusion([b_scored, v_scored])[:top_k]]
    expanded = list(expand_fk_closure(fused, db_graph))[: top_k + 4]
    return [entities[t]["ddl"] for t in expanded if t in entities], [entities[t]["table"] for t in expanded if t in entities]


def _auto_profile_sqlite_tables(db_path: Path, table_names: list[str], max_sample_rows: int = 2) -> str:
    """Zero-leakage automated semantic bootstrapping: sample 2 rows + low-cardinality enums directly from SQLite."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    blocks: list[str] = []
    try:
        for tname in table_names:
            try:
                cur = conn.execute(f'SELECT * FROM "{tname}" LIMIT {max_sample_rows}')
                cols = [d[0] for d in (cur.description or [])]
                rows = cur.fetchall()
                enums: dict[str, list[str]] = {}
                for col in cols[:15]:
                    low = col.lower()
                    if low.endswith("_id") or low == "id":
                        continue
                    try:
                        c2 = conn.execute(
                            f'SELECT DISTINCT "{col}" FROM "{tname}" WHERE "{col}" IS NOT NULL LIMIT 16'
                        )
                        vals = [str(r[0]) for r in c2.fetchall() if r and r[0] is not None]
                        if 1 <= len(vals) <= 15 and all(len(v) <= 36 for v in vals[:6]):
                            enums[col] = vals[:6]
                    except Exception:
                        continue
                sample_preview = [
                    {c: (str(v)[:60] if v is not None else None) for c, v in zip(cols, r)}
                    for r in rows
                ]
                blocks.append(
                    f"- Table `{tname}`:\n"
                    f"  enums: {json.dumps(enums, ensure_ascii=False, sort_keys=True)}\n"
                    f"  sample_rows: {json.dumps(sample_preview, ensure_ascii=False, sort_keys=True)}"
                )
            except Exception:
                continue
    finally:
        conn.close()
    return "\n".join(blocks)


def _load_gold_csv(csv_path: Path) -> Table:
    """Load an official Spider 2.0-Lite gold/exec_result/*.csv with pandas-compatible column-wise numeric parsing."""
    with csv_path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as f:
        rows_raw = list(csv.reader(f))
    if not rows_raw:
        return Table(columns=[], rows=[], complete=True)
    cols = [str(c) for c in rows_raw[0]]
    body = [r for r in rows_raw[1:] if any(cell != "" for cell in r)]
    n_cols = len(cols)
    padded = [r[:n_cols] + [""] * max(0, n_cols - len(r)) for r in body]

    # Column-wise numeric inference matching pandas.read_csv semantics
    parsed_cols: list[list[Any]] = []
    for ci in range(n_cols):
        col_vals = [r[ci] for r in padded]
        numeric_ok = True
        converted: list[Any] = []
        for cell in col_vals:
            s = cell.strip()
            if s == "" or s.lower() in {"nan", "null", "none"}:
                converted.append(None)
                continue
            try:
                fv = float(s)
                if math.isnan(fv) or math.isinf(fv):
                    numeric_ok = False
                    break
                converted.append(fv)
            except ValueError:
                numeric_ok = False
                break
        if numeric_ok and any(v is not None for v in converted):
            parsed_cols.append(converted)
        else:
            parsed_cols.append([None if c.strip() == "" else c for c in col_vals])

    rows_out = [[parsed_cols[ci][ri] for ci in range(n_cols)] for ri in range(len(padded))]
    return Table(columns=cols, rows=rows_out, complete=True)


def _compare_multi_gold_spider2(
    actual: Table,
    gold_tables: list[Table],
    *,
    condition_cols: Any = None,
    ignore_order: bool = True,
) -> dict[str, Any]:
    """Compare against one or more official Spider 2.0-Lite gold variants (matches compare_multi_pandas_table)."""
    if not gold_tables:
        return {"passed": False, "strict_passed": False, "reason": "no_gold_table"}
    if len(gold_tables) == 1:
        return _compare_tables_spider2(actual, gold_tables[0], condition_cols=condition_cols, ignore_order=ignore_order)

    per_cond: list[Any]
    if isinstance(condition_cols, list) and len(condition_cols) == len(gold_tables) and all(isinstance(x, list) for x in condition_cols):
        per_cond = condition_cols
    else:
        per_cond = [condition_cols for _ in gold_tables]

    best_official: dict[str, Any] | None = None
    last_cmp: dict[str, Any] = {"passed": False, "strict_passed": False, "reason": "values"}
    for gtbl, cond in zip(gold_tables, per_cond):
        cmp = _compare_tables_spider2(actual, gtbl, condition_cols=cond, ignore_order=ignore_order)
        last_cmp = cmp
        if cmp.get("strict_passed"):
            return cmp
        if cmp.get("passed") and best_official is None:
            best_official = cmp
    return best_official or last_cmp


def _build_static_tier1_schema(
    db_name: str,
    db_graph: dict[str, Any],
    db_path: Path,
    *,
    with_auto_profile: bool = True,
    core_k: int = 8,
    full_threshold: int = 12,
) -> tuple[str, set[str]]:
    """Build a 100% query-independent, byte-deterministic Tier-1 domain schema prefix.

    All tables are ranked purely by static FK graph centrality + lexicographical tie-breaker;
    selected core tables are then serialized strictly in lexicographical order so every query
    hitting the same database shares an identical Breakpoint-1 prefix.
    """
    entities = db_graph["entities"]
    all_tids = sorted(entities.keys(), key=lambda tid: entities[tid]["table"].lower())
    all_names = [entities[tid]["table"] for tid in all_tids]

    if len(all_tids) <= full_threshold:
        core_tids = all_tids
    else:
        deg: dict[str, int] = {tid: 0 for tid in all_tids}
        for tid, meta in entities.items():
            fks = meta.get("foreign_keys") or []
            deg[tid] += len(fks)
            for fk in fks:
                tgt = str(fk.get("target_table", "")).lower()
                if tgt in deg:
                    deg[tgt] += 1
        ranked = sorted(all_tids, key=lambda tid: (-deg[tid], len(entities[tid].get("columns") or []), entities[tid]["table"].lower()))
        core_tids = sorted(ranked[:core_k], key=lambda tid: entities[tid]["table"].lower())

    core_names = [entities[tid]["table"] for tid in core_tids]
    core_ddls = [entities[tid]["ddl"] for tid in core_tids]
    # Static deterministic truncation for ultra-wide tables (> 4000 chars) without touching query
    core_ddls = [d if len(d) <= 4000 else d[:4000] + "\n-- [truncated wide table DDL]" for d in core_ddls]

    prof_block = _auto_profile_sqlite_tables(db_path, core_names) if with_auto_profile else ""
    prof_section = f"\n\n### Core Tables Data Profiles (Static Tier-1):\n{prof_block}" if prof_block else ""
    long_tail = [n for n in all_names if n not in set(core_names)]
    dir_line = (
        f"All Tables ({len(all_names)}): {', '.join(all_names)}"
        + (f"\nLong-tail tables available via `get_table_ddl`: {', '.join(long_tail)}" if long_tail else "")
    )
    tier1_text = (
        f"Database: {db_name}\n"
        f"{dir_line}\n\n"
        f"### Core Schema DDLs (Static Tier-1, {len(core_ddls)} tables):\n"
        + "\n\n".join(core_ddls)
        + prof_section
    )
    return tier1_text, {n.lower() for n in core_names}


def _apply_sliding_cache_control(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach Claude-Code/Codex-style 2-breakpoint sliding explicit cache without mutating history.

    Breakpoint 1: pinned on the static schema prefix (Message 1 Part 0, before Question) for cross-query reuse.
    Breakpoint 2: slides on the latest user/tool message frontier for 100% intra-task multi-turn prefix reuse.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        nm = dict(m)
        if isinstance(nm.get("content"), list):
            nm["content"] = [dict(p) if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in nm["content"]]
        out.append(nm)

    # Breakpoint 1: static schema block (part 0 of first user message)
    first_user_idx = next((idx for idx, m in enumerate(out) if m.get("role") == "user"), None)
    if first_user_idx is not None:
        c = out[first_user_idx].get("content")
        if isinstance(c, list) and c:
            c[0]["cache_control"] = {"type": "ephemeral"}
        elif isinstance(c, str):
            out[first_user_idx]["content"] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]

    # Breakpoint 2: latest user or tool message tail (sliding frontier)
    for idx in range(len(out) - 1, -1, -1):
        if out[idx].get("role") in ("user", "tool"):
            c = out[idx].get("content")
            if isinstance(c, str):
                out[idx]["content"] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]
            elif isinstance(c, list) and c:
                # If this is the first user message with 2 parts (schema + question), put BP2 on part[-1]
                if idx != first_user_idx or len(c) > 1:
                    c[-1]["cache_control"] = {"type": "ephemeral"}
            break
    return out


def _run_one_task(
    task: dict[str, Any],
    db_path: Path,
    ddls: list[str],
    gold_tables: list[Table],
    *,
    model_name: str,
    base_url: str,
    api_key: str,
    max_steps: int = 5,
    profile_block: str = "",
    use_sanity_check: bool = False,
    eval_cfg: dict[str, Any] | None = None,
    enable_thinking: bool = False,
    thinking_budget: int = 2048,
    rsi_doc: dict[str, Any] | None = None,
    rsi_index_line: str = "",
    explicit_cache: bool = False,
    tier1_static_block: str = "",
    db_graph: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model = HTTPModel(
        base_url=base_url,
        key=api_key,
        model=model_name,
        enable_thinking=enable_thinking,
        thinking_budget=thinking_budget if enable_thinking else None,
    )
    doc_block = ""
    if task.get("external_knowledge"):
        doc_path = SPIDER2_ROOT / "resource" / "documents" / task["external_knowledge"]
        if doc_path.exists():
            doc_block = f"\n\n### External Knowledge ({task['external_knowledge']}):\n" + doc_path.read_text(encoding="utf-8", errors="ignore")[:3000]

    prof_section = f"\n\n### Automated Data Profiles (Enums & Sample Rows):\n{profile_block}" if profile_block else ""
    idx_section = f"\n\n### Verified Semantics Directory (On-Demand Pull):\n{rsi_index_line}" if rsi_index_line else ""
    if explicit_cache and tier1_static_block:
        # Two-Tier Codex/Claude-Code Architecture:
        # Part 0 (Breakpoint 1): 100% query-independent static Tier-1 domain schema (cross-query 95%+ Step-1 cache hit)
        # Part 1 (Breakpoint 2): Query-specific Tier-2 long-tail delta tables + Question (never corrupts Tier-1 prefix)
        delta_parts: list[str] = []
        if ddls:
            delta_parts.append(f"### Retrieved Long-Tail Table DDLs (Tier-2 Delta, {len(ddls)} tables):\n" + "\n\n".join(ddls))
        if profile_block:
            delta_parts.append(f"### Long-Tail Tables Data Profiles:\n{profile_block}")
        if rsi_index_line:
            delta_parts.append(f"### Verified Semantics Directory (On-Demand Pull):\n{rsi_index_line}")
        delta_parts.append(f"### User Question:\n{task['question']}{doc_block}")
        question_block = "\n\n".join(delta_parts)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYS_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": tier1_static_block},
                    {"type": "text", "text": question_block},
                ],
            },
        ]
    elif explicit_cache:
        # Codex / Claude-Code ordering: static domain schema prefix FIRST (Part 0), volatile question LAST (Part 1)
        static_schema_block = (
            f"Database: {task['db']}\n\n"
            f"### Retrieved Table DDLs ({len(ddls)} tables):\n" + "\n\n".join(ddls) + prof_section + idx_section
        )
        question_block = f"### User Question:\n{task['question']}{doc_block}"
        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": static_schema_block},
                    {"type": "text", "text": question_block},
                ],
            },
        ]
    else:
        user_prompt = (
            f"Database: {task['db']}\n"
            f"Question: {task['question']}\n\n"
            f"### Retrieved Table DDLs ({len(ddls)} tables):\n" + "\n\n".join(ddls) + prof_section + idx_section + doc_block
        )
        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    t0 = time.monotonic()
    total_tokens = 0
    prompt_toks = 0
    comp_toks = 0
    cached_prompt_toks = 0
    step1_prompt_toks = 0
    step1_cached_toks = 0
    later_prompt_toks = 0
    later_cached_toks = 0
    final_sql: str | None = None
    last_good_sql: str | None = None
    sanity_reviewed_sqls: set[str] = set()
    lookup_calls: list[str] = []
    steps = 0
    error_msg: str | None = None

    time_limit = 240.0 if enable_thinking else 60.0
    tok_limit = 60_000 if enable_thinking else 28_000
    step_timeout = 90.0 if enable_thinking else 30.0
    step_max_tokens = 4096 if enable_thinking else 2048

    base_tools = (
        list(TOOLS_SCHEMA)
        + ([GET_TABLE_DDL_TOOL] if (explicit_cache and tier1_static_block and db_graph is not None) else [])
        + ([LOOKUP_SEMANTICS_TOOL] if rsi_doc is not None else [])
    )

    for step in range(1, max_steps + 1):
        steps = step
        if time.monotonic() - t0 > time_limit or total_tokens > tok_limit:
            error_msg = "budget_or_timeout"
            break
        # Dual-watermark graceful wrap-up: in explicit_cache mode, enforce STRICT append-only + immutable tool schema
        active_tools = base_tools
        if explicit_cache:
            if step == max_steps:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[FINAL STEP] This is your final step. Stop all exploration. "
                            "You MUST call `submit_final_sql` now with the complete final SQL (do NOT leave temporary LIMIT 10 debugging clauses)."
                        ),
                    }
                )
            elif step == max_steps - 1 and max_steps >= 3:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[SOFT WRAP-UP] Only 2 steps remain. Stop exploratory `LIMIT 10` checks; "
                            "verify your final logic now and call `submit_final_sql` on the next step."
                        ),
                    }
                )
            step_messages = _apply_sliding_cache_control(messages)
        else:
            step_messages = list(messages)
            if step == max_steps:
                active_tools = [t for t in TOOLS_SCHEMA if t["function"]["name"] == "submit_final_sql"]
                step_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[FINAL STEP] This is your final step. Stop all exploration. "
                            "You MUST call `submit_final_sql` now with the complete final SQL (do NOT leave temporary LIMIT 10 debugging clauses)."
                        ),
                    }
                )
            elif step == max_steps - 1 and max_steps >= 3:
                step_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[SOFT WRAP-UP] Only 2 steps remain. Stop exploratory `LIMIT 10` checks; "
                            "verify your final logic now and call `submit_final_sql` on the next step."
                        ),
                    }
                )
        try:
            reply = model.complete(step_messages, active_tools, max_tokens=step_max_tokens, timeout=step_timeout)
        except Exception as exc:
            error_msg = f"llm_error:{type(exc).__name__}"
            break
        total_tokens += reply.tokens
        u = reply.usage or {}
        step_p = int(u.get("prompt_tokens", reply.tokens))
        step_c = int(u.get("completion_tokens", 0))
        details_u = u.get("prompt_tokens_details") or {}
        step_cached = int(
            details_u.get("cached_tokens")
            or u.get("prompt_cache_hit_tokens")
            or 0
        )
        prompt_toks += step_p
        comp_toks += step_c
        cached_prompt_toks += step_cached
        if step == 1:
            step1_prompt_toks += step_p
            step1_cached_toks += step_cached
        else:
            later_prompt_toks += step_p
            later_cached_toks += step_cached

        calls = reply.message.get("tool_calls") or []
        if not calls:
            messages.append(reply.message)
            messages.append({"role": "user", "content": "Please call run_sqlite_query or submit_final_sql."})
            continue
        call = calls[0]
        messages.append(reply.message)
        name = call["function"]["name"]
        try:
            args = json.loads(call["function"]["arguments"])
        except Exception as exc:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"error": f"bad_args:{exc}"})})
            continue

        if name == "get_table_ddl" and db_graph is not None:
            tbl_arg = str(args.get("table", "")).strip()
            ent = db_graph["entities"].get(tbl_arg.lower())
            if ent is None:
                obs = {"ok": False, "error": f"table_not_found: {tbl_arg}", "available_tables": sorted(m["table"] for m in db_graph["entities"].values())}
            else:
                prof_one = _auto_profile_sqlite_tables(db_path, [ent["table"]])
                obs = {"ok": True, "table": ent["table"], "ddl": ent["ddl"], "profile": prof_one}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(obs, ensure_ascii=False, sort_keys=True, default=str)})
            continue

        if name == "lookup_verified_semantics" and rsi_doc is not None:
            tbl_arg = str(args.get("table", "")).strip()
            cols_arg = args.get("columns") if isinstance(args.get("columns"), list) else None
            lookup_calls.append(f"{tbl_arg}({','.join(str(c) for c in (cols_arg or []))})")
            obs = lookup_verified_semantics(rsi_doc, tbl_arg, cols_arg)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(obs, ensure_ascii=False, sort_keys=True, default=str)})
            continue

        sql = str(args.get("sql", "")).strip()

        if name == "submit_final_sql":
            if use_sanity_check and step < max_steps:
                try:
                    check_tbl = _exec_sqlite_readonly(db_path, sql, timeout_s=12.0, max_rows=200)
                    last_good_sql = sql
                    s_warns = audit_execution_result(sql, check_tbl, dialect="sqlite")
                    if s_warns and sql not in sanity_reviewed_sqls:
                        sanity_reviewed_sqls.add(sql)
                        obs = {
                            "ok": False,
                            "error": "sanity_gate: submitted SQL triggered high-risk sanity warnings; inspect & fix before final submission (or re-submit if confirmed).",
                            "sanity_warnings": s_warns,
                            "row_count_preview": len(check_tbl.rows),
                        }
                        messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(obs, ensure_ascii=False, sort_keys=True, default=str)})
                        continue
                except Exception as exc:
                    obs = {"ok": False, "error": f"submit_rejected_exec_error: {type(exc).__name__}: {str(exc)[:260]}"}
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(obs, ensure_ascii=False, sort_keys=True, default=str)})
                    continue
            final_sql = sql
            break

        try:
            tbl = _exec_sqlite_readonly(db_path, sql, timeout_s=12.0, max_rows=50)
            last_good_sql = sql
            obs: dict[str, Any] = {"ok": True, "columns": tbl.columns, "row_count_preview": len(tbl.rows), "sample_rows": tbl.rows[:8]}
            if use_sanity_check:
                warnings = audit_execution_result(sql, tbl, dialect="sqlite")
                if warnings:
                    obs["sanity_warnings"] = warnings
        except Exception as exc:
            obs = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(obs, ensure_ascii=False, sort_keys=True, default=str)})

    chosen_sql = final_sql or last_good_sql
    passed = False
    strict_passed = False
    reason = error_msg or "no_sql"
    cfg = eval_cfg or {}
    if chosen_sql:
        try:
            max_r = max([2000] + [len(gt.rows) + 100 for gt in gold_tables])
            pred_tbl = _exec_sqlite_readonly(db_path, chosen_sql, timeout_s=20.0, max_rows=min(50_000, max_r))
            cmp = _compare_multi_gold_spider2(
                pred_tbl,
                gold_tables,
                condition_cols=cfg.get("condition_cols"),
                ignore_order=bool(cfg.get("ignore_order", True)),
            )
            passed = bool(cmp["passed"])
            strict_passed = bool(cmp.get("strict_passed", False))
            reason = str(cmp["reason"])
        except Exception as exc:
            reason = f"exec_error:{type(exc).__name__}"

    in_p, out_p = COST_RMB_PER_1M.get(model_name, (1.0, 3.0))
    cost = (prompt_toks * in_p + comp_toks * out_p) / 1_000_000.0
    return {
        "id": task["instance_id"],
        "db": task["db"],
        "passed": passed,
        "strict_passed": strict_passed,
        "reason": reason,
        "steps": steps,
        "tokens": total_tokens,
        "prompt_tokens": prompt_toks,
        "cached_prompt_tokens": cached_prompt_toks,
        "uncached_prompt_tokens": max(0, prompt_toks - cached_prompt_toks),
        "prompt_cache_hit_rate_pct": round(cached_prompt_toks / max(1, prompt_toks) * 100.0, 2),
        "step1_prompt_tokens": step1_prompt_toks,
        "step1_cached_tokens": step1_cached_toks,
        "later_prompt_tokens": later_prompt_toks,
        "later_cached_tokens": later_cached_toks,
        "latency_s": round(time.monotonic() - t0, 2),
        "est_cost_rmb": round(cost, 5),
        "lookup_calls": lookup_calls,
        "predicted_sql": chosen_sql,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Spider 2.0-Lite End-to-End SQL Execution Accuracy Benchmark.")
    parser.add_argument("--arms", default="qwen-plus,qwen-max", help="Comma-separated models to evaluate.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of tasks (0 = all executable gold tasks).")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent task workers.")
    parser.add_argument("--with-auto-profile", action="store_true", help="Enable zero-leakage automated data profiling + post-execution sanity checks + 8 steps.")
    parser.add_argument("--with-rsi-semantics", action="store_true", help="Enable Push-mode Verifiable RSI auto_semantics.yaml (inject full semantic cards into prompt).")
    parser.add_argument("--rsi-pull", action="store_true", help="Enable Pull-mode Verifiable RSI: keep lightweight v1 auto_profile prompt + 1-line index + on-demand lookup_verified_semantics tool.")
    parser.add_argument("--use-prod-retrieval", action="store_true", help="Use production HierarchicalTableRetriever (gte-rerank-v2 + dynamic cutoff 8..15 + RSI FK graph + wide-table pruning).")
    parser.add_argument("--rsi-dir", default="auto_semantics", help="Subdirectory under var/benchmarks/spider2-lite/ containing bootstrapped RSI YAML files.")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable model reasoning/thinking mode (e.g. Bailian Qwen enable_thinking=True).")
    parser.add_argument("--thinking-budget", type=int, default=2048, help="Max thinking tokens per step when --enable-thinking is set.")
    parser.add_argument("--full-local", action="store_true", help="Evaluate all 135 local SQLite tasks graded against official gold/exec_result/*.csv (multi-variant).")
    parser.add_argument("--save-sql-dir", default="", help="Optional directory to save predicted <instance_id>.sql files for official evaluate.py verification.")
    parser.add_argument("--explicit-cache", action="store_true", help="Enable Claude-Code-style sliding explicit cache_control breakpoints + immutable tool schema.")
    parser.add_argument("--tiered-schema-cache", action="store_true", help="Enable Two-Tier Schema Caching (static query-independent Tier-1 core prefix + Tier-2 long-tail delta/pull). Implies --explicit-cache.")
    parser.add_argument("--output", default="", help="Optional output JSON filename under evaluation/results/.")
    args = parser.parse_args()

    load_dotenv(override=True)
    base = os.getenv("CHATBI_API_BASE")
    key = os.getenv("CHATBI_API_KEY")
    if not (base and key):
        raise SystemExit("CHATBI_API_BASE / CHATBI_API_KEY not configured in .env")

    per_db, _ = load_spider2_local_schemas(SPIDER2_ROOT)
    per_db_lower = {k.lower(): v for k, v in per_db.items()}
    localdb = SPIDER2_ROOT / "resource" / "databases" / "spider2-localdb"
    by_stem = {p.stem.lower(): p for p in localdb.rglob("*.sqlite")}
    rows = [json.loads(l) for l in (SPIDER2_ROOT / "spider2-lite.jsonl").open(encoding="utf-8")]
    sql_dir = SPIDER2_ROOT / "evaluation_suite" / "gold" / "sql"
    csv_dir = SPIDER2_ROOT / "evaluation_suite" / "gold" / "exec_result"
    csv_by_id: dict[str, list[Path]] = {}
    if csv_dir.exists():
        for cp in sorted(csv_dir.glob("local*.csv")):
            stem = cp.stem
            base_id = stem.split("_")[0] if "_" in stem else stem
            csv_by_id.setdefault(base_id, []).append(cp)
    eval_cfg_path = SPIDER2_ROOT / "evaluation_suite" / "gold" / "spider2lite_eval.jsonl"
    eval_cfgs: dict[str, dict[str, Any]] = {}
    if eval_cfg_path.exists():
        for line in eval_cfg_path.open(encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                eval_cfgs[str(obj["instance_id"])] = obj

    raw_emb = HTTPEmbedder.from_env()
    embedder = (
        CachedEmbedder(raw_emb, store=Store(SPIDER2_ROOT / "embed_cache.sqlite"))
        if raw_emb is not None
        else FeatureHashEmbedder(dim=256)
    )

    rsi_docs: dict[str, dict[str, Any]] = {}
    if args.with_rsi_semantics or args.rsi_pull:
        sem_dir = SPIDER2_ROOT / args.rsi_dir
        for yf in sem_dir.glob("*.yaml"):
            doc = yaml.safe_load(yf.read_text(encoding="utf-8"))
            rsi_docs[yf.stem] = doc
            # Only enrich per_db FK graph in Push mode; keep Pull mode retrieval 100% identical to v1 control!
            if args.with_rsi_semantics and not args.rsi_pull and yf.stem in per_db:
                ents = per_db[yf.stem]["entities"]
                for tname, sem_ent in (doc.get("entities") or {}).items():
                    low_t = tname.lower()
                    if low_t in ents:
                        existing_tgts = {fk.get("target_table", "").lower() for fk in ents[low_t].get("foreign_keys", [])}
                        for fk in sem_ent.get("foreign_keys") or []:
                            tgt = str(fk.get("target_table", "")).lower()
                            if tgt and tgt not in existing_tgts:
                                ents[low_t].setdefault("foreign_keys", []).append({"target_table": tgt})
                                existing_tgts.add(tgt)
                for cj in doc.get("composite_joins") or []:
                    lt = str(cj.get("left_table", "")).lower()
                    rt = str(cj.get("right_table", "")).lower()
                    if lt in ents and rt in ents:
                        existing_tgts = {fk.get("target_table", "").lower() for fk in ents[lt].get("foreign_keys", [])}
                        if rt not in existing_tgts:
                            ents[lt].setdefault("foreign_keys", []).append({"target_table": rt})

    prod_retrievers: dict[str, HierarchicalTableRetriever] = {}
    if args.use_prod_retrieval:
        reranker = BailianReranker.from_env()
        fk_rsi_docs: dict[str, dict[str, Any]] = {}
        for sub in ("auto_semantics_v2", "auto_semantics"):
            sdir = SPIDER2_ROOT / sub
            if sdir.exists():
                for yf in sdir.glob("*.yaml"):
                    if yf.stem not in fk_rsi_docs:
                        fk_rsi_docs[yf.stem] = yaml.safe_load(yf.read_text(encoding="utf-8"))
        fk_rsi_low = {k.lower(): v for k, v in fk_rsi_docs.items()}
        for db_name, dbg in per_db.items():
            if len(dbg["entities"]) > 8:
                doc_match = fk_rsi_docs.get(db_name) or fk_rsi_low.get(db_name.lower())
                enr = enrich_schema_graph_with_rsi(dbg, {db_name: doc_match} if doc_match else {}, federated=False)
                prod_retrievers[db_name.lower()] = HierarchicalTableRetriever(enr, embedder=embedder, reranker=reranker)

    use_explicit_cache = bool(args.explicit_cache or args.tiered_schema_cache)
    tier1_cache: dict[str, tuple[str, set[str]]] = {}
    ready_tasks = []
    for r in rows:
        iid = r["instance_id"]
        if not iid.startswith("local"):
            continue
        db_path = by_stem.get(r["db"].lower())
        db_graph = per_db.get(r["db"]) or per_db_lower.get(r["db"].lower())
        if not db_path or not db_graph:
            continue

        gold_tables: list[Table] = []
        if args.full_local:
            csv_paths = csv_by_id.get(iid) or []
            if csv_paths:
                gold_tables = [_load_gold_csv(cp) for cp in csv_paths]
            else:
                sp = sql_dir / f"{iid}.sql"
                if sp.exists():
                    try:
                        gold_tables = [_exec_sqlite_readonly(db_path, sp.read_text(encoding="utf-8", errors="ignore"), timeout_s=20.0)]
                    except Exception:
                        continue
            if not gold_tables:
                continue
        else:
            sp = sql_dir / f"{iid}.sql"
            if not sp.exists():
                continue
            try:
                gold_tables = [_exec_sqlite_readonly(db_path, sp.read_text(encoding="utf-8", errors="ignore"), timeout_s=20.0)]
            except Exception:
                continue

        if args.use_prod_retrieval and r["db"].lower() in prod_retrievers:
            hres = prod_retrievers[r["db"].lower()].retrieve(
                r["question"],
                use_domain_routing=False,
                coarse_k=30,
                top_k=15,
                use_reranker=True,
                use_fk_closure=True,
                max_fk_bridges=4,
                dynamic_cutoff=True,
                min_k=8,
                max_k=15,
                score_ratio_threshold=0.25,
                prune_wide_tables=True,
                wide_col_threshold=40,
                keep_top_cols=25,
            )
            ddls, tnames = [], []
            for tid in hres.selected_tables:
                if tid in db_graph["entities"]:
                    tnames.append(db_graph["entities"][tid]["table"])
                    if tid in hres.pruned_tables and hres.pruned_tables[tid].get("pruned"):
                        ddls.append(hres.pruned_tables[tid]["pruned_ddl"])
                    else:
                        ddls.append(db_graph["entities"][tid]["ddl"])
        else:
            ddls, tnames = _retrieve_db_context(r["question"], db_graph, embedder, top_k=8)
        if use_explicit_cache and tnames:
            # OpenAI Codex pattern: deterministic lexicographical table ordering for stable prefix hashing
            paired = sorted(zip(tnames, ddls), key=lambda pair: pair[0].lower())
            tnames = [p[0] for p in paired]
            ddls = [p[1] for p in paired]

        tier1_block = ""
        if args.tiered_schema_cache:
            db_key = r["db"].lower()
            if db_key not in tier1_cache:
                tier1_cache[db_key] = _build_static_tier1_schema(
                    r["db"],
                    db_graph,
                    db_path,
                    with_auto_profile=bool(args.with_auto_profile or args.rsi_pull),
                )
            tier1_block, core_set = tier1_cache[db_key]
            # Keep only Tier-2 long-tail delta tables not already covered by static Tier-1 core prefix
            delta_pairs = [(t, d) for t, d in zip(tnames, ddls) if t.lower() not in core_set]
            tnames = [p[0] for p in delta_pairs]
            ddls = [p[1] for p in delta_pairs]

        task_rsi_doc: dict[str, Any] | None = None
        task_rsi_index = ""
        if args.rsi_pull:
            prof_block = _auto_profile_sqlite_tables(db_path, tnames) if tnames else ""
            if r["db"] in rsi_docs:
                task_rsi_doc = rsi_docs[r["db"]]
                task_rsi_index = render_rsi_directory_index(task_rsi_doc, tnames)
        elif args.with_rsi_semantics and r["db"] in rsi_docs:
            prof_block = render_semantic_cards_for_prompt(rsi_docs[r["db"]], tnames) if tnames else ""
        elif args.with_auto_profile:
            prof_block = _auto_profile_sqlite_tables(db_path, tnames) if tnames else ""
        else:
            prof_block = ""
        ready_tasks.append((r, db_path, ddls, gold_tables, prof_block, task_rsi_doc, task_rsi_index, tier1_block, db_graph))

    if args.limit > 0:
        ready_tasks = ready_tasks[: args.limit]

    use_enhanced = args.with_auto_profile or args.with_rsi_semantics or args.rsi_pull
    mode_tag = (
        "prod_rag+auto_profile+sanity+8steps"
        if args.use_prod_retrieval and args.with_auto_profile
        else (
            "rsi_pull+auto_profile+sanity+8steps"
            if args.rsi_pull
            else ("rsi_auto_semantics+sanity+8steps" if args.with_rsi_semantics else ("auto_profile+sanity+8steps" if args.with_auto_profile else "raw_ddl+5steps"))
        )
    )
    print(f"Prepared {len(ready_tasks)} executable Spider 2.0-Lite tasks (mode={mode_tag}, full_local={args.full_local}, embedder={embedder.model_id}).", flush=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_reports = []
    save_sql_dir = Path(args.save_sql_dir) if args.save_sql_dir else None
    if save_sql_dir is not None:
        save_sql_dir.mkdir(parents=True, exist_ok=True)

    for arm in arms:
        details: list[dict[str, Any]] = []
        if use_explicit_cache:
            # Domain-aware sticky scheduling: run same-DB tasks sequentially inside one worker so cross-query Step-1 hits BP1
            by_db_groups: dict[str, list[Any]] = {}
            for item in ready_tasks:
                by_db_groups.setdefault(item[0]["db"], []).append(item)

            def _run_db_group(group_items: list[Any]) -> list[dict[str, Any]]:
                out_group: list[dict[str, Any]] = []
                for r, dbp, ddls, gtbls, prof, rdoc, ridx, t1_blk, dbg in group_items:
                    out_group.append(
                        _run_one_task(
                            r,
                            dbp,
                            ddls,
                            gtbls,
                            model_name=arm,
                            base_url=base,
                            api_key=key,
                            max_steps=8 if use_enhanced else 5,
                            profile_block=prof,
                            use_sanity_check=use_enhanced,
                            eval_cfg=eval_cfgs.get(r["instance_id"]),
                            enable_thinking=args.enable_thinking,
                            thinking_budget=args.thinking_budget,
                            rsi_doc=rdoc,
                            rsi_index_line=ridx,
                            explicit_cache=True,
                            tier1_static_block=t1_blk,
                            db_graph=dbg,
                        )
                    )
                return out_group

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                group_futs = [ex.submit(_run_db_group, grp) for grp in by_db_groups.values()]
                for fut in concurrent.futures.as_completed(group_futs):
                    for res in fut.result():
                        details.append(res)
                        if save_sql_dir is not None and res.get("predicted_sql"):
                            (save_sql_dir / f"{res['id']}.sql").write_text(str(res["predicted_sql"]), encoding="utf-8")
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [
                    ex.submit(
                        _run_one_task,
                        r,
                        dbp,
                        ddls,
                        gtbls,
                        model_name=arm,
                        base_url=base,
                        api_key=key,
                        max_steps=8 if use_enhanced else 5,
                        profile_block=prof,
                        use_sanity_check=use_enhanced,
                        eval_cfg=eval_cfgs.get(r["instance_id"]),
                        enable_thinking=args.enable_thinking,
                        thinking_budget=args.thinking_budget,
                        rsi_doc=rdoc,
                        rsi_index_line=ridx,
                        explicit_cache=False,
                    )
                    for r, dbp, ddls, gtbls, prof, rdoc, ridx, _t1, _dbg in ready_tasks
                ]
                done_cnt = 0
                total_cnt = len(futs)
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    details.append(res)
                    if save_sql_dir is not None and res.get("predicted_sql"):
                        (save_sql_dir / f"{res['id']}.sql").write_text(str(res["predicted_sql"]), encoding="utf-8")
                    done_cnt += 1
                    if total_cnt >= 30 and (done_cnt % 15 == 0 or done_cnt == total_cnt):
                        p_now = sum(1 for d in details if d["passed"])
                        s_now = sum(1 for d in details if d.get("strict_passed"))
                        c_now = sum(d["est_cost_rmb"] for d in details)
                        print(
                            f"  [{arm} progress {done_cnt}/{total_cnt}] Official={p_now}/{done_cnt} ({p_now/done_cnt*100:.1f}%) "
                            f"| Strict={s_now}/{done_cnt} | cost_so_far=¥{c_now:.3f}",
                            flush=True,
                        )
        details.sort(key=lambda x: x["id"])

        n = len(details)
        passed = sum(1 for d in details if d["passed"])
        strict_passed = sum(1 for d in details if d.get("strict_passed"))
        tot_cost = sum(d["est_cost_rmb"] for d in details)
        avg_lat = sum(d["latency_s"] for d in details) / max(1, n)
        avg_tok = sum(d["tokens"] for d in details) / max(1, n)
        avg_steps = sum(d["steps"] for d in details) / max(1, n)
        sum_prompt = sum(d.get("prompt_tokens", 0) for d in details)
        sum_cached = sum(d.get("cached_prompt_tokens", 0) for d in details)
        sum_s1_prompt = sum(d.get("step1_prompt_tokens", 0) for d in details)
        sum_s1_cached = sum(d.get("step1_cached_tokens", 0) for d in details)
        sum_later_prompt = sum(d.get("later_prompt_tokens", 0) for d in details)
        sum_later_cached = sum(d.get("later_cached_tokens", 0) for d in details)
        overall_cache_pct = round(sum_cached / max(1, sum_prompt) * 100.0, 2)
        s1_cache_pct = round(sum_s1_cached / max(1, sum_s1_prompt) * 100.0, 2)
        later_cache_pct = round(sum_later_cached / max(1, sum_later_prompt) * 100.0, 2)
        arm_reports.append(
            {
                "arm": arm,
                "mode": mode_tag,
                "official_passed": passed,
                "strict_passed": strict_passed,
                "total": n,
                "official_ex_accuracy": round(passed / max(1, n), 4),
                "strict_ex_accuracy": round(strict_passed / max(1, n), 4),
                "avg_steps": round(avg_steps, 2),
                "avg_tokens": round(avg_tok, 1),
                "avg_prompt_tokens": round(sum_prompt / max(1, n), 1),
                "avg_cached_prompt_tokens": round(sum_cached / max(1, n), 1),
                "prompt_cache_hit_rate_pct": overall_cache_pct,
                "step1_cache_hit_rate_pct": s1_cache_pct,
                "later_steps_cache_hit_rate_pct": later_cache_pct,
                "avg_latency_s": round(avg_lat, 2),
                "est_cost_rmb": round(tot_cost, 5),
                "details": details,
            }
        )
        print(
            f"[{arm:12s} | {mode_tag}] Official_EX={passed}/{n} ({passed/max(1,n)*100:.1f}%) "
            f"| Strict_EX={strict_passed}/{n} ({strict_passed/max(1,n)*100:.1f}%) "
            f"| avg_steps={avg_steps:.2f} | cache_hit={overall_cache_pct:.2f}% (s1={s1_cache_pct:.2f}%, later={later_cache_pct:.2f}%) "
            f"| avg_lat={avg_lat:.2f}s | est_cost=¥{tot_cost:.4f}"
        )

    out_name = args.output or ("spider2-lite-e2e-profiled-summary.json" if args.with_auto_profile else "spider2-lite-e2e-summary.json")
    out_path = PROJECT_ROOT / "evaluation" / "results" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "benchmark": "Spider 2.0-Lite Local SQLite End-to-End EX",
                "embedder": embedder.model_id,
                "executable_tasks": len(ready_tasks),
                "arms": arm_reports,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
