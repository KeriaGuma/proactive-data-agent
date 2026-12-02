"""Real-World Multi-Hundred-Table Benchmark on Spider 2.0-Lite (28 SQLite DBs, 398 Real Tables).

Parses downloaded Spider 2.0-Lite DDL.csv files + external knowledge docs + official Gold SQLs
via sqlglot AST, builds a federated 398-table schema catalog, and evaluates:
  1. Single-DB vs Federated 398-Table Enterprise Lake retrieval (BM25 vs Vector vs Hybrid RRF + FK Closure)
  2. Context Token compression vs Full-Schema Prompting
  3. Table-level Recall@K and Full Table-Set Recall against sqlglot-extracted Gold SQL tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import sqlglot
import yaml
from dotenv import load_dotenv
from sqlglot import exp

from chatbi.context.bm25 import BM25Index
from chatbi.context.embeddings import CachedEmbedder, Embedder, FeatureHashEmbedder, HTTPEmbedder, cosine_similarity
from chatbi.context.hybrid_rag import (
    BailianReranker,
    HierarchicalTableRetriever,
    enrich_schema_graph_with_rsi,
    expand_fk_closure,
    reciprocal_rank_fusion,
)
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import PROJECT_ROOT

SPIDER2_ROOT = PROJECT_ROOT / "var" / "benchmarks" / "spider2-lite"


def _parse_ddl_columns_and_fks(ddl: str, db_prefix: str | None = None) -> tuple[list[str], list[dict[str, str]]]:
    cols: list[str] = []
    fks: list[dict[str, str]] = []
    try:
        tree = sqlglot.parse_one(ddl, read="sqlite")
        for col_def in tree.find_all(exp.ColumnDef):
            cols.append(col_def.name)
        for fk in tree.find_all(exp.ForeignKey):
            ref = fk.args.get("reference")
            if ref and isinstance(ref, exp.Reference):
                tgt = ref.this.this.name if isinstance(ref.this, exp.Schema) else ref.this.name
                if tgt:
                    tgt_id = f"{db_prefix}.{tgt}" if db_prefix else tgt
                    fks.append({"target_table": tgt_id})
    except Exception:
        # Regex fallback for quirky SQLite DDLs
        for m in re.finditer(r'^\s*["`\[]?([a-zA-Z_][a-zA-Z0-9_]*)["`\]]?\s+(?:INT|TEXT|REAL|NUM|BLOB|CHAR|VAR|DATE|TIME|DEC|FLOAT|DOUBLE|BOOL)', ddl, re.I | re.M):
            cols.append(m.group(1))
    return cols, fks


def _extract_gold_tables(sql_text: str) -> set[str]:
    tables: set[str] = set()
    cte_names: set[str] = set()
    try:
        for stmt in sqlglot.parse(sql_text, read="sqlite"):
            if stmt is None:
                continue
            for cte in stmt.find_all(exp.CTE):
                if cte.alias:
                    cte_names.add(cte.alias.lower())
            for tbl in stmt.find_all(exp.Table):
                if tbl.name and tbl.name.lower() not in cte_names:
                    tables.add(tbl.name.lower())
    except Exception:
        pass
    return tables


def load_spider2_local_schemas(root: Path = SPIDER2_ROOT) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return (per_db_graphs, federated_graph) over all downloaded Spider 2.0-Lite SQLite DDL.csv files."""
    per_db: dict[str, dict[str, Any]] = {}
    federated_entities: dict[str, dict[str, Any]] = {}

    sqlite_root = root / "resource" / "databases" / "sqlite"
    for ddl_csv in sorted(sqlite_root.glob("*/DDL.csv")):
        db_name = ddl_csv.parent.name
        db_entities: dict[str, dict[str, Any]] = {}
        with ddl_csv.open(encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                tname = (row.get("table_name") or "").strip()
                ddl = (row.get("DDL") or "").strip()
                if not tname:
                    continue
                cols, fks_local = _parse_ddl_columns_and_fks(ddl, db_prefix=None)
                _, fks_fed = _parse_ddl_columns_and_fks(ddl, db_prefix=db_name)
                db_entities[tname.lower()] = {
                    "table": tname,
                    "db": db_name,
                    "columns": cols,
                    "ddl": ddl,
                    "foreign_keys": fks_local,
                }
                fed_key = f"{db_name}.{tname}".lower()
                federated_entities[fed_key] = {
                    "table": tname,
                    "db": db_name,
                    "columns": cols,
                    "ddl": ddl,
                    "foreign_keys": fks_fed,
                }
        per_db[db_name] = {"entities": db_entities}

    # Backfill any local .sqlite database missing DDL.csv directly from sqlite_master
    localdb_root = root / "resource" / "databases" / "spider2-localdb"
    if localdb_root.exists():
        existing_lower = {k.lower() for k in per_db}
        for sqlite_file in sorted(localdb_root.rglob("*.sqlite")):
            db_name = sqlite_file.stem
            if db_name.lower() in existing_lower:
                continue
            db_entities = {}
            try:
                conn = sqlite3.connect(f"file:{sqlite_file}?mode=ro", uri=True, timeout=10.0)
                try:
                    tbl_rows = conn.execute(
                        "SELECT name, sql FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
                    ).fetchall()
                    for tname, ddl in tbl_rows:
                        ddl = (ddl or "").strip()
                        if not tname or not ddl:
                            continue
                        cols, fks_local = _parse_ddl_columns_and_fks(ddl, db_prefix=None)
                        if not cols:
                            cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{tname}")').fetchall()]
                        _, fks_fed = _parse_ddl_columns_and_fks(ddl, db_prefix=db_name)
                        db_entities[tname.lower()] = {
                            "table": tname,
                            "db": db_name,
                            "columns": cols,
                            "ddl": ddl,
                            "foreign_keys": fks_local,
                        }
                        federated_entities[f"{db_name}.{tname}".lower()] = {
                            "table": tname,
                            "db": db_name,
                            "columns": cols,
                            "ddl": ddl,
                            "foreign_keys": fks_fed,
                        }
                finally:
                    conn.close()
            except Exception:
                continue
            if db_entities:
                per_db[db_name] = {"entities": db_entities}
                existing_lower.add(db_name.lower())

    return per_db, {"entities": federated_entities}


def _build_table_index(schema_graph: dict[str, Any], embedder: Embedder | None = None):
    entities = schema_graph["entities"]
    ids: list[str] = []
    docs: list[str] = []
    for tid, meta in entities.items():
        ids.append(tid)
        docs.append(f"{meta['db']} {meta['table']} {' '.join(meta['columns'])}")
    bm25 = BM25Index(ids, docs)
    emb = embedder or FeatureHashEmbedder(dim=256)
    vecs = emb.embed(docs)
    return ids, bm25, emb, vecs


def _eval_retrieval_mode(
    tasks: list[dict[str, Any]],
    schema_graph: dict[str, Any],
    *,
    federated: bool,
    top_k: int = 8,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    ids, bm25, emb, vecs = _build_table_index(schema_graph, embedder=embedder)
    entities = schema_graph["entities"]
    full_ddl_chars = sum(len(m["ddl"]) for m in entities.values())
    full_tokens = max(1, int(full_ddl_chars / 3.2))

    stats = {
        "bm25": {"table_hits": 0, "table_total": 0, "full_set": 0, "tokens": []},
        "vector": {"table_hits": 0, "table_total": 0, "full_set": 0, "tokens": []},
        "hybrid_rrf_fk": {"table_hits": 0, "table_total": 0, "full_set": 0, "tokens": []},
    }

    for task in tasks:
        q = f"{task['db']} {task['question']}" if federated else task["question"]
        gold = {f"{task['db']}.{t}".lower() if federated else t.lower() for t in task["gold_tables"]}
        gold = {g for g in gold if g in entities}
        if not gold:
            continue

        # 1. BM25
        b_scored = bm25.search(q, top_k=top_k * 2)
        b_top = {tid for tid, _ in b_scored[:top_k]}

        # 2. Vector
        qv = emb.embed([q])[0]
        v_scored = sorted(
            [(i, cosine_similarity(qv, v)) for i, v in zip(ids, vecs)],
            key=lambda x: (-x[1], x[0]),
        )[: top_k * 2]
        v_top = {tid for tid, _ in v_scored[:top_k]}

        # 3. Hybrid RRF + FK closure
        fused = [tid for tid, _ in reciprocal_rank_fusion([b_scored, v_scored])[:top_k]]
        h_top = set(list(expand_fk_closure(fused, schema_graph))[: top_k + 4])

        for mode_name, picked in (("bm25", b_top), ("vector", v_top), ("hybrid_rrf_fk", h_top)):
            hits = len(gold & picked)
            stats[mode_name]["table_hits"] += hits
            stats[mode_name]["table_total"] += len(gold)
            if gold <= picked:
                stats[mode_name]["full_set"] += 1
            chars = sum(len(entities[t]["ddl"]) for t in picked if t in entities)
            stats[mode_name]["tokens"].append(max(1, int(chars / 3.2)))

    n_valid = len(stats["bm25"]["tokens"])
    summary = {"total_tables": len(entities), "valid_tasks": n_valid, "full_schema_tokens": full_tokens, "modes": {}}
    for mode_name, d in stats.items():
        avg_tok = round(sum(d["tokens"]) / max(1, len(d["tokens"])), 1)
        summary["modes"][mode_name] = {
            "table_recall": round(d["table_hits"] / max(1, d["table_total"]), 4),
            "full_table_set_recall": round(d["full_set"] / max(1, n_valid), 4),
            "avg_context_tokens": avg_tok,
            "token_reduction_pct": round((1.0 - avg_tok / full_tokens) * 100.0, 1),
        }
    return summary


def _run_hierarchical_ablation(
    eval_tasks: list[dict[str, Any]],
    federated_graph: dict[str, Any],
    *,
    embedder: Embedder,
    reranker: BailianReranker | None,
    rsi_docs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run controlled layered ablation on 432 real tables: Flat -> Domain Route -> Rerank -> RSI FK Enrichment."""
    raw_entities = federated_graph["entities"]
    full_tokens = max(1, int(sum(len(m["ddl"]) for m in raw_entities.values()) / 3.2))

    enriched_graph = enrich_schema_graph_with_rsi(federated_graph, rsi_docs, federated=True) if rsi_docs else federated_graph
    base_ret = HierarchicalTableRetriever(federated_graph, embedder=embedder, reranker=reranker)
    enr_ret = HierarchicalTableRetriever(enriched_graph, embedder=embedder, reranker=reranker)

    arms = [
        ("flat_hybrid_top10", base_ret, dict(use_domain_routing=False, use_reranker=False, use_fk_closure=False, coarse_k=25, top_k=10)),
        ("L1_domain_route_top10", base_ret, dict(use_domain_routing=True, top_domains=2, use_reranker=False, use_fk_closure=False, coarse_k=25, top_k=10)),
        ("L1_L2_rerank_top10", base_ret, dict(use_domain_routing=True, top_domains=2, use_reranker=True, use_fk_closure=False, coarse_k=25, top_k=10)),
        ("L1_L2_L3_rsi_fk_top10", enr_ret, dict(use_domain_routing=True, top_domains=2, use_reranker=True, use_fk_closure=True, coarse_k=25, top_k=10, max_fk_bridges=4)),
        ("L1_L2_L3_dom3_top15", enr_ret, dict(use_domain_routing=True, top_domains=3, use_reranker=True, use_fk_closure=True, coarse_k=35, top_k=15, max_fk_bridges=4)),
        ("L1_L2_L3_dom3_top20", enr_ret, dict(use_domain_routing=True, top_domains=3, use_reranker=True, use_fk_closure=True, coarse_k=40, top_k=20, max_fk_bridges=4)),
        (
            "L1_L2_L3_prod_dynamic_pruned",
            enr_ret,
            dict(
                use_domain_routing=True,
                top_domains=3,
                use_reranker=True,
                use_fk_closure=True,
                coarse_k=35,
                top_k=15,
                max_fk_bridges=4,
                dynamic_cutoff=True,
                min_k=5,
                max_k=15,
                score_ratio_threshold=0.25,
                prune_wide_tables=True,
                wide_col_threshold=30,
                keep_top_cols=20,
            ),
        ),
    ]

    def _eval_query_mode(include_db_hint: bool) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, ret, kw in arms:
            th = tt = fs = dom_hit = pruned_wide_cnt = 0
            toks: list[int] = []
            tbl_counts: list[int] = []
            misses: list[dict[str, Any]] = []
            for t in eval_tasks:
                q = f"{t['db']} {t['question']}" if include_db_hint else t["question"]
                gold = {f"{t['db']}.{g}".lower() for g in t["gold_tables"] if f"{t['db']}.{g}".lower() in raw_entities}
                if not gold:
                    continue
                res = ret.retrieve(q, **kw)
                picked = set(res.selected_tables)
                tbl_counts.append(len(picked))
                if t["db"].lower() in res.routed_domains:
                    dom_hit += 1
                th += len(gold & picked)
                tt += len(gold)
                if gold <= picked:
                    fs += 1
                else:
                    misses.append({"id": t["instance_id"], "db": t["db"], "missing": sorted(gold - picked), "routed": res.routed_domains})
                chars = 0
                for x in picked:
                    if x in res.pruned_tables and res.pruned_tables[x].get("pruned"):
                        pruned_wide_cnt += 1
                        chars += len(res.pruned_tables[x]["pruned_ddl"])
                    elif x in raw_entities:
                        chars += len(raw_entities[x]["ddl"])
                toks.append(max(1, int(chars / 3.2)))
            n = len(toks)
            avg_tok = round(sum(toks) / max(1, n), 1)
            out[name] = {
                "table_recall": round(th / max(1, tt), 4),
                "table_hits": th,
                "table_total": tt,
                "full_table_set_recall": round(fs / max(1, n), 4),
                "full_set_hits": fs,
                "total_tasks": n,
                "domain_route_hit_rate": round(dom_hit / max(1, n), 4),
                "avg_selected_tables": round(sum(tbl_counts) / max(1, n), 2),
                "pruned_wide_table_hits": pruned_wide_cnt,
                "avg_context_tokens": avg_tok,
                "token_reduction_pct": round((1.0 - avg_tok / full_tokens) * 100.0, 1),
                "misses": misses,
            }
        return out

    return {
        "benchmark": "Spider 2.0-Lite 432-Table Hierarchical Retrieval & Rerank Ablation",
        "embedder": embedder.model_id,
        "reranker": reranker.reranker_id if reranker else "noop",
        "rsi_dbs_loaded": len(rsi_docs),
        "total_real_tables": len(raw_entities),
        "full_schema_tokens": full_tokens,
        "federated_with_db_hint": _eval_query_mode(include_db_hint=True),
        "federated_blind_question": _eval_query_mode(include_db_hint=False),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Spider 2.0-Lite 398/432-table retrieval.")
    parser.add_argument("--dense", action="store_true", help="Use configured HTTP dense embedder (e.g. Bailian text-embedding-v3) with SQLite cache.")
    parser.add_argument("--hierarchical", action="store_true", help="Run 4-layer hierarchical retrieval + gte-rerank-v2 + RSI FK closure ablation.")
    args = parser.parse_args()

    load_dotenv(override=True)
    if not (SPIDER2_ROOT / "spider2-lite.jsonl").exists():
        raise SystemExit(f"Spider 2.0-Lite not found at {SPIDER2_ROOT}")

    embedder: Embedder | None = None
    embedder_label = "subword-hash-256"
    if args.dense or args.hierarchical:
        raw_emb = HTTPEmbedder.from_env()
        if raw_emb is None:
            raise SystemExit("CHATBI_EMBEDDING_MODEL / API key not configured in .env")
        cache_store = Store(SPIDER2_ROOT / "embed_cache.sqlite")
        embedder = CachedEmbedder(raw_emb, store=cache_store)
        embedder_label = embedder.model_id

    per_db, federated_graph = load_spider2_local_schemas(SPIDER2_ROOT)
    rows = [json.loads(line) for line in (SPIDER2_ROOT / "spider2-lite.jsonl").open(encoding="utf-8")]
    sql_dir = SPIDER2_ROOT / "evaluation_suite" / "gold" / "sql"

    eval_tasks = []
    for r in rows:
        iid = r["instance_id"]
        sql_path = sql_dir / f"{iid}.sql"
        if iid.startswith("local") and sql_path.exists() and r["db"] in per_db:
            gold_tables = _extract_gold_tables(sql_path.read_text(encoding="utf-8", errors="ignore"))
            if gold_tables:
                eval_tasks.append({**r, "gold_tables": sorted(gold_tables)})

    if args.hierarchical:
        reranker = BailianReranker.from_env()
        rsi_docs: dict[str, dict[str, Any]] = {}
        for sub in ("auto_semantics_v2", "auto_semantics"):
            sdir = SPIDER2_ROOT / sub
            if sdir.exists():
                for yf in sdir.glob("*.yaml"):
                    if yf.stem not in rsi_docs:
                        rsi_docs[yf.stem] = yaml.safe_load(yf.read_text(encoding="utf-8"))
        report = _run_hierarchical_ablation(
            eval_tasks,
            federated_graph,
            embedder=embedder,
            reranker=reranker,
            rsi_docs=rsi_docs,
        )
        out_path = PROJECT_ROOT / "evaluation" / "results" / "spider2-lite-hierarchical-retrieval-summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"Spider 2.0-Lite Hierarchical Retrieval [{embedder_label} + {report['reranker']}]: "
            f"{len(per_db)} DBs, {len(federated_graph['entities'])} Real Tables, {len(eval_tasks)} Gold-SQL Tasks "
            f"(Full DDL={report['full_schema_tokens']:,} tok)\n"
        )
        for sec_label, sec_key in (("With DB Hint", "federated_with_db_hint"), ("Blind Question (No DB Name)", "federated_blind_question")):
            print(f"=== {sec_label} ===")
            print("| Strategy | Domain Hit | Table Recall | Full Table-Set Recall | Avg Tokens | Reduction |")
            print("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for name, d in report[sec_key].items():
                print(
                    f"| `{name}` | {d['domain_route_hit_rate']*100:.1f}% | "
                    f"{d['table_recall']*100:.1f}% ({d['table_hits']}/{d['table_total']}) | "
                    f"**{d['full_table_set_recall']*100:.1f}% ({d['full_set_hits']}/{d['total_tasks']})** | "
                    f"{d['avg_context_tokens']:,.0f} | −{d['token_reduction_pct']}% |"
                )
            print()
        print(f"Saved to {out_path}")
        return

    fed_summary = _eval_retrieval_mode(eval_tasks, federated_graph, federated=True, top_k=10, embedder=embedder)

    # Single-DB average across tasks
    single_hits = {"bm25": [0.0, 0.0, 0], "vector": [0.0, 0.0, 0], "hybrid_rrf_fk": [0.0, 0.0, 0]}
    for t in eval_tasks:
        res = _eval_retrieval_mode([t], per_db[t["db"]], federated=False, top_k=6, embedder=embedder)
        for m in single_hits:
            single_hits[m][0] += res["modes"][m]["table_recall"]
            single_hits[m][1] += res["modes"][m]["full_table_set_recall"]
            single_hits[m][2] += 1

    single_summary = {
        m: {
            "avg_table_recall": round(v[0] / max(1, v[2]), 4),
            "full_table_set_recall": round(v[1] / max(1, v[2]), 4),
        }
        for m, v in single_hits.items()
    }

    report = {
        "benchmark": "Spider 2.0-Lite (Local SQLite Subset)",
        "embedder": embedder_label,
        "total_downloaded_dbs": len(per_db),
        "total_real_tables": len(federated_graph["entities"]),
        "evaluated_gold_sql_tasks": len(eval_tasks),
        "federated_398_tables_top10": fed_summary,
        "single_db_top6": single_summary,
    }
    fname = "spider2-lite-dense-retrieval-summary.json" if args.dense else "spider2-lite-retrieval-summary.json"
    out_path = PROJECT_ROOT / "evaluation" / "results" / fname
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Spider 2.0-Lite Real Schema Benchmark [{embedder_label}]: {len(per_db)} DBs, {len(federated_graph['entities'])} Real Tables, {len(eval_tasks)} Gold-SQL Tasks")
    print(f"Full 398-Table Schema DDL Prompt: {fed_summary['full_schema_tokens']:,} tokens\n")
    print("| Scope | Strategy | Table Recall | Full Table-Set Recall | Avg Context Tokens | Token Reduction |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for m, d in fed_summary["modes"].items():
        print(
            f"| Federated 398 Tables (Top-10) | `{m}` | {d['table_recall']*100:.1f}% | "
            f"{d['full_table_set_recall']*100:.1f}% | {d['avg_context_tokens']:,.0f} | {d['token_reduction_pct']}% |"
        )
    for m, d in single_summary.items():
        print(
            f"| Single-DB (Top-6) | `{m}` | {d['avg_table_recall']*100:.1f}% | "
            f"{d['full_table_set_recall']*100:.1f}% | — | — |"
        )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
