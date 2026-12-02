"""Hybrid RAG (BM25 + Dense Vector + Reciprocal Rank Fusion) with FK Graph Closure and Markdown Chunking."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from chatbi.context.bm25 import BM25Index
from chatbi.context.embeddings import CachedEmbedder, Embedder, FeatureHashEmbedder, cosine_similarity
from chatbi.engine.storage import Store, sha256


@dataclass(frozen=True)
class MarkdownChunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    line_start: int
    line_end: int
    content: str
    doc_sha256: str

    def citation(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "heading": self.heading,
            "lines": [self.line_start, self.line_end],
            "doc_sha256": self.doc_sha256,
        }


def chunk_markdown(doc_id: str, path: Path) -> list[MarkdownChunk]:
    """Heading-aware Markdown chunker preserving fenced YAML/SQL blocks and exact 1-based line spans."""
    raw = path.read_bytes()
    doc_hash = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("utf-8").splitlines()
    if not lines:
        return []
    doc_title = doc_id
    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            break

    chunks: list[MarkdownChunk] = []
    in_fence = False
    current_heading = doc_title
    start_line = 1
    buffer: list[str] = []

    def flush(end_line: int) -> None:
        body = "\n".join(buffer).strip()
        if not body:
            return
        cid = f"{doc_id}#L{start_line}-L{end_line}"
        chunks.append(
            MarkdownChunk(
                chunk_id=cid,
                doc_id=doc_id,
                title=doc_title,
                heading=current_heading,
                line_start=start_line,
                line_end=end_line,
                content=body,
                doc_sha256=doc_hash,
            )
        )

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        if not in_fence and re.match(r"^#{1,3}\s+\S", line):
            if buffer:
                flush(idx - 1)
                buffer = []
            current_heading = re.sub(r"^#{1,3}\s+", "", line).strip()
            start_line = idx
        buffer.append(line)

    if buffer:
        flush(len(lines))
    return chunks


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    *,
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Fuse lexical and dense rankings via score(d) = sum(1 / (k + rank_r(d)))."""
    fused: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank, (item_id, _) in enumerate(ranking, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_k]


def expand_fk_closure(selected_tables: list[str], schema_graph: dict[str, Any]) -> list[str]:
    """Ensure joinability by adding shortest-path bridge tables across the declarative FK graph."""
    entities = schema_graph.get("entities", {})
    if len(selected_tables) <= 1 or not entities:
        return list(dict.fromkeys(selected_tables))

    adj: dict[str, set[str]] = {t: set() for t in entities}
    for tbl, meta in entities.items():
        for fk in meta.get("foreign_keys", []):
            target = fk.get("target_table")
            if target in entities:
                adj[tbl].add(target)
                adj[target].add(tbl)

    def shortest_path(src: str, dst: str) -> list[str]:
        if src == dst:
            return [src]
        queue: deque[list[str]] = deque([[src]])
        visited = {src}
        while queue:
            path = queue.popleft()
            node = path[-1]
            for nxt in sorted(adj.get(node, ())):
                if nxt == dst:
                    return path + [nxt]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(path + [nxt])
        return []

    closed = list(dict.fromkeys(selected_tables))
    initial = [t for t in closed if t in entities]
    for idx, src in enumerate(initial):
        for dst in initial[idx + 1 :]:
            for bridge in shortest_path(src, dst):
                if bridge not in closed:
                    closed.append(bridge)
    return closed


@dataclass
class ContextBundle:
    tables: list[dict[str, Any]]
    metrics: list[dict[str, Any]]
    rules: list[dict[str, Any]]
    ambiguous_terms: list[dict[str, Any]]
    knowledge_chunks: list[dict[str, Any]] = field(default_factory=list)
    few_shot_examples: list[dict[str, Any]] = field(default_factory=list)
    retrieval_trace: dict[str, Any] = field(default_factory=dict)


class HybridRetriever:
    """BM25 + Vector (Neural API or Offline Subword Hash) + RRF retriever with FK Graph Closure."""

    def __init__(
        self,
        catalog,
        knowledge_dir: Path | None = None,
        embedder: Embedder | None = None,
        store: Store | None = None,
    ):
        self.catalog = catalog
        if embedder is None:
            syn_groups = [
                [m["id"], m.get("name", ""), *m.get("aliases", [])]
                for m in catalog.data.get("metrics", [])
            ]
            embedder = FeatureHashEmbedder(synonym_groups=syn_groups)
        self.embedder = CachedEmbedder(embedder, store=store)
        self.schema_graph = catalog.data.get("schema_graph", {})

        # 1. Build table cards
        self.table_cards: dict[str, dict[str, Any]] = {}
        table_ids, table_texts = [], []
        for tbl_name, tbl_meta in catalog.data.get("tables", {}).items():
            cols = tbl_meta.get("columns", {})
            col_desc = "; ".join(f"{c}: {d}" for c, d in cols.items())
            text = f"table {tbl_name} {tbl_meta.get('description', '')} {col_desc}"
            self.table_cards[tbl_name] = {
                "table": tbl_name,
                "description": tbl_meta.get("description", ""),
                "columns": cols,
            }
            table_ids.append(tbl_name)
            table_texts.append(text)
        self.table_bm25 = BM25Index(table_ids, table_texts)
        self.table_ids = table_ids
        self.table_vecs = self.embedder.embed(table_texts) if table_texts else []

        # 2. Build metric cards
        self.metric_cards: dict[str, dict[str, Any]] = {}
        metric_ids, metric_texts = [], []
        for m in catalog.data.get("metrics", []):
            mid = m["id"]
            aliases = " ".join(m.get("aliases", []))
            text = f"{mid} {m.get('name', '')} {aliases} {m.get('definition', '')} {m.get('sql', '')}"
            self.metric_cards[mid] = m
            metric_ids.append(mid)
            metric_texts.append(text)
        self.metric_bm25 = BM25Index(metric_ids, metric_texts)
        self.metric_ids = metric_ids
        self.metric_vecs = self.embedder.embed(metric_texts) if metric_texts else []

        # 3. Build unstructured Markdown + CSV metadata chunks
        self.chunks: dict[str, MarkdownChunk] = {}
        chunk_ids, chunk_texts = [], []
        if knowledge_dir and knowledge_dir.is_dir():
            for md_path in sorted(knowledge_dir.glob("*.md")):
                for ch in chunk_markdown(md_path.stem, md_path):
                    self.chunks[ch.chunk_id] = ch
                    chunk_ids.append(ch.chunk_id)
                    chunk_texts.append(f"{ch.title} {ch.heading}\n{ch.content}")
            for csv_path in sorted(knowledge_dir.glob("*.csv")):
                lines = csv_path.read_text(encoding="utf-8").splitlines()
                preview = "\n".join(lines[:15])
                cid = f"{csv_path.name}#L1-L{len(lines)}"
                ch = MarkdownChunk(
                    chunk_id=cid,
                    doc_id=csv_path.stem,
                    title=csv_path.name,
                    heading="CSV Mapping Table",
                    line_start=1,
                    line_end=len(lines),
                    content=preview,
                    doc_sha256=sha256(csv_path),
                )
                self.chunks[cid] = ch
                chunk_ids.append(cid)
                chunk_texts.append(f"{csv_path.name} mapping csv\n{preview}")
        self.chunk_bm25 = BM25Index(chunk_ids, chunk_texts)
        self.chunk_ids = chunk_ids
        self.chunk_vecs = self.embedder.embed(chunk_texts) if chunk_texts else []

        # 4. Build verified Few-shot feedback corpus (Badcase flywheel)
        self.store = store
        self.few_shots: dict[str, dict[str, Any]] = {}
        self.few_shot_ids: list[str] = []
        self.few_shot_bm25 = BM25Index([], [])
        self.few_shot_vecs: list[list[float]] = []
        if store is not None:
            self.reload_few_shots(store)

    def reload_few_shots(self, store: Store | None = None) -> int:
        target = store or self.store
        if target is None:
            return 0
        examples = target.list_feedback(status="approved", limit=500)
        self.few_shots = {ex["id"]: ex for ex in examples}
        self.few_shot_ids = [ex["id"] for ex in examples]
        texts = [f"{ex['question']} {ex['note']} {ex['corrected_sql']}" for ex in examples]
        self.few_shot_bm25 = BM25Index(self.few_shot_ids, texts)
        self.few_shot_vecs = self.embedder.embed(texts) if texts else []
        return len(self.few_shot_ids)

    def _hybrid_rank(
        self,
        query: str,
        q_vec: list[float],
        bm25: BM25Index,
        ids: list[str],
        vecs: list[list[float]],
        top_k: int,
    ) -> tuple[list[tuple[str, float]], list[str], list[str]]:
        if not ids:
            return [], [], []
        lex = bm25.search(query, top_k=max(top_k * 2, 8))
        dense = sorted(
            [(doc_id, cosine_similarity(q_vec, vec)) for doc_id, vec in zip(ids, vecs)],
            key=lambda item: (-item[1], item[0]),
        )[: max(top_k * 2, 8)]
        fused = reciprocal_rank_fusion([lex, dense], top_k=top_k)
        return fused, [i for i, _ in lex[:top_k]], [i for i, _ in dense[:top_k]]

    def retrieve(
        self,
        query: str,
        *,
        top_tables: int = 5,
        top_metrics: int = 6,
        top_chunks: int = 3,
        top_few_shots: int = 2,
    ) -> ContextBundle:
        q_vec = self.embedder.embed([query])[0]

        t_fused, t_lex, t_vec = self._hybrid_rank(
            query, q_vec, self.table_bm25, self.table_ids, self.table_vecs, top_tables
        )
        m_fused, m_lex, m_vec = self._hybrid_rank(
            query, q_vec, self.metric_bm25, self.metric_ids, self.metric_vecs, top_metrics
        )
        c_fused, c_lex, c_vec = self._hybrid_rank(
            query, q_vec, self.chunk_bm25, self.chunk_ids, self.chunk_vecs, top_chunks
        )
        f_fused, _, _ = self._hybrid_rank(
            query, q_vec, self.few_shot_bm25, self.few_shot_ids, self.few_shot_vecs, top_few_shots
        )

        # Ensure core tables implied by retrieved metric contracts are also included before FK closure
        raw_tables = [tid for tid, _ in t_fused] or ["orders", "order_items"]
        for mid, _ in m_fused[:3]:
            contract = self.catalog.contracts.get(mid)
            if contract:
                for tbl_name in self.table_ids:
                    if re.search(rf"\b{re.escape(tbl_name)}\b", contract.get("base", "") + " " + contract.get("where", "")):
                        if tbl_name not in raw_tables:
                            raw_tables.append(tbl_name)

        closed_tables = expand_fk_closure(raw_tables, self.schema_graph)
        selected_chunks = [
            {
                **self.chunks[cid].citation(),
                "score": round(score, 6),
                "content": self.chunks[cid].content,
            }
            for cid, score in c_fused
        ]
        selected_few_shots = [
            {
                "id": fid,
                "question": self.few_shots[fid]["question"],
                "corrected_sql": self.few_shots[fid]["corrected_sql"],
                "note": self.few_shots[fid]["note"],
                "score": round(score, 6),
            }
            for fid, score in f_fused
        ]

        return ContextBundle(
            tables=[self.table_cards[t] for t in closed_tables if t in self.table_cards],
            metrics=[self.metric_cards[mid] for mid, _ in m_fused],
            rules=self.catalog.data.get("rules", []),
            ambiguous_terms=self.catalog.data.get("ambiguous_terms", []),
            knowledge_chunks=selected_chunks,
            few_shot_examples=selected_few_shots,
            retrieval_trace={
                "embedder": self.embedder.model_id,
                "tables_lexical": t_lex,
                "tables_dense": t_vec,
                "tables_fk_closed": closed_tables,
                "metrics_fused": [mid for mid, _ in m_fused],
                "chunks_fused": [cid for cid, _ in c_fused],
                "few_shots_fused": [fid for fid, _ in f_fused],
            },
        )


class Reranker(Protocol):
    reranker_id: str

    def rerank(self, query: str, documents: list[str], *, top_n: int = 10) -> list[tuple[int, float]]: ...


class NoOpReranker:
    """Offline fallback reranker that preserves first-stage fused ordering."""

    reranker_id = "noop"

    def rerank(self, query: str, documents: list[str], *, top_n: int = 10) -> list[tuple[int, float]]:
        n = min(len(documents), max(1, top_n))
        return [(i, 1.0 / (i + 1)) for i in range(n)]


class BailianReranker:
    """Alibaba Bailian (DashScope) Cross-Encoder Reranker (e.g., gte-rerank-v2) with retry & graceful fallback."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gte-rerank-v2",
        endpoint: str = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
        timeout: float = 20.0,
        retries: int = 2,
    ):
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.timeout = timeout
        self.retries = retries
        self.reranker_id = f"bailian:{model}"

    @classmethod
    def from_env(cls) -> BailianReranker | None:
        key = (
            os.getenv("CHATBI_RERANK_API_KEY")
            or os.getenv("DASHSCOPE_API_KEY")
            or os.getenv("CHATBI_API_KEY")
            or os.getenv("ENTERPRISE_LLM_API_KEY")
            or ""
        ).strip()
        if not key:
            return None
        model = (os.getenv("CHATBI_RERANK_MODEL") or "gte-rerank-v2").strip()
        endpoint = (
            os.getenv("CHATBI_RERANK_ENDPOINT")
            or "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
        ).strip()
        return cls(api_key=key, model=model, endpoint=endpoint)

    def rerank(self, query: str, documents: list[str], *, top_n: int = 10) -> list[tuple[int, float]]:
        if not documents:
            return []
        capped_n = min(len(documents), max(1, top_n))
        payload = json.dumps(
            {
                "model": self.model,
                "input": {"query": query[:1500], "documents": [d[:1500] for d in documents]},
                "parameters": {"top_n": capped_n, "return_documents": False},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(
                    self.endpoint,
                    data=payload,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                results = ((body.get("output") or {}).get("results")) or []
                ranked = [
                    (int(r["index"]), float(r.get("relevance_score", 0.0)))
                    for r in results
                    if isinstance(r.get("index"), int) and 0 <= int(r["index"]) < len(documents)
                ]
                ranked.sort(key=lambda x: (-x[1], x[0]))
                if ranked:
                    return ranked[:capped_n]
            except Exception as exc:
                last_err = exc
                if attempt < self.retries:
                    time.sleep(0.6 * (attempt + 1))
        # Graceful degradation: preserve first-stage fused ordering rather than failing the query
        _ = last_err
        return [(i, 1.0 / (i + 1)) for i in range(capped_n)]


def enrich_schema_graph_with_rsi(
    schema_graph: dict[str, Any],
    rsi_docs: dict[str, dict[str, Any]],
    *,
    federated: bool = True,
) -> dict[str, Any]:
    """Return a copy of schema_graph enriched with empirically verified RSI implicit FKs, composite joins & enum hints.

    Strictly zero-leakage: only uses database-grounded auto_semantics artifacts (never questions or gold SQLs).
    """
    orig_entities = schema_graph.get("entities", {})
    entities: dict[str, dict[str, Any]] = {
        tid: {
            **meta,
            "foreign_keys": list(meta.get("foreign_keys", [])),
            "semantic_hints": list(meta.get("semantic_hints", [])),
        }
        for tid, meta in orig_entities.items()
    }
    rsi_by_lower = {k.lower(): v for k, v in rsi_docs.items()}

    for tid, meta in entities.items():
        db_name = str(meta.get("db", "") or "")
        doc = rsi_docs.get(db_name) or rsi_by_lower.get(db_name.lower())
        if not doc:
            continue
        sem_ents = doc.get("entities") or {}
        sem_by_lower = {k.lower(): v for k, v in sem_ents.items()}
        tname = str(meta.get("table", tid))
        sem_ent = sem_ents.get(tname) or sem_by_lower.get(tname.lower())
        if not sem_ent:
            continue

        existing_tgts = {str(fk.get("target_table", "")).lower() for fk in meta["foreign_keys"]}
        fk_names: list[str] = []
        for fk in sem_ent.get("foreign_keys") or []:
            tgt_raw = str(fk.get("target_table", "")).strip()
            if not tgt_raw:
                continue
            tgt_id = f"{db_name}.{tgt_raw}".lower() if federated and db_name else tgt_raw.lower()
            if tgt_id in entities and tgt_id not in existing_tgts:
                meta["foreign_keys"].append({"target_table": tgt_id})
                existing_tgts.add(tgt_id)
                fk_names.append(tgt_raw)

        # Grounded semantic hints: verified join neighbors + non-PII low-cardinality enum values
        hints = list(meta["semantic_hints"])
        if sem_ent.get("business_summary"):
            hints.append(str(sem_ent["business_summary"])[:120])
        if fk_names:
            hints.append("joins:" + ",".join(fk_names[:6]))
        top_enums = sem_ent.get("top_enums") or {}
        if top_enums:
            enum_toks = [f"{col}={'|'.join(str(v).split('(')[0] for v in vals[:4])}" for col, vals in list(top_enums.items())[:4]]
            hints.append("enums:" + ";".join(enum_toks))
        meta["semantic_hints"] = hints

    # Also merge verified multi-column composite joins into the FK adjacency graph
    for db_name, doc in rsi_docs.items():
        for cj in doc.get("composite_joins") or []:
            lt_raw = str(cj.get("left_table", "")).strip()
            rt_raw = str(cj.get("right_table", "")).strip()
            if not (lt_raw and rt_raw):
                continue
            lt_id = f"{db_name}.{lt_raw}".lower() if federated else lt_raw.lower()
            rt_id = f"{db_name}.{rt_raw}".lower() if federated else rt_raw.lower()
            if lt_id in entities and rt_id in entities:
                existing_tgts = {str(fk.get("target_table", "")).lower() for fk in entities[lt_id]["foreign_keys"]}
                if rt_id not in existing_tgts:
                    entities[lt_id]["foreign_keys"].append({"target_table": rt_id})

    return {"entities": entities}


def prune_wide_table_columns(
    query: str,
    table_meta: dict[str, Any],
    *,
    wide_threshold: int = 30,
    keep_top_cols: int = 20,
    restricted_columns: set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Column-level pruning for wide enterprise tables (e.g., 30-500+ columns).

    Always removes PII restricted_columns; when remaining column count > wide_threshold,
    retains structural PK/FK anchors plus the highest query-relevant columns up to keep_top_cols,
    emitting a compact pruned DDL with an explicit `inspect_schema(table=...)` fallback hint.
    """
    tname = str(table_meta.get("table", ""))
    orig_cols = [str(c) for c in (table_meta.get("columns") or []) if str(c)]
    restricted = {str(c).lower() for c in (restricted_columns or ())}
    allowed_cols = [c for c in orig_cols if c.lower() not in restricted]
    removed_pii = [c for c in orig_cols if c.lower() in restricted]

    if len(allowed_cols) <= wide_threshold:
        ddl_out = str(table_meta.get("ddl") or "")
        if removed_pii and ddl_out:
            ddl_out = f"CREATE TABLE {tname} ({', '.join(allowed_cols)}) -- [RBAC: {len(removed_pii)} restricted columns omitted]"
        return {
            "table": tname,
            "pruned": False,
            "original_col_count": len(orig_cols),
            "kept_columns": allowed_cols,
            "omitted_col_count": 0,
            "removed_pii_count": len(removed_pii),
            "pruned_ddl": ddl_out,
        }

    # 1. Structural anchors: declared PKs, FK columns, and primary id/date keys (capped so query cols always get budget)
    pk_set = {str(c).lower() for c in (table_meta.get("primary_key") or [])}
    fk_set = {str(fk.get("column", "")).lower() for fk in (table_meta.get("foreign_keys") or []) if fk.get("column")}
    anchors: list[str] = []
    anchor_cap = max(4, keep_top_cols // 2)
    for col in allowed_cols:
        low = col.lower()
        if low in pk_set or low in fk_set:
            anchors.append(col)
    for col in allowed_cols:
        if len(anchors) >= anchor_cap:
            break
        low = col.lower()
        if col not in anchors and (low == "id" or low.endswith("_id") or "date" in low or "time" in low or low in {"year", "month"}):
            anchors.append(col)
    anchors = anchors[:anchor_cap]
    anchor_set = set(anchors)

    # 2. Query-relevant columns via BM25 over identifier-split column names
    remaining = [c for c in allowed_cols if c not in anchor_set]
    rem_docs = [re.sub(r"[_\-]+", " ", c) for c in remaining]
    bm25 = BM25Index(remaining, rem_docs)
    q_clean = re.sub(r"[_\-]+", " ", query)
    q_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", q_clean.lower()))
    ranked_rem = bm25.search(q_clean, top_k=len(remaining))
    score_map = dict(ranked_rem)
    # Add substring token boost for camelCase/compound identifiers
    scored_rem: list[tuple[str, float]] = []
    for c in remaining:
        sc = float(score_map.get(c, 0.0))
        low_c = c.lower()
        sub_hits = sum(1 for tok in q_tokens if len(tok) >= 3 and tok in low_c)
        scored_rem.append((c, sc + 0.5 * sub_hits))
    scored_rem.sort(key=lambda x: (-x[1], remaining.index(x[0])))

    slots_left = max(1, keep_top_cols - len(anchors))
    picked_rem = [c for c, _ in scored_rem[:slots_left]]
    kept_set = set(anchors) | set(picked_rem)
    # Preserve original table column ordering for readability
    kept_ordered = [c for c in allowed_cols if c in kept_set]
    omitted = len(allowed_cols) - len(kept_ordered)

    pruned_ddl = (
        f"CREATE TABLE {tname} ({', '.join(kept_ordered)})\n"
        f"-- [Column Pruning: showing {len(kept_ordered)}/{len(allowed_cols)} authorized columns; "
        f"call inspect_schema(table={tname!r}) to inspect remaining {omitted} columns]"
    )
    return {
        "table": tname,
        "pruned": True,
        "original_col_count": len(orig_cols),
        "kept_columns": kept_ordered,
        "omitted_col_count": omitted,
        "removed_pii_count": len(removed_pii),
        "pruned_ddl": pruned_ddl,
    }


@dataclass
class HierarchicalRetrievalResult:
    selected_tables: list[str]
    routed_domains: list[str]
    coarse_candidates: list[str]
    reranked_tables: list[str]
    fk_bridges_added: list[str]
    reranker_id: str
    rerank_scores: dict[str, float] = field(default_factory=dict)
    rbac_filtered_domains: int = 0
    rbac_filtered_tables: int = 0
    cutoff_applied: bool = False
    pruned_tables: dict[str, dict[str, Any]] = field(default_factory=dict)


class HierarchicalTableRetriever:
    """Production 4-layer enterprise table retriever:
    Layer 0: RBAC Pre-Filtering (authorizes domains, tables, and FK subgraph BEFORE retrieval — zero side-channel leak).
    Layer 1: Hierarchical Domain/DB Router (eliminates cross-domain same-name table collisions).
    Layer 2: Wide Coarse Hybrid Recall (BM25 + Dense Vector RRF) -> Cross-Encoder Rerank + Dynamic Score Cutoff (min_k..max_k).
    Layer 3: Authorized Implicit FK Graph Closure + Wide-Table Column Pruning (with Layer-4 `inspect_schema` pull fallback).
    """

    def __init__(
        self,
        schema_graph: dict[str, Any],
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ):
        self.schema_graph = schema_graph
        self.entities: dict[str, dict[str, Any]] = schema_graph.get("entities", {})
        self.embedder: Embedder = embedder or FeatureHashEmbedder(dim=256)
        self.reranker: Reranker = reranker or NoOpReranker()

        # Build domain/DB cards and table cards
        self.domain_to_tables: dict[str, list[str]] = {}
        self.table_ids: list[str] = []
        self.table_docs: dict[str, str] = {}
        table_doc_list: list[str] = []

        for tid, meta in self.entities.items():
            dom = str(meta.get("db") or meta.get("domain") or "default").lower()
            self.domain_to_tables.setdefault(dom, []).append(tid)
            hints = " ".join(meta.get("semantic_hints") or [])
            doc = f"{meta.get('db', '')} {meta.get('table', tid)} {' '.join(meta.get('columns', []))} {hints}".strip()
            self.table_ids.append(tid)
            self.table_docs[tid] = doc
            table_doc_list.append(doc)

        self.table_bm25 = BM25Index(self.table_ids, table_doc_list)
        self.table_vecs = self.embedder.embed(table_doc_list) if table_doc_list else []
        self.table_vec_map = dict(zip(self.table_ids, self.table_vecs))

        # Domain-level index (for Layer-1 hierarchical routing)
        self.domain_ids = sorted(self.domain_to_tables.keys())
        domain_docs: list[str] = []
        for dom in self.domain_ids:
            tids = self.domain_to_tables[dom]
            db_disp = str(self.entities[tids[0]].get("db") or dom)
            tbl_names = [str(self.entities[t].get("table", t)) for t in tids]
            key_cols = []
            for t in tids[:18]:
                key_cols.extend(self.entities[t].get("columns", [])[:6])
            domain_docs.append(f"database {db_disp} tables {' '.join(tbl_names)} columns {' '.join(key_cols[:80])}")
        self.domain_bm25 = BM25Index(self.domain_ids, domain_docs)
        self.domain_vecs = self.embedder.embed(domain_docs) if domain_docs else []
        self.domain_vec_map = dict(zip(self.domain_ids, self.domain_vecs))

    def route_domains(
        self,
        query: str,
        q_vec: list[float] | None = None,
        *,
        top_domains: int = 2,
        authorized_domains: list[str] | None = None,
    ) -> list[str]:
        pool = list(authorized_domains) if authorized_domains is not None else list(self.domain_ids)
        if len(pool) <= top_domains:
            return pool
        pool_set = set(pool)
        qv = q_vec if q_vec is not None else self.embedder.embed([query])[0]
        lex = [(d, sc) for d, sc in self.domain_bm25.search(query, top_k=max(len(self.domain_ids), 10)) if d in pool_set][: max(top_domains * 3, 6)]
        dense = sorted(
            [(did, cosine_similarity(qv, self.domain_vec_map[did])) for did in pool],
            key=lambda x: (-x[1], x[0]),
        )[: max(top_domains * 3, 6)]
        fused = reciprocal_rank_fusion([lex, dense], top_k=top_domains)
        return [did for did, _ in fused]

    def retrieve(
        self,
        query: str,
        *,
        top_domains: int = 3,
        coarse_k: int = 35,
        top_k: int = 15,
        use_domain_routing: bool = True,
        use_reranker: bool = True,
        use_fk_closure: bool = True,
        max_fk_bridges: int = 4,
        # Production Guardrail 1: RBAC Pre-Filtering (BEFORE L1/L2/L3)
        allowed_domains: set[str] | list[str] | None = None,
        allowed_tables: set[str] | list[str] | None = None,
        restricted_columns: dict[str, list[str]] | None = None,
        # Production Guardrail 2: Dynamic Score Cutoff (min_k..max_k)
        dynamic_cutoff: bool = False,
        min_k: int = 5,
        max_k: int | None = None,
        score_ratio_threshold: float = 0.25,
        # Production Guardrail 3: Wide-Table Column Pruning
        prune_wide_tables: bool = False,
        wide_col_threshold: int = 30,
        keep_top_cols: int = 20,
    ) -> HierarchicalRetrievalResult:
        qv = self.embedder.embed([query])[0]
        effective_max_k = max_k if max_k is not None else top_k

        # Layer 0: Strict RBAC Pre-Filtering BEFORE L1 domain routing (prevents slot waste & metadata side-channels)
        allowed_dom_set = {str(d).lower() for d in allowed_domains} if allowed_domains is not None else None
        allowed_tbl_set = {str(t).lower() for t in allowed_tables} if allowed_tables is not None else None

        authorized_table_set: set[str] = set()
        for tid, meta in self.entities.items():
            dom = str(meta.get("db") or meta.get("domain") or "default").lower()
            bare_tbl = str(meta.get("table", tid)).lower()
            if allowed_dom_set is not None and dom not in allowed_dom_set:
                continue
            if allowed_tbl_set is not None and (tid.lower() not in allowed_tbl_set and bare_tbl not in allowed_tbl_set):
                continue
            authorized_table_set.add(tid)

        authorized_domains = [
            dom for dom in self.domain_ids
            if (allowed_dom_set is None or dom in allowed_dom_set)
            and any(t in authorized_table_set for t in self.domain_to_tables.get(dom, []))
        ]
        rbac_filtered_domains = len(self.domain_ids) - len(authorized_domains)
        rbac_filtered_tables = len(self.table_ids) - len(authorized_table_set)

        if not authorized_table_set:
            return HierarchicalRetrievalResult(
                selected_tables=[],
                routed_domains=[],
                coarse_candidates=[],
                reranked_tables=[],
                fk_bridges_added=[],
                reranker_id=self.reranker.reranker_id if use_reranker else "disabled",
                rbac_filtered_domains=rbac_filtered_domains,
                rbac_filtered_tables=rbac_filtered_tables,
            )

        # Layer 1: Hierarchical Domain/DB Routing (strictly within authorized_domains)
        if use_domain_routing and len(authorized_domains) > top_domains:
            routed_domains = self.route_domains(query, q_vec=qv, top_domains=top_domains, authorized_domains=authorized_domains)
            candidate_pool = [
                tid
                for dom in routed_domains
                for tid in self.domain_to_tables.get(dom, [])
                if tid in authorized_table_set
            ]
        else:
            routed_domains = list(authorized_domains)
            candidate_pool = [tid for tid in self.table_ids if tid in authorized_table_set]

        # Layer 2a: Wide Coarse Hybrid Recall (BM25 + Dense Vector RRF) within authorized candidate pool
        pool_set = set(candidate_pool)
        lex_all = [(tid, sc) for tid, sc in self.table_bm25.search(query, top_k=max(coarse_k * 3, 60)) if tid in pool_set][: coarse_k * 2]
        dense_all = sorted(
            [(tid, cosine_similarity(qv, self.table_vec_map[tid])) for tid in candidate_pool],
            key=lambda x: (-x[1], x[0]),
        )[: coarse_k * 2]
        coarse_ranked = reciprocal_rank_fusion([lex_all, dense_all], top_k=min(coarse_k, len(candidate_pool)))
        coarse_fused = [tid for tid, _ in coarse_ranked]

        # Layer 2b: Cross-Encoder Neural Rerank + Optional Dynamic Score Cutoff (min_k..max_k)
        scored_tables: list[tuple[str, float]]
        if use_reranker and len(coarse_fused) > 1 and self.reranker.reranker_id != "noop":
            cand_docs = [self.table_docs[tid] for tid in coarse_fused]
            reranked_idx = self.reranker.rerank(query, cand_docs, top_n=min(effective_max_k, len(coarse_fused)))
            scored_tables = [(coarse_fused[i], float(sc)) for i, sc in reranked_idx]
        else:
            scored_tables = [(tid, float(sc)) for tid, sc in coarse_ranked[:effective_max_k]]

        rerank_scores = {tid: round(sc, 5) for tid, sc in scored_tables}
        cutoff_applied = False
        if dynamic_cutoff and len(scored_tables) > min_k:
            top1 = scored_tables[0][1]
            floor_sc = top1 * score_ratio_threshold if top1 > 0 else 0.0
            kept: list[str] = []
            for rank, (tid, sc) in enumerate(scored_tables):
                if rank < min_k or (rank < effective_max_k and sc >= floor_sc):
                    kept.append(tid)
                else:
                    cutoff_applied = True
            reranked_tables = kept
        else:
            reranked_tables = [tid for tid, _ in scored_tables[:effective_max_k]]

        # Layer 3: Authorized Implicit FK Graph Closure (NEVER bridges through unauthorized tables!)
        if use_fk_closure:
            auth_graph = (
                {"entities": {t: self.entities[t] for t in authorized_table_set}}
                if rbac_filtered_tables > 0
                else self.schema_graph
            )
            closed = expand_fk_closure(reranked_tables, auth_graph)
            bridges = [t for t in closed if t not in reranked_tables and t in authorized_table_set][:max_fk_bridges]
            selected = list(reranked_tables) + bridges
        else:
            bridges = []
            selected = list(reranked_tables)

        # Layer 3b: Wide-Table Column Pruning (for wide DWS tables > wide_col_threshold columns)
        pruned_tables: dict[str, dict[str, Any]] = {}
        if prune_wide_tables:
            restr_lower = {k.lower(): v for k, v in (restricted_columns or {}).items()}
            for tid in selected:
                meta = self.entities.get(tid)
                if not meta:
                    continue
                bare = str(meta.get("table", tid)).lower()
                rc = restr_lower.get(tid.lower()) or restr_lower.get(bare)
                pruned_tables[tid] = prune_wide_table_columns(
                    query,
                    meta,
                    wide_threshold=wide_col_threshold,
                    keep_top_cols=keep_top_cols,
                    restricted_columns=rc,
                )

        return HierarchicalRetrievalResult(
            selected_tables=selected,
            routed_domains=routed_domains,
            coarse_candidates=coarse_fused,
            reranked_tables=reranked_tables,
            fk_bridges_added=bridges,
            reranker_id=self.reranker.reranker_id if use_reranker else "disabled",
            rerank_scores=rerank_scores,
            rbac_filtered_domains=rbac_filtered_domains,
            rbac_filtered_tables=rbac_filtered_tables,
            cutoff_applied=cutoff_applied,
            pruned_tables=pruned_tables,
        )
