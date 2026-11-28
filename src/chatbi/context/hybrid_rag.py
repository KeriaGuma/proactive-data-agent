"""Hybrid RAG (BM25 + Dense Vector + Reciprocal Rank Fusion) with FK Graph Closure and Markdown Chunking."""
from __future__ import annotations

import hashlib
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
