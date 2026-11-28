"""Hybrid RAG tests: mixed tokenization, SQLite vector cache, Markdown chunking, RRF fusion, and FK closure."""
from __future__ import annotations

from pathlib import Path

from chatbi.context.bm25 import BM25Index, tokenize_mixed
from chatbi.context.embeddings import CachedEmbedder, FeatureHashEmbedder
from chatbi.context.hybrid_rag import HybridRetriever, chunk_markdown, expand_fk_closure
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import ASSETS_ROOT, Catalog


def test_mixed_tokenizer_handles_snake_case_and_cjk():
    toks = tokenize_mixed("按 customer_unique_id 统计准时送达率")
    assert "customer_unique_id" in toks
    assert "unique" in toks
    assert "准时" in toks
    assert "送达" in toks

    bm25 = BM25Index(["m1", "m2"], ["订单准时送达率 delivered", "商品销售额 price"])
    ranked = bm25.search("准时送达率", top_k=2)
    assert ranked[0][0] == "m1"


def test_cached_embedder_persists_vectors_in_sqlite(tmp_path: Path):
    calls = 0
    base = FeatureHashEmbedder(dim=64)

    class CountingEmbedder:
        model_id = "counting-64"

        def embed(self, texts: list[str]) -> list[list[float]]:
            nonlocal calls
            calls += len(texts)
            return base.embed(texts)

    store = Store(tmp_path / "vec.sqlite")
    cached = CachedEmbedder(CountingEmbedder(), store=store)
    v1 = cached.embed(["GMV 成交额", "客单价 AOV"])
    assert calls == 2
    v2 = cached.embed(["GMV 成交额", "准时率"])
    assert calls == 3  # "GMV 成交额" served from SQLite cache!
    assert v1[0] == v2[0]


def test_markdown_chunker_preserves_fenced_yaml_and_line_spans():
    chunks = chunk_markdown("regional_rules", ASSETS_ROOT / "knowledge/regional_rules.md")
    assert len(chunks) >= 3
    contract_chunk = next(c for c in chunks if "```yaml" in c.content)
    assert "regional-gmv" in contract_chunk.content
    assert 1 <= contract_chunk.line_start < contract_chunk.line_end
    assert len(contract_chunk.doc_sha256) == 64


def test_fk_closure_and_hybrid_retriever(tmp_path: Path):
    cat = Catalog()
    closed = expand_fk_closure(["order_items", "customers"], cat.schema_graph)
    assert "orders" in closed  # Bridge table automatically added!

    store = Store(tmp_path / "rag.sqlite")
    retriever = HybridRetriever(cat, knowledge_dir=ASSETS_ROOT / "knowledge", store=store)
    bundle = retriever.retrieve("卖家超时发货率 shipping_limit_date 怎么按明细统计？")
    recalled_metrics = [m["id"] for m in bundle.metrics]
    assert "late_ship_rate" in recalled_metrics
    assert any("fulfillment_playbook" in c["chunk_id"] for c in bundle.knowledge_chunks)
    recalled_tables = [t["table"] for t in bundle.tables]
    assert "orders" in recalled_tables and "order_items" in recalled_tables


def test_embedder_module_has_zero_domain_hardcoding():
    import inspect
    from chatbi.context import embeddings

    src = inspect.getsource(embeddings).lower()
    for forbidden in ("olist", "gmv", "order_payments", "voucher", "shipping_limit_date", "customer_unique_id"):
        assert forbidden not in src, f"Domain term {forbidden!r} must live in declarative YAML, not embeddings.py"
