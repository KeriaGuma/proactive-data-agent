"""Context engineering subpackage: BM25, dense embeddings, RRF hybrid RAG, and cross-source registry."""
from chatbi.context.bm25 import BM25Index, tokenize_mixed
from chatbi.context.embeddings import CachedEmbedder, Embedder, FeatureHashEmbedder, HTTPEmbedder, cosine_similarity
from chatbi.context.hybrid_rag import ContextBundle, HybridRetriever, MarkdownChunk, chunk_markdown
from chatbi.context.sources import CrossSourcePlan, SourceRegistry, rollup

__all__ = [
    "BM25Index",
    "CachedEmbedder",
    "ContextBundle",
    "CrossSourcePlan",
    "Embedder",
    "FeatureHashEmbedder",
    "HTTPEmbedder",
    "HybridRetriever",
    "MarkdownChunk",
    "SourceRegistry",
    "chunk_markdown",
    "cosine_similarity",
    "rollup",
    "tokenize_mixed",
]
