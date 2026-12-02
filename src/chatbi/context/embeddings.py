"""Dense embedding clients, SQLite SHA-256 vector cache, and domain-agnostic subword n-gram embedder."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Sequence
from typing import Protocol

import httpx

from chatbi.context.bm25 import tokenize_mixed
from chatbi.engine.storage import Store


class Embedder(Protocol):
    model_id: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class HTTPEmbedder:
    """OpenAI-compatible /embeddings client with automatic batching (Alibaba Bailian / OpenAI compatible)."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0, batch_size: int = 10):
        if not api_key:
            raise ValueError("Missing embedding API key")
        self.url = base_url.rstrip("/")
        self.key = api_key
        self.model = model
        self.model_id = f"http:{model}"
        self.timeout = timeout
        self.batch_size = max(1, batch_size)

    @classmethod
    def from_env(cls) -> HTTPEmbedder | None:
        key = os.getenv("CHATBI_EMBEDDING_API_KEY") or os.getenv("CHATBI_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        base = os.getenv("CHATBI_EMBEDDING_API_BASE") or os.getenv("CHATBI_API_BASE")
        if not base and os.getenv("DASHSCOPE_API_KEY"):
            base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        model = os.getenv("CHATBI_EMBEDDING_MODEL")
        if not (key and base and model):
            return None
        return cls(base_url=base, api_key=key, model=model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout, trust_env=False) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = [t[:2048] if t else " " for t in texts[start : start + self.batch_size]]
                last_exc: Exception | None = None
                for attempt in range(3):
                    try:
                        resp = client.post(
                            f"{self.url}/embeddings",
                            headers={"Authorization": f"Bearer {self.key}"},
                            json={"model": self.model, "input": batch},
                        )
                        resp.raise_for_status()
                        data = resp.json()["data"]
                        ordered = sorted(data, key=lambda item: item["index"])
                        vectors.extend([[float(v) for v in item["embedding"]] for item in ordered])
                        last_exc = None
                        break
                    except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                        last_exc = exc
                        if attempt < 2:
                            time.sleep(0.8 * (attempt + 1))
                if last_exc is not None:
                    raise last_exc
        return vectors


def _subword_ngrams(text: str) -> list[str]:
    """Extract domain-agnostic CJK 2/3-grams and ASCII identifier 3/4-grams (FastText-style)."""
    grams: list[str] = []
    lowered = text.lower()
    for cjk_run in re.findall(r"[\u4e00-\u9fff]{2,}", lowered):
        for n in (2, 3):
            for i in range(len(cjk_run) - n + 1):
                grams.append(f"c{n}:{cjk_run[i : i + n]}")
    for word in re.findall(r"[a-z0-9]{3,}", lowered):
        padded = f"<{word}>"
        for n in (3, 4):
            for i in range(len(padded) - n + 1):
                grams.append(f"a{n}:{padded[i : i + n]}")
    return grams


class FeatureHashEmbedder:
    """Domain-agnostic signed subword n-gram feature hashing with optional declarative catalog synonym projection.

    Used strictly as the offline / zero-API-key fallback when `HTTPEmbedder` is not configured.
    Contains zero hardcoded table, column, or metric names.
    """

    def __init__(self, dim: int = 256, synonym_groups: Sequence[Sequence[str]] | None = None):
        self.dim = dim
        self.synonym_groups: tuple[tuple[str, ...], ...] = tuple(
            tuple(term.lower() for term in grp if term and term.strip())
            for grp in (synonym_groups or ())
            if grp
        )
        self.model_id = f"subword-hash-{dim}"

    def _hash_feature(self, vec: list[float], feat: str, weight: float = 1.0) -> None:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        lowered = text.lower()
        for tok in tokenize_mixed(text):
            self._hash_feature(vec, f"tok:{tok}", weight=1.2)
        for gram in _subword_ngrams(text):
            self._hash_feature(vec, gram, weight=0.6)
        for idx, group in enumerate(self.synonym_groups):
            hits = sum(1 for kw in group if kw and kw in lowered)
            if hits:
                self._hash_feature(vec, f"syn_group:{idx}", weight=1.8 * min(hits, 3))
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]


class CachedEmbedder:
    """Content-addressed SQLite vector cache wrapping any Embedder implementation."""

    def __init__(self, inner: Embedder, store: Store | None = None):
        self.inner = inner
        self.store = store
        self.model_id = inner.model_id

    def _key(self, text: str) -> str:
        raw = f"{self.model_id}:{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.store is None:
            return self.inner.embed(texts)
        keys = [self._key(t) for t in texts]
        cached: dict[str, list[float]] = {}
        with self.store.connect() as c:
            placeholders = ",".join("?" for _ in keys)
            rows = c.execute(
                f"SELECT key, vector FROM embeddings_cache WHERE model=? AND key IN ({placeholders})",
                (self.model_id, *keys),
            ).fetchall()
        for k, raw_vec in rows:
            cached[k] = json.loads(raw_vec)
        missing_indices = [i for i, k in enumerate(keys) if k not in cached]
        if missing_indices:
            computed = self.inner.embed([texts[i] for i in missing_indices])
            now = time.time()
            with self.store.connect() as c:
                for idx, vec in zip(missing_indices, computed):
                    k = keys[idx]
                    cached[k] = vec
                    c.execute(
                        "INSERT INTO embeddings_cache(key, model, vector, created) VALUES(?,?,?,?) "
                        "ON CONFLICT(key) DO UPDATE SET vector=excluded.vector, created=excluded.created",
                        (k, self.model_id, json.dumps(vec), now),
                    )
        return [cached[k] for k in keys]
