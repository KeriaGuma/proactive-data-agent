"""Dense embedding clients, SQLite SHA-256 vector cache, and offline deterministic embedder."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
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
    """OpenAI-compatible /embeddings client."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 20.0):
        if not api_key:
            raise ValueError("Missing embedding API key")
        self.url = base_url.rstrip("/")
        self.key = api_key
        self.model = model
        self.model_id = f"http:{model}"
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> HTTPEmbedder | None:
        key = os.getenv("CHATBI_EMBEDDING_API_KEY") or os.getenv("CHATBI_API_KEY")
        base = os.getenv("CHATBI_EMBEDDING_API_BASE") or os.getenv("CHATBI_API_BASE")
        model = os.getenv("CHATBI_EMBEDDING_MODEL")
        if not (key and base and model):
            return None
        return cls(base_url=base, api_key=key, model=model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with httpx.Client(timeout=self.timeout, trust_env=False) as client:
            resp = client.post(
                f"{self.url}/embeddings",
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": self.model, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        return [[float(v) for v in item["embedding"]] for item in ordered]


# Domain-aware bilingual concept anchors improve offline vector recall in zero-key tests.
_CONCEPT_ANCHORS: tuple[tuple[str, ...], ...] = (
    ("gmv", "成交额", "交易额", "销售额", "price", "freight_value", "含运费"),
    ("item_sales", "商品金额", "商品销售额", "货款", "不含运费"),
    ("paid_amount", "实付", "支付", "付款", "payment_value", "order_payments", "voucher"),
    ("orders", "订单量", "订单数", "单量", "有效订单", "canceled", "unavailable"),
    ("buyers", "客户数", "买家", "去重", "customer_unique_id", "customers"),
    ("aov", "客单价", "笔单价", "单均", "平均订单金额"),
    ("on_time_rate", "准时率", "准时送达", "延迟", "延误", "delivered", "order_delivered_customer_date"),
    ("late_ship_rate", "超时发货", "最晚发货", "交物流", "shipping_limit_date", "order_delivered_carrier_date"),
    ("avg_review", "评分", "评价", "好评", "差评", "review_score", "order_reviews"),
    ("buyer_state", "买家州", "地区", "区域", "运营组", "customer_state", "region", "ops_regions"),
    ("seller_state", "卖家州", "卖家", "seller_id", "sellers"),
    ("category", "类目", "品类", "商品", "product_category_name", "products"),
)


class FeatureHashEmbedder:
    """Deterministic L2-normalized signed feature hashing + bilingual concept projection (offline/CI safe)."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.model_id = f"deterministic-hash-{dim}"

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize_mixed(text)
        lowered = text.lower()
        for idx, group in enumerate(_CONCEPT_ANCHORS):
            hits = sum(1 for kw in group if kw in lowered)
            if hits:
                vec[idx % self.dim] += 2.5 * hits
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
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
