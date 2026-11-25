"""Mixed CJK + SQL identifier tokenizer and Okapi BM25 lexical index."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_ASCII_TOKEN = re.compile(r"[a-z0-9_]+")
_CJK_SPAN = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize snake_case SQL identifiers alongside Chinese unigrams and bigrams."""
    norm = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for match in _ASCII_TOKEN.finditer(norm):
        word = match.group(0)
        tokens.append(word)
        if "_" in word:
            tokens.extend(part for part in word.split("_") if len(part) > 1)
    for match in _CJK_SPAN.finditer(norm):
        span = match.group(0)
        tokens.extend(list(span))
        if len(span) >= 2:
            tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
    return tokens


class BM25Index:
    """In-memory Okapi BM25 scorer over heterogeneous schema, metric, and document cards."""

    def __init__(self, doc_ids: list[str], texts: list[str], *, k1: float = 1.5, b: float = 0.75):
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts length mismatch")
        self.doc_ids = list(doc_ids)
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()
        for text in texts:
            toks = tokenize_mixed(text)
            counts = Counter(toks)
            self.doc_freqs.append(counts)
            self.doc_lens.append(len(toks))
            for term in counts:
                df[term] += 1
        self.n_docs = len(self.doc_ids)
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        if not self.n_docs:
            return []
        q_terms = tokenize_mixed(query)
        if not q_terms:
            return []
        scores: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self.doc_ids):
            tf_map = self.doc_freqs[idx]
            dl = self.doc_lens[idx] or 1
            score = 0.0
            for term in q_terms:
                tf = tf_map.get(term, 0)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((doc_id, score))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]
