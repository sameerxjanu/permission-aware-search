"""Hybrid retrieval: BM25 (rank_bm25) + dense cosine, fused with reciprocal rank fusion.

With no embedder the index is BM25 only (used by `pasearch search` so it runs without a model)."""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

RRF_K = 60         # constant from Cormack, Clarke & Buettcher (2009)
RANK_DEPTH = 50    # how deep each ranked list goes into the fusion

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "has", "have", "how",
    "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "should", "that", "the", "their",
    "this", "to", "was", "we", "were", "what", "when", "which", "who", "will", "with", "you", "your",
})


def tokenize(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())  # 450,000 -> 450000
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS]


def rrf(rankings: list[list], k: int = RRF_K) -> dict:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank(d)), rank from 1."""
    scores: dict = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores


def _unit_rows(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


class Index:
    """One entry per paragraph. Search can be limited to a subset of documents."""

    def __init__(self, corpus: dict, matters: list[dict], embedder):
        names = {m["id"]: m.get("name", "") for m in matters}
        self.docs = {d["id"]: d for d in corpus["docs"]}
        self.units = []
        for doc in corpus["docs"]:
            header = " ".join(filter(None, [doc["title"], doc.get("matter"), names.get(doc.get("matter"))]))
            for para in doc["paragraphs"]:
                self.units.append(
                    {"doc": doc["id"], "para": para["id"], "text": para["text"],
                     "index_text": f"{header}. {para['text']}"}
                )
        self.bm25 = BM25Okapi([tokenize(u["index_text"]) for u in self.units])
        self.embedder = embedder
        self.vectors = None
        if embedder is not None:
            self.vectors = _unit_rows(embedder.embed([u["index_text"] for u in self.units], kind="document"))
        self._query_vectors: dict = {}

    def _query_vector(self, question: str) -> np.ndarray:
        if question not in self._query_vectors:
            self._query_vectors[question] = _unit_rows(self.embedder.embed([question], kind="query"))[0]
        return self._query_vectors[question]

    def search(self, question: str, keep=None, top_k: int = 6) -> list[dict]:
        """Best paragraphs among documents where keep(doc) is true (all when keep is None)."""
        candidates = [i for i, u in enumerate(self.units) if keep is None or keep(self.docs[u["doc"]])]
        if not candidates:
            return []
        bm25_all = self.bm25.get_scores(tokenize(question))
        by_bm25 = [i for i in sorted(candidates, key=lambda i: (-bm25_all[i], i)) if bm25_all[i] > 0]
        rankings = [by_bm25[:RANK_DEPTH]]
        if self.vectors is not None:
            dense_all = self.vectors @ self._query_vector(question)
            rankings.append(sorted(candidates, key=lambda i: (-dense_all[i], i))[:RANK_DEPTH])
        else:
            dense_all = np.zeros(len(self.units))
        fused = rrf(rankings)
        best = sorted(fused, key=lambda i: (-fused[i], i))[:top_k]
        return [
            {"doc": self.units[i]["doc"], "para": self.units[i]["para"],
             "bm25": round(float(bm25_all[i]), 2), "dense": round(float(dense_all[i]), 3),
             "rrf": round(fused[i], 4), "text": self.units[i]["text"]}
            for i in best
        ]
