"""Dense + BM25 retrieval with Reciprocal Rank Fusion and optional cross-encoder reranking.

Modes (used for ablations): dense | bm25 | hybrid. Heavy models load lazily, so bm25-only runs
(e.g. in CI) need no GPU, no downloads and no vector DB.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from documind.config import get_settings

_TOKEN = re.compile(r"\w+")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge convention


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    score: float


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def load_chunks(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Retriever:
    def __init__(self, chunks_path: Path | str | None = None):
        self.settings = get_settings()
        path = Path(chunks_path) if chunks_path else self.settings.chunks_path
        self.chunks = {c["id"]: c for c in load_chunks(path)}
        self._ids = list(self.chunks)
        self._bm25 = BM25Okapi([tokenize(self.chunks[i]["text"]) for i in self._ids])
        self._embedder = None
        self._client = None
        self._reranker = None

    # ---- helpers -------------------------------------------------------------------------
    @staticmethod
    def _passes(meta: dict, filters: dict | None) -> bool:
        return not filters or all(meta.get(k) == v for k, v in filters.items())

    def _hit(self, cid: str, score: float) -> Hit:
        c = self.chunks[cid]
        return Hit(cid, c["text"], c["metadata"], score)

    # ---- retrievers ----------------------------------------------------------------------
    def bm25_search(self, query: str, n: int, filters: dict | None = None) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        out = []
        for idx in np.argsort(scores)[::-1]:
            if scores[idx] <= 0:
                break
            cid = self._ids[idx]
            if self._passes(self.chunks[cid]["metadata"], filters):
                out.append(cid)
                if len(out) == n:
                    break
        return out

    def dense_search(self, query: str, n: int, filters: dict | None = None) -> list[str]:
        from qdrant_client import QdrantClient, models
        from sentence_transformers import SentenceTransformer

        s = self.settings
        if self._embedder is None:
            self._embedder = SentenceTransformer(s.embed_model)
            self._client = (
                QdrantClient(url=s.qdrant_url) if s.qdrant_url else QdrantClient(path=str(s.data_dir / "qdrant"))
            )
        vec = self._embedder.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
        qfilter = None
        if filters:
            qfilter = models.Filter(
                must=[models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in filters.items()]
            )
        res = self._client.query_points(s.collection, query=vec, limit=n, query_filter=qfilter)
        return [str(p.id) for p in res.points]

    def rerank(self, query: str, ids: list[str]) -> list[Hit]:
        from sentence_transformers import CrossEncoder

        if self._reranker is None:
            self._reranker = CrossEncoder(self.settings.rerank_model)
        scores = self._reranker.predict([(query, self.chunks[i]["text"]) for i in ids])
        order = np.argsort(scores)[::-1]
        return [self._hit(ids[i], float(scores[i])) for i in order]

    # ---- public API ----------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        k: int = 5,
        mode: str = "hybrid",
        rerank: bool = True,
        candidates: int = 30,
        filters: dict | None = None,
    ) -> list[Hit]:
        if mode == "bm25":
            ranked = [(i, 0.0) for i in self.bm25_search(query, candidates, filters)]
        elif mode == "dense":
            ranked = [(i, 0.0) for i in self.dense_search(query, candidates, filters)]
        elif mode == "hybrid":
            ranked = rrf([self.dense_search(query, candidates, filters), self.bm25_search(query, candidates, filters)])
        else:
            raise ValueError(f"unknown mode: {mode}")

        ids = [i for i, _ in ranked[:candidates]]
        if rerank and ids:
            return self.rerank(query, ids)[:k]
        score_by_id = dict(ranked)
        return [self._hit(i, score_by_id[i]) for i in ids[:k]]
