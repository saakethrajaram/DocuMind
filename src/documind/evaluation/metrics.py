"""Retrieval metrics. Relevance is judged by whether a gold evidence snippet appears in the chunk,
which stays valid when you change chunk size (chunk ids change, evidence text does not)."""

from __future__ import annotations

import re

import numpy as np


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def covers(chunk_text: str, evidence: str) -> bool:
    return normalize(evidence) in normalize(chunk_text)


def evidence_recall(hit_texts: list[str], evidence: list[str], k: int) -> float:
    """Fraction of gold evidence snippets found in the top-k hits (handles multi-hop)."""
    top = hit_texts[:k]
    found = sum(any(covers(t, e) for t in top) for e in evidence)
    return found / len(evidence)


def hit_rate(hit_texts: list[str], evidence: list[str], k: int) -> float:
    return float(any(covers(t, e) for t in hit_texts[:k] for e in evidence))


def reciprocal_rank(hit_texts: list[str], evidence: list[str]) -> float:
    for rank, t in enumerate(hit_texts, start=1):
        if any(covers(t, e) for e in evidence):
            return 1.0 / rank
    return 0.0


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else 0.0
