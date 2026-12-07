from pathlib import Path

from documind.retrieval.hybrid import Retriever, rrf

FIXTURE = Path(__file__).parent.parent / "eval" / "fixtures" / "chunks.jsonl"


def test_rrf_prefers_docs_ranked_high_in_both_lists():
    fused = dict(rrf([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] > fused["c"] and fused["b"] > fused["d"]
    assert list(fused)[0] in {"a", "b"}


def test_bm25_finds_the_right_chunk():
    r = Retriever(FIXTURE)
    hits = r.retrieve("Globex distribution centers countries", k=3, mode="bm25", rerank=False)
    assert "214 distribution centers" in hits[0].text


def test_metadata_filter_restricts_results():
    r = Retriever(FIXTURE)
    hits = r.retrieve("fiscal 2025 net sales", k=5, mode="bm25", rerank=False, filters={"ticker": "GLOBX"})
    assert hits and all(h.metadata["ticker"] == "GLOBX" for h in hits)
