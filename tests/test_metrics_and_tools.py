import pytest

from documind.agents.tools import safe_eval
from documind.evaluation.metrics import evidence_recall, hit_rate, reciprocal_rank


def test_retrieval_metrics():
    hits = ["nothing here", "net sales were $5 billion", "other"]
    ev = ["net sales were $5 billion"]
    assert reciprocal_rank(hits, ev) == 0.5
    assert hit_rate(hits, ev, k=1) == 0.0 and hit_rate(hits, ev, k=2) == 1.0
    assert evidence_recall(hits, ev + ["missing snippet"], k=3) == 0.5


def test_calculator_growth_rate():
    assert safe_eval("(394.3 - 365.8) / 365.8 * 100") == pytest.approx(7.791, abs=1e-2)
    assert safe_eval("1,200 + 300") == 1500


@pytest.mark.parametrize("bad", ["__import__('os').system('ls')", "2 ** 9999999", "open('x')", "a + 1"])
def test_calculator_rejects_unsafe_input(bad):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(bad)
