import pytest

from documind.ingestion.chunking import chunk_document, split_sections, window_words


def test_window_overlap_and_coverage():
    text = " ".join(str(i) for i in range(1000))
    wins = window_words(text, size=100, overlap=20)
    assert wins[0].split()[-20:] == wins[1].split()[:20]
    assert wins[-1].split()[-1] == "999"


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        window_words("a b c", size=5, overlap=5)


def test_sections_split_on_items_and_drop_stubs():
    body = " ".join(["word"] * 60)
    text = f"Item 1. Business\n{body}\nItem 1A. Risk Factors\n{body}\nItem 2. Properties\nshort"
    labels = [label for label, _ in split_sections(text)]
    assert labels == ["Item 1 Business", "Item 1A Risk Factors"]


def test_chunk_ids_are_deterministic_and_unique():
    text = "Item 7. MD&A\n" + " ".join(["revenue"] * 500)
    a = chunk_document("AAPL", text, {"company": "Apple"}, size=100, overlap=10)
    b = chunk_document("AAPL", text, {"company": "Apple"}, size=100, overlap=10)
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a) > 1
    assert a[0].text.startswith("[Apple | Item 7")
