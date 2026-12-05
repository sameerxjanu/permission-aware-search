import pytest

from pasearch.pipeline import map_citations
from pasearch.retrieve import Index, rrf, tokenize


def test_rrf_scores_match_the_formula():
    scores = rrf([["a", "b", "c"], ["b", "a"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert rrf([]) == {}


def test_rrf_prefers_items_ranked_by_both_lists():
    scores = rrf([["x", "y"], ["z", "y"]])
    assert max(scores, key=scores.get) == "y"


def test_tokenize_joins_thousands_and_drops_stopwords():
    assert tokenize("What is the £4,250,000 price in CORP-1104?") == ["4250000", "price", "corp", "1104"]
    assert tokenize("What should I do if I lose my work laptop?") == ["lose", "work", "laptop"]


def test_search_respects_the_keep_filter(index):
    hits = index.search("Project Larch purchase price", keep=lambda d: d["group"] == "firm")
    assert hits and all(h["doc"] == "firm-holiday-policy" for h in hits)
    assert index.search("anything", keep=lambda d: False) == []


def test_search_ranks_the_right_paragraph_first(index):
    top = index.search("long-stop date for completion of Project Larch")[0]
    assert (top["doc"], top["para"]) == ("corp-1104-spa-draft", "p2")
    assert set(top) >= {"bm25", "dense", "rrf"}


SOURCES = [{"doc": "d1", "para": "p2", "dense": 0.8}, {"doc": "d2", "para": "p5", "dense": 0.6},
           {"doc": "d3", "para": "p1", "dense": 0.4}]


def test_citations_map_to_doc_and_paragraph():
    text, citations = map_citations("The date is 31 March 2027 [1]. See also [3, 1].", SOURCES)
    assert text == "The date is 31 March 2027 [1]. See also [3][1]."
    assert citations == [{"n": 1, "doc": "d1", "para": "p2", "score": 0.8}, {"n": 3, "doc": "d3", "para": "p1", "score": 0.4}]


def test_citations_to_missing_sources_are_removed():
    text, citations = map_citations("Paid in cash [7]. Capped [2] [9].", SOURCES)
    assert text == "Paid in cash. Capped [2]."
    assert [c["n"] for c in citations] == [2]


def test_without_an_embedder_search_is_bm25_only(corpus):
    from conftest import FIRM
    index = Index(corpus, FIRM["matters"], None)
    top = index.search("long-stop date for completion of Project Larch")[0]
    assert (top["doc"], top["para"]) == ("corp-1104-spa-draft", "p2") and top["dense"] == 0.0
    assert index.search("zebra xylophone") == []
