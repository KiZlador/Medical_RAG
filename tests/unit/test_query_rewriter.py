import pytest
from src.medical_rag.routing.query_rewriter import QueryRewriter


def test_rewriter_basic():
    rewriter = QueryRewriter()
    original = "Which methods uset to treat cancer"
    rewritten = rewriter.rewrite(original)
    assert len(rewritten) > 0
    assert "cancer" in rewritten.lower()


def test_rewriter_should_rewrite():
    rewriter = QueryRewriter()
    assert not rewriter.should_rewrite("cancer")
    assert not rewriter.should_rewrite("")
    assert not rewriter.should_rewrite("Is cancer curable?")
    assert not rewriter.should_rewrite("What are the side effects of chemotherapy?")
    assert not rewriter.should_rewrite("treatment")
    assert rewriter.should_rewrite("Which methods uset to treat cancer")
    assert rewriter.should_rewrite("Compare surgery vs radiation")


def test_rewriter_empty_query():
    rewriter = QueryRewriter()
    result = rewriter.rewrite("")
    assert result == ""
    result = rewriter.rewrite("   ")
    assert result == "   "


def test_rewriter_preserves_intent():
    rewriter = QueryRewriter()
    well_formed_queries = [
        "What are the side effects of chemotherapy?",
        "Is cancer curable?",
    ]
    for query in well_formed_queries:
        rewritten = rewriter.rewrite(query)
        assert rewritten == query, f"Well-formed query was modified: {query} → {rewritten}"

    queries_with_typos = [
        "Which methods uset to treat cancer",
        "Compare surgery vs radiation",
    ]
    for query in queries_with_typos:
        rewritten = rewriter.rewrite(query)
        assert len(rewritten) > 0
        assert len(rewritten) < len(query) * 2