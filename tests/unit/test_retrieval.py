import pytest
from src.medical_rag.custom_types import SearchResult
from src.medical_rag.retrieval.reranker import rerank


def test_rerank_empty_list():
    results = rerank("test query", [])
    assert results == []


def test_rerank_single_result():
    results = [
        SearchResult(
            id="1",
            score=0.5,
            text="Cancer is a disease characterized by uncontrolled cell growth.",
            source="test.pdf",
            page_number=1,
        )
    ]
    reranked = rerank("What is cancer?", results, top_k=1)
    assert len(reranked) == 1
    assert reranked[0].id == "1"


def test_rerank_reorders_by_relevance():
    results = [
        SearchResult(
            id="1",
            score=0.9,
            text="The weather today is sunny and warm.",
            source="test.pdf",
            page_number=1,
        ),
        SearchResult(
            id="2",
            score=0.5,
            text="Cancer treatment often involves chemotherapy and radiation therapy.",
            source="test.pdf",
            page_number=2,
        ),
        SearchResult(
            id="3",
            score=0.7,
            text="Stock market crashed yesterday.",
            source="test.pdf",
            page_number=3,
        ),
    ]
    reranked = rerank("What are cancer treatments?", results, top_k=3)
    assert reranked[0].id == "2"
    assert "original_score" in reranked[0].metadata


def test_rerank_respects_top_k():
    results = [
        SearchResult(
            id=str(i),
            score=0.5,
            text=f"Text {i} about medical topics.",
            source="test.pdf",
            page_number=i,
        )
        for i in range(10)
    ]
    reranked = rerank("medical query", results, top_k=3)
    assert len(reranked) == 3


def test_sparse_embeddings_empty():
    from src.medical_rag.retrieval.sparse_embeddings import embed_texts_sparse
    result = embed_texts_sparse([])
    assert result == []


def test_sparse_embeddings_single():
    from src.medical_rag.retrieval.sparse_embeddings import embed_texts_sparse
    result = embed_texts_sparse(["This is a test document about cancer."])
    assert len(result) == 1
    assert isinstance(result[0], dict)
    assert len(result[0]) > 0


def test_sparse_query_embedding():
    from src.medical_rag.retrieval.sparse_embeddings import embed_query_sparse
    result = embed_query_sparse("What is cancer?")
    assert isinstance(result, dict)
    assert len(result) > 0