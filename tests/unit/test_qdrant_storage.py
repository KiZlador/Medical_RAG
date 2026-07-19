import pytest
from src.medical_rag.storage import QdrantStorage


def test_qdrant_singleton():
    instance1 = QdrantStorage.get_instance()
    instance2 = QdrantStorage.get_instance()
    assert instance1 is instance2


def test_collection_exists():
    storage = QdrantStorage.get_instance()
    assert storage.client.collection_exists(storage.collection)


def test_upsert_and_search():
    storage = QdrantStorage.get_instance()

    texts = ["This is a test document about cancer treatment."]
    dense_vectors = [[0.1] * 768]
    sparse_vectors = [{0: 1.0, 1: 0.5}]
    payloads = [{"page_number": 1, "chunk_index": 0}]
    source_id = "test_doc.pdf"

    num_upserted = storage.upsert(texts, dense_vectors, sparse_vectors, payloads, source_id)
    assert num_upserted == 1

    results = storage.search(
        query_dense=[0.1] * 768,
        query_sparse={0: 1.0},
        top_k=1,
    )
    assert len(results) > 0
    assert results[0].text == texts[0]

    storage.delete_by_source(source_id)