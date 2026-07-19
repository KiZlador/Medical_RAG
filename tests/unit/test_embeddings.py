from src.medical_rag.ingestion.embeddings import embed_texts


def test_embed_texts_empty():
    result = embed_texts([])
    assert result == []


def test_embed_texts_single():
    result = embed_texts(["This is a test sentence."])
    assert len(result) == 1
    assert len(result[0]) == 768


def test_embed_texts_multiple():
    texts = ["First sentence.", "Second sentence.", "Third sentence."]
    result = embed_texts(texts)
    assert len(result) == 3
    assert all(len(emb) == 768 for emb in result)