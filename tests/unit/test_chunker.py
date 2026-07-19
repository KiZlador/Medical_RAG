from llama_index.core.schema import Document
from src.medical_rag.ingestion.chunker import chunk_documents


def test_chunk_documents_empty():
    result = chunk_documents([], source_id="test.pdf")
    assert result == []


def test_chunk_documents_single_page():
    doc = Document(text="This is a test document with some content. " * 50)
    result = chunk_documents([doc], source_id="test.pdf")
    assert len(result) > 0
    chunk_text, chunk_meta = result[0]
    assert chunk_meta.source == "test.pdf"
    assert chunk_meta.page_number == 1
    assert len(chunk_text) > 0