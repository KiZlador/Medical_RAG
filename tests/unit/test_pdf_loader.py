import pytest
from pathlib import Path
from src.medical_rag.ingestion.pdf_loader import load_pdf


def test_load_pdf_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_pdf("nonexistent.pdf")


@pytest.mark.skipif(
    not Path("data/sample_medical_docs/test.pdf").exists(),
    reason="Test PDF not available"
)
def test_load_pdf_success():
    docs = load_pdf("data/sample_medical_docs/test.pdf")
    assert len(docs) > 0
    assert docs[0].metadata["source"] == "test.pdf"