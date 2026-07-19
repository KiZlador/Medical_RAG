import pytest
import numpy as np
from pathlib import Path

from src.medical_rag.ingestion import load_pdf, chunk_documents, embed_texts
from src.medical_rag.ingestion.embeddings import EmbeddingModel

TEST_PDF_PATH = Path("data/sample_medical_docs/test.pdf")


def compute_chunk_metrics(chunks: list[tuple[str, "ChunkMetadata"]], original_text: str) -> dict:
    if not chunks:
        return {"error": "no chunks"}

    chunk_texts = [text for text, _ in chunks]
    chunk_lengths = [len(t) for t in chunk_texts]

    metrics = {
        "count": len(chunks),
        "size_min": min(chunk_lengths),
        "size_max": max(chunk_lengths),
        "size_avg": sum(chunk_lengths) / len(chunk_lengths),
        "size_median": sorted(chunk_lengths)[len(chunk_lengths) // 2],
    }

    total_chunk_chars = sum(chunk_lengths)
    metrics["coverage_pct"] = (total_chunk_chars / len(original_text)) * 100 if original_text else 0

    metrics["empty_chunks"] = sum(1 for t in chunk_texts if len(t) < 50)

    if len(chunk_texts) > 1:
        overlaps = []
        for i in range(len(chunk_texts) - 1):
            text_a, text_b = chunk_texts[i], chunk_texts[i + 1]
            common = 0
            min_len = min(len(text_a), len(text_b))
            for j in range(min(100, min_len)):
                if text_a[-(j+1)] == text_b[j]:
                    common += 1
                else:
                    break
            overlaps.append(common)
        metrics["avg_overlap_chars"] = sum(overlaps) / len(overlaps) if overlaps else 0
    else:
        metrics["avg_overlap_chars"] = 0

    try:
        model = EmbeddingModel.get_model()
        coherences = []
        for text in chunk_texts[:5]:
            sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 20]
            if len(sentences) >= 2:
                embs = model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)
                similarities = []
                for i in range(len(embs)):
                    for j in range(i + 1, len(embs)):
                        similarities.append(float(np.dot(embs[i], embs[j])))
                if similarities:
                    coherences.append(sum(similarities) / len(similarities))
        metrics["semantic_coherence"] = sum(coherences) / len(coherences) if coherences else None
    except Exception as e:
        metrics["semantic_coherence_error"] = str(e)

    return metrics


@pytest.mark.skipif(
    not TEST_PDF_PATH.exists(),
    reason=f"Test PDF not found at {TEST_PDF_PATH}"
)
def test_full_ingestion_pipeline():
    documents = load_pdf(TEST_PDF_PATH)
    assert len(documents) > 0, "No documents loaded"
    print(f"✅ Loaded {len(documents)} pages")

    chunks = chunk_documents(
        documents,
        source_id=TEST_PDF_PATH.name,
        chunk_size=1000,
        chunk_overlap=200,
        use_semantic=True,
    )
    assert len(chunks) > 0, "No chunks created"

    original_text = " ".join(doc.text for doc in documents if hasattr(doc, "text"))
    metrics = compute_chunk_metrics(chunks, original_text)
    print(f"✅ Created {metrics['count']} chunks")
    print(f"   📏 Size: min={metrics['size_min']}, max={metrics['size_max']}, "
          f"avg={metrics['size_avg']:.0f}, median={metrics['size_median']}")
    print(f"   📊 Coverage: {metrics['coverage_pct']:.1f}%")
    print(f"   🔄 Avg overlap: {metrics['avg_overlap_chars']:.0f} chars")
    print(f"   ⚠️  Empty chunks (<50 chars): {metrics['empty_chunks']}")
    if metrics.get('semantic_coherence') is not None:
        print(f"   🧠 Semantic coherence: {metrics['semantic_coherence']:.3f}")

    assert metrics['count'] >= 20, f"Too few chunks: {metrics['count']}"
    assert metrics['coverage_pct'] > 80, f"Low coverage: {metrics['coverage_pct']:.1f}%"
    empty_pct = (metrics['empty_chunks'] / metrics['count']) * 100 if metrics['count'] > 0 else 0
    assert empty_pct < 5, f"Too many empty chunks: {metrics['empty_chunks']} ({empty_pct:.1f}%)"

    texts = [chunk for chunk, _ in chunks[:3]]
    embeddings = embed_texts(texts)
    assert len(embeddings) == 3, "Not all embeddings generated"
    assert len(embeddings[0]) == 768, f"Wrong embedding dimension: {len(embeddings[0])}"
    print(f"✅ Generated {len(embeddings)} embeddings (dim={len(embeddings[0])})")
    print("\n✅ Full ingestion pipeline works!")


def test_pdf_loader_with_missing_file():
    with pytest.raises(FileNotFoundError):
        load_pdf("nonexistent.pdf")


def test_embeddings_with_empty_list():
    result = embed_texts([])
    assert result == []