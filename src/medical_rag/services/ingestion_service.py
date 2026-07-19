from __future__ import annotations

import structlog
from pathlib import Path
from typing import Optional

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.medical_rag.ingestion import load_pdf, chunk_documents, embed_texts
from src.medical_rag.retrieval.sparse_embeddings import embed_texts_sparse
from src.medical_rag.storage import QdrantStorage

logger = structlog.get_logger(__name__)


class IngestionService:
    @staticmethod
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, TimeoutError)),
        reraise=True,
    )
    def ingest_pdf(
        pdf_path: str | Path,
        source_id: Optional[str] = None,
        use_semantic_chunking: bool = True,
    ) -> dict:
        pdf_path = Path(pdf_path)
        source_id = source_id or pdf_path.name

        logger.info(
            "Starting ingestion",
            source=source_id,
            path=str(pdf_path),
            use_semantic=use_semantic_chunking,
        )

        logger.debug("Loading PDF")
        documents = load_pdf(pdf_path)
        total_pages = len(documents)

        logger.debug("Chunking documents")
        chunks_with_metadata = chunk_documents(
            documents,
            source_id=source_id,
            use_semantic=use_semantic_chunking,
        )

        if not chunks_with_metadata:
            logger.warning("No chunks created from PDF", source=source_id)
            return {
                "source_id": source_id,
                "total_chunks": 0,
                "total_pages": total_pages,
            }

        logger.debug("Generating embeddings")
        texts = [chunk for chunk, _ in chunks_with_metadata]
        dense_vectors = embed_texts(texts)
        sparse_vectors = embed_texts_sparse(texts)

        logger.debug("Upserting to Qdrant")
        storage = QdrantStorage.get_instance()

        payloads = [
            {
                "page_number": meta.page_number,
                "chunk_index": meta.chunk_index,
                "char_start": meta.char_start,
                "char_end": meta.char_end,
            }
            for _, meta in chunks_with_metadata
        ]

        num_upserted = storage.upsert(
            texts=texts,
            dense_vectors=dense_vectors,
            sparse_vectors=sparse_vectors,
            payloads=payloads,
            source_id=source_id,
        )

        logger.info(
            "Ingestion completed",
            source=source_id,
            chunks=num_upserted,
            pages=total_pages,
        )

        return {
            "source_id": source_id,
            "total_chunks": num_upserted,
            "total_pages": total_pages,
        }