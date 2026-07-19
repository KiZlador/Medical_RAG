from __future__ import annotations

import time
import structlog

from src.medical_rag.config import get_settings
from src.medical_rag.custom_types import RetrievalResult, SearchResult
from src.medical_rag.storage import QdrantStorage
from src.medical_rag.ingestion.embeddings import embed_texts
from src.medical_rag.retrieval.sparse_embeddings import embed_query_sparse
from src.medical_rag.retrieval.reranker import rerank

logger = structlog.get_logger(__name__)


def retrieve(
    query: str,
    top_k: int | None = None,
    source_filter: str | None = None,
    page_filter: int | None = None,
    use_reranker: bool = True,
) -> RetrievalResult:
    start_time = time.time()
    settings = get_settings()
    top_k = top_k or settings.retrieval.top_k

    logger.info(
        "Starting retrieval",
        query_length=len(query),
        top_k=top_k,
        use_reranker=use_reranker,
    )

    logger.debug("Generating query embeddings")
    query_dense = embed_texts([query])[0]
    query_sparse = embed_query_sparse(query)

    logger.debug("Executing hybrid search")
    storage = QdrantStorage.get_instance()
    candidates_to_retrieve = top_k * 4 if use_reranker else top_k

    candidates = storage.search(
        query_dense=query_dense,
        query_sparse=query_sparse,
        top_k=candidates_to_retrieve,
        source_filter=source_filter,
        page_filter=page_filter,
    )

    logger.debug(
        "Hybrid search completed",
        candidates_found=len(candidates),
    )

    if use_reranker and candidates:
        logger.debug("Applying cross-encoder reranking")
        final_results = rerank(query, candidates, top_k=top_k)
    else:
        final_results = candidates[:top_k]

    retrieval_time_ms = (time.time() - start_time) * 1000

    result = RetrievalResult(
        query=query,
        results=final_results,
        total_found=len(candidates),
        retrieval_time_ms=retrieval_time_ms,
    )

    logger.info(
        "Retrieval completed",
        query=query[:50],
        candidates=len(candidates),
        final=len(final_results),
        time_ms=round(retrieval_time_ms, 2),
    )

    return result