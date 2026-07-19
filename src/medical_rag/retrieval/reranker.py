from __future__ import annotations

import structlog
from typing import Optional

from sentence_transformers import CrossEncoder

from src.medical_rag.config import get_settings
from src.medical_rag.custom_types import SearchResult

logger = structlog.get_logger(__name__)


class RerankerModel:
    _instance: Optional[CrossEncoder] = None

    @classmethod
    def get_model(cls) -> CrossEncoder:
        if cls._instance is None:
            settings = get_settings()
            model_name = settings.reranker.model_name
            logger.info("Loading reranker model", model=model_name)
            cls._instance = CrossEncoder(model_name)
            logger.info("Reranker model loaded successfully")
        return cls._instance


def rerank(
    query: str,
    results: list[SearchResult],
    top_k: Optional[int] = None,
) -> list[SearchResult]:
    if not results:
        return []

    settings = get_settings()
    top_k = top_k or settings.reranker.top_k
    model = RerankerModel.get_model()

    logger.debug(
        "Reranking results",
        num_candidates=len(results),
        top_k=top_k,
    )

    pairs = [(query, result.text) for result in results]
    scores = model.predict(pairs)

    reranked = []
    for result, score in zip(results, scores):
        reranked.append(
            SearchResult(
                id=result.id,
                score=float(score),
                text=result.text,
                source=result.source,
                page_number=result.page_number,
                metadata={
                    **result.metadata,
                    "original_score": result.score,
                },
            )
        )

    reranked.sort(key=lambda x: x.score, reverse=True)
    final = reranked[:top_k]

    logger.info(
        "Reranking completed",
        candidates=len(results),
        returned=len(final),
        top_score=final[0].score if final else 0.0,
    )

    return final