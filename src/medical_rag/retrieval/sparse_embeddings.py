from __future__ import annotations

import structlog
from typing import Optional

from fastembed import SparseTextEmbedding

from src.medical_rag.config import get_settings

logger = structlog.get_logger(__name__)


class SparseEmbeddingModel:
    _instance: Optional[SparseTextEmbedding] = None

    @classmethod
    def get_model(cls) -> SparseTextEmbedding:
        if cls._instance is None:
            model_name = "Qdrant/bm42-all-minilm-l6-v2-attentions"
            logger.info("Loading sparse embedding model", model=model_name)
            cls._instance = SparseTextEmbedding(model_name=model_name)
            logger.info("Sparse embedding model loaded successfully")
        return cls._instance


def embed_texts_sparse(texts: list[str]) -> list[dict[int, float]]:
    if not texts:
        return []

    model = SparseEmbeddingModel.get_model()
    logger.debug("Generating sparse embeddings", num_texts=len(texts))

    sparse_embeddings = list(model.passage_embed(texts))

    result = []
    for sparse_emb in sparse_embeddings:
        sparse_dict = dict(zip(sparse_emb.indices.tolist(), sparse_emb.values.tolist()))
        result.append(sparse_dict)

    return result


def embed_query_sparse(query: str) -> dict[int, float]:
    model = SparseEmbeddingModel.get_model()
    sparse_emb = next(iter(model.query_embed(query)))
    return dict(zip(sparse_emb.indices.tolist(), sparse_emb.values.tolist()))