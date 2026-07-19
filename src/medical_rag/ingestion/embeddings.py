from __future__ import annotations

import structlog
import torch
from sentence_transformers import SentenceTransformer
from src.medical_rag.config import get_settings

logger = structlog.get_logger(__name__)


class EmbeddingModel:
    _instance: SentenceTransformer | None = None

    @classmethod
    def get_model(cls) -> SentenceTransformer:
        if cls._instance is None:
            settings = get_settings()
            model_name = settings.embedding.model_name
            logger.info("Loading embedding model", model=model_name)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info("Using device for embeddings", device=device)
            cls._instance = SentenceTransformer(model_name, device=device)
            logger.info("Embedding model loaded successfully")
        return cls._instance


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = EmbeddingModel.get_model()
    logger.debug("Generating embeddings", num_texts=len(texts))
    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.tolist()


def get_embedding_dim() -> int:
    settings = get_settings()
    return settings.embedding.model_dim