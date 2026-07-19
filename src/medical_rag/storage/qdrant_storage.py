from __future__ import annotations

import uuid
import structlog
from typing import Optional

from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    SparseVectorParams,
    SparseIndexParams,
    SparseVector,
    Filter,
    FieldCondition,
    MatchValue,
    FilterSelector,
    FusionQuery,
    Fusion,
    Prefetch,
)

from src.medical_rag.config import get_settings
from src.medical_rag.custom_types import SearchResult

logger = structlog.get_logger(__name__)


class QdrantStorage:
    _instance: Optional[QdrantStorage] = None

    def __init__(self):
        settings = get_settings()
        self.client = QdrantClient(
            url=settings.qdrant.url,
            timeout=settings.qdrant.timeout,
        )
        self.collection = settings.qdrant.collection
        self.vector_dim = settings.qdrant.vector_dim
        self._ensure_collection()

    @classmethod
    def get_instance(cls) -> QdrantStorage:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _ensure_collection(self):
        if not self.client.collection_exists(self.collection):
            logger.info("Creating Qdrant collection", collection=self.collection)
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "dense": VectorParams(
                        size=self.vector_dim,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(
                            on_disk=False,
                        )
                    )
                },
            )
            logger.info("Collection created successfully")
        else:
            logger.debug("Collection already exists", collection=self.collection)

    @staticmethod
    def _build_sparse_vector(sparse_dict: dict[int, float]) -> SparseVector:
        indices = list(sparse_dict.keys())
        values = list(sparse_dict.values())
        return SparseVector(indices=indices, values=values)

    def upsert(
        self,
        texts: list[str],
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict[int, float]],
        payloads: list[dict],
        source_id: str,
    ) -> int:
        if not texts:
            logger.warning("No texts to upsert")
            return 0

        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
            for i in range(len(texts))
        ]

        points = []
        for i, (text, dense_vec, sparse_dict, payload) in enumerate(
            zip(texts, dense_vectors, sparse_vectors, payloads)
        ):
            points.append(
                PointStruct(
                    id=ids[i],
                    vector={
                        "dense": dense_vec,
                        "sparse": self._build_sparse_vector(sparse_dict),
                    },
                    payload={
                        **payload,
                        "text": text,
                        "source": source_id,
                    },
                )
            )

        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection,
                points=batch,
            )
            logger.debug("Upserted batch", batch_size=len(batch), total=len(points))

        logger.info(
            "Upsert completed",
            source=source_id,
            num_points=len(points),
        )
        return len(points)

    def search(
        self,
        query_dense: list[float],
        query_sparse: dict[int, float],
        top_k: int = 5,
        source_filter: Optional[str] = None,
        page_filter: Optional[int] = None,
    ) -> list[SearchResult]:
        must_conditions = []
        if source_filter:
            must_conditions.append(
                FieldCondition(
                    key="source",
                    match=MatchValue(value=source_filter),
                )
            )
        if page_filter is not None:
            must_conditions.append(
                FieldCondition(
                    key="page_number",
                    match=MatchValue(value=page_filter),
                )
            )
        query_filter = Filter(must=must_conditions) if must_conditions else None

        sparse_query = self._build_sparse_vector(query_sparse)

        results = self.client.query_points(
            collection_name=self.collection,
            query=FusionQuery(fusion=Fusion.RRF),
            prefetch=[
                Prefetch(
                    query=query_dense,
                    using="dense",
                    limit=top_k * 2,
                ),
                Prefetch(
                    query=sparse_query,
                    using="sparse",
                    limit=top_k * 2,
                ),
            ],
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        search_results = []
        for point in results.points:
            payload = point.payload or {}
            search_results.append(
                SearchResult(
                    id=str(point.id),
                    score=point.score if point.score is not None else 0.0,
                    text=payload.get("text", ""),
                    source=payload.get("source", ""),
                    page_number=payload.get("page_number", 0),
                    metadata={
                        k: v for k, v in payload.items()
                        if k not in ["text", "source", "page_number"]
                    },
                )
            )

        logger.debug(
            "Search completed",
            num_results=len(search_results),
            source_filter=source_filter,
            page_filter=page_filter,
        )
        return search_results

    def delete_by_source(self, source_id: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="source",
                            match=MatchValue(value=source_id),
                        )
                    ]
                )
            ),
        )
        logger.info("Deleted points by source", source=source_id)