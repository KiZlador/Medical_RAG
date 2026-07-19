from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    source: str = Field(description="Original filename or path")
    total_pages: int = Field(description="Total number of pages in the document")
    upload_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    title: Optional[str] = Field(default=None, description="Document title if available")


class ChunkMetadata(BaseModel):
    source: str = Field(description="Source document identifier")
    page_number: int = Field(description="Page number (1-indexed)")
    chunk_index: int = Field(description="Chunk index within the page")
    section_title: Optional[str] = Field(default=None, description="Section heading if detected")
    char_start: int = Field(description="Start character position in original text")
    char_end: int = Field(description="End character position in original text")


class IngestedDocument(BaseModel):
    source_id: str = Field(description="Unique identifier for the source document")
    total_chunks: int = Field(description="Number of chunks created")
    metadata: DocumentMetadata


class VectorPoint(BaseModel):
    id: str = Field(description="Deterministic UUID v5 for idempotency")
    vector: list[float] = Field(description="Embedding vector")
    payload: dict = Field(description="Metadata + text content")


class SearchResult(BaseModel):
    id: str
    score: float = Field(description="Similarity score")
    text: str = Field(description="Chunk text content")
    source: str = Field(description="Source document identifier")
    page_number: int = Field(description="Page number")
    metadata: dict = Field(default_factory=dict, description="Additional metadata")


class RetrievalResult(BaseModel):
    query: str
    results: list[SearchResult] = Field(description="Reranked search results")
    total_found: int = Field(description="Total results before reranking")
    retrieval_time_ms: float = Field(description="Retrieval time in milliseconds")


class LLMProvider(str, Enum):
    LOCAL_PRIMARY = "local_primary"
    LOCAL_MEDICAL = "local_medical"
    CLOUD_YANDEX = "cloud_yandex"


class LLMRequest(BaseModel):
    prompt: str = Field(description="User prompt with context")
    provider: LLMProvider = Field(default=LLMProvider.LOCAL_PRIMARY)
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1024, gt=0)


class LLMResponse(BaseModel):
    answer: str
    provider: LLMProvider
    tokens_used: Optional[int] = Field(default=None, description="Total tokens used")
    generation_time_ms: float = Field(description="Generation time in milliseconds")


class QueryRequest(BaseModel):
    question: str = Field(description="User question")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    use_cloud_llm: bool = Field(default=False, description="Use YandexGPT instead of local LLM")
    use_medical_llm: bool = Field(default=False, description="Use Meditron 7B instead of Phi-3.5")


class QueryResponse(BaseModel):
    answer: str
    sources: list[str] = Field(description="Unique source documents used")
    num_contexts: int = Field(description="Number of context chunks used")
    retrieval_results: Optional[RetrievalResult] = Field(default=None, description="Detailed retrieval info")
    llm_response: Optional[LLMResponse] = Field(default=None, description="Detailed LLM info")