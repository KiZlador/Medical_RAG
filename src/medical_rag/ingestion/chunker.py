from __future__ import annotations

import structlog
from llama_index.core.node_parser import SentenceSplitter, SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.schema import Document as LlamaDocument

from src.medical_rag.custom_types import ChunkMetadata
from src.medical_rag.config import get_settings

logger = structlog.get_logger(__name__)

MIN_CHUNK_LENGTH = 50
MAX_CHUNK_LENGTH = 3000


def _get_llama_index_embed_model() -> HuggingFaceEmbedding:
    settings = get_settings()
    return HuggingFaceEmbedding(model_name=settings.embedding.model_name)


def chunk_documents(
    documents: list,
    source_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    use_semantic: bool = False,
    semantic_buffer_size: int = 3,
    semantic_breakpoint_percentile: int = 90,
) -> list[tuple[str, ChunkMetadata]]:
    if not isinstance(documents, list):
        documents = [documents]

    logger.info(
        "Chunking documents",
        num_documents=len(documents),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        use_semantic=use_semantic,
    )

    combined_text = ""
    page_positions = []

    for page_idx, doc in enumerate(documents):
        page_number = page_idx + 1
        text = doc.text if hasattr(doc, "text") else str(doc)
        if not text or not text.strip():
            logger.debug("Skipping empty page", page=page_number)
            continue
        page_marker = f"\n[PAGE {page_number}]\n"
        start_pos = len(combined_text)
        combined_text += page_marker + text
        end_pos = len(combined_text)
        page_positions.append({
            "page_number": page_number,
            "start": start_pos,
            "end": end_pos,
        })

    if not combined_text:
        logger.warning("No text found in documents")
        return []

    logger.info(
        "Combined text created",
        total_chars=len(combined_text),
        pages_with_text=len(page_positions),
    )

    if use_semantic:
        text_chunks = _semantic_chunking(
            combined_text,
            buffer_size=semantic_buffer_size,
            breakpoint_percentile=semantic_breakpoint_percentile,
        )
    else:
        text_chunks = _sentence_chunking(combined_text, chunk_size, chunk_overlap)

    text_chunks = _postprocess_chunks(text_chunks)
    logger.info("Text split into chunks", num_chunks=len(text_chunks))

    chunks_with_metadata: list[tuple[str, ChunkMetadata]] = []
    for chunk_idx, chunk_text in enumerate(text_chunks):
        chunk_start = combined_text.find(chunk_text)
        chunk_end = chunk_start + len(chunk_text) if chunk_start != -1 else -1
        page_number = 1
        for page_info in page_positions:
            if page_info["start"] <= chunk_start < page_info["end"]:
                page_number = page_info["page_number"]
                break
        metadata = ChunkMetadata(
            source=source_id,
            page_number=page_number,
            chunk_index=chunk_idx,
            char_start=chunk_start if chunk_start != -1 else 0,
            char_end=chunk_end if chunk_end != -1 else 0,
        )
        chunks_with_metadata.append((chunk_text, metadata))

    logger.info(
        "Chunking completed",
        total_chunks=len(chunks_with_metadata),
        pages_processed=len(page_positions),
    )
    return chunks_with_metadata


def _sentence_chunking(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


def _semantic_chunking(
    text: str,
    buffer_size: int = 3,
    breakpoint_percentile: int = 90,
) -> list[str]:
    embed_model = _get_llama_index_embed_model()
    splitter = SemanticSplitterNodeParser(
        buffer_size=buffer_size,
        breakpoint_percentile_threshold=breakpoint_percentile,
        embed_model=embed_model,
    )
    doc = LlamaDocument(text=text)
    nodes = splitter.get_nodes_from_documents([doc])
    return [node.get_content() for node in nodes]


def _postprocess_chunks(chunks: list[str]) -> list[str]:
    if not chunks:
        return []
    result = []
    for chunk in chunks:
        chunk = chunk.strip()
        if len(chunk) < MIN_CHUNK_LENGTH:
            logger.debug("Skipping short chunk", length=len(chunk))
            continue
        if len(chunk) > MAX_CHUNK_LENGTH:
            logger.debug("Splitting long chunk", length=len(chunk))
            splitter = SentenceSplitter(chunk_size=MAX_CHUNK_LENGTH, chunk_overlap=200)
            sub_chunks = splitter.split_text(chunk)
            result.extend(sub_chunks)
        else:
            result.append(chunk)
    logger.info(
        "Post-processing completed",
        original_count=len(chunks),
        final_count=len(result),
    )
    return result