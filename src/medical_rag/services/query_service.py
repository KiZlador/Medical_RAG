from __future__ import annotations

import structlog
from pathlib import Path

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.medical_rag.custom_types import QueryResponse, LLMProvider
from src.medical_rag.retrieval import retrieve
from src.medical_rag.llm import LocalLLM, YandexGPTLLM
from src.medical_rag.routing import QueryRouter
from src.medical_rag.routing.query_rewriter import QueryRewriter
from src.medical_rag.config import get_settings

logger = structlog.get_logger(__name__)

RETRIEVAL_TOP_K = 3
ENABLE_RERANKER = True
ENABLE_AUTO_ROUTING = True
ENABLE_QUERY_REWRITER = True


def _truncate_context(context_block: str, max_tokens: int = 1000) -> str:
    max_chars = max_tokens * 4
    if len(context_block) <= max_chars:
        return context_block
    truncated = context_block[:max_chars]
    last_period = truncated.rfind('.')
    if last_period > max_chars * 0.8:
        return truncated[:last_period + 1]
    return truncated + "..."


def _is_model_available(provider: LLMProvider) -> bool:
    settings = get_settings()
    if provider == LLMProvider.CLOUD_YANDEX:
        return settings.yandex_gpt.is_configured
    elif provider == LLMProvider.LOCAL_MEDICAL:
        model_path = Path(settings.local_llm.medical_model_path)
        return model_path.exists()
    elif provider == LLMProvider.LOCAL_PRIMARY:
        model_path = Path(settings.local_llm.primary_model_path)
        return model_path.exists()
    return False


class QueryService:
    def __init__(self):
        self.router = QueryRouter(
            context_token_threshold=3000,
            enable_medical_routing=True,
            enable_complexity_routing=True,
        )
        self.rewriter = QueryRewriter()

    @staticmethod
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, TimeoutError)),
        reraise=True,
    )
    def query(question: str) -> QueryResponse:
        logger.info("Starting query", question=question[:50])

        if ENABLE_QUERY_REWRITER:
            rewriter = QueryRewriter()
            if rewriter.should_rewrite(question):
                rewritten_question = rewriter.rewrite(question)
                logger.info(
                    "Query rewritten",
                    original=question[:50],
                    rewritten=rewritten_question[:50],
                )
                retrieval_query = rewritten_question
            else:
                retrieval_query = question
                logger.debug("Query not rewritten (already well-formed)")
        else:
            retrieval_query = question

        logger.debug("Retrieving contexts")
        retrieval_result = retrieve(
            query=retrieval_query,
            top_k=RETRIEVAL_TOP_K,
            use_reranker=ENABLE_RERANKER,
        )

        if not retrieval_result.results:
            logger.warning("No contexts found for query", question=question[:50])
            return QueryResponse(
                answer="I don't have enough information to answer this question.",
                sources=[],
                num_contexts=0,
                retrieval_results=retrieval_result,
            )

        logger.debug("Building context")
        context_block = "\n\n".join(
            f"[Source: {r.source}, Page {r.page_number}]\n{r.text}"
            for r in retrieval_result.results
        )

        router = QueryRouter()
        selected_provider, routing_metadata = router.route(
            query=retrieval_query,
            context_length=len(context_block),
        )

        logger.info(
            "Auto-routed query",
            provider=selected_provider.value,
            reason=routing_metadata["reason"],
        )

        if not _is_model_available(selected_provider):
            logger.warning(
                "Selected model not available, falling back to Phi-3.5-mini",
                selected_provider=selected_provider.value,
            )
            if _is_model_available(LLMProvider.LOCAL_PRIMARY):
                selected_provider = LLMProvider.LOCAL_PRIMARY
                routing_metadata["reason"] += " → fallback to Phi-3.5-mini"
                logger.info("Fallback to Phi-3.5-mini successful")
            else:
                raise RuntimeError(
                    "No LLM models available. Please download Phi-3.5-mini or configure YandexGPT."
                )

        max_context_tokens = {
            LLMProvider.LOCAL_PRIMARY: 1000,
            LLMProvider.LOCAL_MEDICAL: 700,
            LLMProvider.CLOUD_YANDEX: 8000,
        }
        context_max_tokens = max_context_tokens.get(selected_provider, 1000)
        original_length = len(context_block)
        context_block = _truncate_context(context_block, max_tokens=context_max_tokens)

        logger.info(
            "Context prepared",
            provider=selected_provider.value,
            original_chars=original_length,
            final_chars=len(context_block),
            truncated=len(context_block) < original_length,
            max_tokens=context_max_tokens,
            estimated_tokens=len(context_block) // 4,
            routing_reason=routing_metadata["reason"],
        )

        prompt = (
            "You are a medical AI assistant. Answer the user's question using ONLY the provided context. "
            "If the context doesn't contain enough information, say 'I don't have enough information to answer this question.'\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        logger.debug("Generating answer", provider=selected_provider.value)
        if selected_provider == LLMProvider.CLOUD_YANDEX:
            llm = YandexGPTLLM.get_instance()
        elif selected_provider == LLMProvider.LOCAL_MEDICAL:
            llm = LocalLLM.get_instance(LLMProvider.LOCAL_MEDICAL)
        else:
            llm = LocalLLM.get_instance(LLMProvider.LOCAL_PRIMARY)

        system_prompt = (
            "You are a medical AI assistant. Answer questions using ONLY the provided context. "
            "Be concise and accurate. If you don't know the answer, say so."
        )

        max_tokens_map = {
            LLMProvider.LOCAL_PRIMARY: 1024,
            LLMProvider.LOCAL_MEDICAL: 512,
            LLMProvider.CLOUD_YANDEX: 2048,
        }
        max_tokens = max_tokens_map.get(selected_provider, 1024)

        llm_response = llm.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.2,
            max_tokens=max_tokens,
        )

        unique_sources = list(set(r.source for r in retrieval_result.results))
        response = QueryResponse(
            answer=llm_response.answer,
            sources=unique_sources,
            num_contexts=len(retrieval_result.results),
            retrieval_results=retrieval_result,
            llm_response=llm_response,
        )

        logger.info(
            "Query completed",
            provider=selected_provider.value,
            answer_length=len(response.answer),
            sources=len(response.sources),
            contexts=len(retrieval_result.results),
        )

        return response