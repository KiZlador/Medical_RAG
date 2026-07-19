from __future__ import annotations

import structlog

from src.medical_rag.custom_types import LLMProvider
from src.medical_rag.llm import LocalLLM

logger = structlog.get_logger(__name__)


class QueryRewriter:
    REWRITE_PROMPT = """Rewrite the following query to fix typos and improve clarity.
STRICT RULES:
Fix ONLY typos and grammatical errors
Expand abbreviations if needed (e.g., "chemo" -> "chemotherapy")
DO NOT add new information
DO NOT change the meaning
DO NOT make the query longer
Keep the same question structure
If the query is already clear, return it unchanged
Original query: {query}
Rewritten query (keep it short and clear):"""

    def __init__(self):
        self.llm = LocalLLM.get_instance(LLMProvider.LOCAL_PRIMARY)

    def rewrite(self, query: str) -> str:
        if not query or not query.strip():
            return query

        if not self.should_rewrite(query):
            logger.debug("Query is well-formed, skipping rewrite", query=query[:50])
            return query

        logger.debug("Rewriting query", original=query[:50])

        try:
            prompt = self.REWRITE_PROMPT.format(query=query)
            response = self.llm.generate(
                prompt=prompt,
                system_prompt="You are a query rewriter. Fix typos only. Do not change meaning.",
                temperature=0.1,
                max_tokens=50,
            )
            rewritten = response.answer.strip()

            if not rewritten or len(rewritten) < 5:
                logger.warning("Rewritten query too short, using original")
                return query

            if len(rewritten) > len(query) * 2:
                logger.warning("Rewritten query too long, using original")
                return query

            original_words = set(query.lower().split())
            rewritten_words = set(rewritten.lower().split())
            overlap = len(original_words & rewritten_words) / len(original_words) if original_words else 0

            if overlap < 0.5:
                logger.warning("Rewritten query too different, using original", overlap=overlap)
                return query

            logger.info(
                "Query rewritten",
                original=query[:50],
                rewritten=rewritten[:50],
            )
            return rewritten
        except Exception as e:
            logger.error("Query rewriting failed", error=str(e))
            return query

    def should_rewrite(self, query: str) -> bool:
        if len(query.strip()) < 5:
            return False
        if query.strip().endswith("?"):
            return False
        if " " not in query.strip():
            return False
        return True