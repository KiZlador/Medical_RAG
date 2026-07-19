from __future__ import annotations

import re
import structlog
from typing import Optional

from src.medical_rag.custom_types import LLMProvider

logger = structlog.get_logger(__name__)


class QueryRouter:
    MEDICAL_KEYWORDS = {
        "cancer", "tumor", "carcinoma", "melanoma", "leukemia", "lymphoma",
        "diabetes", "hypertension", "asthma", "copd", "pneumonia", "infection",
        "fracture", "arthritis", "osteoporosis", "stroke", "infarction",
        "chemotherapy", "radiation", "immunotherapy", "surgery", "transplant",
        "dosage", "dose", "medication", "drug", "pharmaceutical", "prescription",
        "antibiotic", "analgesic", "anesthetic", "vaccine", "therapy",
        "biopsy", "endoscopy", "colonoscopy", "mri", "ct scan", "x-ray",
        "ultrasound", "blood test", "urinalysis", "diagnosis", "screening",
        "organ", "tissue", "cell", "gene", "protein", "enzyme", "hormone",
        "receptor", "antibody", "antigen", "lymphocyte", "neuron",
        "prognosis", "diagnosis", "symptom", "syndrome", "pathology",
        "physiology", "anatomy", "metabolism", "homeostasis", "immune",
        "side effects", "adverse effects", "complications",
        "mechanism of action", "treatment options", "management strategies",
        "aspirin", "ibuprofen", "paracetamol", "metformin", "insulin",
        "chemo", "checkpoint inhibitor", "targeted therapy",
    }

    COMPLEX_PATTERNS = [
        r"compare|contrast|difference between",
        r"analyze|evaluate|assess|critique",
        r"pros and cons|advantages and disadvantages",
        r"step by step|detailed explanation|comprehensive|in detail",
    ]

    def __init__(
        self,
        context_token_threshold: int = 3000,
        enable_medical_routing: bool = True,
        enable_complexity_routing: bool = True,
    ):
        self.context_token_threshold = context_token_threshold
        self.enable_medical_routing = enable_medical_routing
        self.enable_complexity_routing = enable_complexity_routing

    def route(
        self,
        query: str,
        context_length: int,
        estimated_context_tokens: Optional[int] = None,
    ) -> tuple[LLMProvider, dict]:
        if estimated_context_tokens is None:
            estimated_context_tokens = context_length // 4

        metadata = {
            "query_length": len(query),
            "context_chars": context_length,
            "estimated_context_tokens": estimated_context_tokens,
            "reason": "",
        }

        if estimated_context_tokens > self.context_token_threshold:
            metadata["reason"] = f"long_context ({estimated_context_tokens} tokens > {self.context_token_threshold})"
            logger.info(
                "Routing to YandexGPT",
                reason="long_context",
                tokens=estimated_context_tokens,
            )
            return LLMProvider.CLOUD_YANDEX, metadata

        query_lower = query.lower()

        if self.enable_complexity_routing:
            for pattern in self.COMPLEX_PATTERNS:
                if re.search(pattern, query_lower):
                    metadata["reason"] = f"complex_reasoning (pattern: {pattern})"
                    logger.info(
                        "Routing to YandexGPT",
                        reason="complex_reasoning",
                        pattern=pattern,
                    )
                    return LLMProvider.CLOUD_YANDEX, metadata

        if self.enable_medical_routing:
            medical_matches = [kw for kw in self.MEDICAL_KEYWORDS if kw in query_lower]
            if medical_matches:
                metadata["reason"] = f"medical_keywords ({', '.join(medical_matches[:3])})"
                metadata["medical_keywords"] = medical_matches
                logger.info(
                    "Routing to Meditron 7B",
                    reason="medical_keywords",
                    keywords=medical_matches[:3],
                )
                return LLMProvider.LOCAL_MEDICAL, metadata

        metadata["reason"] = "default (simple query, short context)"
        logger.info(
            "Routing to Phi-3.5-mini",
            reason="default",
        )
        return LLMProvider.LOCAL_PRIMARY, metadata

    def explain_routing_decision(
        self,
        query: str,
        context_length: int,
        estimated_context_tokens: Optional[int] = None,
    ) -> str:
        provider, metadata = self.route(query, context_length, estimated_context_tokens)
        provider_names = {
            LLMProvider.LOCAL_PRIMARY: "Phi-3.5-mini (fast, general-purpose)",
            LLMProvider.LOCAL_MEDICAL: "Meditron 7B (medical domain specialist)",
            LLMProvider.CLOUD_YANDEX: "YandexGPT (cloud, large context, complex reasoning)",
        }
        explanation = f"Selected: {provider_names[provider]}\n"
        explanation += f"Reason: {metadata['reason']}\n"
        explanation += f"Query length: {metadata['query_length']} chars\n"
        explanation += f"Context length: {metadata['context_chars']} chars (~{metadata['estimated_context_tokens']} tokens)"
        if "medical_keywords" in metadata:
            explanation += f"\nMedical keywords detected: {', '.join(metadata['medical_keywords'])}"
        return explanation