import pytest
from src.medical_rag.routing import QueryRouter
from src.medical_rag.custom_types import LLMProvider


def test_router_default_routing():
    router = QueryRouter()
    provider, metadata = router.route("What is the weather?", context_length=1000)
    assert provider == LLMProvider.LOCAL_PRIMARY
    assert "default" in metadata["reason"]


def test_router_medical_routing():
    router = QueryRouter()
    provider, metadata = router.route("What are the side effects of chemotherapy?", context_length=1000)
    assert provider == LLMProvider.LOCAL_MEDICAL
    assert "medical_keywords" in metadata["reason"]
    assert "chemotherapy" in metadata.get("medical_keywords", [])


def test_router_long_context_routing():
    router = QueryRouter(context_token_threshold=100)
    provider, metadata = router.route("Simple question", context_length=1000)
    assert provider == LLMProvider.CLOUD_YANDEX
    assert "long_context" in metadata["reason"]


def test_router_complex_reasoning_routing():
    router = QueryRouter()
    provider, metadata = router.route("Compare the pros and cons of immunotherapy vs chemotherapy", context_length=1000)
    assert provider == LLMProvider.CLOUD_YANDEX
    assert "complex_reasoning" in metadata["reason"]


def test_router_explain_routing_decision():
    router = QueryRouter()
    explanation = router.explain_routing_decision(
        query="What are the side effects of metformin?",
        context_length=2000,
    )
    assert "Meditron 7B" in explanation
    assert "medical_keywords" in explanation.lower()


def test_router_medical_keywords_detection():
    router = QueryRouter()
    medical_queries = [
        "How does cancer treatment work?",
        "What is the dosage for aspirin?",
        "Explain the mechanism of action of insulin",
        "What are the symptoms of diabetes?",
    ]
    for query in medical_queries:
        provider, metadata = router.route(query, context_length=1000)
        assert provider == LLMProvider.LOCAL_MEDICAL, f"Failed for query: {query}"
        assert "medical_keywords" in metadata["reason"]


def test_router_complex_patterns_detection():
    router = QueryRouter()
    complex_queries = [
        "Compare the advantages and disadvantages of surgery vs radiation",
        "Analyze the step by step process of chemotherapy",
        "What are the pros and cons of immunotherapy?",
        "Explain the mechanism of action in detail",
    ]
    for query in complex_queries:
        provider, metadata = router.route(query, context_length=1000)
        assert provider == LLMProvider.CLOUD_YANDEX, f"Failed for query: {query}"
        assert "complex_reasoning" in metadata["reason"]


def test_router_context_threshold():
    router = QueryRouter(context_token_threshold=500)
    provider1, _ = router.route("Question", context_length=1000)
    assert provider1 != LLMProvider.CLOUD_YANDEX
    provider2, _ = router.route("Question", context_length=3000)
    assert provider2 == LLMProvider.CLOUD_YANDEX