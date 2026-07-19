import os
import pytest
from src.medical_rag.llm import LocalLLM, YandexGPTLLM
from src.medical_rag.custom_types import LLMProvider


def test_local_llm_singleton():
    instance1 = LocalLLM.get_instance(LLMProvider.LOCAL_PRIMARY)
    instance2 = LocalLLM.get_instance(LLMProvider.LOCAL_PRIMARY)
    assert instance1 is instance2

    instance3 = LocalLLM.get_instance(LLMProvider.LOCAL_MEDICAL)
    assert instance1 is not instance3


def test_yandex_llm_singleton():
    if not os.getenv("YANDEX_GPT_API_KEY") or not os.getenv("YANDEX_FOLDER_ID"):
        pytest.skip("YandexGPT is not configured, skipping singleton test")

    instance1 = YandexGPTLLM.get_instance()
    instance2 = YandexGPTLLM.get_instance()
    assert instance1 is instance2


def test_yandex_llm_not_configured():
    YandexGPTLLM._instance = None

    api_key = os.getenv("YANDEX_GPT_API_KEY")
    folder_id = os.getenv("YANDEX_FOLDER_ID")
    try:
        if "YANDEX_GPT_API_KEY" in os.environ:
            del os.environ["YANDEX_GPT_API_KEY"]
        if "YANDEX_FOLDER_ID" in os.environ:
            del os.environ["YANDEX_FOLDER_ID"]

        YandexGPTLLM._instance = None
        with pytest.raises(ValueError, match="YandexGPT is not configured"):
            YandexGPTLLM()
    finally:
        if api_key:
            os.environ["YANDEX_GPT_API_KEY"] = api_key
        if folder_id:
            os.environ["YANDEX_FOLDER_ID"] = folder_id


def test_local_llm_provider_name():
    llm = LocalLLM.get_instance(LLMProvider.LOCAL_PRIMARY)
    assert llm.provider_name == "local_primary"


def test_yandex_llm_provider_name():
    if not os.getenv("YANDEX_GPT_API_KEY") or not os.getenv("YANDEX_FOLDER_ID"):
        pytest.skip("YandexGPT is not configured, skipping provider name test")

    llm = YandexGPTLLM.get_instance()
    assert llm.provider_name == "cloud_yandex"