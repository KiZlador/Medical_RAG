from __future__ import annotations

import time
import structlog
from typing import Iterator, Optional

import httpx

from src.medical_rag.config import get_settings
from src.medical_rag.custom_types import LLMProvider, LLMResponse
from src.medical_rag.llm.base import BaseLLM

logger = structlog.get_logger(__name__)


class YandexGPTLLM(BaseLLM):
    _instance: Optional[YandexGPTLLM] = None

    def __init__(self):
        self.settings = get_settings().yandex_gpt

        if not self.settings.is_configured:
            raise ValueError(
                "YandexGPT is not configured. Please set YANDEX_GPT_API_KEY and YANDEX_FOLDER_ID in .env"
            )

        self.api_url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"

    @classmethod
    def get_instance(cls) -> YandexGPTLLM:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _build_request(
        self,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
        stream: bool = False,
    ) -> dict:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "text": system_prompt})
        messages.append({"role": "user", "text": prompt})

        return {
            "modelUri": self.settings.model_uri,
            "completionOptions": {
                "stream": stream,
                "temperature": temperature,
                "maxTokens": str(max_tokens),
            },
            "messages": messages,
        }

    def _get_headers(self) -> dict:
        return {
            "Authorization": f"Api-Key {self.settings.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        start_time = time.time()

        request_data = self._build_request(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature or self.settings.temperature,
            max_tokens=max_tokens or self.settings.max_tokens,
            stream=False,
        )

        logger.debug(
            "Sending request to YandexGPT",
            model_uri=self.settings.model_uri,
            prompt_length=len(prompt),
        )

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    self.api_url,
                    headers=self._get_headers(),
                    json=request_data,
                )
                response.raise_for_status()

            result = response.json()

            alternatives = result.get("result", {}).get("alternatives", [])
            if not alternatives:
                raise ValueError("No alternatives in YandexGPT response")

            answer = alternatives[0].get("message", {}).get("text", "").strip()

            usage = result.get("result", {}).get("usage", {})
            tokens_used = int(usage.get("totalTokens", 0))

            generation_time_ms = (time.time() - start_time) * 1000

            logger.info(
                "YandexGPT generation completed",
                generation_time_ms=round(generation_time_ms, 2),
                tokens_used=tokens_used,
            )

            return LLMResponse(
                answer=answer,
                provider=LLMProvider.CLOUD_YANDEX,
                tokens_used=tokens_used,
                generation_time_ms=generation_time_ms,
            )

        except httpx.HTTPStatusError as e:
            logger.error("YandexGPT API error", status_code=e.response.status_code, error=str(e))
            raise
        except Exception as e:
            logger.error("YandexGPT request failed", error=str(e))
            raise

    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        request_data = self._build_request(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature or self.settings.temperature,
            max_tokens=max_tokens or self.settings.max_tokens,
            stream=True,
        )

        with httpx.Client(timeout=60.0) as client:
            with client.stream(
                "POST",
                self.api_url,
                headers=self._get_headers(),
                json=request_data,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line.strip():
                        yield line

    @property
    def provider_name(self) -> str:
        return LLMProvider.CLOUD_YANDEX.value