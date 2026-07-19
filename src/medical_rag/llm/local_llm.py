from __future__ import annotations

import time
import structlog
from pathlib import Path
from typing import Iterator, Optional

from llama_cpp import Llama

from src.medical_rag.config import get_settings
from src.medical_rag.custom_types import LLMProvider, LLMResponse
from src.medical_rag.llm.base import BaseLLM

logger = structlog.get_logger(__name__)


class LocalLLM(BaseLLM):
    _instances: dict[str, LocalLLM] = {}
    _llm_cache: dict[str, Llama] = {}

    def __init__(self, provider: LLMProvider = LLMProvider.LOCAL_PRIMARY):
        self.provider = provider
        self.settings = get_settings().local_llm

        if provider == LLMProvider.LOCAL_PRIMARY:
            self.model_path = self.settings.primary_model_path
            self.model_name = "Phi-3.5-mini-instruct"
        elif provider == LLMProvider.LOCAL_MEDICAL:
            self.model_path = self.settings.medical_model_path
            self.model_name = "Meditron-7B"
        else:
            raise ValueError(f"Unsupported provider for LocalLLM: {provider}")

    @classmethod
    def get_instance(cls, provider: LLMProvider = LLMProvider.LOCAL_PRIMARY) -> LocalLLM:
        if provider not in cls._instances:
            cls._instances[provider] = cls(provider)
        return cls._instances[provider]

    def _get_llm(self) -> Llama:
        model_path_str = str(self.model_path)

        if model_path_str not in self._llm_cache:
            logger.info(
                "Loading local LLM model",
                model=self.model_name,
                path=model_path_str,
            )

            if not Path(model_path_str).exists():
                raise FileNotFoundError(
                    f"Model file not found: {model_path_str}\n"
                    f"Please download the model and place it in the models/ directory."
                )

            n_ctx = 2048 if self.provider == LLMProvider.LOCAL_MEDICAL else self.settings.n_ctx
            n_batch = 256 if self.provider == LLMProvider.LOCAL_MEDICAL else 512
            n_ubatch = 256 if self.provider == LLMProvider.LOCAL_MEDICAL else 512

            self._llm_cache[model_path_str] = Llama(
                model_path=model_path_str,
                n_gpu_layers=-1,
                n_ctx=n_ctx,
                n_batch=n_batch,
                n_ubatch=n_ubatch,
                n_threads=self.settings.n_threads,
                verbose=False,
            )

            logger.info("Model loaded successfully", model=self.model_name)

        return self._llm_cache[model_path_str]

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        start_time = time.time()
        llm = self._get_llm()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        safe_max_tokens = 256 if self.provider == LLMProvider.LOCAL_MEDICAL else (max_tokens or self.settings.max_tokens)

        response = llm.create_chat_completion(
            messages=messages,
            temperature=temperature or self.settings.temperature,
            max_tokens=safe_max_tokens,
            stop=["</s>", "<|end|>"],
        )

        answer = response["choices"][0]["message"]["content"].strip()

        generation_time_ms = (time.time() - start_time) * 1000
        tokens_used = response.get("usage", {}).get("total_tokens")

        logger.info(
            "LLM generation completed",
            provider=self.provider_name,
            generation_time_ms=round(generation_time_ms, 2),
            tokens_used=tokens_used,
        )

        return LLMResponse(
            answer=answer,
            provider=self.provider,
            tokens_used=tokens_used,
            generation_time_ms=generation_time_ms,
        )

    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        llm = self._get_llm()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        safe_max_tokens = 256 if self.provider == LLMProvider.LOCAL_MEDICAL else (max_tokens or self.settings.max_tokens)

        stream = llm.create_chat_completion(
            messages=messages,
            temperature=temperature or self.settings.temperature,
            max_tokens=safe_max_tokens,
            stream=True,
            stop=["</s>", "<|end|>"],
        )

        for chunk in stream:
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                yield delta["content"]

    @property
    def provider_name(self) -> str:
        return self.provider.value