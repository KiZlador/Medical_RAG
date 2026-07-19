from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, Optional

from src.medical_rag.custom_types import LLMResponse


class BaseLLM(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        pass

    @abstractmethod
    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass