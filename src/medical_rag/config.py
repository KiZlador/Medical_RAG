from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class QdrantSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QDRANT_")
    url: str = "http://localhost:6333"
    collection: str = "medical_docs"
    vector_dim: int = 768
    timeout: int = 30


class LocalLLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LOCAL_LLM_")
    primary_model_path: Path = Field(default=Path("./models/Phi-3.5-mini-instruct-Q4_K_M.gguf"))
    medical_model_path: Path = Field(default=Path("./models/meditron-7b.Q4_K_M.gguf"))
    n_gpu_layers: int = 99
    n_ctx: int = 4096
    n_threads: int = 4
    temperature: float = 0.2
    max_tokens: int = 1024
    repetition_penalty: float = 1.1


class YandexGPTSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="YANDEX_GPT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    api_key: SecretStr = SecretStr("")
    folder_id: str = ""
    model_uri_prefix: str = "gpt://"
    model_name: str = "yandexgpt-lite"
    model_version: str = "latest"
    temperature: float = 0.3
    max_tokens: int = 2000

    @property
    def model_uri(self) -> str:
        return f"{self.model_uri_prefix}{self.folder_id}/{self.model_name}/{self.model_version}"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key.get_secret_value()) and bool(self.folder_id)


class EmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EMBEDDING_")
    model_name: str = "NeuML/pubmedbert-base-embeddings"
    model_dim: int = 768


class RerankerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RERANKER_")
    model_name: str = "BAAI/bge-reranker-v2-m3"
    top_k: int = 5


class RetrievalSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_")
    top_k: int = 20
    hybrid_alpha: float = Field(default=0.7, ge=0.0, le=1.0)

    @field_validator("hybrid_alpha")
    @classmethod
    def _validate_alpha(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("hybrid_alpha must be in [0, 1]")
        return v


class InngestSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INNGEST_")
    app_id: str = "medical_rag"
    api_base: str = "http://127.0.0.1:8288/v0"
    is_production: bool = False


class LogSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LOG_")
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: Literal["console", "json"] = "console"


class Settings(BaseSettings):
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    local_llm: LocalLLMSettings = Field(default_factory=LocalLLMSettings)
    yandex_gpt: YandexGPTSettings = Field(default_factory=YandexGPTSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    inngest: InngestSettings = Field(default_factory=InngestSettings)
    log: LogSettings = Field(default_factory=LogSettings)
    project_root: Path = PROJECT_ROOT

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


def get_settings() -> Settings:
    if not hasattr(get_settings, "_instance"):
        get_settings._instance = Settings()  # type: ignore[attr-defined]
    return get_settings._instance  # type: ignore[attr-defined]