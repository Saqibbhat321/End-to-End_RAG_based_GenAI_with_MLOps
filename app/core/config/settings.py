"""Application settings loaded from environment variables via Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralised, validated application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ────────────────────────────────────────────────────────────
    app_name: str = Field(default="RAG GenAI System")
    app_version: str = Field(default="1.0.0")
    app_env: Literal["development", "staging", "production"] = Field(default="development")
    debug: bool = Field(default=False)
    secret_key: str = Field(default="change-me-in-production-min-32-chars-xx")
    api_v1_prefix: str = Field(default="/api/v1")

    # ── Server ─────────────────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    workers: int = Field(default=4)
    reload: bool = Field(default=False)

    # ── Database ───────────────────────────────────────────────────────────────
    database_url: str = Field(
        default="postgresql+asyncpg://raguser:ragpassword@localhost:5432/ragdb"
    )
    database_url_sync: str = Field(
        default="postgresql://raguser:ragpassword@localhost:5432/ragdb"
    )
    db_pool_size: int = Field(default=20)
    db_max_overflow: int = Field(default=10)
    db_pool_timeout: int = Field(default=30)

    # ── FAISS ──────────────────────────────────────────────────────────────────
    faiss_index_path: str = Field(default="./data/faiss_index")
    faiss_index_type: Literal["Flat", "IVFFlat", "HNSW"] = Field(default="IVFFlat")
    faiss_nlist: int = Field(default=100)
    faiss_nprobe: int = Field(default=10)

    # ── Embeddings ─────────────────────────────────────────────────────────────
    default_embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_batch_size: int = Field(default=32)
    embedding_cache_dir: str = Field(default="./data/models")
    embedding_dimension: int = Field(default=384)  # all-MiniLM-L6-v2 dimension

    # ── LLM ────────────────────────────────────────────────────────────────────
    llm_provider: Literal["openai", "nvidia", "ollama"] = Field(default="openai")
    openai_api_key: str = Field(default="sk-placeholder")
    openai_api_base: str = Field(default="https://api.openai.com/v1")
    openai_model: str = Field(default="gpt-4o-mini")
    nvidia_api_key: str = Field(default="nvapi-placeholder")
    nvidia_api_base: str = Field(default="https://integrate.api.nvidia.com/v1")
    nvidia_model: str = Field(default="meta/llama-3.1-70b-instruct")
    llm_max_tokens: int = Field(default=2048)
    llm_temperature: float = Field(default=0.1)
    llm_top_p: float = Field(default=0.95)

    # ── RAG Pipeline ───────────────────────────────────────────────────────────
    retrieval_top_k: int = Field(default=10)
    reranker_top_k: int = Field(default=5)
    chunk_size: int = Field(default=512)
    chunk_overlap: int = Field(default=64)
    min_chunk_size: int = Field(default=100)
    chunking_strategy: Literal["fixed", "recursive", "overlapping", "semantic"] = Field(
        default="recursive"
    )
    reranker_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")

    # ── MLflow ─────────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")
    mlflow_experiment_name: str = Field(default="rag-genai-experiments")
    mlflow_artifact_root: str = Field(default="./mlflow_artifacts")

    # ── Storage ────────────────────────────────────────────────────────────────
    upload_dir: str = Field(default="./data/uploads")
    processed_dir: str = Field(default="./data/processed")
    max_upload_size_mb: int = Field(default=50)
    allowed_extensions: str = Field(default="pdf,docx,txt,md")

    # ── Security ───────────────────────────────────────────────────────────────
    access_token_expire_minutes: int = Field(default=30)
    refresh_token_expire_days: int = Field(default=7)
    algorithm: str = Field(default="HS256")
    cors_origins: str = Field(default="http://localhost:3000,http://localhost:8080")

    # ── Observability ─────────────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )
    log_format: Literal["json", "text"] = Field(default="json")
    enable_metrics: bool = Field(default=True)
    metrics_port: int = Field(default=9090)

    @field_validator("allowed_extensions", mode="before")
    @classmethod
    def parse_extensions(cls, v: str) -> str:
        """Ensure lowercase, comma-separated extension list."""
        return v.lower()

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors(cls, v: str) -> str:
        return v

    @property
    def allowed_extensions_list(self) -> list[str]:
        return [ext.strip() for ext in self.allowed_extensions.split(",")]

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]

    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def processed_path(self) -> Path:
        p = Path(self.processed_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def faiss_index_path_obj(self) -> Path:
        p = Path(self.faiss_index_path)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return singleton settings instance."""
    return Settings()
