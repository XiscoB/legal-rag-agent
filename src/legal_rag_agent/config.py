"""Server-side application configuration loaded from environment variables / `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for database, model providers, parsing, and retrieval."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database (PostgreSQL 16 + pgvector on host port 5435 by default)
    database_url: str = Field(
        default="postgresql://boe:boe@localhost:5435/boe_study",
        alias="DATABASE_URL",
    )

    # LLM Provider (100% local Ollama by default; also LAN or OpenAI-compatible cloud)
    llm_provider: Literal["ollama", "openai_compatible", "mock"] = Field(
        default="ollama",
        alias="LLM_PROVIDER",
    )
    llm_base_url: str = Field(
        default="http://localhost:11434/v1",
        alias="LLM_BASE_URL",
    )
    llm_model: str = Field(
        default="qwen2.5:7b-instruct",
        alias="LLM_MODEL",
    )
    llm_api_key: str = Field(
        default="ollama",
        alias="LLM_API_KEY",
    )
    llm_temperature: float | None = Field(
        default=0.1,
        alias="LLM_TEMPERATURE",
    )
    llm_num_ctx: int = Field(
        default=8192,
        ge=1024,
        le=131072,
        alias="LLM_NUM_CTX",
    )
    llm_timeout_seconds: float = Field(
        default=120.0,
        alias="LLM_TIMEOUT_SECONDS",
    )

    # Embeddings Provider (100% local Ollama bge-m3 by default)
    embedding_provider: Literal["ollama", "openai_compatible", "mock"] = Field(
        default="ollama",
        alias="EMBEDDING_PROVIDER",
    )
    embedding_base_url: str = Field(
        default="http://localhost:11434",
        alias="EMBEDDING_BASE_URL",
    )
    embedding_model: str = Field(
        default="bge-m3",
        alias="EMBEDDING_MODEL",
    )
    embedding_api_key: str = Field(
        default="",
        alias="EMBEDDING_API_KEY",
    )
    embedding_dimensions: int = Field(
        default=1024,
        ge=8,
        le=4096,
        alias="EMBEDDING_DIMENSIONS",
    )
    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=512,
        alias="EMBEDDING_BATCH_SIZE",
    )
    embedding_timeout_seconds: float = Field(
        default=120.0,
        alias="EMBEDDING_TIMEOUT_SECONDS",
    )

    # Parsing & Corpus Directories
    pdf_parser_backend: Literal["pymupdf", "docling"] = Field(
        default="pymupdf",
        alias="PDF_PARSER_BACKEND",
    )
    boe_pdf_dir: Path = Field(
        default=Path("data/boe_pdfs"),
        alias="BOE_PDF_DIR",
    )
    user_docs_dir: Path = Field(
        default=Path("user_docs"),
        alias="USER_DOCS_DIR",
    )
    uploads_dir: Path = Field(
        default=Path("data/uploads"),
        alias="UPLOADS_DIR",
    )

    # Retrieval & Exam Defaults
    rag_top_k: int = Field(default=6, ge=1, le=50, alias="RAG_TOP_K")
    rag_rrf_k: int = Field(default=60, ge=1, le=500, alias="RAG_RRF_K")
    rag_min_evidence_score: float = Field(
        default=0.015,
        ge=0.0,
        alias="RAG_MIN_EVIDENCE_SCORE",
    )
    rag_min_vector_score: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        alias="RAG_MIN_VECTOR_SCORE",
    )
    exam_default_penalty: float = Field(
        default=0.3333,
        ge=0.0,
        le=1.0,
        alias="EXAM_DEFAULT_PENALTY",
    )

    # Optional LangSmith Tracing Hooks (disabled by default)
    langchain_tracing_v2: bool = Field(default=False, alias="LANGCHAIN_TRACING_V2")
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langchain_project: str = Field(default="legal-rag-agent", alias="LANGCHAIN_PROJECT")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
