"""Factories for embedding, chat, and LangChain model clients."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from legal_rag_agent.config import Settings
from legal_rag_agent.models.base import (
    ChatModelClient,
    EmbeddingClient,
    MockChatClient,
    MockEmbeddingClient,
)
from legal_rag_agent.models.chat import OllamaChatClient, OpenAICompatChatClient
from legal_rag_agent.models.embeddings import OllamaEmbeddingClient, OpenAICompatEmbeddingClient


def create_embedding_client(
    settings: Settings,
    *,
    force_mock: bool = False,
) -> EmbeddingClient:
    """Build the configured embedding client (local Ollama `bge-m3` by default)."""
    if force_mock or settings.embedding_provider == "mock":
        return MockEmbeddingClient(
            dimensions=settings.embedding_dimensions,
            default_batch_size=settings.embedding_batch_size,
        )
    if settings.embedding_provider == "ollama":
        return OllamaEmbeddingClient(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            default_batch_size=settings.embedding_batch_size,
            timeout_seconds=settings.embedding_timeout_seconds,
        )
    return OpenAICompatEmbeddingClient(
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        default_batch_size=settings.embedding_batch_size,
        timeout_seconds=settings.embedding_timeout_seconds,
    )


def create_chat_client(
    settings: Settings,
    *,
    force_mock: bool = False,
) -> ChatModelClient:
    """Build the configured adaptive chat model client (local Ollama `qwen2.5:7b-instruct`)."""
    if force_mock or settings.llm_provider == "mock":
        return MockChatClient()
    if settings.llm_provider == "ollama":
        return OllamaChatClient(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            num_ctx=settings.llm_num_ctx,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return OpenAICompatChatClient(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key or "ollama",
        provider_label=settings.llm_provider,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
    )


def create_langchain_chat_model(settings: Settings) -> ChatOpenAI:
    """Build a LangChain `ChatOpenAI` pointed at local Ollama or OpenAI-compatible server."""
    kwargs: dict[str, object] = {
        "base_url": settings.llm_base_url,
        "api_key": settings.llm_api_key or "ollama",
        "model": settings.llm_model,
        "timeout": settings.llm_timeout_seconds,
    }
    if settings.llm_temperature is not None:
        kwargs["temperature"] = settings.llm_temperature
    return ChatOpenAI(**kwargs)  # type: ignore[arg-type]
