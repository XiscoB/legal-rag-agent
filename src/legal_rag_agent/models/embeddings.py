"""Ollama and OpenAI-compatible batched embedding clients with dimension checks."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence

import httpx

from legal_rag_agent.models.base import ModelClientError


def _validate_vectors(
    vectors: list[list[float]],
    expected_count: int,
    expected_dims: int,
    provider: str,
) -> list[list[float]]:
    if len(vectors) != expected_count:
        raise ModelClientError(
            f"{provider} returned {len(vectors)} embeddings for {expected_count} inputs."
        )
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dims:
            raise ModelClientError(
                f"{provider} embedding[{idx}] dimension mismatch: expected {expected_dims}, "
                f"got {len(vec)}. Verify EMBEDDING_DIMENSIONS matches your embedding model."
            )
    return vectors


class OllamaEmbeddingClient:
    """Batched embedding client calling Ollama `/api/embed` (default: `bge-m3`)."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "bge-m3",
        dimensions: int = 1024,
        default_batch_size: int = 32,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        if self._base_url.endswith("/v1"):
            self._base_url = self._base_url[:-3]
        self._model = model
        self._dimensions = dimensions
        self._default_batch_size = max(1, default_batch_size)
        self._timeout = timeout_seconds
        self._max_retries = max(1, max_retries)
        self._external_client = client

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        on_batch_complete: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        step = max(1, batch_size or self._default_batch_size)
        total_batches = math.ceil(len(texts) / step)
        url = f"{self._base_url}/api/embed"
        owns_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=self._timeout)
        all_vectors: list[list[float]] = []

        try:
            for batch_idx, start in enumerate(range(0, len(texts), step), start=1):
                batch = list(texts[start : start + step])
                batch_vectors = self._request_batch(client, url, batch)
                all_vectors.extend(batch_vectors)
                if on_batch_complete is not None:
                    on_batch_complete(batch_idx, total_batches)
        finally:
            if owns_client:
                client.close()

        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text], batch_size=1)[0]

    def _request_batch(
        self,
        client: httpx.Client,
        url: str,
        batch: list[str],
    ) -> list[list[float]]:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                response = client.post(url, json={"model": self._model, "input": batch})
                if response.status_code in {429, 500, 502, 503, 504} and attempt < (
                    self._max_retries - 1
                ):
                    time.sleep(0.5 * (2**attempt))
                    continue
                response.raise_for_status()
                data = response.json()
                raw_vectors = data.get("embeddings")
                if not isinstance(raw_vectors, list):
                    raise ModelClientError("Ollama /api/embed response missing 'embeddings' list.")
                vectors = [[float(v) for v in row] for row in raw_vectors]
                return _validate_vectors(vectors, len(batch), self._dimensions, "ollama")
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self._max_retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                break
        raise ModelClientError(
            f"Ollama embedding request failed after {self._max_retries} attempts: {last_exc}"
        ) from last_exc


class OpenAICompatEmbeddingClient:
    """Batched embedding client calling any OpenAI-compatible `/embeddings` endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int = 1024,
        default_batch_size: int = 32,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("EMBEDDING_BASE_URL must be configured for openai_compatible mode.")
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions
        self._default_batch_size = max(1, default_batch_size)
        self._timeout = timeout_seconds
        self._max_retries = max(1, max_retries)
        self._external_client = client

    @property
    def provider_name(self) -> str:
        return "openai_compatible"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        on_batch_complete: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        step = max(1, batch_size or self._default_batch_size)
        total_batches = math.ceil(len(texts) / step)
        url = f"{self._base_url}/embeddings"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key.strip():
            headers["Authorization"] = f"Bearer {self._api_key}"

        owns_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=self._timeout)
        all_vectors: list[list[float]] = []

        try:
            for batch_idx, start in enumerate(range(0, len(texts), step), start=1):
                batch = list(texts[start : start + step])
                batch_vectors = self._request_batch(client, url, headers, batch)
                all_vectors.extend(batch_vectors)
                if on_batch_complete is not None:
                    on_batch_complete(batch_idx, total_batches)
        finally:
            if owns_client:
                client.close()

        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text], batch_size=1)[0]

    def _request_batch(
        self,
        client: httpx.Client,
        url: str,
        headers: dict[str, str],
        batch: list[str],
    ) -> list[list[float]]:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                response = client.post(
                    url,
                    headers=headers,
                    json={"model": self._model, "input": batch},
                )
                if response.status_code in {429, 500, 502, 503, 504} and attempt < (
                    self._max_retries - 1
                ):
                    time.sleep(0.5 * (2**attempt))
                    continue
                response.raise_for_status()
                data = response.json()
                items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
                vectors = [[float(v) for v in item["embedding"]] for item in items]
                return _validate_vectors(vectors, len(batch), self._dimensions, "openai_compatible")
            except (httpx.HTTPError, KeyError, TypeError) as exc:
                last_exc = exc
                if attempt < self._max_retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                break
        raise ModelClientError(
            f"OpenAI-compatible embedding request failed after {self._max_retries} attempts: "
            f"{last_exc}"
        ) from last_exc
