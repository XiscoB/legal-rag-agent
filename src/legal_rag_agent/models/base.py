"""Model client protocols, defensive JSON parsing, and deterministic offline mocks."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol


class ModelClientError(RuntimeError):
    """Raised when an embedding or chat model request fails."""


class EmbeddingClient(Protocol):
    """Provider-agnostic embedding client supporting configurable batching."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        on_batch_complete: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class ChatModelClient(Protocol):
    """Provider-agnostic chat completion client."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def generate_text(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
    ) -> str: ...

    def generate_json(
        self,
        messages: Sequence[dict[str, str]],
    ) -> dict[str, Any]: ...


def parse_json_defensive(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object even if wrapped in Markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ModelClientError(f"Model output is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelClientError("Expected JSON object from model output.")
    return parsed


class MockEmbeddingClient:
    """Deterministic, fast, token-hashed mock embeddings for offline tests and CI.

    Uses signed feature hashing over normalized tokens so texts sharing Spanish legal
    terms (e.g., 'alzada', 'silencio', 'articulo', '47') produce meaningfully high cosine
    similarity even without Ollama running.
    """

    def __init__(self, dimensions: int = 1024, default_batch_size: int = 32) -> None:
        self._dimensions = dimensions
        self._default_batch_size = max(1, default_batch_size)
        self.call_count = 0
        self.embedded_text_count = 0

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return f"mock-hash-{self._dimensions}"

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
        vectors: list[list[float]] = []
        for batch_idx, start in enumerate(range(0, len(texts), step), start=1):
            batch = texts[start : start + step]
            self.call_count += 1
            self.embedded_text_count += len(batch)
            for text in batch:
                vectors.append(self._hash_vector(text))
            if on_batch_complete is not None:
                on_batch_complete(batch_idx, total_batches)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def _hash_vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = re.findall(r"[a-z0-9áéíóúüñ]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            normalized = (
                token.replace("á", "a")
                .replace("é", "e")
                .replace("í", "i")
                .replace("ó", "o")
                .replace("ú", "u")
                .replace("ü", "u")
                .replace("ñ", "n")
            )
            digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


class MockChatClient:
    """Deterministic chat client for offline contract and graph testing."""

    def __init__(self, canned_response: str = '{"status": "ok"}') -> None:
        self._canned_response = canned_response
        self.calls: list[list[dict[str, str]]] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "mock-chat"

    def generate_text(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
    ) -> str:
        self.calls.append([dict(m) for m in messages])
        return self._canned_response

    def generate_json(self, messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        raw = self.generate_text(messages, json_mode=True)
        return parse_json_defensive(raw)
