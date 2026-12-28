"""Adaptive OpenAI-compatible chat client supporting Ollama, LAN servers, and cloud APIs."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from legal_rag_agent.models.base import ModelClientError, parse_json_defensive

_ADAPTIVE_OPTIONAL_PARAMS = ("temperature", "response_format")


class OpenAICompatChatClient:
    """Calls any OpenAI-compatible `/chat/completions` endpoint (Ollama, llama.cpp, vLLM, cloud).

    When a strict or reasoning model rejects `temperature` or `response_format` with HTTP 400,
    this client strips the rejected parameter, retries immediately without consuming backoff
    retries, and remembers the capability downgrade for subsequent calls.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        provider_label: str = "openai_compatible",
        temperature: float | None = 0.1,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("LLM_BASE_URL must be configured.")
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._provider_label = provider_label
        self._temperature = temperature
        self._timeout = timeout_seconds
        self._max_retries = max(1, max_retries)
        self._backoff_base = backoff_base_seconds
        self._external_client = client
        self._omitted_params: set[str] = set()

    @property
    def provider_name(self) -> str:
        return self._provider_label

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def omitted_params(self) -> frozenset[str]:
        return frozenset(self._omitted_params)

    def _build_payload(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [dict(m) for m in messages],
        }
        if self._temperature is not None and "temperature" not in self._omitted_params:
            payload["temperature"] = self._temperature
        if json_mode and "response_format" not in self._omitted_params:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def generate_text(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
    ) -> str:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key.strip():
            headers["Authorization"] = f"Bearer {self._api_key}"
        url = f"{self._base_url}/chat/completions"
        owns_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=self._timeout)
        last_error: Exception | None = None

        try:
            for attempt in range(self._max_retries):
                try:
                    response = self._post_with_param_fallback(
                        client,
                        url,
                        headers,
                        messages,
                        json_mode=json_mode,
                    )
                    if (
                        response.status_code in {429, 500, 502, 503, 504}
                        and attempt < self._max_retries - 1
                    ):
                        time.sleep(self._backoff_base * (2**attempt))
                        continue
                    response.raise_for_status()
                    data = response.json()
                    choices = data.get("choices")
                    if not isinstance(choices, list) or not choices:
                        raise ModelClientError("Chat completion response missing 'choices'.")
                    content = choices[0].get("message", {}).get("content", "")
                    return str(content)
                except httpx.TimeoutException as exc:
                    raise ModelClientError(
                        f"Chat completion request timed out after {self._timeout:.0f}s: {exc}"
                    ) from exc
                except httpx.HTTPError as exc:
                    last_error = exc
                    if attempt < self._max_retries - 1:
                        time.sleep(self._backoff_base * (2**attempt))
                        continue
                    break
        finally:
            if owns_client:
                client.close()

        raise ModelClientError(
            f"Chat completion request failed after {self._max_retries} attempts: {last_error}"
        ) from last_error

    def generate_json(self, messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        raw = self.generate_text(messages, json_mode=True)
        return parse_json_defensive(raw)

    def _post_with_param_fallback(
        self,
        client: httpx.Client,
        url: str,
        headers: dict[str, str],
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool,
    ) -> httpx.Response:
        payload = self._build_payload(messages, json_mode=json_mode)
        response = client.post(url, headers=headers, json=payload)

        for _ in range(len(_ADAPTIVE_OPTIONAL_PARAMS)):
            if response.status_code != 400:
                return response
            body_lower = (response.text or "").lower()
            dropped_any = False
            for param in _ADAPTIVE_OPTIONAL_PARAMS:
                if param in payload and param in body_lower:
                    self._omitted_params.add(param)
                    dropped_any = True
            if not dropped_any:
                return response
            payload = self._build_payload(messages, json_mode=json_mode)
            response = client.post(url, headers=headers, json=payload)

        return response


class OllamaChatClient:
    """Native Ollama `/api/chat` client that enforces `options.num_ctx` to prevent GPU VRAM spill.

    Ollama's `/v1/chat/completions` compatibility layer ignores `num_ctx` and defaults to a
    model's full 32K context window, which can overflow 8 GB GPUs into slow CPU offload. Calling
    `/api/chat` directly keeps `qwen2.5:7b-instruct` 100% on GPU alongside `bge-m3`.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:7b-instruct",
        temperature: float | None = 0.1,
        num_ctx: int = 8192,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("LLM_BASE_URL must be configured.")
        cleaned = base_url.rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3].rstrip("/")
        self._base_url = cleaned
        self._model = model
        self._temperature = temperature
        self._num_ctx = num_ctx
        self._timeout = timeout_seconds
        self._max_retries = max(1, max_retries)
        self._backoff_base = backoff_base_seconds
        self._external_client = client

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    def generate_text(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
    ) -> str:
        url = f"{self._base_url}/api/chat"
        options: dict[str, Any] = {"num_ctx": self._num_ctx}
        if self._temperature is not None:
            options["temperature"] = self._temperature

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [dict(m) for m in messages],
            "stream": False,
            "options": options,
        }
        if json_mode:
            payload["format"] = "json"

        owns_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=self._timeout)
        last_error: Exception | None = None

        try:
            for attempt in range(self._max_retries):
                try:
                    response = client.post(url, json=payload)
                    if (
                        response.status_code in {429, 500, 502, 503, 504}
                        and attempt < self._max_retries - 1
                    ):
                        time.sleep(self._backoff_base * (2**attempt))
                        continue
                    response.raise_for_status()
                    data = response.json()
                    message = data.get("message")
                    if not isinstance(message, dict) or "content" not in message:
                        raise ModelClientError(
                            "Ollama /api/chat response missing 'message.content'."
                        )
                    return str(message.get("content", ""))
                except httpx.TimeoutException as exc:
                    raise ModelClientError(
                        f"Ollama chat request timed out after {self._timeout:.0f}s: {exc}"
                    ) from exc
                except httpx.HTTPError as exc:
                    last_error = exc
                    if attempt < self._max_retries - 1:
                        time.sleep(self._backoff_base * (2**attempt))
                        continue
                    break
        finally:
            if owns_client:
                client.close()

        raise ModelClientError(
            f"Ollama chat request failed after {self._max_retries} attempts: {last_error}"
        ) from last_error

    def generate_json(self, messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        raw = self.generate_text(messages, json_mode=True)
        return parse_json_defensive(raw)
