"""Unit tests for parsers (PyMuPDF & Docling), RRF fusion, and adaptive HTTP 400 fallback."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pymupdf
import pytest

from legal_rag_agent.ingestion.parsers.base import EmptyDocumentError, ParserUnavailableError
from legal_rag_agent.ingestion.parsers.factory import create_parser
from legal_rag_agent.models.base import MockEmbeddingClient, ModelClientError
from legal_rag_agent.models.chat import OllamaChatClient, OpenAICompatChatClient
from legal_rag_agent.models.embeddings import OllamaEmbeddingClient
from legal_rag_agent.retrieval.rrf import fuse_rrf
from legal_rag_agent.schemas import RetrievalResult


def test_pymupdf_parser_extracts_generated_pdf_and_rejects_blank_pdf(tmp_path: Path) -> None:
    valid_pdf = tmp_path / "ley_test.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Artículo 1. España se constituye en un Estado social.")
    doc.save(valid_pdf)
    doc.close()

    parser = create_parser("pymupdf")
    parsed = parser.parse(valid_pdf)
    assert parsed.page_count == 1
    assert parsed.parser_backend == "pymupdf"
    assert "Artículo 1." in parsed.pages[0].text

    blank_pdf = tmp_path / "scanned_empty.pdf"
    empty_doc = pymupdf.open()
    empty_doc.new_page()
    empty_doc.save(blank_pdf)
    empty_doc.close()

    with pytest.raises(EmptyDocumentError, match="docling"):
        parser.parse(blank_pdf)


def test_docling_parser_raises_clear_hint_when_not_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "dummy.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("docling"):
            raise ImportError("No module named 'docling'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    parser = create_parser("docling")
    with pytest.raises(ParserUnavailableError, match="uv sync --extra docling"):
        parser.parse(pdf_path)


def test_fuse_rrf_combines_scores_and_promotes_dual_matches() -> None:
    def make_hit(cid: int, vec: float = 0.0, lex: float = 0.0) -> RetrievalResult:
        return RetrievalResult(
            chunk_id=cid,
            document_id=1,
            law_code="BOE-A-2015-10565",
            law_title="Ley 39/2015",
            unit_type="articulo",
            article_number=str(cid),
            citation_label=f"Ley 39/2015, art. {cid}",
            hierarchy_path=f"Artículo {cid}",
            source_type="boe_official",
            blocks=["B3"],
            page_start=1,
            page_end=1,
            content=f"Contenido {cid}",
            vector_score=vec,
            lexical_score=lex,
        )

    vector_hits = [make_hit(10, vec=0.92), make_hit(21, vec=0.88)]
    lexical_hits = [make_hit(21, lex=0.75), make_hit(47, lex=0.60)]

    fused = fuse_rrf(vector_hits=vector_hits, lexical_hits=lexical_hits, top_k=3, rrf_k=60)
    assert [r.chunk_id for r in fused] == [21, 10, 47]
    assert fused[0].vector_score == 0.88
    assert fused[0].lexical_score == 0.75
    assert fused[0].rrf_score > fused[1].rrf_score


def test_openai_compat_chat_client_drops_rejected_temperature_and_response_format() -> None:
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if "temperature" in payload:
            return httpx.Response(
                400,
                json={"error": {"message": "Unsupported parameter: temperature is not allowed"}},
            )
        if "response_format" in payload:
            return httpx.Response(
                400,
                json={"error": {"message": "response_format json_object is not supported"}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer": "ok"}'}}]},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        chat = OpenAICompatChatClient(
            base_url="https://api.example.com/v1",
            api_key="test-key",
            model="reasoning-model",
            temperature=0.2,
            client=http_client,
        )
        result = chat.generate_json([{"role": "user", "content": "hola"}])
        assert result == {"answer": "ok"}
        assert chat.omitted_params == frozenset({"temperature", "response_format"})
        assert len(seen_payloads) == 3

        # Next call should remember omissions and succeed on the very first HTTP request
        result2 = chat.generate_json([{"role": "user", "content": "otra"}])
        assert result2 == {"answer": "ok"}
        assert len(seen_payloads) == 4
        assert "temperature" not in seen_payloads[3]
        assert "response_format" not in seen_payloads[3]


def test_ollama_embedding_client_batches_and_validates_dimensions() -> None:
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        inputs = payload["input"]
        batch_sizes.append(len(inputs))
        return httpx.Response(200, json={"embeddings": [[0.1] * 8 for _ in inputs]})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = OllamaEmbeddingClient(
            base_url="http://localhost:11434",
            model="bge-m3",
            dimensions=8,
            default_batch_size=2,
            client=http_client,
        )
        progress_calls: list[tuple[int, int]] = []
        vectors = client.embed_texts(
            ["a", "b", "c", "d", "e"],
            on_batch_complete=lambda idx, total: progress_calls.append((idx, total)),
        )
        assert len(vectors) == 5
        assert batch_sizes == [2, 2, 1]
        assert progress_calls == [(1, 3), (2, 3), (3, 3)]

        # Dimension mismatch should fail fast with diagnostic error
        bad_client = OllamaEmbeddingClient(
            base_url="http://localhost:11434",
            model="bge-m3",
            dimensions=16,
            client=http_client,
        )
        with pytest.raises(ModelClientError, match="dimension mismatch"):
            bad_client.embed_query("test")


def test_mock_embedding_client_is_deterministic_and_batched() -> None:
    embedder = MockEmbeddingClient(dimensions=32, default_batch_size=2)
    v1 = embedder.embed_query("recurso de alzada")
    v2 = embedder.embed_query("recurso de alzada")
    assert v1 == v2
    assert len(v1) == 32


def test_ollama_chat_client_sends_num_ctx_and_fails_fast_on_timeout() -> None:
    seen_urls: list[str] = []
    seen_payloads: list[dict[str, object]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"message": {"content": '{"answer": "Tres meses"}'}})

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as http_client:
        chat = OllamaChatClient(
            base_url="http://localhost:11434/v1",
            model="qwen2.5:7b-instruct",
            num_ctx=8192,
            temperature=0.1,
            client=http_client,
        )
        res = chat.generate_json([{"role": "user", "content": "hola"}])
        assert res == {"answer": "Tres meses"}
        assert seen_urls == ["http://localhost:11434/api/chat"]
        assert seen_payloads[0]["format"] == "json"
        assert seen_payloads[0]["options"] == {"num_ctx": 8192, "temperature": 0.1}

    timeout_attempts = 0

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal timeout_attempts
        timeout_attempts += 1
        raise httpx.ReadTimeout("timed out")

    with httpx.Client(transport=httpx.MockTransport(timeout_handler)) as http_client:
        chat_t = OllamaChatClient(
            base_url="http://localhost:11434",
            model="qwen2.5:7b-instruct",
            max_retries=3,
            client=http_client,
        )
        with pytest.raises(ModelClientError, match="timed out"):
            chat_t.generate_json([{"role": "user", "content": "hola"}])
        assert timeout_attempts == 1

    openai_attempts = 0

    def openai_timeout_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal openai_attempts
        openai_attempts += 1
        raise httpx.ReadTimeout("timed out")

    with httpx.Client(transport=httpx.MockTransport(openai_timeout_handler)) as http_client:
        oa = OpenAICompatChatClient(
            base_url="https://api.example.com/v1",
            model="test-model",
            max_retries=3,
            client=http_client,
        )
        with pytest.raises(ModelClientError, match="timed out"):
            oa.generate_json([{"role": "user", "content": "hola"}])
        assert openai_attempts == 1
