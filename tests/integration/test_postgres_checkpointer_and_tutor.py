"""Live PostgreSQL 16 (port 5435) integration tests for LangGraph PostgresSaver & FastAPI Tutor."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient

from legal_rag_agent.api.app import create_app
from legal_rag_agent.api.dependencies import AppContainer
from legal_rag_agent.config import Settings
from legal_rag_agent.db.repository import LegalCorpusRepository
from legal_rag_agent.db.runs_repository import AgentRunsRepository
from legal_rag_agent.db.schema import drop_schema, ensure_schema
from legal_rag_agent.graph.checkpointer import CheckpointerManager
from legal_rag_agent.graph.workflow import TutorAgentService
from legal_rag_agent.ingestion.parsers.pymupdf_parser import PyMuPDFParser
from legal_rag_agent.ingestion.service import IngestionService
from legal_rag_agent.models.base import MockEmbeddingClient, parse_json_defensive
from legal_rag_agent.retrieval.hybrid import HybridRetriever

pytestmark = pytest.mark.integration


def _skip_if_pg_down(database_url: str) -> None:
    try:
        with psycopg.connect(database_url, connect_timeout=3) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL 16 not reachable at {database_url}: {exc}")


class _DynamicMockTutorLLM:
    """Deterministic LLM that inspects the prompt's retrieved IDs and cites the top chunk."""

    provider_name = "mock"
    model_name = "integration-mock-llm"

    def generate_text(self, messages: Sequence[dict[str, str]], *, json_mode: bool = False) -> str:
        user_msg = messages[-1]["content"]
        if '"standalone_query"' in user_msg:
            return json.dumps(
                {"standalone_query": "plazo máximo resolución recurso de alzada artículo 122"}
            )
        # Extract first valid chunk_id from `IDs válidos permitidos: [12, ...]`
        import re

        m = re.search(r"IDs válidos permitidos:\s*\[(\d+)", user_msg)
        first_id = int(m.group(1)) if m else -1
        return json.dumps(
            {
                "answer": "Respuesta verificada basada en el art. 122 de la Ley 39/2015.",
                "cited_chunk_ids": [first_id],
                "study_tip": "Repasar plazos del recurso de alzada.",
                "abstain": False,
                "abstention_reason": None,
            }
        )

    def generate_json(self, messages: Sequence[dict[str, str]]) -> dict[str, object]:
        return parse_json_defensive(self.generate_text(messages, json_mode=True))


def test_postgres_checkpointer_persistence_and_fastapi_tutor_e2e(
    sample_docs_dir: Path,
    test_settings: Settings,
) -> None:
    _skip_if_pg_down(test_settings.database_url)
    drop_schema(test_settings.database_url)
    ensure_schema(
        test_settings.database_url,
        embedding_dimensions=test_settings.embedding_dimensions,
    )

    corpus_repo = LegalCorpusRepository(test_settings.database_url)
    runs_repo = AgentRunsRepository(test_settings.database_url)
    embedder = MockEmbeddingClient(dimensions=test_settings.embedding_dimensions)
    ingestion_service = IngestionService(
        repository=corpus_repo,
        parser=PyMuPDFParser(),
        embedding_client=embedder,
        settings=test_settings,
    )
    job = ingestion_service.ingest_path(sample_docs_dir)
    assert job.status == "completed"

    retriever = HybridRetriever(
        database_url=test_settings.database_url,
        embedding_client=embedder,
        default_top_k=5,
    )

    # First service instance runs Turn 1 on a fresh thread
    thread_id = f"pg-thread-{uuid4().hex[:8]}"
    cp1 = CheckpointerManager.create_postgres(test_settings.database_url)
    try:
        tutor1 = TutorAgentService(
            retriever=retriever,
            chat_client=_DynamicMockTutorLLM(),
            runs_store=runs_repo,
            settings=test_settings,
            checkpointer=cp1.saver,
        )
        run1 = tutor1.ask(
            "¿Cuál es el plazo del recurso de alzada contra acto expreso?",
            thread_id=thread_id,
            block="B3",
        )
        assert run1.abstained is False
        assert len(run1.citations) == 1
        assert run1.standalone_query == run1.user_query
    finally:
        cp1.close()

    # Second fresh instance (simulating server restart) resumes thread via PostgresSaver
    cp2 = CheckpointerManager.create_postgres(test_settings.database_url)
    try:
        tutor2 = TutorAgentService(
            retriever=retriever,
            chat_client=_DynamicMockTutorLLM(),
            runs_store=runs_repo,
            settings=test_settings,
            checkpointer=cp2.saver,
        )
        container = AppContainer(
            settings=test_settings,
            corpus_repo=corpus_repo,
            runs_store=runs_repo,
            checkpointer_manager=cp2,
            ingestion_service=ingestion_service,
            tutor_service=tutor2,
        )
        client = TestClient(create_app(container=container))

        resp2 = client.post(
            "/api/v1/tutor/chat",
            json={"message": "¿Y cuál es el plazo para resolverlo?", "thread_id": thread_id},
        )
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["abstained"] is False
        # Proves PostgresSaver reloaded Turn 1's messages and triggered multi-turn rewrite!
        assert "artículo 122" in data2["standalone_query"].lower()

        hist = client.get(f"/api/v1/threads/{thread_id}/history").json()
        assert len(hist) == 2

        fetched = client.get(f"/api/v1/runs/{data2['run_id']}").json()
        assert fetched["run_id"] == data2["run_id"]
        assert len(fetched["trace"]) >= 6
    finally:
        cp2.close()
