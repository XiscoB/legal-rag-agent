"""Offline static security and route contract tests for the zero-build Web UI (Spec 004)."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from legal_rag_agent.api.app import create_app
from legal_rag_agent.api.dependencies import AppContainer
from legal_rag_agent.config import Settings
from legal_rag_agent.db.exam_repository import InMemoryExamRepository
from legal_rag_agent.db.runs_repository import InMemoryRunsRepository
from legal_rag_agent.exam.service import ExamStudyService
from legal_rag_agent.graph.checkpointer import CheckpointerManager
from legal_rag_agent.graph.workflow import TutorAgentService
from legal_rag_agent.ingestion.parsers.pymupdf_parser import PyMuPDFParser
from legal_rag_agent.ingestion.service import IngestionService
from legal_rag_agent.models.base import MockChatClient, MockEmbeddingClient
from legal_rag_agent.schemas import CorpusStats, RetrievalResult

WEB_DIR = Path(__file__).resolve().parents[2] / "src" / "legal_rag_agent" / "web"
FORBIDDEN_DOM_SINKS = re.compile(
    r"\b(?:innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\s*\()",
    re.IGNORECASE,
)
FORBIDDEN_API_KEY_INPUTS = re.compile(
    r"(?:api[_-]?key|openai[_-]?key|anthropic[_-]?key|secret[_-]?key)",
    re.IGNORECASE,
)


class _DummyRepo:
    def get_corpus_stats(self, recent_jobs_limit: int = 5) -> CorpusStats:
        return CorpusStats()


class _DummyRetriever:
    def search(self, query: str, **kwargs: object) -> list[RetrievalResult]:
        return []


def _test_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        LLM_PROVIDER="mock",
        EMBEDDING_PROVIDER="mock",
        EMBEDDING_DIMENSIONS=32,
        UPLOADS_DIR=tmp_path / "uploads",
    )
    repo = _DummyRepo()
    runs = InMemoryRunsRepository()
    exams = InMemoryExamRepository()
    cp = CheckpointerManager.create_memory()
    tutor = TutorAgentService(
        retriever=_DummyRetriever(),
        chat_client=MockChatClient(),
        runs_store=runs,
        settings=settings,
        checkpointer=cp.saver,
        exam_store=exams,
    )
    container = AppContainer(
        settings=settings,
        corpus_repo=repo,
        runs_store=runs,
        checkpointer_manager=cp,
        ingestion_service=IngestionService(
            repository=repo,  # type: ignore[arg-type]
            parser=PyMuPDFParser(),
            embedding_client=MockEmbeddingClient(dimensions=32),
            settings=settings,
        ),
        tutor_service=tutor,
        exam_store=exams,
        exam_service=ExamStudyService(
            tutor_service=tutor,
            exam_store=exams,
            runs_store=runs,
            settings=settings,
        ),
    )
    return TestClient(create_app(container=container))


def test_web_ui_serves_index_and_all_static_assets(tmp_path: Path) -> None:
    client = _test_client(tmp_path)

    root = client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"]
    assert '<meta name="color-scheme" content="light dark"' in root.text
    for view_label in ("Tutor Legal", "Tests y Simulacros", "Progreso y Repaso", "Temario y PDFs"):
        assert view_label in root.text

    expected_assets = [
        "/static/styles.css",
        "/static/theme.js",
        "/static/dom.js",
        "/static/api.js",
        "/static/app.js",
        "/static/views/tutor.js",
        "/static/views/exam.js",
        "/static/views/progress.js",
        "/static/views/corpus.js",
    ]
    for asset_path in expected_assets:
        resp = client.get(asset_path)
        assert resp.status_code == 200, f"Missing static asset {asset_path}"
        assert len(resp.text) > 100


def test_zero_unsafe_dom_sinks_and_zero_api_key_inputs() -> None:
    web_files = list(WEB_DIR.rglob("*.html")) + list(WEB_DIR.rglob("*.js"))
    assert len(web_files) >= 9

    for file_path in web_files:
        text = file_path.read_text(encoding="utf-8")
        # Strip JS comments before checking DOM sink tokens so documentation comments don't trip
        stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        stripped = re.sub(r"//.*", "", stripped)
        assert not FORBIDDEN_DOM_SINKS.search(stripped), (
            f"Forbidden unsafe DOM sink found in {file_path}"
        )

    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert not FORBIDDEN_API_KEY_INPUTS.search(index_html), (
        "Browser UI must never ask for third-party API keys."
    )
