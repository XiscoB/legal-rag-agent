"""Application dependency container managing DB pool, checkpointer, and domain services."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from legal_rag_agent.config import Settings, get_settings
from legal_rag_agent.db.exam_repository import ExamRepository, ExamStore
from legal_rag_agent.db.repository import LegalCorpusRepository
from legal_rag_agent.db.runs_repository import AgentRunsRepository, RunsStore
from legal_rag_agent.db.schema import ensure_schema
from legal_rag_agent.exam.service import ExamStudyService
from legal_rag_agent.graph.checkpointer import CheckpointerManager
from legal_rag_agent.graph.workflow import TutorAgentService
from legal_rag_agent.ingestion.parsers.factory import create_parser
from legal_rag_agent.ingestion.service import IngestionService
from legal_rag_agent.models.factory import create_chat_client, create_embedding_client
from legal_rag_agent.retrieval.hybrid import HybridRetriever


@dataclass
class AppContainer:
    """Holds initialized runtime services for the FastAPI application."""

    settings: Settings
    corpus_repo: Any
    runs_store: RunsStore
    checkpointer_manager: CheckpointerManager
    ingestion_service: IngestionService
    tutor_service: TutorAgentService
    exam_store: ExamStore | None = None
    exam_service: ExamStudyService | None = None
    database_ok: bool = True

    def close(self) -> None:
        self.checkpointer_manager.close()


def build_default_container(settings: Settings | None = None) -> AppContainer:
    """Create production/local `AppContainer` wired to PostgreSQL 16 (port 5435) and Ollama."""
    cfg = settings or get_settings()
    ensure_schema(cfg.database_url, embedding_dimensions=cfg.embedding_dimensions)

    corpus_repo = LegalCorpusRepository(cfg.database_url)
    runs_store = AgentRunsRepository(cfg.database_url)
    exam_store = ExamRepository(cfg.database_url)
    checkpointer_manager = CheckpointerManager.create_postgres(cfg.database_url)

    parser = create_parser(cfg.pdf_parser_backend)
    embedder = create_embedding_client(cfg)
    chat_client = create_chat_client(cfg)

    retriever = HybridRetriever(
        database_url=cfg.database_url,
        embedding_client=embedder,
        default_top_k=cfg.rag_top_k,
        default_rrf_k=cfg.rag_rrf_k,
    )
    ingestion_service = IngestionService(
        repository=corpus_repo,
        parser=parser,
        embedding_client=embedder,
        settings=cfg,
    )
    tutor_service = TutorAgentService(
        retriever=retriever,
        chat_client=chat_client,
        runs_store=runs_store,
        settings=cfg,
        checkpointer=checkpointer_manager.saver,
        corpus_source=corpus_repo,
        exam_store=exam_store,
    )
    exam_service = ExamStudyService(
        tutor_service=tutor_service,
        exam_store=exam_store,
        runs_store=runs_store,
        settings=cfg,
    )

    return AppContainer(
        settings=cfg,
        corpus_repo=corpus_repo,
        runs_store=runs_store,
        checkpointer_manager=checkpointer_manager,
        ingestion_service=ingestion_service,
        tutor_service=tutor_service,
        exam_store=exam_store,
        exam_service=exam_service,
        database_ok=True,
    )
