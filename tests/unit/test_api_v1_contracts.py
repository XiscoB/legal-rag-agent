"""Offline FastAPI v1 contract tests (health, chat, traces, upload validation, path traversal)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from fastapi.testclient import TestClient

from boe_study_agent.api.app import create_app
from boe_study_agent.api.dependencies import AppContainer
from boe_study_agent.config import Settings
from boe_study_agent.db.runs_repository import InMemoryRunsRepository
from boe_study_agent.graph.checkpointer import CheckpointerManager
from boe_study_agent.graph.workflow import TutorAgentService
from boe_study_agent.ingestion.parsers.pymupdf_parser import PyMuPDFParser
from boe_study_agent.ingestion.service import IngestionService
from boe_study_agent.models.base import MockEmbeddingClient, parse_json_defensive
from boe_study_agent.schemas import (
    CorpusStats,
    IngestionErrorItem,
    IngestionJobRecord,
    LegalDocumentRecord,
    RetrievalResult,
    SourceType,
)


class _StubCorpusRepo:
    def __init__(self) -> None:
        self.jobs: dict[UUID, IngestionJobRecord] = {}
        self.docs: list[LegalDocumentRecord] = []

    def get_corpus_stats(self, recent_jobs_limit: int = 5) -> CorpusStats:
        return CorpusStats(
            active_documents=len(self.docs),
            active_chunks=len(self.docs) * 5,
            total_chunks=len(self.docs) * 5,
            recent_jobs=list(self.jobs.values())[:recent_jobs_limit],
        )

    def list_documents(
        self,
        *,
        include_historical: bool = False,
        source_type: SourceType | None = None,
        block: str | None = None,
    ) -> list[LegalDocumentRecord]:
        return list(self.docs)

    def get_document_by_sha256(self, sha256: str) -> LegalDocumentRecord | None:
        return None

    def upsert_document_with_chunks(self, **kwargs: object) -> tuple[LegalDocumentRecord, str]:
        doc = LegalDocumentRecord(
            id=len(self.docs) + 1,
            law_code=str(kwargs["law_code"]),
            title=str(kwargs["title"]),
            source_type=kwargs["source_type"],  # type: ignore[arg-type]
            source_path=str(kwargs["source_path"]),
            sha256=str(kwargs["sha256"]),
            blocks=list(kwargs["blocks"]),  # type: ignore[arg-type]
            page_count=int(kwargs["page_count"]),  # type: ignore[arg-type]
            parser_backend=str(kwargs["parser_backend"]),
        )
        self.docs.append(doc)
        return doc, "ingested"

    def create_ingestion_job(
        self,
        *,
        job_id: UUID,
        target_path: str,
        source_type: str,
        parser_backend: str,
        total_files: int = 0,
        status: str = "running",
    ) -> IngestionJobRecord:
        job = IngestionJobRecord(
            id=job_id,
            status=status,  # type: ignore[arg-type]
            target_path=target_path,
            source_type=source_type,
            parser_backend=parser_backend,
            total_files=total_files,
        )
        self.jobs[job_id] = job
        return job

    def update_ingestion_job(self, *, job_id: UUID, **kwargs: object) -> IngestionJobRecord:
        job = self.jobs[job_id]
        data = job.model_dump()
        for key in (
            "status",
            "total_files",
            "processed_files",
            "skipped_files",
            "failed_files",
            "total_pages",
            "total_chunks",
            "embedded_batches",
            "current_file",
        ):
            if kwargs.get(key) is not None:
                data[key] = kwargs[key]
        if kwargs.get("clear_current_file"):
            data["current_file"] = None
        if kwargs.get("errors") is not None:
            data["errors"] = [
                e.model_dump() if isinstance(e, IngestionErrorItem) else e
                for e in kwargs["errors"]  # type: ignore[union-attr]
            ]
        updated = IngestionJobRecord(**data)
        self.jobs[job_id] = updated
        return updated

    def get_ingestion_job(self, job_id: UUID) -> IngestionJobRecord:
        if job_id not in self.jobs:
            raise ValueError("not found")
        return self.jobs[job_id]

    def list_recent_jobs(self, limit: int = 20) -> list[IngestionJobRecord]:
        return list(self.jobs.values())[:limit]


class _FakeChat:
    provider_name = "mock"
    model_name = "mock-tutor"

    def generate_text(self, messages: Sequence[dict[str, str]], *, json_mode: bool = False) -> str:
        return json.dumps(
            {
                "answer": "Según el art. 47 de la Ley 39/2015, son nulos de pleno derecho...",
                "cited_chunk_ids": [47],
                "study_tip": "Memoriza los 7 supuestos del art. 47.1 LPACAP.",
                "abstain": False,
                "abstention_reason": None,
            }
        )

    def generate_json(self, messages: Sequence[dict[str, str]]) -> dict[str, object]:
        return parse_json_defensive(self.generate_text(messages, json_mode=True))


class _FakeRetriever:
    def search(self, query: str, **kwargs: object) -> list[RetrievalResult]:
        if kwargs.get("source_type") == "syllabus_scope":
            return []
        return [
            RetrievalResult(
                chunk_id=47,
                document_id=1,
                law_code="BOE-A-2015-10565",
                law_title="Ley 39/2015",
                unit_type="articulo",
                article_number="47",
                citation_label="Ley 39/2015, art. 47",
                hierarchy_path="TÍTULO III > CAPÍTULO III > Artículo 47",
                source_type="boe_official",
                blocks=["B3"],
                page_start=36,
                page_end=36,
                content="Artículo 47. Nulidad de pleno derecho.",
                vector_score=0.71,
                lexical_score=0.20,
                rrf_score=0.0328,
                vigente=True,
            )
        ]


def _make_client(tmp_path: Path) -> TestClient:
    boe_dir = tmp_path / "boe_pdfs"
    user_dir = tmp_path / "user_docs"
    uploads_dir = tmp_path / "uploads"
    boe_dir.mkdir()
    user_dir.mkdir()
    settings = Settings(
        LLM_PROVIDER="mock",
        LLM_API_KEY="super-secret-api-key-must-never-leak",
        EMBEDDING_PROVIDER="mock",
        EMBEDDING_DIMENSIONS=32,
        BOE_PDF_DIR=boe_dir,
        USER_DOCS_DIR=user_dir,
        UPLOADS_DIR=uploads_dir,
    )
    corpus_repo = _StubCorpusRepo()
    runs_store = InMemoryRunsRepository()
    cp = CheckpointerManager.create_memory()
    ingestion_service = IngestionService(
        repository=corpus_repo,  # type: ignore[arg-type]
        parser=PyMuPDFParser(),
        embedding_client=MockEmbeddingClient(dimensions=32),
        settings=settings,
    )
    tutor_service = TutorAgentService(
        retriever=_FakeRetriever(),
        chat_client=_FakeChat(),
        runs_store=runs_store,
        settings=settings,
        checkpointer=cp.saver,
    )
    container = AppContainer(
        settings=settings,
        corpus_repo=corpus_repo,
        runs_store=runs_store,
        checkpointer_manager=cp,
        ingestion_service=ingestion_service,
        tutor_service=tutor_service,
    )
    return TestClient(create_app(container=container))


def test_health_redacts_secrets_and_exposes_mermaid(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    assert "super-secret-api-key" not in health_resp.text
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["checkpointer"] == "memory"

    mermaid_resp = client.get("/api/v1/graph/mermaid")
    assert mermaid_resp.status_code == 200
    assert "verify_citations" in mermaid_resp.json()["mermaid"]


def test_tutor_chat_run_and_thread_history_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.post(
        "/api/v1/tutor/chat",
        json={"message": "¿Qué actos son nulos de pleno derecho?", "thread_id": "study-42"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert data["citations"][0]["citation_label"] == "Ley 39/2015, art. 47"
    run_id = data["run_id"]

    run_resp = client.get(f"/api/v1/runs/{run_id}")
    assert run_resp.status_code == 200
    assert run_resp.json()["run_id"] == run_id

    hist_resp = client.get("/api/v1/threads/study-42/history")
    assert hist_resp.status_code == 200
    assert len(hist_resp.json()) == 1


def test_upload_validation_and_path_traversal_protection(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Reject unsupported file extension
    bad_upload = client.post(
        "/api/v1/corpus/ingest/upload",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    # Accept valid text upload and complete background ingestion
    good_upload = client.post(
        "/api/v1/corpus/ingest/upload",
        files={
            "file": (
                "nota_tema1.txt",
                "Artículo 1. Prueba.\nArtículo 2. Dos.\nArtículo 3. Tres.\n".encode(),
                "text/plain",
            )
        },
        data={"source_type": "private_notes", "block": "B1"},
    )
    assert good_upload.status_code == 202
    job_id = good_upload.json()["job_id"]

    job_resp = client.get(f"/api/v1/corpus/jobs/{job_id}")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "completed"
    assert job_resp.json()["processed_files"] == 1

    # Reject path traversal outside whitelisted roots
    traversal = client.post(
        "/api/v1/corpus/ingest/path",
        json={"target": "boe_pdfs", "subpath": "../../.env"},
    )
    assert traversal.status_code == 400
