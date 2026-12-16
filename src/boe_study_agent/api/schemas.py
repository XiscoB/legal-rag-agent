"""Pydantic request and response models for FastAPI v1 endpoints."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from boe_study_agent.schemas import SourceType


class HealthResponse(BaseModel):
    """Non-secret runtime readiness report for `/api/v1/health`."""

    status: Literal["ok", "degraded"]
    database_ok: bool
    checkpointer: str
    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    parser_backend: str
    langsmith_enabled: bool
    active_documents: int = 0
    active_chunks: int = 0


class MermaidResponse(BaseModel):
    """Compiled LangGraph topology rendered in Mermaid syntax."""

    mermaid: str


class TutorChatRequest(BaseModel):
    """Payload for `POST /api/v1/tutor/chat`."""

    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=128)
    block: str | None = Field(default=None, max_length=120)
    law_code: str | None = Field(default=None, max_length=64)
    source_type: SourceType | None = None
    include_historical: bool = False
    top_k: int | None = Field(default=None, ge=1, le=25)


class IngestPathRequest(BaseModel):
    """Whitelisted local directory ingestion request for `POST /api/v1/corpus/ingest/path`."""

    target: Literal["boe_pdfs", "user_docs", "sample_docs"] = "boe_pdfs"
    subpath: str | None = Field(default=None, max_length=300)
    source_type: SourceType | None = None
    block: str | None = Field(default=None, max_length=120)


class IngestAcceptedResponse(BaseModel):
    """202 Accepted response returned immediately when async ingestion starts."""

    job_id: UUID
    status: str = "pending"
    target_path: str
