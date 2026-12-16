"""Core Pydantic domain models shared across ingestion, storage, retrieval, and agents."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

SourceType = Literal["boe_official", "syllabus_scope", "private_notes"]
UnitType = Literal["articulo", "disposicion", "preambulo", "anexo", "seccion", "alcance"]
JobStatus = Literal["pending", "running", "completed", "completed_with_errors", "failed"]
FileIngestOutcome = Literal["ingested", "superseded", "skipped", "failed"]


class ParsedPage(BaseModel):
    """Single extracted page from a PDF or plain-text document."""

    page_number: int = Field(ge=1)
    text: str


class ParsedDocument(BaseModel):
    """Raw extracted document emitted by a `DocumentParser` backend."""

    source_path: str
    page_count: int = Field(ge=1)
    pages: list[ParsedPage]
    parser_backend: str
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class DiscoveredFile(BaseModel):
    """A candidate study file discovered on disk with inferred block and source metadata."""

    path: str
    source_type: SourceType
    block_code: str | None = None
    block_label: str | None = None
    blocks: list[str] = Field(default_factory=list)


class DocumentMetadata(BaseModel):
    """Canonical legal metadata extracted from a BOE/DOUE/study document."""

    law_code: str
    title: str
    short_title: str
    consolidation_date: date | None = None
    boe_reference: str | None = None


class ChunkDraft(BaseModel):
    """A structured legal or study chunk ready for embedding and database persistence."""

    chunk_index: int = Field(ge=0)
    unit_type: UnitType
    article_number: str | None = None
    citation_label: str
    hierarchy_path: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    content: str


class LegalDocumentRecord(BaseModel):
    """Persisted document row from `legal_documents`."""

    id: int
    law_code: str
    title: str
    source_type: SourceType
    source_path: str
    sha256: str
    blocks: list[str] = Field(default_factory=list)
    page_count: int
    parser_backend: str
    vigente: bool = True
    superseded_by: int | None = None
    consolidation_date: date | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    ingested_at: datetime | None = None


class IngestionProgressEvent(BaseModel):
    """Live progress notification emitted during batch or large-PDF ingestion."""

    job_id: UUID
    stage: Literal["discover", "file_start", "parsed", "embedding_batch", "file_done", "job_done"]
    current_file: str | None = None
    file_index: int = 0
    total_files: int = 0
    pages: int = 0
    chunks: int = 0
    batch_index: int = 0
    total_batches: int = 0
    outcome: FileIngestOutcome | None = None
    message: str = ""


class IngestionErrorItem(BaseModel):
    """Structured per-file error recorded inside an ingestion job."""

    file: str
    error: str


class IngestionJobRecord(BaseModel):
    """Persisted batch/single ingestion job state from `ingestion_jobs`."""

    id: UUID
    status: JobStatus
    target_path: str
    source_type: str
    parser_backend: str
    total_files: int = 0
    processed_files: int = 0
    skipped_files: int = 0
    failed_files: int = 0
    total_pages: int = 0
    total_chunks: int = 0
    embedded_batches: int = 0
    current_file: str | None = None
    errors: list[IngestionErrorItem] = Field(default_factory=list)
    started_at: datetime | None = None
    finished_at: datetime | None = None


class RetrievalResult(BaseModel):
    """Ranked hybrid search hit with transparent vector, lexical, and RRF scores."""

    chunk_id: int
    document_id: int
    law_code: str
    law_title: str
    unit_type: UnitType
    article_number: str | None = None
    citation_label: str
    hierarchy_path: str
    source_type: SourceType
    blocks: list[str] = Field(default_factory=list)
    page_start: int
    page_end: int
    content: str
    vector_score: float = 0.0
    lexical_score: float = 0.0
    rrf_score: float = 0.0
    vigente: bool = True


class CorpusStats(BaseModel):
    """Aggregate corpus statistics returned by CLI and API health/admin views."""

    active_documents: int = 0
    superseded_documents: int = 0
    active_chunks: int = 0
    total_chunks: int = 0
    by_source_type: dict[str, int] = Field(default_factory=dict)
    by_block: dict[str, int] = Field(default_factory=dict)
    recent_jobs: list[IngestionJobRecord] = Field(default_factory=list)


AgentMode = Literal["tutor", "exam", "review"]


class VerifiedCitation(BaseModel):
    """Post-generation verified citation referencing an actual retrieved BOE/study chunk."""

    chunk_id: int
    law_code: str
    law_title: str
    citation_label: str
    hierarchy_path: str
    page_start: int
    page_end: int
    source_type: SourceType
    excerpt: str
    vector_score: float = 0.0
    lexical_score: float = 0.0
    rrf_score: float = 0.0


class TraceStep(BaseModel):
    """Node-level execution trace emitted by the LangGraph state machine."""

    node: str
    latency_ms: float = 0.0
    status: Literal["ok", "retry", "abstained", "error"] = "ok"
    summary: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentRunRecord(BaseModel):
    """Persisted LangGraph execution record stored locally in `agent_runs`."""

    run_id: UUID
    thread_id: str
    mode: AgentMode = "tutor"
    user_query: str
    standalone_query: str
    filters: dict[str, Any] = Field(default_factory=dict)
    answer: str
    study_tip: str | None = None
    abstained: bool = False
    abstention_reason: str | None = None
    citations: list[VerifiedCitation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievalResult] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    retry_count: int = 0
    model_name: str = ""
    total_latency_ms: float = 0.0
    created_at: datetime | None = None
