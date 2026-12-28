"""Pydantic request and response models for FastAPI v1 endpoints."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from legal_rag_agent.schemas import (
    ArticleMasteryRecord,
    ExamDifficulty,
    ExamProfile,
    ExamQuestionView,
    ExamSessionDetail,
    ExamSessionSummary,
    ExamSessionType,
    LawProgressBreakdown,
    OptionLetter,
    SourceType,
    TraceStep,
)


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


class CreateExamSessionRequest(BaseModel):
    """Payload for `POST /api/v1/exam/sessions`."""

    session_type: ExamSessionType = "practice"
    exam_profile: ExamProfile | None = None
    custom_weights: dict[str, float] | None = None
    num_questions: int = Field(default=5, ge=1, le=30)
    difficulty: ExamDifficulty = "medio"
    block: str | None = Field(default=None, max_length=120)
    law_code: str | None = Field(default=None, max_length=64)
    topic: str | None = Field(default=None, max_length=300)
    penalty_per_wrong: float | None = Field(default=None, ge=0.0, le=1.0)


class AnswerQuestionRequest(BaseModel):
    """Payload for `POST /api/v1/exam/sessions/{session_id}/answer`."""

    question_id: UUID
    selected_option: OptionLetter | None = None
    leave_blank: bool = False


class AnswerFeedbackResponse(BaseModel):
    """Immediate Practice grading response with revealed citation and distractor explanations."""

    session: ExamSessionSummary
    question: ExamQuestionView
    article_mastery: ArticleMasteryRecord


class SubmitExamSessionRequest(BaseModel):
    """Batch submission payload for `POST /api/v1/exam/sessions/{session_id}/submit`."""

    answers: list[AnswerQuestionRequest] = Field(default_factory=list)


class ExamSessionSubmissionResponse(BaseModel):
    """Finalized Simulacro / Supuesto Práctico report with INAP 0-50 and 0-10 scores."""

    session: ExamSessionDetail
    by_law: list[LawProgressBreakdown] = Field(default_factory=list)
    updated_mastery: list[ArticleMasteryRecord] = Field(default_factory=list)


class CreateWeakSpotReviewRequest(BaseModel):
    """Payload for `POST /api/v1/review/session`."""

    num_questions: int = Field(default=5, ge=1, le=20)
    difficulty: ExamDifficulty = "medio"
    block: str | None = Field(default=None, max_length=120)
    law_code: str | None = Field(default=None, max_length=64)
    penalty_per_wrong: float | None = Field(default=None, ge=0.0, le=1.0)


class WeakSpotReviewResponse(BaseModel):
    """Response from LangGraph `mode='review'` pairing diagnosis with targeted quiz session."""

    has_weak_spots: bool
    diagnosis: str
    targeted_articles: list[ArticleMasteryRecord] = Field(default_factory=list)
    session: ExamSessionDetail | None = None
    trace: list[TraceStep] = Field(default_factory=list)
