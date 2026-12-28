"""FastAPI v1 application exposing Legal Tutor, traces, corpus inspection, and async ingestion."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from legal_rag_agent.api.dependencies import AppContainer, build_default_container
from legal_rag_agent.api.schemas import (
    AnswerFeedbackResponse,
    AnswerQuestionRequest,
    CreateExamSessionRequest,
    CreateWeakSpotReviewRequest,
    ExamSessionSubmissionResponse,
    HealthResponse,
    IngestAcceptedResponse,
    IngestPathRequest,
    MermaidResponse,
    SubmitExamSessionRequest,
    TutorChatRequest,
    WeakSpotReviewResponse,
)
from legal_rag_agent.config import Settings
from legal_rag_agent.db.exam_repository import AlreadyAnsweredError
from legal_rag_agent.exam.service import NoEligibleSourcesError
from legal_rag_agent.ingestion.discovery import SUPPORTED_EXTENSIONS
from legal_rag_agent.schemas import (
    AgentRunRecord,
    ArticleMasteryRecord,
    CorpusStats,
    ExamSessionDetail,
    ExamSessionSummary,
    ExamSessionType,
    IngestionErrorItem,
    IngestionJobRecord,
    LegalDocumentRecord,
    SourceType,
    StudyProgressSummary,
)

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WEB_DIR = Path(__file__).resolve().parent.parent / "web"
_STATIC_DIR = _WEB_DIR / "static"


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "document.pdf"


def _resolve_whitelisted_path(settings: Settings, target: str, subpath: str | None) -> Path:
    roots: dict[str, Path] = {
        "boe_pdfs": settings.boe_pdf_dir,
        "user_docs": settings.user_docs_dir,
        "sample_docs": Path("sample_docs"),
    }
    root = roots[target].resolve()
    if not subpath or not subpath.strip():
        candidate = root
    else:
        rel = Path(subpath.strip())
        if rel.is_absolute() or ".." in rel.parts:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid subpath: path traversal or absolute paths are forbidden.",
            )
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Resolved path escapes the allowed corpus directory.",
            ) from exc

    if not candidate.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target path not found inside '{target}': {subpath or '.'}",
        )
    return candidate


def _run_background_ingestion(
    container: AppContainer,
    *,
    job_id: UUID,
    target_path: Path,
    source_type: SourceType | None,
    block: str | None,
    law_code: str | None = None,
) -> None:
    try:
        container.ingestion_service.ingest_path(
            target_path,
            source_type=source_type,
            block=block,
            law_code=law_code,
            job_id=job_id,
        )
    except Exception as exc:
        container.corpus_repo.update_ingestion_job(
            job_id=job_id,
            status="failed",
            failed_files=1,
            errors=[IngestionErrorItem(file=str(target_path), error=str(exc))],
            clear_current_file=True,
            finished=True,
        )


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create the FastAPI v1 application (accepts an injected `AppContainer` for offline tests)."""
    state_holder: dict[str, AppContainer] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        owns_container = container is None
        active = container or build_default_container()
        state_holder["container"] = active
        try:
            yield
        finally:
            if owns_container:
                active.close()

    app = FastAPI(
        title="legal-rag-agent API",
        version="0.2.0",
        description=(
            "Stateful LangGraph legal RAG and adaptive assessment backend, "
            "demonstrated on public Spanish statutory law (BOE)."
        ),
        lifespan=lifespan,
    )

    def get_container() -> AppContainer:
        if "container" not in state_holder:
            if container is not None:
                state_holder["container"] = container
            else:
                state_holder["container"] = build_default_container()
        return state_holder["container"]

    # ------------------------------------------------------------------
    # System & LangGraph Introspection
    # ------------------------------------------------------------------

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        ctx = get_container()
        db_ok = ctx.database_ok
        active_docs = 0
        active_chunks = 0
        try:
            stats = ctx.corpus_repo.get_corpus_stats(recent_jobs_limit=0)
            active_docs = stats.active_documents
            active_chunks = stats.active_chunks
        except Exception:
            db_ok = False
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            database_ok=db_ok,
            checkpointer=ctx.checkpointer_manager.backend,
            llm_provider=ctx.settings.llm_provider,
            llm_model=ctx.settings.llm_model,
            embedding_provider=ctx.settings.embedding_provider,
            embedding_model=ctx.settings.embedding_model,
            parser_backend=ctx.settings.pdf_parser_backend,
            langsmith_enabled=ctx.tutor_service.langsmith_enabled,
            active_documents=active_docs,
            active_chunks=active_chunks,
        )

    @app.get("/api/v1/graph/mermaid", response_model=MermaidResponse, tags=["graph"])
    def graph_mermaid() -> MermaidResponse:
        ctx = get_container()
        return MermaidResponse(mermaid=ctx.tutor_service.get_mermaid())

    # ------------------------------------------------------------------
    # Legal Tutor & Execution Traces
    # ------------------------------------------------------------------

    @app.post("/api/v1/tutor/chat", response_model=AgentRunRecord, tags=["tutor"])
    def tutor_chat(request: TutorChatRequest) -> AgentRunRecord:
        ctx = get_container()
        try:
            return ctx.tutor_service.ask(
                request.message,
                thread_id=request.thread_id,
                block=request.block,
                law_code=request.law_code,
                source_type=request.source_type,
                include_historical=request.include_historical,
                top_k=request.top_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get(
        "/api/v1/threads/{thread_id}/history",
        response_model=list[AgentRunRecord],
        tags=["tutor"],
    )
    def thread_history(
        thread_id: str,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[AgentRunRecord]:
        ctx = get_container()
        return ctx.tutor_service.get_thread_history(thread_id, limit=limit)

    @app.get("/api/v1/runs/{run_id}", response_model=AgentRunRecord, tags=["traces"])
    def get_run(run_id: UUID) -> AgentRunRecord:
        ctx = get_container()
        record = ctx.tutor_service.get_run(run_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run '{run_id}' not found.",
            )
        return record

    # ------------------------------------------------------------------
    # Corpus Management & Async Ingestion
    # ------------------------------------------------------------------

    @app.get("/api/v1/corpus/stats", response_model=CorpusStats, tags=["corpus"])
    def corpus_stats() -> CorpusStats:
        ctx = get_container()
        return ctx.corpus_repo.get_corpus_stats()

    @app.get(
        "/api/v1/corpus/documents",
        response_model=list[LegalDocumentRecord],
        tags=["corpus"],
    )
    def corpus_documents(
        block: str | None = None,
        source_type: SourceType | None = None,
        include_historical: bool = False,
    ) -> list[LegalDocumentRecord]:
        ctx = get_container()
        return ctx.corpus_repo.list_documents(
            include_historical=include_historical,
            source_type=source_type,
            block=block,
        )

    @app.post(
        "/api/v1/corpus/ingest/upload",
        response_model=IngestAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["corpus"],
    )
    async def ingest_upload(
        background_tasks: BackgroundTasks,
        file: Annotated[UploadFile, File(...)],
        source_type: Annotated[SourceType, Form()] = "boe_official",
        block: Annotated[str | None, Form()] = None,
        law_code: Annotated[str | None, Form()] = None,
    ) -> IngestAcceptedResponse:
        ctx = get_container()
        raw_name = file.filename or ""
        suffix = Path(raw_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Unsupported file extension '{suffix}'. "
                    f"Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
                ),
            )

        data = await file.read()
        if not data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )
        if len(data) > _MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded file exceeds {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
            )

        upload_dir = ctx.settings.uploads_dir
        upload_dir.mkdir(parents=True, exist_ok=True)
        job_id = uuid4()
        safe_name = _sanitize_filename(raw_name)
        saved_path = upload_dir / f"{job_id.hex[:12]}_{safe_name}"
        saved_path.write_bytes(data)

        ctx.corpus_repo.create_ingestion_job(
            job_id=job_id,
            target_path=str(saved_path),
            source_type=source_type,
            parser_backend=ctx.settings.pdf_parser_backend,
            total_files=1,
            status="pending",
        )
        background_tasks.add_task(
            _run_background_ingestion,
            ctx,
            job_id=job_id,
            target_path=saved_path,
            source_type=source_type,
            block=block,
            law_code=law_code,
        )
        return IngestAcceptedResponse(
            job_id=job_id,
            status="pending",
            target_path=safe_name,
        )

    @app.post(
        "/api/v1/corpus/ingest/path",
        response_model=IngestAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["corpus"],
    )
    def ingest_local_path(
        request: IngestPathRequest,
        background_tasks: BackgroundTasks,
    ) -> IngestAcceptedResponse:
        ctx = get_container()
        resolved = _resolve_whitelisted_path(ctx.settings, request.target, request.subpath)
        job_id = uuid4()
        ctx.corpus_repo.create_ingestion_job(
            job_id=job_id,
            target_path=str(resolved),
            source_type=request.source_type or "auto",
            parser_backend=ctx.settings.pdf_parser_backend,
            total_files=0,
            status="pending",
        )
        background_tasks.add_task(
            _run_background_ingestion,
            ctx,
            job_id=job_id,
            target_path=resolved,
            source_type=request.source_type,
            block=request.block,
        )
        return IngestAcceptedResponse(
            job_id=job_id,
            status="pending",
            target_path=str(resolved),
        )

    @app.get("/api/v1/corpus/jobs", response_model=list[IngestionJobRecord], tags=["corpus"])
    def list_jobs(limit: Annotated[int, Query(ge=1, le=100)] = 20) -> list[IngestionJobRecord]:
        ctx = get_container()
        return ctx.corpus_repo.list_recent_jobs(limit=limit)

    @app.get("/api/v1/corpus/jobs/{job_id}", response_model=IngestionJobRecord, tags=["corpus"])
    def get_job(job_id: UUID) -> IngestionJobRecord:
        ctx = get_container()
        try:
            return ctx.corpus_repo.get_ingestion_job(job_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Ingestion job '{job_id}' not found.",
            ) from exc

    # ------------------------------------------------------------------
    # Exam Simulator, Supuesto Práctico & Weak-Spot Study Progress
    # ------------------------------------------------------------------

    def _require_exam_service(ctx: AppContainer) -> object:
        if ctx.exam_service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Exam study service is not configured.",
            )
        return ctx.exam_service

    @app.post(
        "/api/v1/exam/sessions",
        response_model=ExamSessionDetail,
        status_code=status.HTTP_201_CREATED,
        tags=["exam"],
    )
    def create_exam_session(request: CreateExamSessionRequest) -> ExamSessionDetail:
        ctx = get_container()
        svc = _require_exam_service(ctx)
        try:
            return svc.create_exam_session(  # type: ignore[attr-defined]
                session_type=request.session_type,
                num_questions=request.num_questions,
                difficulty=request.difficulty,
                exam_profile=request.exam_profile,
                custom_weights=request.custom_weights,
                block=request.block,
                law_code=request.law_code,
                topic=request.topic,
                penalty_per_wrong=request.penalty_per_wrong,
            )
        except NoEligibleSourcesError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get(
        "/api/v1/exam/sessions",
        response_model=list[ExamSessionSummary],
        tags=["exam"],
    )
    def list_exam_sessions(
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        session_type: ExamSessionType | None = None,
    ) -> list[ExamSessionSummary]:
        ctx = get_container()
        svc = _require_exam_service(ctx)
        return svc.list_sessions(limit=limit, session_type=session_type)  # type: ignore[attr-defined]

    @app.get(
        "/api/v1/exam/sessions/{session_id}",
        response_model=ExamSessionDetail,
        tags=["exam"],
    )
    def get_exam_session(session_id: UUID) -> ExamSessionDetail:
        ctx = get_container()
        svc = _require_exam_service(ctx)
        detail = svc.get_session(session_id)  # type: ignore[attr-defined]
        if detail is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Exam session '{session_id}' not found.",
            )
        return detail

    @app.post(
        "/api/v1/exam/sessions/{session_id}/answer",
        response_model=AnswerFeedbackResponse,
        tags=["exam"],
    )
    def answer_exam_question(
        session_id: UUID,
        request: AnswerQuestionRequest,
    ) -> AnswerFeedbackResponse:
        ctx = get_container()
        svc = _require_exam_service(ctx)
        try:
            sess, q_view, mastery = svc.answer_question(  # type: ignore[attr-defined]
                session_id=session_id,
                question_id=request.question_id,
                selected_option=request.selected_option,
                leave_blank=request.leave_blank,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except AlreadyAnsweredError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        return AnswerFeedbackResponse(session=sess, question=q_view, article_mastery=mastery)

    @app.post(
        "/api/v1/exam/sessions/{session_id}/submit",
        response_model=ExamSessionSubmissionResponse,
        tags=["exam"],
    )
    def submit_exam_session(
        session_id: UUID,
        request: SubmitExamSessionRequest,
    ) -> ExamSessionSubmissionResponse:
        ctx = get_container()
        svc = _require_exam_service(ctx)
        try:
            detail, by_law, masteries = svc.submit_session(  # type: ignore[attr-defined]
                session_id=session_id,
                answers=[
                    (a.question_id, a.selected_option, a.leave_blank) for a in request.answers
                ],
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except AlreadyAnsweredError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        return ExamSessionSubmissionResponse(
            session=detail,
            by_law=by_law,
            updated_mastery=masteries,
        )

    @app.get(
        "/api/v1/progress/summary",
        response_model=StudyProgressSummary,
        tags=["progress"],
    )
    def progress_summary() -> StudyProgressSummary:
        ctx = get_container()
        svc = _require_exam_service(ctx)
        return svc.get_progress_summary()  # type: ignore[attr-defined]

    @app.get(
        "/api/v1/progress/weak-spots",
        response_model=list[ArticleMasteryRecord],
        tags=["progress"],
    )
    def progress_weak_spots(
        block: str | None = None,
        law_code: str | None = None,
        limit: Annotated[int, Query(ge=1, le=50)] = 15,
        max_accuracy_pct: Annotated[float, Query(ge=0.0, le=100.0)] = 85.0,
    ) -> list[ArticleMasteryRecord]:
        ctx = get_container()
        svc = _require_exam_service(ctx)
        return svc.list_weak_spots(  # type: ignore[attr-defined]
            block=block,
            law_code=law_code,
            limit=limit,
            max_accuracy_pct=max_accuracy_pct,
        )

    @app.post(
        "/api/v1/review/session",
        response_model=WeakSpotReviewResponse,
        tags=["progress"],
    )
    def create_review_session(request: CreateWeakSpotReviewRequest) -> WeakSpotReviewResponse:
        ctx = get_container()
        svc = _require_exam_service(ctx)
        has_weak, diagnosis, targeted, detail, trace = svc.create_weak_spot_review(  # type: ignore[attr-defined]
            num_questions=request.num_questions,
            difficulty=request.difficulty,
            block=request.block,
            law_code=request.law_code,
            penalty_per_wrong=request.penalty_per_wrong,
        )
        return WeakSpotReviewResponse(
            has_weak_spots=has_weak,
            diagnosis=diagnosis,
            targeted_articles=targeted,
            session=detail,
            trace=trace,
        )

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        return FileResponse(_WEB_DIR / "index.html", media_type="text/html; charset=utf-8")

    return app


app = create_app()
