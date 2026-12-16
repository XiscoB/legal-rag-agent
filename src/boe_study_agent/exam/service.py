"""High-level service for Practice, Weighted Simulacro, Supuesto Práctico, and Weak-Spot Review."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from uuid import UUID, uuid4

from boe_study_agent.config import Settings
from boe_study_agent.db.exam_repository import ExamStore
from boe_study_agent.db.runs_repository import RunsStore
from boe_study_agent.graph.workflow import TutorAgentService
from boe_study_agent.schemas import (
    AgentRunRecord,
    ArticleMasteryRecord,
    ExamDifficulty,
    ExamProfile,
    ExamQuestionRecord,
    ExamQuestionView,
    ExamSessionDetail,
    ExamSessionSummary,
    ExamSessionType,
    LawProgressBreakdown,
    OptionLetter,
    StudyProgressSummary,
    TraceStep,
)


class NoEligibleSourcesError(ValueError):
    """Raised when no active legal chunks match the requested exam filters."""


class ExamStudyService:
    """Orchestrates LangGraph `exam`/`review` execution, grading, and mastery tracking."""

    def __init__(
        self,
        *,
        tutor_service: TutorAgentService,
        exam_store: ExamStore,
        runs_store: RunsStore,
        settings: Settings,
    ) -> None:
        self._tutor = tutor_service
        self._exam_store = exam_store
        self._runs_store = runs_store
        self._settings = settings

    def create_exam_session(
        self,
        *,
        session_type: ExamSessionType = "practice",
        num_questions: int = 5,
        difficulty: ExamDifficulty = "medio",
        exam_profile: ExamProfile | None = None,
        custom_weights: Mapping[str, float] | None = None,
        block: str | None = None,
        law_code: str | None = None,
        topic: str | None = None,
        penalty_per_wrong: float | None = None,
    ) -> ExamSessionDetail:
        """Run LangGraph `mode='exam'` to generate and persist a grounded exam session."""
        effective_profile: ExamProfile = exam_profile or (
            "age_c1_parte2" if session_type == "supuesto_practico" else "age_c1_parte1"
        )
        effective_penalty = (
            self._settings.exam_default_penalty
            if penalty_per_wrong is None
            else float(penalty_per_wrong)
        )
        run_id = uuid4()
        thread_id = f"exam-{run_id.hex[:12]}"
        exam_config = {
            "session_type": session_type,
            "num_questions": num_questions,
            "difficulty": difficulty,
            "exam_profile": effective_profile,
            "custom_weights": dict(custom_weights) if custom_weights else None,
            "block": block,
            "law_code": law_code,
            "topic": topic,
        }

        started = time.perf_counter()
        result_state = self._tutor.compiled_graph.invoke(
            {
                "run_id": str(run_id),
                "thread_id": thread_id,
                "mode": "exam",
                "user_query": f"Generar {session_type} ({num_questions} preguntas, {difficulty})",
                "standalone_query": topic or session_type,
                "filters": {"block": block, "law_code": law_code},
                "exam_config": exam_config,
                "effective_block_weights": {},
                "weak_spots": [],
                "review_diagnosis": None,
                "case_scenario": None,
                "exam_source_chunks": [],
                "exam_cursor": 0,
                "question_retry_count": 0,
                "question_correction_feedback": None,
                "current_question_draft": None,
                "verified_exam_questions": [],
                "trace_steps": [],
            },
            config={
                "configurable": {"thread_id": thread_id},
                "recursion_limit": max(45, num_questions * 6 + 15),
            },
        )
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        trace = [TraceStep(**t) for t in result_state.get("trace_steps", [])]
        verified_raw = list(result_state.get("verified_exam_questions", []))

        if not verified_raw:
            hint = (
                "No se encontraron artículos vigentes elegibles para crear el examen"
                + (f" (bloque={block})" if block else "")
                + (f" (ley={law_code})" if law_code else "")
                + ". Comprueba que la normativa correspondiente esté ingesta en PostgreSQL."
            )
            raise NoEligibleSourcesError(hint)

        session_id = uuid4()
        questions = [
            ExamQuestionRecord(
                id=uuid4(),
                session_id=session_id,
                question_index=idx,
                chunk_id=q.get("chunk_id"),
                law_code=q["law_code"],
                law_title=q["law_title"],
                article_number=q.get("article_number"),
                citation_label=q["citation_label"],
                hierarchy_path=q["hierarchy_path"],
                page_start=int(q.get("page_start") or 1),
                page_end=int(q.get("page_end") or 1),
                blocks=list(q.get("blocks") or []),
                difficulty=q.get("difficulty") or difficulty,
                stem=q["stem"],
                options=dict(q["options"]),
                correct_option=q["correct_option"],
                explanation=q["explanation"],
                option_explanations=dict(q["option_explanations"]),
            )
            for idx, q in enumerate(verified_raw)
        ]

        summary = ExamSessionSummary(
            id=session_id,
            session_type=session_type,
            status="in_progress",
            exam_profile="custom" if custom_weights else effective_profile,
            block_weights=dict(result_state.get("effective_block_weights") or {}),
            case_scenario=result_state.get("case_scenario"),
            block=block,
            law_code=law_code,
            topic=topic,
            difficulty=difficulty,
            penalty_per_wrong=effective_penalty,
            total_questions=len(questions),
        )
        stored_sess, stored_qs = self._exam_store.create_session(summary, questions)

        # Persist graph run trace locally in `agent_runs`
        self._runs_store.save_run(
            AgentRunRecord(
                run_id=run_id,
                thread_id=thread_id,
                mode="exam",
                user_query=f"{session_type}: {num_questions} preguntas ({difficulty})",
                standalone_query=topic or f"{session_type}/{effective_profile}",
                filters={"block": block, "law_code": law_code, "profile": effective_profile},
                answer=f"Sesión {session_id} creada con {len(stored_qs)} preguntas verificadas.",
                abstained=False,
                trace=trace,
                model_name=self._tutor.model_name,
                total_latency_ms=total_ms,
            )
        )

        return ExamSessionDetail(
            **stored_sess.model_dump(),
            questions=[ExamQuestionView.from_record(q, reveal_solution=False) for q in stored_qs],
            trace=trace,
        )

    def create_weak_spot_review(
        self,
        *,
        num_questions: int = 5,
        difficulty: ExamDifficulty = "medio",
        block: str | None = None,
        law_code: str | None = None,
        penalty_per_wrong: float | None = None,
    ) -> tuple[bool, str, list[ArticleMasteryRecord], ExamSessionDetail | None, list[TraceStep]]:
        """Run LangGraph `mode='review'` to diagnose weak articles and build a targeted quiz."""
        effective_penalty = (
            self._settings.exam_default_penalty
            if penalty_per_wrong is None
            else float(penalty_per_wrong)
        )
        run_id = uuid4()
        thread_id = f"review-{run_id.hex[:12]}"
        exam_config = {
            "session_type": "weak_review",
            "num_questions": num_questions,
            "difficulty": difficulty,
            "exam_profile": "uniform",
            "block": block,
            "law_code": law_code,
        }

        started = time.perf_counter()
        result_state = self._tutor.compiled_graph.invoke(
            {
                "run_id": str(run_id),
                "thread_id": thread_id,
                "mode": "review",
                "user_query": f"Repaso puntos débiles ({num_questions} preguntas)",
                "standalone_query": "weak_spot_review",
                "filters": {"block": block, "law_code": law_code},
                "exam_config": exam_config,
                "effective_block_weights": {},
                "weak_spots": [],
                "review_diagnosis": None,
                "case_scenario": None,
                "exam_source_chunks": [],
                "exam_cursor": 0,
                "question_retry_count": 0,
                "question_correction_feedback": None,
                "current_question_draft": None,
                "verified_exam_questions": [],
                "trace_steps": [],
            },
            config={
                "configurable": {"thread_id": thread_id},
                "recursion_limit": max(45, num_questions * 6 + 15),
            },
        )
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        trace = [TraceStep(**t) for t in result_state.get("trace_steps", [])]
        weak_records = [ArticleMasteryRecord(**w) for w in result_state.get("weak_spots", [])]
        diagnosis = str(result_state.get("review_diagnosis") or "")
        verified_raw = list(result_state.get("verified_exam_questions", []))

        self._runs_store.save_run(
            AgentRunRecord(
                run_id=run_id,
                thread_id=thread_id,
                mode="review",
                user_query=f"Repaso puntos débiles ({num_questions})",
                standalone_query="weak_spot_review",
                filters={"block": block, "law_code": law_code},
                answer=diagnosis,
                abstained=(len(verified_raw) == 0),
                trace=trace,
                model_name=self._tutor.model_name,
                total_latency_ms=total_ms,
            )
        )

        if not weak_records or not verified_raw:
            return False, diagnosis, weak_records, None, trace

        session_id = uuid4()
        questions = [
            ExamQuestionRecord(
                id=uuid4(),
                session_id=session_id,
                question_index=idx,
                chunk_id=q.get("chunk_id"),
                law_code=q["law_code"],
                law_title=q["law_title"],
                article_number=q.get("article_number"),
                citation_label=q["citation_label"],
                hierarchy_path=q["hierarchy_path"],
                page_start=int(q.get("page_start") or 1),
                page_end=int(q.get("page_end") or 1),
                blocks=list(q.get("blocks") or []),
                difficulty=q.get("difficulty") or difficulty,
                stem=q["stem"],
                options=dict(q["options"]),
                correct_option=q["correct_option"],
                explanation=q["explanation"],
                option_explanations=dict(q["option_explanations"]),
            )
            for idx, q in enumerate(verified_raw)
        ]

        summary = ExamSessionSummary(
            id=session_id,
            session_type="weak_review",
            status="in_progress",
            exam_profile="uniform",
            block=block,
            law_code=law_code,
            difficulty=difficulty,
            penalty_per_wrong=effective_penalty,
            total_questions=len(questions),
            review_summary=diagnosis,
        )
        stored_sess, stored_qs = self._exam_store.create_session(summary, questions)
        detail = ExamSessionDetail(
            **stored_sess.model_dump(),
            questions=[ExamQuestionView.from_record(q, reveal_solution=False) for q in stored_qs],
            trace=trace,
        )
        return True, diagnosis, weak_records, detail, trace

    def get_session(self, session_id: UUID) -> ExamSessionDetail | None:
        loaded = self._exam_store.get_session(session_id)
        if loaded is None:
            return None
        sess, questions = loaded
        reveal = sess.status == "completed"
        return ExamSessionDetail(
            **sess.model_dump(),
            questions=[ExamQuestionView.from_record(q, reveal_solution=reveal) for q in questions],
        )

    def list_sessions(
        self,
        *,
        limit: int = 20,
        session_type: ExamSessionType | None = None,
    ) -> list[ExamSessionSummary]:
        return self._exam_store.list_sessions(limit=limit, session_type=session_type)

    def answer_question(
        self,
        *,
        session_id: UUID,
        question_id: UUID,
        selected_option: OptionLetter | None,
        leave_blank: bool = False,
    ) -> tuple[ExamSessionSummary, ExamQuestionView, ArticleMasteryRecord]:
        sess, q_rec, mastery = self._exam_store.record_single_answer(
            session_id=session_id,
            question_id=question_id,
            selected_option=selected_option,
            leave_blank=leave_blank,
        )
        return sess, ExamQuestionView.from_record(q_rec, reveal_solution=True), mastery

    def submit_session(
        self,
        *,
        session_id: UUID,
        answers: Sequence[tuple[UUID, OptionLetter | None, bool]],
    ) -> tuple[ExamSessionDetail, list[LawProgressBreakdown], list[ArticleMasteryRecord]]:
        sess, q_recs, masteries = self._exam_store.submit_session_answers(
            session_id=session_id,
            answers=answers,
        )
        detail = ExamSessionDetail(
            **sess.model_dump(),
            questions=[ExamQuestionView.from_record(q, reveal_solution=True) for q in q_recs],
        )
        # Per-law breakdown for this session
        by_law_map: dict[str, list[object]] = {}
        for q in q_recs:
            entry = by_law_map.setdefault(q.law_code, [q.law_title, 0, 0, 0])
            if q.is_correct is True:
                entry[1] = int(entry[1]) + 1
            elif q.is_correct is False:
                entry[2] = int(entry[2]) + 1
            else:
                entry[3] = int(entry[3]) + 1

        by_law: list[LawProgressBreakdown] = []
        for code, (title, c, w, b) in sorted(by_law_map.items()):
            att = int(c) + int(w) + int(b)
            by_law.append(
                LawProgressBreakdown(
                    law_code=code,
                    law_title=str(title),
                    attempts=att,
                    correct_count=int(c),
                    wrong_count=int(w),
                    blank_count=int(b),
                    accuracy_pct=round((int(c) / att) * 100.0, 1) if att else 0.0,
                )
            )
        return detail, by_law, masteries

    def get_progress_summary(self) -> StudyProgressSummary:
        return self._exam_store.get_progress_summary()

    def list_weak_spots(
        self,
        *,
        block: str | None = None,
        law_code: str | None = None,
        limit: int = 15,
        max_accuracy_pct: float = 85.0,
    ) -> list[ArticleMasteryRecord]:
        return self._exam_store.list_weak_spots(
            block=block,
            law_code=law_code,
            limit=limit,
            max_accuracy_pct=max_accuracy_pct,
        )
