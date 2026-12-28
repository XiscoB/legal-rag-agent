"""PostgreSQL and in-memory repositories for exam sessions, questions, and article mastery."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from legal_rag_agent.exam.scoring import (
    INAP_PARTE1_WEIGHTS,
    compute_article_mastery,
    compute_exam_score,
    compute_weighted_readiness,
)
from legal_rag_agent.schemas import (
    ArticleMasteryRecord,
    BlockProgressBreakdown,
    ExamQuestionRecord,
    ExamSessionSummary,
    ExamSessionType,
    LawProgressBreakdown,
    OptionLetter,
    StudyProgressSummary,
)


def _article_key(question: ExamQuestionRecord) -> str:
    return (question.article_number or "").strip() or question.citation_label


class ExamStore(Protocol):
    """Protocol implemented by PostgreSQL and in-memory exam/progress stores."""

    def create_session(
        self,
        session: ExamSessionSummary,
        questions: Sequence[ExamQuestionRecord],
    ) -> tuple[ExamSessionSummary, list[ExamQuestionRecord]]: ...

    def get_session(
        self,
        session_id: UUID,
    ) -> tuple[ExamSessionSummary, list[ExamQuestionRecord]] | None: ...

    def list_sessions(
        self,
        *,
        limit: int = 20,
        session_type: ExamSessionType | None = None,
    ) -> list[ExamSessionSummary]: ...

    def record_single_answer(
        self,
        *,
        session_id: UUID,
        question_id: UUID,
        selected_option: OptionLetter | None,
        leave_blank: bool,
    ) -> tuple[ExamSessionSummary, ExamQuestionRecord, ArticleMasteryRecord]: ...

    def submit_session_answers(
        self,
        *,
        session_id: UUID,
        answers: Sequence[tuple[UUID, OptionLetter | None, bool]],
    ) -> tuple[ExamSessionSummary, list[ExamQuestionRecord], list[ArticleMasteryRecord]]: ...

    def list_weak_spots(
        self,
        *,
        block: str | None = None,
        law_code: str | None = None,
        limit: int = 15,
        max_accuracy_pct: float = 85.0,
    ) -> list[ArticleMasteryRecord]: ...

    def get_progress_summary(self) -> StudyProgressSummary: ...


class AlreadyAnsweredError(ValueError):
    """Raised when attempting to re-grade an already answered question or completed session."""


class InMemoryExamRepository:
    """In-memory exam and mastery store for fast offline unit & API contract tests."""

    def __init__(self) -> None:
        self._sessions: dict[UUID, ExamSessionSummary] = {}
        self._questions: dict[UUID, list[ExamQuestionRecord]] = {}
        self._mastery: dict[tuple[str, str], ArticleMasteryRecord] = {}
        self._order: list[UUID] = []

    def create_session(
        self,
        session: ExamSessionSummary,
        questions: Sequence[ExamQuestionRecord],
    ) -> tuple[ExamSessionSummary, list[ExamQuestionRecord]]:
        stored = session.model_copy(
            update={"started_at": session.started_at or datetime.now(UTC)},
            deep=True,
        )
        q_list = [q.model_copy(deep=True) for q in questions]
        self._sessions[stored.id] = stored
        self._questions[stored.id] = q_list
        self._order.append(stored.id)
        return stored.model_copy(deep=True), [q.model_copy(deep=True) for q in q_list]

    def get_session(
        self,
        session_id: UUID,
    ) -> tuple[ExamSessionSummary, list[ExamQuestionRecord]] | None:
        sess = self._sessions.get(session_id)
        if sess is None:
            return None
        return sess.model_copy(deep=True), [
            q.model_copy(deep=True) for q in self._questions[session_id]
        ]

    def list_sessions(
        self,
        *,
        limit: int = 20,
        session_type: ExamSessionType | None = None,
    ) -> list[ExamSessionSummary]:
        items = [self._sessions[sid] for sid in reversed(self._order)]
        if session_type is not None:
            items = [s for s in items if s.session_type == session_type]
        return [s.model_copy(deep=True) for s in items[:limit]]

    def record_single_answer(
        self,
        *,
        session_id: UUID,
        question_id: UUID,
        selected_option: OptionLetter | None,
        leave_blank: bool,
    ) -> tuple[ExamSessionSummary, ExamQuestionRecord, ArticleMasteryRecord]:
        sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Exam session {session_id} not found.")
        q_list = self._questions[session_id]
        target = next((q for q in q_list if q.id == question_id), None)
        if target is None:
            raise KeyError(f"Question {question_id} not found in session {session_id}.")
        if target.answered_at is not None:
            raise AlreadyAnsweredError("Esta pregunta ya fue respondida y corregida.")

        is_blank = leave_blank or selected_option is None
        is_correct = None if is_blank else (selected_option == target.correct_option)
        now = datetime.now(UTC)

        target.selected_option = None if is_blank else selected_option
        target.is_blank = is_blank
        target.is_correct = is_correct
        target.answered_at = now

        mastery = self._update_mastery_in_memory(target, is_blank=is_blank, is_correct=is_correct)
        updated_sess = self._recompute_session_in_memory(sess, q_list)
        return updated_sess.model_copy(deep=True), target.model_copy(deep=True), mastery

    def submit_session_answers(
        self,
        *,
        session_id: UUID,
        answers: Sequence[tuple[UUID, OptionLetter | None, bool]],
    ) -> tuple[ExamSessionSummary, list[ExamQuestionRecord], list[ArticleMasteryRecord]]:
        sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Exam session {session_id} not found.")
        if sess.status == "completed":
            raise AlreadyAnsweredError("Esta sesión de examen ya está finalizada.")

        q_list = self._questions[session_id]
        by_qid = {qid: (opt, blank) for qid, opt, blank in answers}
        updated_masteries: list[ArticleMasteryRecord] = []
        now = datetime.now(UTC)

        for q in q_list:
            if q.answered_at is not None:
                continue
            opt, blank = by_qid.get(q.id, (None, True))
            is_blank = blank or opt is None
            is_correct = None if is_blank else (opt == q.correct_option)
            q.selected_option = None if is_blank else opt
            q.is_blank = is_blank
            q.is_correct = is_correct
            q.answered_at = now
            updated_masteries.append(
                self._update_mastery_in_memory(q, is_blank=is_blank, is_correct=is_correct)
            )

        updated_sess = self._recompute_session_in_memory(sess, q_list, force_complete=True)
        return (
            updated_sess.model_copy(deep=True),
            [q.model_copy(deep=True) for q in q_list],
            updated_masteries,
        )

    def _update_mastery_in_memory(
        self,
        q: ExamQuestionRecord,
        *,
        is_blank: bool,
        is_correct: bool | None,
    ) -> ArticleMasteryRecord:
        key = (q.law_code, _article_key(q))
        cur = self._mastery.get(key)
        c_cnt = (cur.correct_count if cur else 0) + (1 if is_correct is True else 0)
        w_cnt = (cur.wrong_count if cur else 0) + (1 if is_correct is False else 0)
        b_cnt = (cur.blank_count if cur else 0) + (1 if is_blank else 0)
        acc, mastery = compute_article_mastery(
            correct_count=c_cnt,
            wrong_count=w_cnt,
            blank_count=b_cnt,
        )
        blocks = list(dict.fromkeys([*(cur.blocks if cur else []), *q.blocks]))
        rec = ArticleMasteryRecord(
            law_code=q.law_code,
            article_key=key[1],
            law_title=q.law_title,
            citation_label=q.citation_label,
            hierarchy_path=q.hierarchy_path,
            blocks=blocks,
            attempts=c_cnt + w_cnt + b_cnt,
            correct_count=c_cnt,
            wrong_count=w_cnt,
            blank_count=b_cnt,
            accuracy_pct=acc,
            mastery_score=mastery,
            last_was_correct=is_correct,
            last_answered_at=datetime.now(UTC),
        )
        self._mastery[key] = rec
        return rec.model_copy(deep=True)

    def _recompute_session_in_memory(
        self,
        sess: ExamSessionSummary,
        q_list: list[ExamQuestionRecord],
        *,
        force_complete: bool = False,
    ) -> ExamSessionSummary:
        correct = sum(1 for q in q_list if q.is_correct is True)
        wrong = sum(1 for q in q_list if q.is_correct is False)
        blank = sum(1 for q in q_list if q.is_blank)
        score = compute_exam_score(
            total_questions=sess.total_questions,
            correct_count=correct,
            wrong_count=wrong,
            blank_count=blank,
            penalty_per_wrong=sess.penalty_per_wrong,
        )
        all_done = force_complete or all(q.answered_at is not None for q in q_list)
        sess.answered_count = score.answered_count
        sess.correct_count = score.correct_count
        sess.wrong_count = score.wrong_count
        sess.blank_count = score.blank_count
        sess.raw_score = score.raw_score
        sess.score_over_10 = score.score_over_10
        sess.score_over_50 = score.score_over_50
        sess.passed_cutoff_25 = score.passed_cutoff_25
        if all_done:
            sess.status = "completed"
            sess.completed_at = sess.completed_at or datetime.now(UTC)
        return sess

    def list_weak_spots(
        self,
        *,
        block: str | None = None,
        law_code: str | None = None,
        limit: int = 15,
        max_accuracy_pct: float = 85.0,
    ) -> list[ArticleMasteryRecord]:
        items = list(self._mastery.values())
        if block:
            items = [m for m in items if block in m.blocks]
        if law_code:
            items = [m for m in items if m.law_code == law_code.upper()]
        items = [m for m in items if m.accuracy_pct <= max_accuracy_pct and m.attempts > 0]
        items.sort(key=lambda m: (m.mastery_score, -m.wrong_count, m.accuracy_pct))
        return [m.model_copy(deep=True) for m in items[:limit]]

    def get_progress_summary(self) -> StudyProgressSummary:
        sessions = list(self._sessions.values())
        completed = [s for s in sessions if s.status == "completed"]
        masteries = list(self._mastery.values())
        return _build_progress_summary(sessions, completed, masteries)


class ExamRepository:
    """PostgreSQL 16 repository for `exam_sessions`, `exam_questions`, and `article_mastery`."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        return psycopg.connect(self._database_url, row_factory=dict_row, autocommit=False)

    def create_session(
        self,
        session: ExamSessionSummary,
        questions: Sequence[ExamQuestionRecord],
    ) -> tuple[ExamSessionSummary, list[ExamQuestionRecord]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO exam_sessions (
                        id, session_type, status, exam_profile, block_weights_json, case_scenario,
                        block, law_code, topic, difficulty, penalty_per_wrong, total_questions,
                        review_summary
                    )
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING *;
                    """,
                    (
                        session.id,
                        session.session_type,
                        session.status,
                        session.exam_profile,
                        json.dumps(session.block_weights, ensure_ascii=False),
                        session.case_scenario,
                        session.block,
                        session.law_code,
                        session.topic,
                        session.difficulty,
                        session.penalty_per_wrong,
                        session.total_questions,
                        session.review_summary,
                    ),
                )
                sess_row = cur.fetchone()

                q_rows = []
                for q in questions:
                    cur.execute(
                        """
                        INSERT INTO exam_questions (
                            id, session_id, question_index, chunk_id, law_code, law_title,
                            article_number, citation_label, hierarchy_path, page_start, page_end,
                            blocks, difficulty, stem, options_json, correct_option, explanation,
                            option_explanations_json
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s::jsonb, %s, %s,
                            %s::jsonb
                        )
                        RETURNING *;
                        """,
                        (
                            q.id,
                            session.id,
                            q.question_index,
                            q.chunk_id,
                            q.law_code,
                            q.law_title,
                            q.article_number,
                            q.citation_label,
                            q.hierarchy_path,
                            q.page_start,
                            q.page_end,
                            list(q.blocks),
                            q.difficulty,
                            q.stem,
                            json.dumps(q.options, ensure_ascii=False),
                            q.correct_option,
                            q.explanation,
                            json.dumps(q.option_explanations, ensure_ascii=False),
                        ),
                    )
                    q_rows.append(cur.fetchone())
            conn.commit()
            assert sess_row is not None
            return self._row_to_session(sess_row), [
                self._row_to_question(r) for r in q_rows if r is not None
            ]

    def get_session(
        self,
        session_id: UUID,
    ) -> tuple[ExamSessionSummary, list[ExamQuestionRecord]] | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM exam_sessions WHERE id = %s;", (session_id,))
            sess_row = cur.fetchone()
            if sess_row is None:
                return None
            cur.execute(
                "SELECT * FROM exam_questions WHERE session_id = %s ORDER BY question_index ASC;",
                (session_id,),
            )
            q_rows = cur.fetchall()
            return self._row_to_session(sess_row), [self._row_to_question(r) for r in q_rows]

    def list_sessions(
        self,
        *,
        limit: int = 20,
        session_type: ExamSessionType | None = None,
    ) -> list[ExamSessionSummary]:
        with self._connect() as conn, conn.cursor() as cur:
            if session_type is not None:
                cur.execute(
                    """
                    SELECT * FROM exam_sessions
                    WHERE session_type = %s
                    ORDER BY started_at DESC
                    LIMIT %s;
                    """,
                    (session_type, limit),
                )
            else:
                cur.execute(
                    "SELECT * FROM exam_sessions ORDER BY started_at DESC LIMIT %s;",
                    (limit,),
                )
            return [self._row_to_session(r) for r in cur.fetchall()]

    def record_single_answer(
        self,
        *,
        session_id: UUID,
        question_id: UUID,
        selected_option: OptionLetter | None,
        leave_blank: bool,
    ) -> tuple[ExamSessionSummary, ExamQuestionRecord, ArticleMasteryRecord]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM exam_sessions WHERE id = %s FOR UPDATE;",
                    (session_id,),
                )
                sess_row = cur.fetchone()
                if sess_row is None:
                    raise KeyError(f"Exam session {session_id} not found.")

                cur.execute(
                    """
                    SELECT * FROM exam_questions
                    WHERE id = %s AND session_id = %s
                    FOR UPDATE;
                    """,
                    (question_id, session_id),
                )
                q_row = cur.fetchone()
                if q_row is None:
                    raise KeyError(f"Question {question_id} not found in session {session_id}.")
                if q_row["answered_at"] is not None:
                    raise AlreadyAnsweredError("Esta pregunta ya fue respondida y corregida.")

                is_blank = leave_blank or selected_option is None
                is_correct = (
                    None if is_blank else (selected_option == str(q_row["correct_option"]).strip())
                )
                now = datetime.now(UTC)

                cur.execute(
                    """
                    UPDATE exam_questions
                    SET selected_option = %s, is_blank = %s, is_correct = %s, answered_at = %s
                    WHERE id = %s
                    RETURNING *;
                    """,
                    (None if is_blank else selected_option, is_blank, is_correct, now, question_id),
                )
                updated_q_row = cur.fetchone()
                assert updated_q_row is not None
                updated_q = self._row_to_question(updated_q_row)

                mastery = self._upsert_mastery_tx(
                    cur,
                    updated_q,
                    is_blank=is_blank,
                    is_correct=is_correct,
                )
                updated_sess = self._recompute_session_tx(
                    cur,
                    session_id=session_id,
                    total_questions=int(sess_row["total_questions"]),
                    penalty=float(sess_row["penalty_per_wrong"]),
                    force_complete=False,
                )
            conn.commit()
            return updated_sess, updated_q, mastery

    def submit_session_answers(
        self,
        *,
        session_id: UUID,
        answers: Sequence[tuple[UUID, OptionLetter | None, bool]],
    ) -> tuple[ExamSessionSummary, list[ExamQuestionRecord], list[ArticleMasteryRecord]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM exam_sessions WHERE id = %s FOR UPDATE;",
                    (session_id,),
                )
                sess_row = cur.fetchone()
                if sess_row is None:
                    raise KeyError(f"Exam session {session_id} not found.")
                if sess_row["status"] == "completed":
                    raise AlreadyAnsweredError("Esta sesión de examen ya está finalizada.")

                cur.execute(
                    """
                    SELECT * FROM exam_questions
                    WHERE session_id = %s
                    ORDER BY question_index ASC
                    FOR UPDATE;
                    """,
                    (session_id,),
                )
                q_rows = cur.fetchall()
                by_qid = {qid: (opt, blank) for qid, opt, blank in answers}
                now = datetime.now(UTC)
                masteries: list[ArticleMasteryRecord] = []
                final_questions: list[ExamQuestionRecord] = []

                for row in q_rows:
                    if row["answered_at"] is not None:
                        final_questions.append(self._row_to_question(row))
                        continue
                    qid = row["id"]
                    opt, blank = by_qid.get(qid, (None, True))
                    is_blank = blank or opt is None
                    is_correct = (
                        None
                        if is_blank
                        else (opt == str(row["correct_option"]).strip())
                    )
                    cur.execute(
                        """
                        UPDATE exam_questions
                        SET selected_option = %s, is_blank = %s, is_correct = %s, answered_at = %s
                        WHERE id = %s
                        RETURNING *;
                        """,
                        (None if is_blank else opt, is_blank, is_correct, now, qid),
                    )
                    upd_row = cur.fetchone()
                    assert upd_row is not None
                    q_rec = self._row_to_question(upd_row)
                    final_questions.append(q_rec)
                    masteries.append(
                        self._upsert_mastery_tx(
                            cur,
                            q_rec,
                            is_blank=is_blank,
                            is_correct=is_correct,
                        )
                    )

                updated_sess = self._recompute_session_tx(
                    cur,
                    session_id=session_id,
                    total_questions=int(sess_row["total_questions"]),
                    penalty=float(sess_row["penalty_per_wrong"]),
                    force_complete=True,
                )
            conn.commit()
            return updated_sess, final_questions, masteries

    def _upsert_mastery_tx(
        self,
        cur: psycopg.Cursor[dict[str, Any]],
        q: ExamQuestionRecord,
        *,
        is_blank: bool,
        is_correct: bool | None,
    ) -> ArticleMasteryRecord:
        akey = _article_key(q)
        cur.execute(
            """
            SELECT * FROM article_mastery
            WHERE law_code = %s AND article_key = %s
            FOR UPDATE;
            """,
            (q.law_code, akey),
        )
        existing = cur.fetchone()
        c_cnt = (int(existing["correct_count"]) if existing else 0) + (
            1 if is_correct is True else 0
        )
        w_cnt = (int(existing["wrong_count"]) if existing else 0) + (
            1 if is_correct is False else 0
        )
        b_cnt = (int(existing["blank_count"]) if existing else 0) + (1 if is_blank else 0)
        attempts = c_cnt + w_cnt + b_cnt
        acc, mastery = compute_article_mastery(
            correct_count=c_cnt,
            wrong_count=w_cnt,
            blank_count=b_cnt,
        )
        merged_blocks = list(
            dict.fromkeys([*(list(existing["blocks"]) if existing else []), *q.blocks])
        )
        now = datetime.now(UTC)

        cur.execute(
            """
            INSERT INTO article_mastery (
                law_code, article_key, law_title, citation_label, hierarchy_path, blocks,
                attempts, correct_count, wrong_count, blank_count,
                accuracy_pct, mastery_score, last_was_correct, last_answered_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (law_code, article_key) DO UPDATE SET
                law_title = EXCLUDED.law_title,
                citation_label = EXCLUDED.citation_label,
                hierarchy_path = EXCLUDED.hierarchy_path,
                blocks = EXCLUDED.blocks,
                attempts = EXCLUDED.attempts,
                correct_count = EXCLUDED.correct_count,
                wrong_count = EXCLUDED.wrong_count,
                blank_count = EXCLUDED.blank_count,
                accuracy_pct = EXCLUDED.accuracy_pct,
                mastery_score = EXCLUDED.mastery_score,
                last_was_correct = EXCLUDED.last_was_correct,
                last_answered_at = EXCLUDED.last_answered_at
            RETURNING *;
            """,
            (
                q.law_code,
                akey,
                q.law_title,
                q.citation_label,
                q.hierarchy_path,
                merged_blocks,
                attempts,
                c_cnt,
                w_cnt,
                b_cnt,
                acc,
                mastery,
                is_correct,
                now,
            ),
        )
        row = cur.fetchone()
        assert row is not None
        return self._row_to_mastery(row)

    def _recompute_session_tx(
        self,
        cur: psycopg.Cursor[dict[str, Any]],
        *,
        session_id: UUID,
        total_questions: int,
        penalty: float,
        force_complete: bool,
    ) -> ExamSessionSummary:
        cur.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE answered_at IS NOT NULL) AS answered_cnt,
                COUNT(*) FILTER (WHERE is_correct IS TRUE) AS correct_cnt,
                COUNT(*) FILTER (WHERE is_correct IS FALSE) AS wrong_cnt,
                COUNT(*) FILTER (WHERE is_blank IS TRUE) AS blank_cnt
            FROM exam_questions
            WHERE session_id = %s;
            """,
            (session_id,),
        )
        agg = cur.fetchone() or {}
        score = compute_exam_score(
            total_questions=total_questions,
            correct_count=int(agg.get("correct_cnt") or 0),
            wrong_count=int(agg.get("wrong_cnt") or 0),
            blank_count=int(agg.get("blank_cnt") or 0),
            penalty_per_wrong=penalty,
        )
        is_complete = force_complete or (int(agg.get("answered_cnt") or 0) >= total_questions)
        status = "completed" if is_complete else "in_progress"
        completed_at = datetime.now(UTC) if is_complete else None

        cur.execute(
            """
            UPDATE exam_sessions
            SET status = %s,
                answered_count = %s,
                correct_count = %s,
                wrong_count = %s,
                blank_count = %s,
                raw_score = %s,
                score_over_10 = %s,
                score_over_50 = %s,
                passed_cutoff_25 = %s,
                completed_at = COALESCE(completed_at, %s)
            WHERE id = %s
            RETURNING *;
            """,
            (
                status,
                score.answered_count,
                score.correct_count,
                score.wrong_count,
                score.blank_count,
                score.raw_score,
                score.score_over_10,
                score.score_over_50,
                score.passed_cutoff_25,
                completed_at,
                session_id,
            ),
        )
        row = cur.fetchone()
        assert row is not None
        return self._row_to_session(row)

    def list_weak_spots(
        self,
        *,
        block: str | None = None,
        law_code: str | None = None,
        limit: int = 15,
        max_accuracy_pct: float = 85.0,
    ) -> list[ArticleMasteryRecord]:
        clauses = ["attempts > 0", "accuracy_pct <= %s"]
        params: list[Any] = [max_accuracy_pct]
        if block and block.strip():
            clauses.append("%s = ANY(blocks)")
            params.append(block.strip())
        if law_code and law_code.strip():
            clauses.append("law_code = %s")
            params.append(law_code.strip().upper())
        params.append(max(1, limit))

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT * FROM article_mastery
                WHERE {' AND '.join(clauses)}
                ORDER BY mastery_score ASC, wrong_count DESC, accuracy_pct ASC, last_answered_at ASC
                LIMIT %s;
                """,
                params,
            )
            return [self._row_to_mastery(r) for r in cur.fetchall()]

    def get_progress_summary(self) -> StudyProgressSummary:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM exam_sessions ORDER BY started_at DESC;")
            sessions = [self._row_to_session(r) for r in cur.fetchall()]
            cur.execute("SELECT * FROM article_mastery;")
            masteries = [self._row_to_mastery(r) for r in cur.fetchall()]
        completed = [s for s in sessions if s.status == "completed"]
        return _build_progress_summary(sessions, completed, masteries)

    @staticmethod
    def _row_to_session(row: dict[str, Any]) -> ExamSessionSummary:
        return ExamSessionSummary(
            id=row["id"],
            session_type=row["session_type"],
            status=row["status"],
            exam_profile=row.get("exam_profile") or "age_c1_parte1",
            block_weights=dict(row.get("block_weights_json") or {}),
            case_scenario=row.get("case_scenario"),
            block=row.get("block"),
            law_code=row.get("law_code"),
            topic=row.get("topic"),
            difficulty=row["difficulty"],
            penalty_per_wrong=float(row["penalty_per_wrong"]),
            total_questions=int(row["total_questions"]),
            answered_count=int(row["answered_count"]),
            correct_count=int(row["correct_count"]),
            wrong_count=int(row["wrong_count"]),
            blank_count=int(row["blank_count"]),
            raw_score=float(row["raw_score"]),
            score_over_10=float(row["score_over_10"]),
            score_over_50=float(row.get("score_over_50") or 0.0),
            passed_cutoff_25=bool(row.get("passed_cutoff_25") or False),
            review_summary=row.get("review_summary"),
            started_at=row.get("started_at"),
            completed_at=row.get("completed_at"),
        )

    @staticmethod
    def _row_to_question(row: dict[str, Any]) -> ExamQuestionRecord:
        sel = row.get("selected_option")
        return ExamQuestionRecord(
            id=row["id"],
            session_id=row["session_id"],
            question_index=int(row["question_index"]),
            chunk_id=int(row["chunk_id"]) if row.get("chunk_id") is not None else None,
            law_code=str(row["law_code"]),
            law_title=str(row["law_title"]),
            article_number=row.get("article_number"),
            citation_label=str(row["citation_label"]),
            hierarchy_path=str(row["hierarchy_path"]),
            page_start=int(row["page_start"]),
            page_end=int(row["page_end"]),
            blocks=list(row.get("blocks") or []),
            difficulty=row["difficulty"],
            stem=str(row["stem"]),
            options=dict(row["options_json"]),
            correct_option=str(row["correct_option"]).strip(),  # type: ignore[arg-type]
            explanation=str(row["explanation"]),
            option_explanations=dict(row["option_explanations_json"]),
            selected_option=str(sel).strip() if sel else None,  # type: ignore[arg-type]
            is_blank=bool(row.get("is_blank") or False),
            is_correct=row.get("is_correct"),
            answered_at=row.get("answered_at"),
        )

    @staticmethod
    def _row_to_mastery(row: dict[str, Any]) -> ArticleMasteryRecord:
        return ArticleMasteryRecord(
            law_code=str(row["law_code"]),
            article_key=str(row["article_key"]),
            law_title=str(row["law_title"]),
            citation_label=str(row["citation_label"]),
            hierarchy_path=str(row.get("hierarchy_path") or ""),
            blocks=list(row.get("blocks") or []),
            attempts=int(row["attempts"]),
            correct_count=int(row["correct_count"]),
            wrong_count=int(row["wrong_count"]),
            blank_count=int(row["blank_count"]),
            accuracy_pct=float(row["accuracy_pct"]),
            mastery_score=float(row["mastery_score"]),
            last_was_correct=row.get("last_was_correct"),
            last_answered_at=row.get("last_answered_at"),
        )


def _build_progress_summary(
    sessions: list[ExamSessionSummary],
    completed: list[ExamSessionSummary],
    masteries: list[ArticleMasteryRecord],
) -> StudyProgressSummary:
    total_correct = sum(m.correct_count for m in masteries)
    total_wrong = sum(m.wrong_count for m in masteries)
    total_blank = sum(m.blank_count for m in masteries)
    total_answered = total_correct + total_wrong + total_blank
    overall_acc = round((total_correct / total_answered) * 100.0, 1) if total_answered else 0.0

    avg_10 = (
        round(sum(s.score_over_10 for s in completed) / len(completed), 2) if completed else 0.0
    )
    avg_50 = (
        round(sum(s.score_over_50 for s in completed) / len(completed), 2) if completed else 0.0
    )

    # Aggregate by law
    law_acc: dict[str, list[Any]] = {}
    for m in masteries:
        entry = law_acc.setdefault(m.law_code, [m.law_title, 0, 0, 0])
        entry[1] += m.correct_count
        entry[2] += m.wrong_count
        entry[3] += m.blank_count

    by_law: list[LawProgressBreakdown] = []
    for code, (title, c, w, b) in sorted(law_acc.items()):
        att = c + w + b
        by_law.append(
            LawProgressBreakdown(
                law_code=code,
                law_title=title,
                attempts=att,
                correct_count=c,
                wrong_count=w,
                blank_count=b,
                accuracy_pct=round((c / att) * 100.0, 1) if att else 0.0,
            )
        )

    # Aggregate by AGE C1 block code (B1..B6)
    block_acc: dict[str, list[int]] = {}
    for m in masteries:
        short_blocks = [b for b in m.blocks if b in INAP_PARTE1_WEIGHTS]
        for blk in short_blocks:
            entry = block_acc.setdefault(blk, [0, 0, 0])
            entry[0] += m.correct_count
            entry[1] += m.wrong_count
            entry[2] += m.blank_count

    by_block: list[BlockProgressBreakdown] = []
    block_acc_map: dict[str, float] = {}
    for blk in sorted(block_acc.keys()):
        c, w, b = block_acc[blk]
        att = c + w + b
        acc = round((c / att) * 100.0, 1) if att else 0.0
        block_acc_map[blk] = acc
        by_block.append(
            BlockProgressBreakdown(
                block=blk,
                official_weight=round(INAP_PARTE1_WEIGHTS.get(blk, 0.0), 4),
                attempts=att,
                correct_count=c,
                wrong_count=w,
                blank_count=b,
                accuracy_pct=acc,
            )
        )

    weighted_readiness = compute_weighted_readiness(block_acc_map)
    weak_spots = sorted(
        [m for m in masteries if m.attempts > 0 and m.accuracy_pct <= 85.0],
        key=lambda m: (m.mastery_score, -m.wrong_count, m.accuracy_pct),
    )[:10]

    return StudyProgressSummary(
        total_sessions=len(sessions),
        completed_sessions=len(completed),
        total_answered=total_answered,
        total_correct=total_correct,
        total_wrong=total_wrong,
        total_blank=total_blank,
        overall_accuracy_pct=overall_acc,
        weighted_readiness_pct=weighted_readiness,
        average_score_over_10=avg_10,
        average_score_over_50=avg_50,
        by_law=by_law,
        by_block=by_block,
        weak_spots=weak_spots,
    )
