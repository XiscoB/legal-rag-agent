"""Live PostgreSQL 16 (port 5435, boe_study_test) integration tests for Spec 003."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import psycopg
import pytest

from boe_study_agent.config import Settings
from boe_study_agent.db.exam_repository import ExamRepository
from boe_study_agent.db.repository import LegalCorpusRepository
from boe_study_agent.db.runs_repository import AgentRunsRepository
from boe_study_agent.db.schema import drop_schema, ensure_schema
from boe_study_agent.exam.service import ExamStudyService
from boe_study_agent.graph.checkpointer import CheckpointerManager
from boe_study_agent.graph.workflow import TutorAgentService
from boe_study_agent.ingestion.parsers.pymupdf_parser import PyMuPDFParser
from boe_study_agent.ingestion.service import IngestionService
from boe_study_agent.models.base import MockEmbeddingClient, parse_json_defensive
from boe_study_agent.retrieval.hybrid import HybridRetriever

pytestmark = pytest.mark.integration


def _skip_if_pg_down(database_url: str) -> None:
    try:
        with psycopg.connect(database_url, connect_timeout=3) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL 16 not reachable at {database_url}: {exc}")


class _IntegrationExamLLM:
    provider_name = "mock"
    model_name = "integration-exam-llm"

    def generate_text(self, messages: Sequence[dict[str, str]], *, json_mode: bool = False) -> str:
        user_txt = messages[-1]["content"]
        if '"case_scenario"' in user_txt:
            return json.dumps(
                {
                    "case_scenario": (
                        "En la Subdirección General de Gestión de un Ministerio, D. Carlos Pérez "
                        "presenta un recurso administrativo y se tramita un convenio público."
                    )
                }
            )
        m = re.search(r"source_chunk_id=(\d+)", user_txt)
        cid = int(m.group(1)) if m else 1
        return json.dumps(
            {
                "stem": f"Pregunta de integración AGE C1 sobre el fragmento {cid}?",
                "options": {
                    "A": "Alternativa correcta BOE",
                    "B": "Distractor 1",
                    "C": "Distractor 2",
                    "D": "Distractor 3",
                },
                "correct_option": "A",
                "explanation": f"Justificación literal basada en el fragmento {cid}.",
                "option_explanations": {
                    "A": "Correcta conforme al artículo vigente.",
                    "B": "Incorrecta según la ley.",
                    "C": "Incorrecta por plazo.",
                    "D": "Incorrecta por órgano.",
                },
                "source_chunk_id": cid,
            }
        )

    def generate_json(self, messages: Sequence[dict[str, str]]) -> dict[str, object]:
        return parse_json_defensive(self.generate_text(messages, json_mode=True))


def test_postgres_supuesto_practico_mastery_and_weak_spot_review_e2e(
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
    exam_repo = ExamRepository(test_settings.database_url)
    embedder = MockEmbeddingClient(dimensions=test_settings.embedding_dimensions)

    ing = IngestionService(
        repository=corpus_repo,
        parser=PyMuPDFParser(),
        embedding_client=embedder,
        settings=test_settings,
    )
    assert ing.ingest_path(sample_docs_dir).status == "completed"

    retriever = HybridRetriever(
        database_url=test_settings.database_url,
        embedding_client=embedder,
    )
    cp = CheckpointerManager.create_postgres(test_settings.database_url)
    try:
        tutor = TutorAgentService(
            retriever=retriever,
            chat_client=_IntegrationExamLLM(),
            runs_store=runs_repo,
            settings=test_settings,
            checkpointer=cp.saver,
            corpus_source=corpus_repo,
            exam_store=exam_repo,
        )
        svc = ExamStudyService(
            tutor_service=tutor,
            exam_store=exam_repo,
            runs_store=runs_repo,
            settings=test_settings,
        )

        # 1. Create Supuesto Práctico (must pick ONLY B3 from sample_docs, NEVER B1 CE 1978!)
        case_sess = svc.create_exam_session(
            session_type="supuesto_practico",
            num_questions=3,
            difficulty="medio",
            penalty_per_wrong=1 / 3,
        )
        assert case_sess.case_scenario and "Carlos Pérez" in case_sess.case_scenario
        assert len(case_sess.questions) == 3
        assert all("B1" not in q.blocks for q in case_sess.questions)

        # 2. Submit: Q0 correct, Q1 wrong, Q2 blank -> raw = 1 - 1/3 = 0.6667 -> 2.22/10, 11.11/50
        submitted, by_law, masteries = svc.submit_session(
            session_id=case_sess.id,
            answers=[
                (case_sess.questions[0].id, "A", False),
                (case_sess.questions[1].id, "C", False),
                (case_sess.questions[2].id, None, True),
            ],
        )
        assert submitted.status == "completed"
        assert submitted.correct_count == 1
        assert submitted.wrong_count == 1
        assert submitted.blank_count == 1
        assert submitted.raw_score == 0.6667
        assert submitted.score_over_50 == 11.11
        assert submitted.passed_cutoff_25 is False
        assert len(by_law) >= 1
        assert len(masteries) == 3

        # 3. Verify weak-spot ranking puts the wrongly answered article #1
        wrong_q = case_sess.questions[1]
        weak = svc.list_weak_spots(limit=5)
        assert weak
        assert weak[0].law_code == wrong_q.law_code
        assert weak[0].article_key == (wrong_q.article_number or wrong_q.citation_label)
        assert weak[0].wrong_count == 1

        # 4. Targeted weak-spot review generates questions strictly on those weak active articles
        has_weak, diagnosis, targeted, rev_sess, _ = svc.create_weak_spot_review(num_questions=2)
        assert has_weak is True
        assert rev_sess is not None
        assert len(rev_sess.questions) == 2
        assert targeted[0].law_code == wrong_q.law_code
        assert "artículos más flojos" in diagnosis.lower()

        # 5. Progress summary aggregates everything cleanly
        summary = svc.get_progress_summary()
        assert summary.completed_sessions == 1
        assert summary.total_answered == 3
        assert summary.by_block[0].block == "B3"
    finally:
        cp.close()
