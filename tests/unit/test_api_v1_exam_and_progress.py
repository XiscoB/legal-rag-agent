"""Offline FastAPI v1 contract tests for Exam Simulator, Supuesto Práctico, and Progress API."""

from __future__ import annotations

import json
from collections.abc import Sequence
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
from legal_rag_agent.models.base import MockEmbeddingClient, parse_json_defensive
from legal_rag_agent.schemas import CorpusStats, RetrievalResult


class _MiniCorpusRepo:
    def __init__(self) -> None:
        self._chunks = [
            {
                "chunk_id": 101,
                "document_id": 1,
                "law_code": "BOE-A-2015-10565",
                "law_title": "Ley 39/2015 LPACAP",
                "unit_type": "articulo",
                "article_number": "122",
                "citation_label": "Ley 39/2015, art. 122",
                "hierarchy_path": "TÍTULO V > Artículo 122",
                "source_type": "boe_official",
                "blocks": ["B3"],
                "page_start": 60,
                "page_end": 61,
                "content": "Artículo 122. Plazo recurso de alzada: 1 mes expreso.",
                "vigente": True,
            },
            {
                "chunk_id": 102,
                "document_id": 2,
                "law_code": "BOE-A-2015-10566",
                "law_title": "Ley 40/2015 LRJSP",
                "unit_type": "articulo",
                "article_number": "49",
                "citation_label": "Ley 40/2015, art. 49",
                "hierarchy_path": "TÍTULO PRELIMINAR > Artículo 49",
                "source_type": "boe_official",
                "blocks": ["B3"],
                "page_start": 35,
                "page_end": 35,
                "content": "Artículo 49. Duración convenios: máximo 4 años + 4 prórroga.",
                "vigente": True,
            },
        ]

    def get_corpus_stats(self, recent_jobs_limit: int = 5) -> CorpusStats:
        return CorpusStats(active_documents=2, active_chunks=2, total_chunks=2)

    def get_available_block_codes(self) -> list[str]:
        return ["B3"]

    def sample_active_exam_chunks(
        self,
        *,
        limit: int = 5,
        block: str | None = None,
        law_code: str | None = None,
        exclude_chunk_ids: Sequence[int] = (),
        include_alcance: bool = False,
    ) -> list[dict[str, object]]:
        res = [
            dict(c)
            for c in self._chunks
            if int(c["chunk_id"]) not in exclude_chunk_ids  # type: ignore[arg-type]
            and (not block or block in c["blocks"])  # type: ignore[operator]
            and (not law_code or c["law_code"] == law_code)
        ]
        return res[:limit]

    def get_active_chunks_for_articles(
        self,
        targets: Sequence[tuple[str, str]],
    ) -> list[dict[str, object]]:
        out = []
        for law, akey in targets:
            for c in self._chunks:
                if c["law_code"] == law and c["article_number"] == akey:
                    out.append(dict(c))
        return out

    def get_scope_notes_for_block(self, block: str, limit: int = 2) -> list[dict[str, object]]:
        return []


class _AutoExamChat:
    provider_name = "mock"
    model_name = "auto-exam-mock"

    def generate_text(self, messages: Sequence[dict[str, str]], *, json_mode: bool = False) -> str:
        import re

        user_txt = messages[-1]["content"]
        if '"case_scenario"' in user_txt:
            return json.dumps({"case_scenario": "Expediente ministerial de prueba AGE C1."})
        m = re.search(r"source_chunk_id=(\d+)", user_txt)
        cid = int(m.group(1)) if m else 101
        return json.dumps(
            {
                "stem": f"Pregunta oficial AGE C1 verificada sobre fragmento {cid}?",
                "options": {
                    "A": "Respuesta A",
                    "B": "Respuesta B",
                    "C": "Respuesta C",
                    "D": "Respuesta D",
                },
                "correct_option": "A",
                "explanation": f"Explicación jurídica exacta del fragmento {cid}.",
                "option_explanations": {
                    "A": "Correcta según el BOE.",
                    "B": "Incorrecta según el BOE.",
                    "C": "Incorrecta por plazo.",
                    "D": "Incorrecta por órgano.",
                },
                "source_chunk_id": cid,
            }
        )

    def generate_json(self, messages: Sequence[dict[str, str]]) -> dict[str, object]:
        return parse_json_defensive(self.generate_text(messages, json_mode=True))


class _EmptyRetriever:
    def search(self, query: str, **kwargs: object) -> list[RetrievalResult]:
        return []


def _client(tmp_path: Path) -> TestClient:
    settings = Settings(
        LLM_PROVIDER="mock",
        EMBEDDING_PROVIDER="mock",
        EMBEDDING_DIMENSIONS=32,
        UPLOADS_DIR=tmp_path / "uploads",
    )
    corpus_repo = _MiniCorpusRepo()
    runs_store = InMemoryRunsRepository()
    exam_store = InMemoryExamRepository()
    cp = CheckpointerManager.create_memory()
    tutor = TutorAgentService(
        retriever=_EmptyRetriever(),
        chat_client=_AutoExamChat(),
        runs_store=runs_store,
        settings=settings,
        checkpointer=cp.saver,
        corpus_source=corpus_repo,
        exam_store=exam_store,
    )
    exam_svc = ExamStudyService(
        tutor_service=tutor,
        exam_store=exam_store,
        runs_store=runs_store,
        settings=settings,
    )
    ing_svc = IngestionService(
        repository=corpus_repo,  # type: ignore[arg-type]
        parser=PyMuPDFParser(),
        embedding_client=MockEmbeddingClient(dimensions=32),
        settings=settings,
    )
    container = AppContainer(
        settings=settings,
        corpus_repo=corpus_repo,
        runs_store=runs_store,
        checkpointer_manager=cp,
        ingestion_service=ing_svc,
        tutor_service=tutor,
        exam_store=exam_store,
        exam_service=exam_svc,
    )
    return TestClient(create_app(container=container))


def test_practice_answer_409_guard_and_simulacro_submit_and_review(tmp_path: Path) -> None:
    client = _client(tmp_path)

    # 1. Create Practice session -> solutions hidden!
    p_resp = client.post(
        "/api/v1/exam/sessions",
        json={"session_type": "practice", "num_questions": 2, "block": "B3"},
    )
    assert p_resp.status_code == 201
    p_data = p_resp.json()
    assert len(p_data["questions"]) == 2
    assert p_data["questions"][0]["correct_option"] is None
    q0_id = p_data["questions"][0]["id"]
    sess_id = p_data["id"]

    # 2. Answer Q0 wrongly ('B' vs 'A') -> reveals solution & distractor explanations
    ans_resp = client.post(
        f"/api/v1/exam/sessions/{sess_id}/answer",
        json={"question_id": q0_id, "selected_option": "B"},
    )
    assert ans_resp.status_code == 200
    ans_data = ans_resp.json()
    assert ans_data["question"]["is_correct"] is False
    assert ans_data["question"]["correct_option"] == "A"
    assert len(ans_data["question"]["option_explanations"]) == 4

    # 3. Answering Q0 a second time -> 409 Conflict
    dup_resp = client.post(
        f"/api/v1/exam/sessions/{sess_id}/answer",
        json={"question_id": q0_id, "selected_option": "A"},
    )
    assert dup_resp.status_code == 409

    # 4. Create Simulacro & batch-submit (1 correct, 1 blank -> 5.0/10, 25.0/50 -> passed cutoff!)
    s_resp = client.post(
        "/api/v1/exam/sessions",
        json={
            "session_type": "simulacro",
            "exam_profile": "age_c1_parte1",
            "num_questions": 2,
            "penalty_per_wrong": 0.3333,
        },
    )
    assert s_resp.status_code == 201
    sim = s_resp.json()
    sub_resp = client.post(
        f"/api/v1/exam/sessions/{sim['id']}/submit",
        json={
            "answers": [
                {"question_id": sim["questions"][0]["id"], "selected_option": "A"},
                {"question_id": sim["questions"][1]["id"], "leave_blank": True},
            ]
        },
    )
    assert sub_resp.status_code == 200
    sub_data = sub_resp.json()
    assert sub_data["session"]["status"] == "completed"
    assert sub_data["session"]["score_over_10"] == 5.0
    assert sub_data["session"]["score_over_50"] == 25.0
    assert sub_data["session"]["passed_cutoff_25"] is True
    assert sub_data["session"]["questions"][0]["correct_option"] == "A"

    # 5. Progress summary & Weak-Spot Review
    prog = client.get("/api/v1/progress/summary").json()
    assert prog["total_answered"] == 3
    assert prog["weighted_readiness_pct"] > 0.0

    rev = client.post("/api/v1/review/session", json={"num_questions": 2}).json()
    assert rev["has_weak_spots"] is True
    assert rev["session"] is not None
    assert len(rev["targeted_articles"]) >= 1
