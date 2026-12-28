"""Offline LangGraph tests for Exam Simulator, Supuesto Práctico, and Weak-Spot Review."""

from __future__ import annotations

import json
from collections.abc import Sequence

from legal_rag_agent.config import Settings
from legal_rag_agent.db.exam_repository import InMemoryExamRepository
from legal_rag_agent.db.runs_repository import InMemoryRunsRepository
from legal_rag_agent.exam.service import ExamStudyService
from legal_rag_agent.graph.checkpointer import CheckpointerManager
from legal_rag_agent.graph.workflow import TutorAgentService
from legal_rag_agent.models.base import parse_json_defensive
from legal_rag_agent.schemas import RetrievalResult


class _StubCorpusSource:
    def __init__(self, chunks: list[dict[str, object]]) -> None:
        self._chunks = chunks

    def get_available_block_codes(self) -> list[str]:
        codes: set[str] = set()
        for ch in self._chunks:
            for b in ch.get("blocks", []):  # type: ignore[union-attr]
                if isinstance(b, str) and b.startswith("B"):
                    codes.add(b)
        return sorted(codes)

    def sample_active_exam_chunks(
        self,
        *,
        limit: int = 5,
        block: str | None = None,
        law_code: str | None = None,
        exclude_chunk_ids: Sequence[int] = (),
        include_alcance: bool = False,
    ) -> list[dict[str, object]]:
        out = []
        for ch in self._chunks:
            if int(ch["chunk_id"]) in exclude_chunk_ids:  # type: ignore[arg-type]
                continue
            if block and block not in ch.get("blocks", []):  # type: ignore[operator]
                continue
            if law_code and ch["law_code"] != law_code:
                continue
            out.append(dict(ch))
        return out[:limit]

    def get_active_chunks_for_articles(
        self,
        targets: Sequence[tuple[str, str]],
    ) -> list[dict[str, object]]:
        res = []
        for law, akey in targets:
            for ch in self._chunks:
                if ch["law_code"] == law and ch.get("article_number") == akey:
                    res.append(dict(ch))
                    break
        return res

    def get_scope_notes_for_block(self, block: str, limit: int = 2) -> list[dict[str, object]]:
        return []


class _NullRetriever:
    def search(self, query: str, **kwargs: object) -> list[RetrievalResult]:
        return []


class _ScriptedExamLLM:
    provider_name = "mock"
    model_name = "mock-exam-llm"

    def __init__(self, responses: list[dict[str, object]]) -> None:
        self._responses = list(responses)

    def generate_text(self, messages: Sequence[dict[str, str]], *, json_mode: bool = False) -> str:
        payload = self._responses.pop(0) if self._responses else {}
        return json.dumps(payload, ensure_ascii=False)

    def generate_json(self, messages: Sequence[dict[str, str]]) -> dict[str, object]:
        return parse_json_defensive(self.generate_text(messages, json_mode=True))


def _chunk(cid: int, law: str, art: str, blk: str) -> dict[str, object]:
    return {
        "chunk_id": cid,
        "document_id": cid,
        "law_code": law,
        "law_title": f"Norma {law}",
        "unit_type": "articulo",
        "article_number": art,
        "citation_label": f"{law}, art. {art}",
        "hierarchy_path": f"TÍTULO I > Artículo {art}",
        "source_type": "boe_official",
        "blocks": [blk],
        "page_start": 10,
        "page_end": 10,
        "content": f"Artículo {art}. Regla oficial verificable del BOE.",
        "vigente": True,
    }


def _valid_q(cid: int, stem: str) -> dict[str, object]:
    return {
        "stem": stem,
        "options": {"A": "Opción A", "B": "Opción B", "C": "Opción C", "D": "Opción D"},
        "correct_option": "B",
        "explanation": f"Justificación según artículo fuente {cid}.",
        "option_explanations": {
            "A": "Incorrecta según el artículo.",
            "B": "Correcta exactamente según el BOE.",
            "C": "Incorrecta por plazo erróneo.",
            "D": "Incorrecta por órgano no competente.",
        },
        "source_chunk_id": cid,
    }


def test_supuesto_practico_generates_scenario_excludes_b1_b6_and_self_corrects() -> None:
    chunks = [
        _chunk(10, "BOE-A-1978-31229", "1", "B1"),
        _chunk(20, "BOE-A-2015-10565", "122", "B3"),
        _chunk(30, "BOE-A-2015-11719", "89", "B4"),
        _chunk(40, "EU-REG-2024-1689", "5", "B6"),
    ]
    llm = _ScriptedExamLLM(
        [
            # 1. Case scenario JSON
            {
                "case_scenario": (
                    "Dña. Ana Ruiz, funcionaria C1 en la Subdirección General de Recursos, "
                    "tramita un recurso de alzada y solicita excedencia por cuidado familiar."
                )
            },
            # 2. First question attempt 1 FAILS validation (wrong source_chunk_id)
            {**_valid_q(20, "Pregunta sobre el recurso de Dña. Ana"), "source_chunk_id": 999},
            # 3. First question retry SUCCEEDS
            _valid_q(20, "En el supuesto de Dña. Ana, ¿cuál es el plazo del recurso de alzada?"),
            # 4. Second question SUCCEEDS
            _valid_q(30, "Respecto a la excedencia de Dña. Ana, ¿qué reserva de puesto tiene?"),
        ]
    )
    settings = Settings(LLM_PROVIDER="mock", EMBEDDING_PROVIDER="mock")
    runs_store = InMemoryRunsRepository()
    exam_store = InMemoryExamRepository()
    cp = CheckpointerManager.create_memory()

    tutor = TutorAgentService(
        retriever=_NullRetriever(),
        chat_client=llm,
        runs_store=runs_store,
        settings=settings,
        checkpointer=cp.saver,
        corpus_source=_StubCorpusSource(chunks),
        exam_store=exam_store,
    )
    svc = ExamStudyService(
        tutor_service=tutor,
        exam_store=exam_store,
        runs_store=runs_store,
        settings=settings,
    )

    mermaid = tutor.get_mermaid()
    assert "generate_case_scenario" in mermaid
    assert "analyze_weak_spots" in mermaid
    assert "verify_exam_question" in mermaid

    detail = svc.create_exam_session(
        session_type="supuesto_practico",
        num_questions=2,
        difficulty="dificil",
    )
    assert detail.session_type == "supuesto_practico"
    assert detail.case_scenario is not None and "Ana Ruiz" in detail.case_scenario
    assert len(detail.questions) == 2
    # Must NOT pick B1 or B6 chunks in Supuesto Práctico!
    assert all("B1" not in q.blocks and "B6" not in q.blocks for q in detail.questions)
    # Answer keys MUST be hidden prior to submission!
    assert all(q.correct_option is None and q.explanation is None for q in detail.questions)
    assert any(s.node == "generate_case_scenario" for s in detail.trace)
    assert any(s.node == "verify_exam_question" and s.status == "retry" for s in detail.trace)


def test_weak_spot_review_handles_empty_history_and_targets_weak_articles() -> None:
    chunks = [_chunk(20, "BOE-A-2015-10565", "122", "B3")]
    llm = _ScriptedExamLLM(
        [
            _valid_q(20, "¿Cuál es el plazo del recurso de alzada en Ley 39/2015?"),
            _valid_q(20, "Refuerzo: ¿cuál es el plazo para resolver el recurso de alzada?"),
        ]
    )
    settings = Settings(LLM_PROVIDER="mock", EMBEDDING_PROVIDER="mock")
    runs_store = InMemoryRunsRepository()
    exam_store = InMemoryExamRepository()
    tutor = TutorAgentService(
        retriever=_NullRetriever(),
        chat_client=llm,
        runs_store=runs_store,
        settings=settings,
        checkpointer=CheckpointerManager.create_memory().saver,
        corpus_source=_StubCorpusSource(chunks),
        exam_store=exam_store,
    )
    svc = ExamStudyService(
        tutor_service=tutor,
        exam_store=exam_store,
        runs_store=runs_store,
        settings=settings,
    )

    # Empty history -> graceful no weak spots response
    has_weak0, diag0, _, sess0, _ = svc.create_weak_spot_review(num_questions=3)
    assert has_weak0 is False
    assert sess0 is None
    assert "no tienes puntos débiles" in diag0.lower()

    # Fail question 1 in Practice -> creates weak spot on BOE-A-2015-10565 art. 122
    practice = svc.create_exam_session(session_type="practice", num_questions=1, block="B3")
    svc.answer_question(
        session_id=practice.id,
        question_id=practice.questions[0].id,
        selected_option="A",  # wrong (correct is B)
    )

    # Now weak-spot review targets art. 122 specifically
    has_weak1, diag1, targeted, rev_sess, _ = svc.create_weak_spot_review(num_questions=3)
    assert has_weak1 is True
    assert rev_sess is not None and len(rev_sess.questions) == 1
    assert targeted[0].law_code == "BOE-A-2015-10565"
    assert targeted[0].article_key == "122"
    assert "art. 122" in diag1
