"""Offline unit tests for the stateful LangGraph Legal Tutor graph."""

from __future__ import annotations

import json
from collections.abc import Sequence

from legal_rag_agent.config import Settings
from legal_rag_agent.db.runs_repository import InMemoryRunsRepository
from legal_rag_agent.graph.checkpointer import CheckpointerManager
from legal_rag_agent.graph.workflow import TutorAgentService
from legal_rag_agent.models.base import ModelClientError, parse_json_defensive
from legal_rag_agent.schemas import RetrievalResult, SourceType


class _ScriptedChatClient:
    """Deterministic chat client returning scripted JSON responses per call."""

    def __init__(self, responses: list[dict[str, object]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "scripted-mock"

    def generate_text(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
    ) -> str:
        self.calls.append([dict(m) for m in messages])
        payload = self._responses.pop(0) if self._responses else {}
        return json.dumps(payload, ensure_ascii=False)

    def generate_json(self, messages: Sequence[dict[str, str]]) -> dict[str, object]:
        return parse_json_defensive(self.generate_text(messages, json_mode=True))


class _StaticRetriever:
    """Offline retriever recording received queries and returning configured hits."""

    def __init__(self, results: list[RetrievalResult]) -> None:
        self._results = results
        self.queries: list[str] = []
        self.exclude_alcance_calls: list[bool] = []
        self.law_code_calls: list[str | None] = []

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        block: str | None = None,
        law_code: str | None = None,
        source_type: SourceType | None = None,
        include_historical: bool = False,
        exclude_alcance: bool = False,
        rrf_k: int | None = None,
    ) -> list[RetrievalResult]:
        self.queries.append(query)
        self.exclude_alcance_calls.append(exclude_alcance)
        self.law_code_calls.append(law_code)
        if source_type == "syllabus_scope":
            return []
        return list(self._results[: (top_k or 8)])


def _art122_hit() -> RetrievalResult:
    return RetrievalResult(
        chunk_id=122,
        document_id=10,
        law_code="BOE-A-2015-10565",
        law_title="Ley 39/2015, del Procedimiento Administrativo Común",
        unit_type="articulo",
        article_number="122",
        citation_label="Ley 39/2015, art. 122",
        hierarchy_path="TÍTULO V > CAPÍTULO II > Sección 2.ª > Artículo 122",
        source_type="boe_official",
        blocks=["B3"],
        page_start=60,
        page_end=61,
        content=(
            "Artículo 122. Plazos. 1. El plazo para la interposición del recurso de alzada "
            "será de un mes, si el acto fuera expreso. 2. El plazo máximo para dictar y "
            "notificar la resolución será de tres meses."
        ),
        vector_score=0.73,
        lexical_score=0.11,
        rrf_score=0.0328,
        vigente=True,
    )


def _offline_settings() -> Settings:
    return Settings(
        LLM_PROVIDER="mock",
        EMBEDDING_PROVIDER="mock",
        RAG_MIN_EVIDENCE_SCORE=0.015,
        RAG_MIN_VECTOR_SCORE=0.45,
    )


def test_grounded_multi_turn_tutor_and_mermaid_export() -> None:
    retriever = _StaticRetriever([_art122_hit()])
    chat = _ScriptedChatClient(
        [
            # Turn 1 (no rewrite LLM call because thread has no prior turns)
            {
                "answer": "Según el art. 122.1 de la Ley 39/2015, el plazo es de un mes.",
                "cited_chunk_ids": [122],
                "study_tip": "Alzada expreso = 1 mes; resolver = 3 meses.",
                "abstain": False,
                "abstention_reason": None,
            },
            # Turn 2 rewrite call
            {"standalone_query": "plazo máximo para dictar y notificar resolución recurso alzada"},
            # Turn 2 tutor answer call
            {
                "answer": "Según el art. 122.2 de la Ley 39/2015, el plazo es de tres meses.",
                "cited_chunk_ids": [122],
                "study_tip": None,
                "abstain": False,
                "abstention_reason": None,
            },
        ]
    )
    runs_store = InMemoryRunsRepository()
    cp = CheckpointerManager.create_memory()
    tutor = TutorAgentService(
        retriever=retriever,
        chat_client=chat,
        runs_store=runs_store,
        settings=_offline_settings(),
        checkpointer=cp.saver,
    )

    mermaid = tutor.get_mermaid()
    assert "route_mode" in mermaid
    assert "verify_citations" in mermaid

    run1 = tutor.ask("¿Plazo recurso de alzada contra acto expreso?", thread_id="t-1", block="B3")
    assert run1.abstained is False
    assert retriever.exclude_alcance_calls[0] is True
    assert run1.retry_count == 0
    assert len(run1.citations) == 1
    assert run1.citations[0].citation_label == "Ley 39/2015, art. 122"
    assert [s.node for s in run1.trace] == [
        "route_mode",
        "rewrite_query",
        "retrieve_legal_context",
        "resolve_legal_references",
        "assess_evidence",
        "generate_tutor_answer",
        "verify_citations",
        "finalize_turn",
    ]

    run2 = tutor.ask("¿Y cuánto tardan en resolverlo?", thread_id="t-1", block="B3")
    assert run2.abstained is False
    assert "recurso alzada" in run2.standalone_query.lower()
    assert retriever.queries[-1] == run2.standalone_query

    history = tutor.get_thread_history("t-1")
    assert len(history) == 2
    assert history[0].run_id == run1.run_id
    assert history[1].run_id == run2.run_id


def test_cyclical_retry_self_corrects_fabricated_citation_then_succeeds() -> None:
    retriever = _StaticRetriever([_art122_hit()])
    chat = _ScriptedChatClient(
        [
            # Attempt 1 hallucinates chunk_id 9999
            {
                "answer": "El plazo es un mes.",
                "cited_chunk_ids": [9999],
                "study_tip": None,
                "abstain": False,
                "abstention_reason": None,
            },
            # Attempt 2 self-corrects to chunk_id 122
            {
                "answer": "Según el art. 122.1 de la Ley 39/2015, el plazo es de un mes.",
                "cited_chunk_ids": [122],
                "study_tip": None,
                "abstain": False,
                "abstention_reason": None,
            },
        ]
    )
    tutor = TutorAgentService(
        retriever=retriever,
        chat_client=chat,
        runs_store=InMemoryRunsRepository(),
        settings=_offline_settings(),
        checkpointer=CheckpointerManager.create_memory().saver,
    )

    run = tutor.ask("¿Plazo recurso alzada?")
    assert run.abstained is False
    assert run.retry_count == 1
    assert [c.chunk_id for c in run.citations] == [122]
    assert [s.node for s in run.trace].count("generate_tutor_answer") == 2
    assert [s.node for s in run.trace].count("verify_citations") == 2


def test_fail_closed_abstention_when_citations_remain_invalid_after_retry() -> None:
    retriever = _StaticRetriever([_art122_hit()])
    chat = _ScriptedChatClient(
        [
            {"answer": "Inventado 1", "cited_chunk_ids": [888], "abstain": False},
            {"answer": "Inventado 2", "cited_chunk_ids": [999], "abstain": False},
        ]
    )
    tutor = TutorAgentService(
        retriever=retriever,
        chat_client=chat,
        runs_store=InMemoryRunsRepository(),
        settings=_offline_settings(),
        checkpointer=CheckpointerManager.create_memory().saver,
    )

    run = tutor.ask("¿Plazo recurso alzada?")
    assert run.abstained is True
    assert run.citations == []
    assert "abstain" in [s.node for s in run.trace]


def test_empty_corpus_abstains_without_calling_llm() -> None:
    retriever = _StaticRetriever([])
    chat = _ScriptedChatClient([])
    tutor = TutorAgentService(
        retriever=retriever,
        chat_client=chat,
        runs_store=InMemoryRunsRepository(),
        settings=_offline_settings(),
        checkpointer=CheckpointerManager.create_memory().saver,
    )

    run = tutor.ask("¿Qué dice la Constitución?")
    assert run.abstained is True
    assert run.citations == []
    assert len(chat.calls) == 0
    assert [s.node for s in run.trace] == [
        "route_mode",
        "rewrite_query",
        "retrieve_legal_context",
        "resolve_legal_references",
        "assess_evidence",
        "abstain",
        "finalize_turn",
    ]


def test_model_transport_error_fails_fast_without_citation_retry_loop() -> None:
    class _TimeoutChatClient(_ScriptedChatClient):
        def generate_text(
            self,
            messages: Sequence[dict[str, str]],
            *,
            json_mode: bool = False,
        ) -> str:
            self.calls.append([dict(m) for m in messages])
            raise ModelClientError("Ollama chat request timed out after 120s")

    retriever = _StaticRetriever([_art122_hit()])
    chat = _TimeoutChatClient([])
    tutor = TutorAgentService(
        retriever=retriever,
        chat_client=chat,
        runs_store=InMemoryRunsRepository(),
        settings=_offline_settings(),
        checkpointer=CheckpointerManager.create_memory().saver,
    )

    run = tutor.ask("¿Plazo recurso de alzada?")
    assert run.abstained is True
    assert run.retry_count == 0
    assert len(chat.calls) == 1
    assert [s.node for s in run.trace].count("generate_tutor_answer") == 1


def test_primary_law_sql_prefilter_applied_from_active_catalog() -> None:
    class _CatalogSource:
        def list_active_law_catalog(self) -> list[dict[str, str]]:
            return [
                {
                    "law_code": "BOE-A-2017-12902",
                    "law_title": "Ley 9/2017, de Contratos del Sector Público",
                    "source_type": "boe_official",
                },
                {
                    "law_code": "BOE-A-2015-10565",
                    "law_title": "Ley 39/2015, del Procedimiento Administrativo Común",
                    "source_type": "boe_official",
                },
            ]

        def get_available_block_codes(self) -> list[str]:
            return ["B3"]

        def sample_active_exam_chunks(self, **_kwargs: object) -> list[dict[str, object]]:
            return []

        def get_active_chunks_for_articles(self, _targets: object) -> list[dict[str, object]]:
            return []

        def get_scope_notes_for_block(self, _block: str, limit: int = 2) -> list[dict[str, object]]:
            return []

    da12 = RetrievalResult(
        chunk_id=4721,
        document_id=20,
        law_code="BOE-A-2017-12902",
        law_title="Ley 9/2017, de Contratos del Sector Público",
        unit_type="disposicion",
        article_number="DA duodécima",
        citation_label="Ley 9/2017, Disposición adicional duodécima",
        hierarchy_path="Disposición adicional duodécima",
        source_type="boe_official",
        blocks=["B3"],
        page_start=265,
        page_end=265,
        content=(
            "Disposición adicional duodécima. Cómputo de plazos. Los plazos establecidos por "
            "días en esta Ley se entenderán referidos a días naturales."
        ),
        vector_score=0.673,
        lexical_score=0.853,
        rrf_score=0.0289,
        vigente=True,
    )
    retriever = _StaticRetriever([da12])
    chat = _ScriptedChatClient(
        [
            {
                "answer": (
                    "No, según la Disposición adicional duodécima de la Ley 9/2017 (LCSP), "
                    "los plazos por días se entienden referidos a días naturales."
                ),
                "cited_chunk_ids": [4721],
                "study_tip": None,
                "abstain": False,
                "abstention_reason": None,
            }
        ]
    )
    tutor = TutorAgentService(
        retriever=retriever,
        chat_client=chat,
        runs_store=InMemoryRunsRepository(),
        settings=_offline_settings(),
        checkpointer=CheckpointerManager.create_memory().saver,
        corpus_source=_CatalogSource(),  # type: ignore[arg-type]
    )

    run = tutor.ask(
        "Según la LCSP, cuando un plazo se señala por días sin especificar si son hábiles "
        "o naturales, ¿se entienden como días hábiles igual que en la Ley 39/2015?"
    )
    assert retriever.law_code_calls == ["BOE-A-2017-12902"]
    assert run.abstained is False
    assert [c.citation_label for c in run.citations] == [
        "Ley 9/2017, Disposición adicional duodécima"
    ]


def test_direct_article_lookup_prepends_short_article_like_ce_art_5() -> None:
    ce_art5_dict = {
        "chunk_id": 779,
        "document_id": 1,
        "law_code": "BOE-A-1978-31229",
        "law_title": "Constitución Española",
        "unit_type": "articulo",
        "article_number": "5",
        "citation_label": "CE 1978, art. 5",
        "hierarchy_path": "TÍTULO PRELIMINAR > Artículo 5",
        "source_type": "boe_official",
        "blocks": ["B1"],
        "page_start": 10,
        "page_end": 10,
        "content": "Artículo 5. La capital del Estado es la villa de Madrid.",
        "vigente": True,
    }
    ce_art1_hit = RetrievalResult(
        chunk_id=775,
        document_id=1,
        law_code="BOE-A-1978-31229",
        law_title="Constitución Española",
        unit_type="articulo",
        article_number="1",
        citation_label="CE 1978, art. 1",
        hierarchy_path="TÍTULO PRELIMINAR > Artículo 1",
        source_type="boe_official",
        blocks=["B1"],
        page_start=9,
        page_end=9,
        content="Artículo 1. España se constituye en un Estado social y democrático de Derecho.",
        vector_score=0.58,
        lexical_score=0.4,
        rrf_score=0.025,
        vigente=True,
    )

    class _CECatalogSource:
        def list_active_law_catalog(self) -> list[dict[str, str]]:
            return [
                {
                    "law_code": "BOE-A-1978-31229",
                    "law_title": "Constitución Española",
                    "source_type": "boe_official",
                }
            ]

        def get_active_chunks_for_reference(
            self,
            law_code: str,
            article_number: str,
            *,
            section_hint: str | None = None,
        ) -> dict[str, object] | None:
            if law_code == "BOE-A-1978-31229" and article_number == "5":
                return dict(ce_art5_dict)
            return None

        def get_available_block_codes(self) -> list[str]:
            return ["B1"]

        def sample_active_exam_chunks(self, **_kwargs: object) -> list[dict[str, object]]:
            return []

        def get_active_chunks_for_articles(self, _targets: object) -> list[dict[str, object]]:
            return [dict(ce_art5_dict)]

        def get_scope_notes_for_block(self, _block: str, limit: int = 2) -> list[dict[str, object]]:
            return []

    # Retriever only returned art. 1 (art. 5 lost in RRF due to ultra-short length)
    retriever = _StaticRetriever([ce_art1_hit])
    chat = _ScriptedChatClient(
        [
            {
                "answer": (
                    "El artículo 5 de la Constitución Española establece que "
                    "«La capital del Estado es la villa de Madrid»."
                ),
                "cited_chunk_ids": [779],
                "study_tip": None,
                "abstain": False,
                "abstention_reason": None,
            }
        ]
    )
    tutor = TutorAgentService(
        retriever=retriever,
        chat_client=chat,
        runs_store=InMemoryRunsRepository(),
        settings=_offline_settings(),
        checkpointer=CheckpointerManager.create_memory().saver,
        corpus_source=_CECatalogSource(),  # type: ignore[arg-type]
    )

    run = tutor.ask("cual es el artículo 5 de la constitución?")
    assert run.abstained is False
    assert run.retrieved_chunks[0].chunk_id == 779
    assert [c.citation_label for c in run.citations] == ["CE 1978, art. 5"]
    assert "Madrid" in run.answer
