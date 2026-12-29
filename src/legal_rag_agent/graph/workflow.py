"""Compiled unified LangGraph StateGraph (Tutor + Exam/Supuesto Práctico + Weak-Spot Review)."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any, Protocol
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from legal_rag_agent.config import Settings
from legal_rag_agent.db.exam_repository import ExamStore
from legal_rag_agent.db.runs_repository import RunsStore
from legal_rag_agent.exam.scoring import (
    PARTE2_ELIGIBLE_BLOCKS,
    allocate_block_quotas,
    resolve_profile_weights,
)
from legal_rag_agent.exam.validator import validate_generated_question
from legal_rag_agent.graph.grounding import (
    assess_evidence_quality,
    build_abstention_message,
    build_cross_reference_hints,
    detect_primary_law_mention,
    extract_explicit_article_requests,
    extract_legal_cross_references,
    extract_missing_part_one_articles,
    grade_and_filter_chunks,
    resolve_law_code_in_catalog,
    sanitize_study_tip,
    verify_and_enrich_citations,
)
from legal_rag_agent.graph.prompts import (
    build_case_scenario_messages,
    build_exam_question_messages,
    build_rewrite_messages,
    build_tutor_messages,
)
from legal_rag_agent.graph.state import StudyAgentState
from legal_rag_agent.models.base import ChatModelClient, ModelClientError
from legal_rag_agent.schemas import (
    AgentRunRecord,
    ExamProfile,
    RetrievalResult,
    SourceType,
    TraceStep,
    VerifiedCitation,
)

_MAX_CITATION_RETRIES = 1
_MAX_QUESTION_RETRIES = 1


class RetrieverProtocol(Protocol):
    """Minimal hybrid retriever interface consumed by the LangGraph retrieval node."""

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
    ) -> list[RetrievalResult]: ...


class CorpusSourceProtocol(Protocol):
    """Subset of `LegalCorpusRepository` used by Exam & Review graph nodes."""

    def get_available_block_codes(self) -> list[str]: ...

    def sample_active_exam_chunks(
        self,
        *,
        limit: int = 5,
        block: str | None = None,
        law_code: str | None = None,
        exclude_chunk_ids: Sequence[int] = (),
        include_alcance: bool = False,
    ) -> list[dict[str, Any]]: ...

    def get_active_chunks_for_articles(
        self,
        targets: Sequence[tuple[str, str]],
    ) -> list[dict[str, Any]]: ...

    def get_scope_notes_for_block(self, block: str, limit: int = 2) -> list[dict[str, Any]]: ...


def configure_optional_langsmith(settings: Settings) -> bool:
    """Propagate optional server-side LangSmith env vars only when explicitly enabled."""
    if settings.langchain_tracing_v2 and settings.langchain_api_key.strip():
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key.strip()
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
        return True
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return False


def _append_trace(
    state: StudyAgentState,
    *,
    node: str,
    started: float,
    status: str = "ok",
    summary: str = "",
    metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    step = TraceStep(
        node=node,
        latency_ms=latency_ms,
        status=status,  # type: ignore[arg-type]
        summary=summary,
        metadata=metadata or {},
    ).model_dump()
    return [*state.get("trace_steps", []), step]


def build_study_agent_graph(
    *,
    retriever: RetrieverProtocol,
    chat_client: ChatModelClient,
    settings: Settings,
    checkpointer: Any,
    corpus_source: CorpusSourceProtocol | None = None,
    exam_store: ExamStore | None = None,
) -> Any:
    """Construct and compile the unified multi-mode LangGraph `StateGraph`."""

    # ------------------------------------------------------------------
    # Router Node
    # ------------------------------------------------------------------

    def route_mode(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        mode = state.get("mode", "tutor")
        return {
            "mode": mode,
            "trace_steps": _append_trace(
                state,
                node="route_mode",
                started=started,
                summary=f"Routed request to mode='{mode}'",
                metadata={"mode": mode},
            ),
        }

    # ------------------------------------------------------------------
    # Legal Tutor Branch (Spec 002)
    # ------------------------------------------------------------------

    def rewrite_query(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        user_query = state.get("user_query", "").strip()
        history = list(state.get("messages", []))

        if not history:
            return {
                "standalone_query": user_query,
                "trace_steps": _append_trace(
                    state,
                    node="rewrite_query",
                    started=started,
                    summary="First turn in thread; kept original query without LLM rewrite.",
                    metadata={"rewritten": False},
                ),
            }

        try:
            messages = build_rewrite_messages(history, user_query)
            parsed = chat_client.generate_json(messages)
            rewritten = str(parsed.get("standalone_query", "")).strip() or user_query
            return {
                "standalone_query": rewritten,
                "trace_steps": _append_trace(
                    state,
                    node="rewrite_query",
                    started=started,
                    summary=f"Rewrote follow-up query using {len(history)} prior messages.",
                    metadata={"rewritten": rewritten != user_query, "standalone_query": rewritten},
                ),
            }
        except Exception as exc:
            return {
                "standalone_query": user_query,
                "trace_steps": _append_trace(
                    state,
                    node="rewrite_query",
                    started=started,
                    status="error",
                    summary=f"Rewrite fallback to original query ({exc}).",
                    metadata={"rewritten": False},
                ),
            }

    def _get_active_catalog() -> list[dict[str, str]] | None:
        if corpus_source is None:
            return None
        catalog_fn = getattr(corpus_source, "list_active_law_catalog", None)
        if callable(catalog_fn):
            return list(catalog_fn())
        return None

    def retrieve_legal_context(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        query = state.get("standalone_query") or state.get("user_query", "")
        filters = dict(state.get("filters") or {})

        top_k = int(filters.get("top_k") or settings.rag_top_k)
        block = filters.get("block")
        law_code = filters.get("law_code")
        source_type = filters.get("source_type")
        include_historical = bool(filters.get("include_historical", False))

        # Auto pre-filter SQL to the primary explicit statute when it exists in the active catalog
        # so secondary comparison laws (e.g. 'igual que en la Ley 39/2015') cannot crowd out top-K.
        auto_law_code: str | None = None
        active_catalog = _get_active_catalog()
        if not law_code and active_catalog is not None:
            primary_law = detect_primary_law_mention(query)
            if primary_law is not None:
                auto_law_code = resolve_law_code_in_catalog(primary_law, active_catalog)

        effective_law_code = law_code or auto_law_code
        results = retriever.search(
            query,
            top_k=top_k,
            block=block,
            law_code=effective_law_code,
            source_type=source_type,
            include_historical=include_historical,
            exclude_alcance=(source_type != "syllabus_scope"),
        )
        chunk_dicts = [r.model_dump() for r in results]

        # Direct Article Lookup: when the query explicitly requests an article number (e.g.
        # 'artículo 5 de la Constitución') of a recognized statute, fetch it directly by metadata
        # and prepend it at rank #1 so ultra-short articles never lose in RRF to longer articles.
        direct_labels: list[str] = []
        if effective_law_code and corpus_source is not None:
            requested_arts = extract_explicit_article_requests(query, max_articles=3)
            if requested_arts:
                ref_lookup = getattr(corpus_source, "get_active_chunks_for_reference", None)
                prepended: list[dict[str, Any]] = []
                prepended_ids: set[int] = set()
                by_id = {int(c["chunk_id"]): c for c in chunk_dicts}
                for art_num, sec_hint in requested_arts:
                    fetched: dict[str, Any] | None = None
                    if callable(ref_lookup):
                        fetched = ref_lookup(
                            effective_law_code,
                            art_num,
                            section_hint=sec_hint,
                        )
                    else:
                        rows = corpus_source.get_active_chunks_for_articles(
                            [(effective_law_code, art_num)]
                        )
                        fetched = rows[0] if rows else None

                    if fetched is None:
                        continue
                    cid = int(fetched["chunk_id"])
                    if cid in prepended_ids:
                        continue
                    prepended_ids.add(cid)
                    if cid in by_id:
                        prepended.append(by_id[cid])
                    else:
                        fetched = dict(fetched)
                        cur_lex = float(fetched.get("lexical_score", 0.0))
                        fetched["lexical_score"] = max(cur_lex, 1.0)
                        fetched["rrf_score"] = max(float(fetched.get("rrf_score", 0.0)), 0.0328)
                        fetched.setdefault("vector_score", 0.0)
                        prepended.append(fetched)
                    direct_labels.append(str(fetched.get("citation_label", f"art. {art_num}")))

                if prepended:
                    remainder = [c for c in chunk_dicts if int(c["chunk_id"]) not in prepended_ids]
                    chunk_dicts = [*prepended, *remainder][: max(top_k, len(prepended))]

        scope_dicts: list[dict[str, Any]] = []
        if block and source_type != "syllabus_scope":
            scope_hits = retriever.search(
                query,
                top_k=2,
                block=block,
                source_type="syllabus_scope",
                include_historical=False,
            )
            scope_dicts = [s.model_dump() for s in scope_hits]

        return {
            "retrieved_chunks": chunk_dicts,
            "scope_notes": scope_dicts,
            "trace_steps": _append_trace(
                state,
                node="retrieve_legal_context",
                started=started,
                summary=(
                    f"Retrieved {len(chunk_dicts)} legal chunks"
                    + (f" (law_code={auto_law_code})" if auto_law_code else "")
                    + (f" [direct: {', '.join(direct_labels)}]" if direct_labels else "")
                    + (f" and {len(scope_dicts)} scope hints." if scope_dicts else ".")
                ),
                metadata={
                    "query": query,
                    "chunk_count": len(chunk_dicts),
                    "scope_count": len(scope_dicts),
                    "filters": filters,
                    "auto_law_code": auto_law_code,
                    "direct_article_hits": direct_labels,
                    "top_citations": [c["citation_label"] for c in chunk_dicts[:3]],
                },
            ),
        }

    def resolve_legal_references(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        chunks = list(state.get("retrieved_chunks", []))
        if not chunks or corpus_source is None:
            return {
                "resolved_references": [],
                "trace_steps": _append_trace(
                    state,
                    node="resolve_legal_references",
                    started=started,
                    summary="No cross-reference expansion needed.",
                    metadata={"added_count": 0},
                ),
            }

        part_one_refs = extract_missing_part_one_articles(
            chunks,
            max_source_chunks=4,
            max_refs=2,
        )
        cross_refs = extract_legal_cross_references(chunks, max_source_chunks=4, max_refs=2)
        all_refs = [*part_one_refs, *cross_refs][:3]
        if not all_refs:
            ref_hints = build_cross_reference_hints(chunks, max_source_chunks=4, max_hints=3)
            return {
                "resolved_references": ref_hints,
                "trace_steps": _append_trace(
                    state,
                    node="resolve_legal_references",
                    started=started,
                    summary=(
                        f"Linked {len(ref_hints)} intra-statute cross-reference(s) "
                        "already present in context."
                        if ref_hints
                        else "No intra-statute cross-references detected in top retrieved chunks."
                    ),
                    metadata={"added_count": 0, "reference_links": ref_hints},
                ),
            }

        existing_ids = {int(c["chunk_id"]) for c in chunks}
        added_chunks: list[dict[str, Any]] = []
        added_labels: list[str] = []
        ref_lookup = getattr(corpus_source, "get_active_chunks_for_reference", None)

        for law_code, article_number, section_hint in all_refs:
            fetched: dict[str, Any] | None = None
            if callable(ref_lookup):
                fetched = ref_lookup(
                    law_code,
                    article_number,
                    section_hint=section_hint,
                )
            else:
                fallback_rows = corpus_source.get_active_chunks_for_articles(
                    [(law_code, article_number)]
                )
                fetched = fallback_rows[0] if fallback_rows else None

            if fetched and int(fetched["chunk_id"]) not in existing_ids:
                fetched.setdefault("vector_score", 0.0)
                fetched.setdefault("lexical_score", 0.0)
                fetched.setdefault("rrf_score", 0.0)
                existing_ids.add(int(fetched["chunk_id"]))
                added_chunks.append(fetched)
                sec_tag = f".{section_hint}" if section_hint else ""
                added_labels.append(f"{fetched.get('citation_label', article_number)}{sec_tag}")

        merged = [*chunks, *added_chunks]
        ref_hints = build_cross_reference_hints(merged, max_source_chunks=4, max_hints=3)
        return {
            "retrieved_chunks": merged,
            "resolved_references": ref_hints,
            "trace_steps": _append_trace(
                state,
                node="resolve_legal_references",
                started=started,
                summary=(
                    f"Injected {len(added_chunks)} cross-referenced chunk(s): "
                    f"{', '.join(added_labels)}; {len(ref_hints)} cross-reference link(s) active."
                    if added_chunks
                    else (
                        f"Linked {len(ref_hints)} intra-statute cross-reference(s) "
                        "already present in context."
                        if ref_hints
                        else "Cross-references detected but already present or unavailable."
                    )
                ),
                metadata={
                    "added_count": len(added_chunks),
                    "resolved": added_labels,
                    "reference_links": ref_hints,
                },
            ),
        }

    def assess_evidence(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        chunks = state.get("retrieved_chunks", [])
        query = state.get("standalone_query") or state.get("user_query", "")
        active_catalog = _get_active_catalog()
        primary_law = detect_primary_law_mention(query)
        filtered_chunks, _ = grade_and_filter_chunks(
            query,
            chunks,
            primary_law=primary_law,
        )
        sufficient, reason = assess_evidence_quality(
            chunks,
            query=query,
            active_catalog=active_catalog,
            primary_law=primary_law,
            min_rrf_score=settings.rag_min_evidence_score,
            min_vector_score=settings.rag_min_vector_score,
        )
        return {
            "retrieved_chunks": filtered_chunks if sufficient else chunks,
            "evidence_sufficient": sufficient,
            "grounding_reason": reason,
            "trace_steps": _append_trace(
                state,
                node="assess_evidence",
                started=started,
                status="ok" if sufficient else "abstained",
                summary=reason,
                metadata={
                    "evidence_sufficient": sufficient,
                    "chunk_count": len(filtered_chunks if sufficient else chunks),
                },
            ),
        }

    def generate_tutor_answer(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        retry_count = int(state.get("retry_count", 0))
        feedback = state.get("correction_feedback")

        messages = build_tutor_messages(
            user_query=state.get("user_query", ""),
            standalone_query=state.get("standalone_query", ""),
            retrieved_chunks=state.get("retrieved_chunks", []),
            scope_notes=state.get("scope_notes", []),
            resolved_references=state.get("resolved_references", []),
            history=list(state.get("messages", [])),
            correction_feedback=feedback,
        )

        try:
            parsed = chat_client.generate_json(messages)
            answer = str(parsed.get("answer", "")).strip()
            raw_ids = parsed.get("cited_chunk_ids", [])
            cited_ids = raw_ids if isinstance(raw_ids, list) else []
            raw_tip = parsed.get("study_tip")
            study_tip = str(raw_tip).strip() if raw_tip not in (None, "", "null") else None
            llm_abstain = bool(parsed.get("abstain", False))
            raw_reason = parsed.get("abstention_reason")
            llm_reason = str(raw_reason).strip() if raw_reason not in (None, "", "null") else None

            return {
                "draft_answer": answer,
                "cited_chunk_ids": cited_ids,
                "study_tip": study_tip,
                "llm_abstain_requested": llm_abstain,
                "llm_abstention_reason": llm_reason,
                "trace_steps": _append_trace(
                    state,
                    node="generate_tutor_answer",
                    started=started,
                    status="retry" if retry_count > 0 else "ok",
                    summary=(
                        f"Generated JSON draft (attempt {retry_count + 1}, "
                        f"abstain={llm_abstain}, cited_ids={cited_ids})."
                    ),
                    metadata={
                        "attempt": retry_count + 1,
                        "llm_abstain": llm_abstain,
                        "cited_chunk_ids": cited_ids,
                        "model": chat_client.model_name,
                    },
                ),
            }
        except ModelClientError as exc:
            return {
                "draft_answer": "",
                "cited_chunk_ids": [],
                "study_tip": None,
                # Do not trigger a citation self-correction loop on transport/timeout failures.
                "llm_abstain_requested": True,
                "llm_abstention_reason": (
                    f"Error de comunicación o tiempo de espera del modelo: {exc}"
                ),
                "trace_steps": _append_trace(
                    state,
                    node="generate_tutor_answer",
                    started=started,
                    status="error",
                    summary=f"Model transport error on attempt {retry_count + 1}: {exc}",
                    metadata={"attempt": retry_count + 1, "error": str(exc)},
                ),
            }
        except Exception as exc:
            return {
                "draft_answer": "",
                "cited_chunk_ids": [],
                "study_tip": None,
                "llm_abstain_requested": False,
                "llm_abstention_reason": f"Error al parsear respuesta del modelo: {exc}",
                "trace_steps": _append_trace(
                    state,
                    node="generate_tutor_answer",
                    started=started,
                    status="error",
                    summary=f"Generation failed on attempt {retry_count + 1}: {exc}",
                    metadata={"attempt": retry_count + 1, "error": str(exc)},
                ),
            }

    def verify_citations(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        retry_count = int(state.get("retry_count", 0))

        if state.get("llm_abstain_requested"):
            reason = (
                state.get("llm_abstention_reason")
                or "La normativa recuperada no contiene base suficiente para responder."
            )
            return {
                "abstained": True,
                "abstention_reason": reason,
                "verified_citations": [],
                "trace_steps": _append_trace(
                    state,
                    node="verify_citations",
                    started=started,
                    status="abstained",
                    summary=f"Model requested grounded abstention: {reason}",
                    metadata={"llm_abstained": True},
                ),
            }

        draft = state.get("draft_answer", "").strip()
        if not draft:
            reason = state.get("llm_abstention_reason") or "Respuesta vacía del modelo."
            next_retry = retry_count + 1
            return {
                "retry_count": next_retry,
                "correction_feedback": (
                    "Tu respuesta anterior estaba vacía o no era JSON válido. "
                    "Devuelve JSON estricto con `answer` y `cited_chunk_ids`."
                ),
                "verified_citations": [],
                "abstention_reason": reason,
                "trace_steps": _append_trace(
                    state,
                    node="verify_citations",
                    started=started,
                    status="retry" if retry_count < _MAX_CITATION_RETRIES else "abstained",
                    summary=reason,
                    metadata={"retry_count": next_retry},
                ),
            }

        is_valid, verified, invalid_ids, reason = verify_and_enrich_citations(
            state.get("cited_chunk_ids", []),
            state.get("retrieved_chunks", []),
            draft_answer=draft,
        )

        if is_valid:
            by_id = {int(c["chunk_id"]): c for c in state.get("retrieved_chunks", [])}
            cited_chunks = [by_id[v.chunk_id] for v in verified if v.chunk_id in by_id]
            clean_tip, tip_note = sanitize_study_tip(
                state.get("study_tip"),
                cited_chunks,
                user_query=state.get("user_query", ""),
            )
            summary_msg = f"{reason} ({tip_note})" if tip_note else reason
            return {
                "abstained": False,
                "abstention_reason": None,
                "verified_citations": [v.model_dump() for v in verified],
                "final_answer": draft,
                "study_tip": clean_tip,
                "correction_feedback": None,
                "trace_steps": _append_trace(
                    state,
                    node="verify_citations",
                    started=started,
                    status="ok",
                    summary=summary_msg,
                    metadata={
                        "verified_ids": [v.chunk_id for v in verified],
                        "study_tip_sanitized": bool(tip_note),
                    },
                ),
            }

        next_retry = retry_count + 1
        will_retry = retry_count < _MAX_CITATION_RETRIES
        return {
            "retry_count": next_retry,
            "correction_feedback": reason,
            "verified_citations": [],
            "abstention_reason": reason,
            "trace_steps": _append_trace(
                state,
                node="verify_citations",
                started=started,
                status="retry" if will_retry else "abstained",
                summary=reason,
                metadata={"invalid_ids": invalid_ids, "will_retry": will_retry},
            ),
        }

    def abstain(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        chunks = state.get("retrieved_chunks", [])
        reason = (
            state.get("abstention_reason")
            or state.get("grounding_reason")
            or "No hay evidencia verificable suficiente en la normativa cargada."
        )
        filters = dict(state.get("filters") or {})
        message = build_abstention_message(
            user_query=state.get("user_query", ""),
            reason=reason,
            block=filters.get("block"),
            corpus_empty=(len(chunks) == 0),
        )
        return {
            "abstained": True,
            "abstention_reason": reason,
            "verified_citations": [],
            "study_tip": None,
            "final_answer": message,
            "trace_steps": _append_trace(
                state,
                node="abstain",
                started=started,
                status="abstained",
                summary=f"Returned mandatory abstention: {reason}",
                metadata={"corpus_empty": len(chunks) == 0},
            ),
        }

    # ------------------------------------------------------------------
    # Exam Simulator, Supuesto Práctico & Weak-Spot Review Branch (Spec 003)
    # ------------------------------------------------------------------

    def analyze_weak_spots(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        cfg = dict(state.get("exam_config") or {})
        block = cfg.get("block")
        law_code = cfg.get("law_code")
        num_questions = int(cfg.get("num_questions") or 5)

        if exam_store is None:
            return {
                "weak_spots": [],
                "review_diagnosis": (
                    "El almacenamiento de progreso no está habilitado en esta instancia."
                ),
                "trace_steps": _append_trace(
                    state,
                    node="analyze_weak_spots",
                    started=started,
                    status="abstained",
                    summary="ExamStore unavailable.",
                ),
            }

        weak = exam_store.list_weak_spots(
            block=block,
            law_code=law_code,
            limit=max(num_questions, 10),
            max_accuracy_pct=85.0,
        )
        if not weak:
            diagnosis = (
                "Todavía no tienes puntos débiles registrados"
                + (f" en el bloque {block}" if block else "")
                + ". Completa primero una sesión de Práctica o un Simulacro para identificar "
                "los artículos que necesitas reforzar."
            )
            return {
                "weak_spots": [],
                "review_diagnosis": diagnosis,
                "final_answer": diagnosis,
                "trace_steps": _append_trace(
                    state,
                    node="analyze_weak_spots",
                    started=started,
                    status="ok",
                    summary="No weak articles recorded yet.",
                    metadata={"weak_count": 0},
                ),
            }

        selected_weak = weak[:num_questions]
        bullets = [
            f"{w.citation_label} ({w.correct_count}/{w.attempts} aciertos, {w.accuracy_pct:.0f}%)"
            for w in selected_weak
        ]
        diagnosis = (
            f"Sesión de repaso dirigida a tus {len(selected_weak)} artículos más flojos: "
            + "; ".join(bullets)
            + "."
        )
        return {
            "weak_spots": [w.model_dump() for w in selected_weak],
            "review_diagnosis": diagnosis,
            "trace_steps": _append_trace(
                state,
                node="analyze_weak_spots",
                started=started,
                summary=f"Identified {len(selected_weak)} weak articles for targeted review.",
                metadata={"weak_citations": [w.citation_label for w in selected_weak]},
            ),
        }

    def select_exam_sources(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        cfg = dict(state.get("exam_config") or {})
        mode = state.get("mode", "exam")
        session_type = str(cfg.get("session_type") or "practice")
        num_questions = int(cfg.get("num_questions") or 5)
        block = cfg.get("block")
        law_code = cfg.get("law_code")
        topic = (cfg.get("topic") or "").strip()
        profile: ExamProfile = cfg.get("exam_profile") or (
            "age_c1_parte2" if session_type == "supuesto_practico" else "age_c1_parte1"
        )
        custom_weights = cfg.get("custom_weights")

        sources: list[dict[str, Any]] = []
        scope_notes: list[dict[str, Any]] = []
        effective_weights: dict[str, float] = {}

        if corpus_source is None:
            return {
                "exam_source_chunks": [],
                "effective_block_weights": {},
                "trace_steps": _append_trace(
                    state,
                    node="select_exam_sources",
                    started=started,
                    status="error",
                    summary="Corpus source repository not configured.",
                ),
            }

        # 1. Weak-Spot Review mode resolves exact weak (law_code, article_key) on vigente=TRUE
        if mode == "review":
            weak_list = state.get("weak_spots", [])
            targets = [(str(w["law_code"]), str(w["article_key"])) for w in weak_list]
            sources = corpus_source.get_active_chunks_for_articles(targets)
        # 2. Topic-guided exam uses HybridRetriever
        elif topic:
            hits = retriever.search(
                topic,
                top_k=max(num_questions * 3, 12),
                block=block,
                law_code=law_code,
                include_historical=False,
            )
            seen: set[int] = set()
            for h in hits:
                if h.unit_type == "preambulo":
                    continue
                if session_type == "supuesto_practico" and not any(
                    b in PARTE2_ELIGIBLE_BLOCKS for b in h.blocks
                ):
                    continue
                if h.chunk_id not in seen:
                    seen.add(h.chunk_id)
                    sources.append(h.model_dump())
        # 3. Single block or specific law filter
        elif block or law_code:
            if session_type == "supuesto_practico" and block and block.upper() not in (
                PARTE2_ELIGIBLE_BLOCKS
            ):
                sources = []
            else:
                sources = corpus_source.sample_active_exam_chunks(
                    limit=num_questions + 4,
                    block=block,
                    law_code=law_code,
                    include_alcance=(bool(block) and block.upper() == "B6"),
                )
                if block:
                    effective_weights = {block.upper(): 1.0}
                    scope_notes = corpus_source.get_scope_notes_for_block(block, limit=1)
        # 4. General Weighted Simulacro or Supuesto Práctico across official INAP block weights
        else:
            available_blocks = corpus_source.get_available_block_codes()
            effective_weights = resolve_profile_weights(
                profile,
                available_blocks,
                custom_weights=custom_weights,
            )
            quotas = allocate_block_quotas(num_questions, effective_weights)
            chosen_ids: list[int] = []
            for blk, quota in quotas.items():
                blk_chunks = corpus_source.sample_active_exam_chunks(
                    limit=quota + 1,
                    block=blk,
                    exclude_chunk_ids=chosen_ids,
                    include_alcance=(blk == "B6"),
                )
                for ch in blk_chunks[:quota]:
                    cid = int(ch["chunk_id"])
                    if cid not in chosen_ids:
                        chosen_ids.append(cid)
                        sources.append(ch)
            # Backfill if a block had fewer unique articles than its quota
            if len(sources) < num_questions and effective_weights:
                for blk in effective_weights:
                    if len(sources) >= num_questions:
                        break
                    extra = corpus_source.sample_active_exam_chunks(
                        limit=num_questions - len(sources),
                        block=blk,
                        exclude_chunk_ids=chosen_ids,
                        include_alcance=(blk == "B6"),
                    )
                    for ch in extra:
                        cid = int(ch["chunk_id"])
                        if cid not in chosen_ids:
                            chosen_ids.append(cid)
                            sources.append(ch)

        return {
            "exam_source_chunks": sources,
            "scope_notes": scope_notes,
            "effective_block_weights": effective_weights,
            "exam_cursor": 0,
            "question_retry_count": 0,
            "question_correction_feedback": None,
            "verified_exam_questions": [],
            "trace_steps": _append_trace(
                state,
                node="select_exam_sources",
                started=started,
                status="ok" if sources else "abstained",
                summary=(
                    f"Selected {len(sources)} active BOE chunks "
                    f"(profile='{profile}', weights={effective_weights})."
                ),
                metadata={
                    "source_count": len(sources),
                    "profile": profile,
                    "effective_weights": effective_weights,
                },
            ),
        }

    def generate_case_scenario(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        cfg = dict(state.get("exam_config") or {})
        num_questions = int(cfg.get("num_questions") or 5)
        difficulty = str(cfg.get("difficulty") or "medio")
        sources = state.get("exam_source_chunks", [])[:num_questions]

        try:
            messages = build_case_scenario_messages(
                source_chunks=sources,
                difficulty=difficulty,
            )
            parsed = chat_client.generate_json(messages)
            scenario = str(parsed.get("case_scenario") or "").strip()
            if not scenario:
                raise ModelClientError("Empty case_scenario returned by model.")
            return {
                "case_scenario": scenario,
                "trace_steps": _append_trace(
                    state,
                    node="generate_case_scenario",
                    started=started,
                    summary=f"Generated ministerial Supuesto Práctico ({len(scenario)} chars).",
                    metadata={"chars": len(scenario), "linked_articles": len(sources)},
                ),
            }
        except Exception as exc:
            fallback = (
                "En una Subdirección General de un Ministerio estatal se tramitan "
                "simultáneamente varios expedientes administrativos, de contratación, "
                "personal y gestión presupuestaria sujetos a la normativa vigente del BOE."
            )
            return {
                "case_scenario": fallback,
                "trace_steps": _append_trace(
                    state,
                    node="generate_case_scenario",
                    started=started,
                    status="error",
                    summary=f"Case scenario fallback used ({exc}).",
                ),
            }

    def generate_exam_question(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        sources = state.get("exam_source_chunks", [])
        cursor = int(state.get("exam_cursor", 0))
        q_retry = int(state.get("question_retry_count", 0))
        cfg = dict(state.get("exam_config") or {})
        difficulty = str(cfg.get("difficulty") or "medio")

        if cursor >= len(sources):
            return {
                "current_question_draft": None,
                "trace_steps": _append_trace(
                    state,
                    node="generate_exam_question",
                    started=started,
                    summary="No more source chunks available.",
                ),
            }

        source_chunk = sources[cursor]
        messages = build_exam_question_messages(
            source_chunk=source_chunk,
            difficulty=difficulty,
            case_scenario=state.get("case_scenario"),
            scope_notes=state.get("scope_notes", []),
            correction_feedback=state.get("question_correction_feedback"),
        )
        try:
            draft = chat_client.generate_json(messages)
            return {
                "current_question_draft": draft,
                "trace_steps": _append_trace(
                    state,
                    node="generate_exam_question",
                    started=started,
                    status="retry" if q_retry > 0 else "ok",
                    summary=(
                        f"Generated MCQ draft for {source_chunk.get('citation_label')} "
                        f"(attempt {q_retry + 1})."
                    ),
                    metadata={
                        "chunk_id": source_chunk.get("chunk_id"),
                        "attempt": q_retry + 1,
                    },
                ),
            }
        except Exception as exc:
            return {
                "current_question_draft": None,
                "question_correction_feedback": f"Error de formato JSON: {exc}",
                "trace_steps": _append_trace(
                    state,
                    node="generate_exam_question",
                    started=started,
                    status="error",
                    summary=f"MCQ generation error for {source_chunk.get('citation_label')}: {exc}",
                ),
            }

    def verify_exam_question(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        sources = state.get("exam_source_chunks", [])
        cursor = int(state.get("exam_cursor", 0))
        q_retry = int(state.get("question_retry_count", 0))
        verified_list = list(state.get("verified_exam_questions", []))
        cfg = dict(state.get("exam_config") or {})
        difficulty = str(cfg.get("difficulty") or "medio")

        if cursor >= len(sources):
            return {
                "trace_steps": _append_trace(
                    state,
                    node="verify_exam_question",
                    started=started,
                    summary="Cursor reached end of sources.",
                )
            }

        source_chunk = sources[cursor]
        expected_cid = int(source_chunk["chunk_id"])
        raw_draft = state.get("current_question_draft")

        is_valid, validated, reason = validate_generated_question(
            raw_draft or {},
            expected_chunk_id=expected_cid,
        )

        if is_valid and validated is not None:
            verified_list.append(
                {
                    "chunk_id": expected_cid,
                    "law_code": str(source_chunk["law_code"]),
                    "law_title": str(source_chunk["law_title"]),
                    "article_number": source_chunk.get("article_number"),
                    "citation_label": str(source_chunk["citation_label"]),
                    "hierarchy_path": str(source_chunk["hierarchy_path"]),
                    "page_start": int(source_chunk.get("page_start") or 1),
                    "page_end": int(source_chunk.get("page_end") or 1),
                    "blocks": list(source_chunk.get("blocks") or []),
                    "difficulty": difficulty,
                    "stem": validated.stem,
                    "options": validated.options,
                    "correct_option": validated.correct_option,
                    "explanation": validated.explanation,
                    "option_explanations": validated.option_explanations,
                }
            )
            return {
                "verified_exam_questions": verified_list,
                "exam_cursor": cursor + 1,
                "question_retry_count": 0,
                "question_correction_feedback": None,
                "current_question_draft": None,
                "trace_steps": _append_trace(
                    state,
                    node="verify_exam_question",
                    started=started,
                    status="ok",
                    summary=(
                        f"Verified question #{len(verified_list)} "
                        f"({source_chunk['citation_label']})."
                    ),
                ),
            }

        # Retry current chunk once; if still invalid, skip cleanly to next source chunk
        if q_retry < _MAX_QUESTION_RETRIES:
            return {
                "question_retry_count": q_retry + 1,
                "question_correction_feedback": reason,
                "current_question_draft": None,
                "trace_steps": _append_trace(
                    state,
                    node="verify_exam_question",
                    started=started,
                    status="retry",
                    summary=f"Retrying question for {source_chunk['citation_label']}: {reason}",
                ),
            }

        return {
            "exam_cursor": cursor + 1,
            "question_retry_count": 0,
            "question_correction_feedback": None,
            "current_question_draft": None,
            "trace_steps": _append_trace(
                state,
                node="verify_exam_question",
                started=started,
                status="error",
                summary=f"Skipped chunk {expected_cid} after failed retry: {reason}",
            ),
        }

    def finalize_turn(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        mode = state.get("mode", "tutor")

        if mode in {"exam", "review"}:
            q_count = len(state.get("verified_exam_questions", []))
            summary_msg = (
                state.get("review_diagnosis")
                or f"Generadas {q_count} preguntas tipo test AGE C1 verificadas."
            )
            return {
                "final_answer": summary_msg,
                "trace_steps": _append_trace(
                    state,
                    node="finalize_turn",
                    started=started,
                    status="ok",
                    summary=f"Mode '{mode}' finalized ({q_count} verified questions).",
                ),
            }

        user_query = state.get("user_query", "")
        final_answer = state.get("final_answer") or state.get("draft_answer", "")
        abstained = bool(state.get("abstained", False))
        return {
            "messages": [
                HumanMessage(content=user_query),
                AIMessage(content=final_answer),
            ],
            "trace_steps": _append_trace(
                state,
                node="finalize_turn",
                started=started,
                status="abstained" if abstained else "ok",
                summary=(
                    f"Turn finalized (abstained={abstained}, "
                    f"citations={len(state.get('verified_citations', []))})."
                ),
            ),
        }

    # ------------------------------------------------------------------
    # Conditional Routing Functions
    # ------------------------------------------------------------------

    def _route_after_mode(state: StudyAgentState) -> str:
        mode = state.get("mode", "tutor")
        if mode == "tutor":
            return "rewrite_query"
        if mode == "exam":
            return "select_exam_sources"
        if mode == "review":
            return "analyze_weak_spots"
        return "abstain"

    def _route_after_weak_spots(state: StudyAgentState) -> str:
        return "select_exam_sources" if state.get("weak_spots") else "finalize_turn"

    def _route_after_exam_sources(state: StudyAgentState) -> str:
        if not state.get("exam_source_chunks"):
            return "finalize_turn"
        cfg = dict(state.get("exam_config") or {})
        if cfg.get("session_type") == "supuesto_practico":
            return "generate_case_scenario"
        return "generate_exam_question"

    def _route_after_verify_question(state: StudyAgentState) -> str:
        cfg = dict(state.get("exam_config") or {})
        target_n = int(cfg.get("num_questions") or 5)
        verified_n = len(state.get("verified_exam_questions", []))
        cursor = int(state.get("exam_cursor", 0))
        sources_n = len(state.get("exam_source_chunks", []))

        if verified_n >= target_n or cursor >= sources_n:
            return "finalize_turn"
        return "generate_exam_question"

    def _route_after_evidence(state: StudyAgentState) -> str:
        return "generate_tutor_answer" if state.get("evidence_sufficient") else "abstain"

    def _route_after_verify(state: StudyAgentState) -> str:
        if state.get("verified_citations") and not state.get("abstained"):
            return "finalize_turn"
        if state.get("llm_abstain_requested"):
            return "abstain"
        if int(state.get("retry_count", 0)) <= _MAX_CITATION_RETRIES:
            return "generate_tutor_answer"
        return "abstain"

    # ------------------------------------------------------------------
    # Graph Assembly
    # ------------------------------------------------------------------

    builder = StateGraph(StudyAgentState)
    builder.add_node("route_mode", route_mode)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("retrieve_legal_context", retrieve_legal_context)
    builder.add_node("resolve_legal_references", resolve_legal_references)
    builder.add_node("assess_evidence", assess_evidence)
    builder.add_node("generate_tutor_answer", generate_tutor_answer)
    builder.add_node("verify_citations", verify_citations)
    builder.add_node("abstain", abstain)
    builder.add_node("analyze_weak_spots", analyze_weak_spots)
    builder.add_node("select_exam_sources", select_exam_sources)
    builder.add_node("generate_case_scenario", generate_case_scenario)
    builder.add_node("generate_exam_question", generate_exam_question)
    builder.add_node("verify_exam_question", verify_exam_question)
    builder.add_node("finalize_turn", finalize_turn)

    builder.add_edge(START, "route_mode")
    builder.add_conditional_edges(
        "route_mode",
        _route_after_mode,
        {
            "rewrite_query": "rewrite_query",
            "select_exam_sources": "select_exam_sources",
            "analyze_weak_spots": "analyze_weak_spots",
            "abstain": "abstain",
        },
    )

    # Tutor edges
    builder.add_edge("rewrite_query", "retrieve_legal_context")
    builder.add_edge("retrieve_legal_context", "resolve_legal_references")
    builder.add_edge("resolve_legal_references", "assess_evidence")
    builder.add_conditional_edges(
        "assess_evidence",
        _route_after_evidence,
        {"generate_tutor_answer": "generate_tutor_answer", "abstain": "abstain"},
    )
    builder.add_edge("generate_tutor_answer", "verify_citations")
    builder.add_conditional_edges(
        "verify_citations",
        _route_after_verify,
        {
            "finalize_turn": "finalize_turn",
            "generate_tutor_answer": "generate_tutor_answer",
            "abstain": "abstain",
        },
    )
    builder.add_edge("abstain", "finalize_turn")

    # Exam / Supuesto Práctico / Weak-Spot Review edges
    builder.add_conditional_edges(
        "analyze_weak_spots",
        _route_after_weak_spots,
        {"select_exam_sources": "select_exam_sources", "finalize_turn": "finalize_turn"},
    )
    builder.add_conditional_edges(
        "select_exam_sources",
        _route_after_exam_sources,
        {
            "generate_case_scenario": "generate_case_scenario",
            "generate_exam_question": "generate_exam_question",
            "finalize_turn": "finalize_turn",
        },
    )
    builder.add_edge("generate_case_scenario", "generate_exam_question")
    builder.add_edge("generate_exam_question", "verify_exam_question")
    builder.add_conditional_edges(
        "verify_exam_question",
        _route_after_verify_question,
        {
            "generate_exam_question": "generate_exam_question",
            "finalize_turn": "finalize_turn",
        },
    )

    builder.add_edge("finalize_turn", END)
    return builder.compile(checkpointer=checkpointer)


class TutorAgentService:
    """High-level service invoking the unified LangGraph workflow and persisting local traces."""

    def __init__(
        self,
        *,
        retriever: RetrieverProtocol,
        chat_client: ChatModelClient,
        runs_store: RunsStore,
        settings: Settings,
        checkpointer: Any,
        corpus_source: CorpusSourceProtocol | None = None,
        exam_store: ExamStore | None = None,
    ) -> None:
        self._settings = settings
        self._chat_client = chat_client
        self._runs_store = runs_store
        self.langsmith_enabled = configure_optional_langsmith(settings)
        self._graph = build_study_agent_graph(
            retriever=retriever,
            chat_client=chat_client,
            settings=settings,
            checkpointer=checkpointer,
            corpus_source=corpus_source,
            exam_store=exam_store,
        )

    @property
    def compiled_graph(self) -> Any:
        return self._graph

    @property
    def model_name(self) -> str:
        return self._chat_client.model_name

    def get_mermaid(self) -> str:
        """Return the live Mermaid topology string of the unified LangGraph graph."""
        return str(self._graph.get_graph().draw_mermaid())

    def ask(
        self,
        message: str,
        *,
        thread_id: str | None = None,
        block: str | None = None,
        law_code: str | None = None,
        source_type: SourceType | None = None,
        include_historical: bool = False,
        top_k: int | None = None,
    ) -> AgentRunRecord:
        """Run one multi-turn Legal Tutor turn with persistent checkpointing & trace storage."""
        cleaned_msg = message.strip()
        if not cleaned_msg:
            raise ValueError("Question message must not be empty.")

        effective_thread = (thread_id or "").strip() or str(uuid4())
        run_id = uuid4()
        filters = {
            "block": block,
            "law_code": law_code,
            "source_type": source_type,
            "include_historical": include_historical,
            "top_k": top_k or self._settings.rag_top_k,
        }

        started = time.perf_counter()
        result_state: StudyAgentState = self._graph.invoke(
            {
                "run_id": str(run_id),
                "thread_id": effective_thread,
                "mode": "tutor",
                "user_query": cleaned_msg,
                "standalone_query": cleaned_msg,
                "filters": filters,
                "retrieved_chunks": [],
                "scope_notes": [],
                "evidence_sufficient": False,
                "grounding_reason": "",
                "draft_answer": "",
                "study_tip": None,
                "cited_chunk_ids": [],
                "llm_abstain_requested": False,
                "llm_abstention_reason": None,
                "correction_feedback": None,
                "retry_count": 0,
                "verified_citations": [],
                "abstained": False,
                "abstention_reason": None,
                "final_answer": "",
                "trace_steps": [],
            },
            config={"configurable": {"thread_id": effective_thread}},
        )
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)

        run_record = AgentRunRecord(
            run_id=run_id,
            thread_id=effective_thread,
            mode="tutor",
            user_query=cleaned_msg,
            standalone_query=str(result_state.get("standalone_query") or cleaned_msg),
            filters=filters,
            answer=str(result_state.get("final_answer") or ""),
            study_tip=result_state.get("study_tip"),
            abstained=bool(result_state.get("abstained", False)),
            abstention_reason=result_state.get("abstention_reason"),
            citations=[
                VerifiedCitation(**c) for c in result_state.get("verified_citations", [])
            ],
            retrieved_chunks=[
                RetrievalResult(**r) for r in result_state.get("retrieved_chunks", [])
            ],
            trace=[TraceStep(**t) for t in result_state.get("trace_steps", [])],
            retry_count=int(result_state.get("retry_count", 0)),
            model_name=self._chat_client.model_name,
            total_latency_ms=total_ms,
        )
        return self._runs_store.save_run(run_record)

    def get_run(self, run_id: UUID) -> AgentRunRecord | None:
        return self._runs_store.get_run(run_id)

    def get_thread_history(self, thread_id: str, limit: int = 50) -> list[AgentRunRecord]:
        return self._runs_store.list_thread_history(thread_id, limit=limit)

    def list_recent_runs(self, limit: int = 20) -> list[AgentRunRecord]:
        return self._runs_store.list_recent_runs(limit=limit)
