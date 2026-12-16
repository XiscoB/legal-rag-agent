"""Compiled stateful LangGraph study agent (`StateGraph`) and Legal Tutor service facade."""

from __future__ import annotations

import os
import time
from typing import Any, Protocol
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from boe_study_agent.config import Settings
from boe_study_agent.db.runs_repository import RunsStore
from boe_study_agent.graph.grounding import (
    assess_evidence_quality,
    build_abstention_message,
    verify_and_enrich_citations,
)
from boe_study_agent.graph.prompts import build_rewrite_messages, build_tutor_messages
from boe_study_agent.graph.state import StudyAgentState
from boe_study_agent.models.base import ChatModelClient, ModelClientError
from boe_study_agent.schemas import (
    AgentRunRecord,
    RetrievalResult,
    SourceType,
    TraceStep,
    VerifiedCitation,
)

_MAX_CITATION_RETRIES = 1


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
        rrf_k: int | None = None,
    ) -> list[RetrievalResult]: ...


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
) -> Any:
    """Construct and compile the stateful LangGraph `StateGraph` for `boe-study-agent`."""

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

    def rewrite_query(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        user_query = state.get("user_query", "").strip()
        history = list(state.get("messages", []))

        # Skip extra LLM latency on single-turn threads (no prior conversation context)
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
            # Graceful fallback to original query if rewrite model fails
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

    def retrieve_legal_context(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        query = state.get("standalone_query") or state.get("user_query", "")
        filters = dict(state.get("filters") or {})

        top_k = int(filters.get("top_k") or settings.rag_top_k)
        block = filters.get("block")
        law_code = filters.get("law_code")
        source_type = filters.get("source_type")
        include_historical = bool(filters.get("include_historical", False))

        results = retriever.search(
            query,
            top_k=top_k,
            block=block,
            law_code=law_code,
            source_type=source_type,
            include_historical=include_historical,
        )
        chunk_dicts = [r.model_dump() for r in results]

        # Optionally fetch syllabus scope hints (`alcance.txt`) when filtering by a block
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
                    + (f" and {len(scope_dicts)} scope hints." if scope_dicts else ".")
                ),
                metadata={
                    "query": query,
                    "chunk_count": len(chunk_dicts),
                    "scope_count": len(scope_dicts),
                    "filters": filters,
                    "top_citations": [c["citation_label"] for c in chunk_dicts[:3]],
                },
            ),
        }

    def assess_evidence(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        chunks = state.get("retrieved_chunks", [])
        sufficient, reason = assess_evidence_quality(
            chunks,
            min_rrf_score=settings.rag_min_evidence_score,
            min_vector_score=settings.rag_min_vector_score,
        )
        return {
            "evidence_sufficient": sufficient,
            "grounding_reason": reason,
            "trace_steps": _append_trace(
                state,
                node="assess_evidence",
                started=started,
                status="ok" if sufficient else "abstained",
                summary=reason,
                metadata={"evidence_sufficient": sufficient, "chunk_count": len(chunks)},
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
        except (ModelClientError, Exception) as exc:
            return {
                "draft_answer": "",
                "cited_chunk_ids": [],
                "study_tip": None,
                "llm_abstain_requested": False,
                "llm_abstention_reason": f"Error al parsear o generar respuesta del modelo: {exc}",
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

        # Respect explicit LLM abstention when retrieved law does not answer the question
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
        )

        if is_valid:
            return {
                "abstained": False,
                "abstention_reason": None,
                "verified_citations": [v.model_dump() for v in verified],
                "final_answer": draft,
                "correction_feedback": None,
                "trace_steps": _append_trace(
                    state,
                    node="verify_citations",
                    started=started,
                    status="ok",
                    summary=reason,
                    metadata={"verified_ids": [v.chunk_id for v in verified]},
                ),
            }

        # Invalid or missing citations -> retry once, otherwise fail-closed to abstention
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

    def finalize_turn(state: StudyAgentState) -> dict[str, Any]:
        started = time.perf_counter()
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

    # Conditional routing functions
    def _route_after_mode(state: StudyAgentState) -> str:
        mode = state.get("mode", "tutor")
        if mode == "tutor":
            return "rewrite_query"
        return "abstain"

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

    builder = StateGraph(StudyAgentState)
    builder.add_node("route_mode", route_mode)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("retrieve_legal_context", retrieve_legal_context)
    builder.add_node("assess_evidence", assess_evidence)
    builder.add_node("generate_tutor_answer", generate_tutor_answer)
    builder.add_node("verify_citations", verify_citations)
    builder.add_node("abstain", abstain)
    builder.add_node("finalize_turn", finalize_turn)

    builder.add_edge(START, "route_mode")
    builder.add_conditional_edges(
        "route_mode",
        _route_after_mode,
        {"rewrite_query": "rewrite_query", "abstain": "abstain"},
    )
    builder.add_edge("rewrite_query", "retrieve_legal_context")
    builder.add_edge("retrieve_legal_context", "assess_evidence")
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
    builder.add_edge("finalize_turn", END)

    return builder.compile(checkpointer=checkpointer)


class TutorAgentService:
    """High-level service invoking the compiled LangGraph workflow and persisting local traces."""

    def __init__(
        self,
        *,
        retriever: RetrieverProtocol,
        chat_client: ChatModelClient,
        runs_store: RunsStore,
        settings: Settings,
        checkpointer: Any,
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
        )

    def get_mermaid(self) -> str:
        """Return the live Mermaid topology string of the compiled LangGraph graph."""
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
