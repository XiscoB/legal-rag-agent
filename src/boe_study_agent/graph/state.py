"""Typed LangGraph state definition for the stateful study agent."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class StudyAgentState(TypedDict, total=False):
    """Shared state persisted per `thread_id` across LangGraph turns."""

    # Multi-turn conversation history managed via LangGraph's built-in add_messages reducer
    messages: Annotated[list[AnyMessage], add_messages]

    # Per-turn inputs (reset on each invocation)
    run_id: str
    thread_id: str
    mode: str
    user_query: str
    standalone_query: str
    filters: dict[str, Any]

    # Retrieval & syllabus scope context
    retrieved_chunks: list[dict[str, Any]]
    scope_notes: list[dict[str, Any]]

    # Grounding & generation state
    evidence_sufficient: bool
    grounding_reason: str
    draft_answer: str
    study_tip: str | None
    cited_chunk_ids: list[int]
    llm_abstain_requested: bool
    llm_abstention_reason: str | None
    correction_feedback: str | None
    retry_count: int

    # Final verified turn output
    verified_citations: list[dict[str, Any]]
    abstained: bool
    abstention_reason: str | None
    final_answer: str

    # Local node-level execution trace for the current turn
    trace_steps: list[dict[str, Any]]
