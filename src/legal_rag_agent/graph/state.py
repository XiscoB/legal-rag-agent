"""Typed LangGraph state definition shared across Tutor, Exam Simulator, and Review modes."""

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
    mode: str  # "tutor" | "exam" | "review"
    user_query: str
    standalone_query: str
    filters: dict[str, Any]

    # Retrieval & syllabus scope context (Tutor + Exam)
    retrieved_chunks: list[dict[str, Any]]
    resolved_references: list[str]
    scope_notes: list[dict[str, Any]]

    # Tutor grounding & generation state
    evidence_sufficient: bool
    grounding_reason: str
    draft_answer: str
    study_tip: str | None
    cited_chunk_ids: list[int]
    llm_abstain_requested: bool
    llm_abstention_reason: str | None
    correction_feedback: str | None
    retry_count: int

    # Exam Simulator & Supuesto Práctico & Weak-Spot Review state (Spec 003)
    exam_config: dict[str, Any]
    effective_block_weights: dict[str, float]
    weak_spots: list[dict[str, Any]]
    review_diagnosis: str | None
    case_scenario: str | None
    exam_source_chunks: list[dict[str, Any]]
    exam_cursor: int
    question_retry_count: int
    question_correction_feedback: str | None
    current_question_draft: dict[str, Any] | None
    verified_exam_questions: list[dict[str, Any]]

    # Final verified turn output
    verified_citations: list[dict[str, Any]]
    abstained: bool
    abstention_reason: str | None
    final_answer: str

    # Local node-level execution trace for the current turn
    trace_steps: list[dict[str, Any]]
