# Implementation Plan: Stateful LangGraph Legal Tutor, Grounding Verification, and FastAPI v1

**Branch**: `002-langgraph-tutor-and-grounding` | **Date**: 2026-12-16 | **Spec**: [spec.md](spec.md)

## Summary

Implement the core stateful **LangGraph** orchestration spine (`StudyAgentState`, `StateGraph`,
conditional routing, cyclical citation self-correction loop, and PostgreSQL 16 checkpointing via
`langgraph-checkpoint-postgres`), delivering **Legal Tutor mode** with multi-turn follow-up query
rewriting, evidence-gated mandatory abstention, post-generation citation verification, local
node-level trace persistence (`agent_runs`), and the versioned **FastAPI v1** API (chat, thread
history, run inspection, Mermaid graph, corpus browsing, and async background PDF ingestion with
live progress polling).

## Technical Context

**Language/Version**: Python 3.12 (`uv`)

**Primary Dependencies**: `langgraph`, `langgraph-checkpoint-postgres`, `langchain-core`, `fastapi`, `uvicorn[standard]`, `python-multipart`, `psycopg[binary,pool]`, `pgvector`, `pydantic`

**Storage**: PostgreSQL 16 + `pgvector` on port `5435` (`checkpoints*` tables via `PostgresSaver` + new `agent_runs` table)

**Testing**: `pytest` (offline graph/verifier/API tests with `MemorySaver` + `integration` tests against live Postgres `5435`), `ruff check .`

**Project Type**: Backend LangGraph orchestration + FastAPI v1 HTTP API + CLI extensions (`ask`, `serve`)

## Constitution Check

- [x] **I. Verifiable Legal Grounding & Mandatory Abstention**: Explicit `assess_evidence` gate + fail-closed `verify_citations` retry/abstention loop.
- [x] **II. Exact Spanish Legal Citations**: Post-generation verifier validates every `cited_chunk_id` against retrieved chunks and enriches with exact `law_code`, `citation_label`, `hierarchy_path`, and page range.
- [x] **III. Stateful LangGraph Orchestration & Traceability**: Native `langgraph.graph.StateGraph` + `PostgresSaver` checkpointing + `agent_runs` local persistence + live Mermaid export + optional LangSmith env hook.
- [x] **IV–VI. Reuse Spec 001 Ingestion, Validity & Adaptive Providers**: Consumes `IngestionService`, `HybridRetriever` (`vigente = true`), and `OpenAICompatChatClient` (HTTP 400 fallback) directly.
- [x] **VII–VIII. Copyright Hygiene & Offline Testing**: Upload staging lives in gitignored `data/uploads/`; all API and graph logic tested offline without Ollama or API keys.

## Project Structure

```text
src/boe_study_agent/
├── db/
│   ├── schema.py              # Add agent_runs table DDL
│   └── runs_repository.py     # Persist & query agent_runs and thread history
├── graph/
│   ├── __init__.py
│   ├── state.py               # StudyAgentState TypedDict + trace helpers
│   ├── prompts.py             # Spanish AGE C1 Tutor & query-rewrite prompts
│   ├── grounding.py           # Evidence gate & deterministic citation verifier
│   ├── checkpointer.py        # PostgresSaver (pool-backed) & MemorySaver factory
│   └── workflow.py            # Compiled LangGraph StateGraph + TutorService facade
├── api/
│   ├── __init__.py
│   ├── schemas.py             # Request/response Pydantic models for /api/v1/*
│   ├── dependencies.py        # Lifespan AppContainer (pool, checkpointer, graph, services)
│   └── app.py                 # FastAPI v1 routes (health, tutor, runs, corpus, async ingest)
└── cli.py                     # Add `boe-agent ask` and `boe-agent serve`

tests/
├── unit/
│   ├── test_grounding_and_citations.py
│   ├── test_langgraph_tutor.py
│   └── test_api_v1_contracts.py
└── integration/
    └── test_postgres_checkpointer_and_tutor.py
```

## Complexity Tracking

No constitution violations. Synchronous execution over `psycopg_pool` avoids Windows async event-loop edge cases while preserving full LangGraph Postgres checkpointing.
