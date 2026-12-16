---

description: "Actionable, dependency-ordered task list for Spec 002 — Stateful LangGraph Legal Tutor, Grounding Verification, and FastAPI v1"
---

# Tasks: Stateful LangGraph Legal Tutor, Grounding Verification, and FastAPI v1

**Input**: Design documents from `/specs/002-langgraph-tutor-and-grounding/`
**Prerequisites**: `spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/api-v1.md`

---

## Phase 1: Schema & Trace Persistence Foundation

- [x] T001 Extend `src/boe_study_agent/db/schema.py` with idempotent `agent_runs` table and indexes
- [x] T002 [P] Add Tutor & trace domain models (`VerifiedCitation`, `TraceStep`, `AgentRunRecord`) in `src/boe_study_agent/schemas.py`
- [x] T003 [P] Implement `AgentRunsRepository` (insert run, get run by ID, list thread history, list recent runs) in `src/boe_study_agent/db/runs_repository.py`
- [x] T004 [P] Add `rag_min_vector_score` and `uploads_dir` settings in `src/boe_study_agent/config.py`

---

## Phase 2: User Stories 1, 2 & 3 — Stateful LangGraph Tutor, Grounding Gate, Citation Verifier & Traceability (Priority: P1) 🎯 MVP

- [x] T005 [P] [US1] Define `StudyAgentState` (`add_messages` reducer, filters, retrieval, grounding, citations, trace_steps) in `src/boe_study_agent/graph/state.py`
- [x] T006 [P] [US1] Implement Spanish AGE C1 Legal Tutor, corrective re-grounding, and follow-up query-rewrite prompts in `src/boe_study_agent/graph/prompts.py`
- [x] T007 [P] [US2] Implement deterministic evidence threshold gate (`assess_evidence_quality`) and post-generation citation verifier (`verify_and_enrich_citations`) in `src/boe_study_agent/graph/grounding.py`
- [x] T008 [P] [US1] Implement `PostgresSaver` (via `psycopg_pool.ConnectionPool` + `.setup()`) and `MemorySaver` checkpointer helpers in `src/boe_study_agent/graph/checkpointer.py`
- [x] T009 [US1] [US2] [US3] Build the compiled LangGraph `StateGraph` (`route_mode -> rewrite_query -> retrieve_legal_context -> assess_evidence -> generate_tutor_answer <-> verify_citations -> abstain -> finalize_turn`), Mermaid exporter, and `TutorAgentService` facade in `src/boe_study_agent/graph/workflow.py` (depends on T003, T005, T006, T007, T008)

---

## Phase 3: User Story 4 — FastAPI v1 Endpoints & CLI Extensions (Priority: P2)

- [x] T010 [P] [US4] Implement FastAPI v1 request/response schemas in `src/boe_study_agent/api/schemas.py`
- [x] T011 [US4] Implement `AppContainer` and FastAPI lifespan wiring (Postgres pool, checkpointer, retriever, ingestion service, TutorAgentService) in `src/boe_study_agent/api/dependencies.py` (depends on T009)
- [x] T012 [US4] Implement FastAPI v1 router & app (`/api/v1/health`, `/api/v1/graph/mermaid`, `/api/v1/tutor/chat`, `/api/v1/threads/{thread_id}/history`, `/api/v1/runs/{run_id}`, `/api/v1/corpus/stats`, `/api/v1/corpus/documents`, `/api/v1/corpus/ingest/upload`, `/api/v1/corpus/ingest/path`, `/api/v1/corpus/jobs`) with strict path-traversal & upload validation in `src/boe_study_agent/api/app.py` (depends on T010, T011)
- [x] T013 [US1] [US4] Extend `src/boe_study_agent/cli.py` with `boe-agent ask` (single/multi-turn Tutor from terminal) and `boe-agent serve` (Uvicorn FastAPI server)

---

## Phase 4: Verification & Quality Gates

- [x] T014 [P] Add offline unit tests for evidence gate and citation verifier in `tests/unit/test_grounding_and_citations.py`
- [x] T015 [P] Add offline LangGraph tests covering grounded answer, multi-turn rewrite, single retry on hallucinated `chunk_id`, fail-closed abstention, and node trace capture in `tests/unit/test_langgraph_tutor.py`
- [x] T016 [P] Add offline FastAPI v1 contract tests (health secret-redaction, chat, thread history, Mermaid, path traversal rejection, invalid upload rejection, async job status) in `tests/unit/test_api_v1_contracts.py`
- [x] T017 Add live PostgreSQL 16 (`5435`) integration test verifying `PostgresSaver` persistence across graph rebuilds, `agent_runs` trace persistence, and `/api/v1/tutor/chat` in `tests/integration/test_postgres_checkpointer_and_tutor.py`
- [x] T018 Run `uv run ruff check .`, offline `uv run pytest -m "not integration"`, live Postgres `uv run pytest -m integration`, and live local Ollama smoke test (`boe-agent ask`)
