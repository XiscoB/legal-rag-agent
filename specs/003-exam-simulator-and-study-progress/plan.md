# Implementation Plan: AGE C1 Exam Simulator, Grounded Grader, and Weak-Spot Study Progress

**Branch**: `003-exam-simulator-and-study-progress` | **Date**: 2026-12-16 | **Spec**: [spec.md](spec.md)

## Summary

Extend the unified **LangGraph** `StateGraph` (`route_mode`) with two new real study modes —
`mode = "exam"` (grounded 4-option AGE C1 question generator + cyclical `verify_exam_question`
validator) and `mode = "review"` (weak-spot analyzer + targeted reinforcement quiz planner) — backed
by three new PostgreSQL 16 tables (`exam_sessions`, `exam_questions`, `article_mastery`),
deterministic official AGE C1 scoring (`+1`, `-1/3`, `0` blank, floored `/10`), FastAPI v1 exam &
progress endpoints, and CLI `boe-agent exam` / `boe-agent progress` commands.

## Technical Context

**Language/Version**: Python 3.12 (`uv`)

**Primary Dependencies**: `langgraph`, `fastapi`, `pydantic`, `psycopg`, `pgvector` (zero new dependencies required)

**Storage**: PostgreSQL 16 + `pgvector` on port `5435` (`exam_sessions`, `exam_questions`, `article_mastery`)

**Testing**: `pytest` (offline unit/graph/scoring/API tests + live Postgres `boe_study_test` integration tests), `ruff check .`

## Constitution Check

- [x] **I & II. Groundedness & Exact Spanish Legal Citations**: Every question is generated from one active (`vigente = true`) legal chunk, verified post-generation against its `chunk_id`, and explains all 4 options citing the exact law and article.
- [x] **III. Unified LangGraph Orchestration & Traceability**: `exam` and `review` live inside the same compiled `StateGraph`, visible in `/api/v1/graph/mermaid` and persisted in `agent_runs`.
- [x] **V. Regulatory Validity**: Both Exam generation and Weak-Spot Review resolve chunks exclusively with `WHERE d.vigente = TRUE`.
- [x] **VI & VIII. Local-First & Offline Testable**: One-article-per-call generation works reliably on local `qwen2.5:7b-instruct`; all scoring, verification, graph routing, and API endpoints are tested offline with mocks.

## Project Structure

```text
src/boe_study_agent/
├── db/
│   ├── schema.py              # Add exam_sessions, exam_questions, article_mastery DDL
│   ├── repository.py          # Add active chunk selection helpers (by block/law/article)
│   └── exam_repository.py     # ExamRepository + InMemoryExamRepository (sessions, answers, mastery)
├── exam/
│   ├── __init__.py
│   ├── scoring.py             # Deterministic AGE C1 scoring (+1, -1/3, 0 blank) & Laplace mastery
│   ├── validator.py           # Post-generation 4-option question & citation verifier
│   └── service.py             # ExamStudyService orchestrating LangGraph exam/review + grading
├── graph/
│   ├── state.py               # Extend StudyAgentState with exam & weak_spots fields
│   ├── prompts.py             # Add Spanish AGE C1 exam generator & retry prompts
│   └── workflow.py            # Add analyze_weak_spots, select_exam_sources, generate_exam_question, verify_exam_question
├── api/
│   ├── schemas.py             # Add exam, submission, progress, and review Pydantic models
│   ├── dependencies.py        # Wire ExamRepository & ExamStudyService into AppContainer
│   └── app.py                 # Add /api/v1/exam/*, /api/v1/progress/*, /api/v1/review/session
└── cli.py                     # Add `boe-agent exam` and `boe-agent progress`

tests/
├── unit/
│   ├── test_exam_scoring_and_validator.py
│   ├── test_langgraph_exam_and_review.py
│   └── test_api_v1_exam_and_progress.py
└── integration/
    └── test_postgres_exam_and_progress.py
```

## Complexity Tracking

No constitution violations and zero new third-party dependencies.
