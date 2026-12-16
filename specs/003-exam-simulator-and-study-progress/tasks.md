---

description: "Actionable, dependency-ordered task list for Spec 003 — AGE C1 Exam Simulator, Grounded Grader, and Weak-Spot Study Progress"
---

# Tasks: AGE C1 Exam Simulator, Grounded Grader, and Weak-Spot Study Progress

**Input**: Design documents from `/specs/003-exam-simulator-and-study-progress/`
**Prerequisites**: `spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/exam-and-progress-api.md`

---

## Phase 1: Schema, Domain Models & Scoring Foundation

- [x] T001 Extend `src/boe_study_agent/db/schema.py` with idempotent `exam_sessions`, `exam_questions`, and `article_mastery` tables and indexes
- [x] T002 [P] Add exam, grading, mastery, and weak-spot domain schemas in `src/boe_study_agent/schemas.py`
- [x] T003 [P] Implement official INAP AGE C1 weighting profiles (`age_c1_parte1`, `age_c1_parte2`, `uniform`, `custom_weights`, largest-remainder quota allocation with partial-corpus renormalization), deterministic scoring (`+1`, `-1/3`, `0` blank, `score_over_10`, `score_over_50`, `passed_cutoff_25`), and Laplace mastery + weighted readiness calculation in `src/boe_study_agent/exam/scoring.py`
- [x] T004 [P] Implement post-generation 4-option exam question & citation verifier (`validate_generated_question`) in `src/boe_study_agent/exam/validator.py`
- [x] T005 Add active (`vigente = true`) legal chunk sampling and article lookup helpers (`sample_exam_chunks`, `get_active_chunks_for_articles`) in `src/boe_study_agent/db/repository.py`
- [x] T006 Implement `ExamRepository` (PostgreSQL) and `InMemoryExamRepository` (offline tests) managing `exam_sessions`, `exam_questions`, atomic `article_mastery` updates, weak-spot ranking, and progress summaries in `src/boe_study_agent/db/exam_repository.py` (depends on T001, T002, T003)

---

## Phase 2: User Stories 1, 2 & 3 — Multi-Mode LangGraph (`exam` & `review`) + ExamStudyService (Priority: P1)

- [x] T007 [P] [US1] [US3] Extend `StudyAgentState` in `src/boe_study_agent/graph/state.py` with exam config, candidate source chunks, generated/verified questions, weak spots, and review diagnosis
- [x] T008 [P] [US1] Add Spanish AGE C1 4-option exam question, *Supuesto Práctico* ministerial case narrative (`generate_case_scenario`), applied case-question, and corrective retry prompts in `src/boe_study_agent/graph/prompts.py`
- [x] T009 [US1] [US3] Extend `build_study_agent_graph` in `src/boe_study_agent/graph/workflow.py` with `analyze_weak_spots`, `select_exam_sources` (profile-weighted & B2–B5 restricted for `supuesto_practico`), `generate_case_scenario`, `generate_exam_question`, and cyclical `verify_exam_question` nodes wired into `route_mode` (depends on T004, T005, T006, T007, T008)
- [x] T010 [US1] [US2] [US3] Implement `ExamStudyService` (start practice/simulacro session, answer single question with immediate feedback & `409` guard, batch simulacro submission, progress summary, weak-spot listing, and targeted review session creation) in `src/boe_study_agent/exam/service.py` (depends on T006, T009)

---

## Phase 3: FastAPI v1 Endpoints & CLI Extensions

- [x] T011 [P] [US1] [US2] [US3] Add exam/progress/review API request & response schemas (including spoiler-free `ExamQuestionView`) in `src/boe_study_agent/api/schemas.py`
- [x] T012 [US1] [US2] [US3] Wire `ExamRepository` and `ExamStudyService` into `AppContainer` in `src/boe_study_agent/api/dependencies.py`
- [x] T013 [US1] [US2] [US3] Add `/api/v1/exam/sessions`, `/api/v1/exam/sessions/{id}`, `/api/v1/exam/sessions/{id}/answer`, `/api/v1/exam/sessions/{id}/submit`, `/api/v1/progress/summary`, `/api/v1/progress/weak-spots`, and `/api/v1/review/session` routes in `src/boe_study_agent/api/app.py` (depends on T011, T012)
- [x] T014 [US1] [US3] Extend `src/boe_study_agent/cli.py` with `boe-agent exam` and `boe-agent progress` commands

---

## Phase 4: Verification & Quality Gates

- [x] T015 [P] Add unit tests for AGE C1 scoring (`+1`, `-1/3`, `0` blank, floor `0.0`), Laplace mastery, and question validator in `tests/unit/test_exam_scoring_and_validator.py`
- [x] T016 [P] Add offline LangGraph tests for `mode="exam"` (valid generation, 1-retry self-correction on malformed option, multi-question loop) and `mode="review"` (weak-spot targeting & empty-history fallback) in `tests/unit/test_langgraph_exam_and_review.py`
- [x] T017 [P] Add offline FastAPI v1 contract tests for practice immediate feedback, non-leakage of answer keys before submit, `409` double-answer guard, simulacro `-1/3` scoring, progress summary, and weak-spot review in `tests/unit/test_api_v1_exam_and_progress.py`
- [x] T018 Add live PostgreSQL 16 (`boe_study_test`, port `5435`) integration tests for exam persistence, atomic `article_mastery` updates, weak-spot ranking, and targeted review targeting active `vigente = true` chunks in `tests/integration/test_postgres_exam_and_progress.py`
- [x] T019 Run `uv run ruff check .`, full `uv run pytest -v`, and live Ollama `qwen2.5:7b-instruct` exam generation smoke test against Block 5
