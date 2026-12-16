# Feature Specification: AGE C1 Exam Simulator, Grounded Grader, and Weak-Spot Study Progress

**Feature Branch**: `003-exam-simulator-and-study-progress`

**Created**: 2026-12-16

**Status**: Approved

**Input**: User description: "Extend the stateful LangGraph agent with an authentic Spanish INAP AGE C1 Exam Simulator & Grader supporting official block weighting profiles (Part 1 70-question split 40 legal B1-B5 + 30 IT B6, Part 2 practical case blocks B2-B5, uniform, and custom weights), three study session modes (Practice with immediate feedback, Simulacro weighted mock exam with -1/3 penalty and 0-50 / 0-10 scoring, and Supuesto Práctico with a generated ministerial case narrative and chained applied questions), plus PostgreSQL study progress tracking per law/article with weighted AGE C1 readiness and targeted weak-spot review sessions."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Practice Mode: Question-by-Question AGE C1 Quiz with Immediate Citation Feedback (Priority: P1)

An AGE C1 candidate starts a **Practice** session filtered by study block (e.g., `B3`), specific law (`BOE-A-2015-10565`), or difficulty (`facil` / `medio` / `dificil`). The LangGraph agent selects active (`vigente = true`) legal articles (respecting `alcance.txt` block scope notes when available), generates a verified 4-option (`A`/`B`/`C`/`D`) official-style question grounded in an exact chunk, hides the solution until answered, and upon receiving the candidate's answer (or blank skip) immediately grades it, cites the exact BOE law + article/paragraph, and explains why the correct option is right and why each of the other three distractors is wrong.

**Why this priority**: Immediate question-by-question practice is fast on local 7B models and directly reinforces exact legal deadlines, exceptions, and terminology.

**Independent Test**: Can be fully tested offline with deterministic mock chat/retrieval providers verifying question structural validation, hidden answers prior to submission, immediate grading with `-1/3` penalty, and option-by-option explanations, plus live verification against PostgreSQL 16 (`5435`) and Ollama `qwen2.5:7b-instruct`.

**Acceptance Scenarios**:

1. **Given** an indexed corpus containing active BOE articles in block `B3`, **When** a candidate creates a `practice` session for `block="B3"`, `num_questions=3`, `difficulty="medio"`, **Then** the agent generates 3 grounded 4-option questions drawn from distinct active articles, returns them without exposing `correct_option` or `explanation`, and records the session in PostgreSQL.
2. **Given** an unanswered practice question, **When** the candidate submits option `"B"`, **Then** the grader scores it (`+1` if correct, `-penalty` if wrong, `0` if blank), reveals `correct_option`, exact citation (`law_code`, `citation_label`, `hierarchy_path`, page range), and per-option explanations for `A`, `B`, `C`, and `D`, and updates the candidate's mastery record for that `(law_code, article)` in PostgreSQL.
3. **Given** an LLM generates a malformed question (missing option `D`, duplicate option text, invalid `correct_option`, or missing distractor explanations), **When** the LangGraph `verify_exam_question` node validates it, **Then** the graph retries generation once with corrective feedback and skips/replaces the candidate chunk if it still fails validation (never storing a broken question).

---

### User Story 2 - Weighted Simulacro & Official *Supuesto Práctico* (INAP Scoring & Block Weights) (Priority: P1)

An AGE C1 candidate wants realistic exam simulations matching the real **INAP** structure documented
in `docs/age-c1-exam-blueprint.md`:
- **Weighted Simulacro (`simulacro`)**: Selects `N` questions respecting realistic official block
  weights — defaulting to **Part 1 (`age_c1_parte1`: 42.86% B6 + 57.14% B1–B5 split as B1 12.14%,
  B2 7.14%, B3 14.29%, B4 13.57%, B5 10.00%)** with automatic renormalization over currently
  indexed blocks, plus `age_c1_parte2`, `uniform`, and `custom_weights` overrides.
- **Practical Case Study (`supuesto_practico`)**: Selects active articles exclusively from **Blocks
  II–V** (`age_c1_parte2`: B3 35%, B4 30%, B5 25%, B2 10%), generates a cohesive realistic Spanish
  ministerial case narrative (`case_scenario` with characters, dates, procedures, contracts, staff
  situations, and budget facts), and generates `N` chained 4-option applied questions grounded in
  both the case narrative and the exact BOE articles.
Both modes hide answer keys until submission, apply official `-1/3` wrong-answer penalty (`+1`
correct, `0` blank), and report both **INAP 0–50 score** (showing whether the `25.00` cutoff was
cleared) and **0–10 score** (floored at `0.0`).

**Why this priority**: Spanish AGE C1 exams heavily weight Block VI (42.9% of Part 1) and evaluate
applied legal reasoning through interwoven ministerial case studies (Part 2); matching real INAP
weights and case-study format makes practice genuinely exam-accurate.

**Independent Test**: Can be fully tested offline verifying exact block-quota allocation across all
profiles (including partial-corpus renormalization), case-scenario generation + chained question
verification, official scoring math (`raw_score`, `score_over_50`, `passed_cutoff_25`,
`score_over_10`), blank handling, and answer-key non-leakage prior to submission.

**Acceptance Scenarios**:

1. **Given** all 6 blocks (`B1`–`B6`) are indexed and a candidate starts a 20-question `simulacro`
   with `exam_profile="age_c1_parte1"`, **When** source chunks are allocated, **Then** block counts
   follow the official INAP proportions (~8–9 questions from `B6` and ~11–12 across `B1`–`B5`
   proportional to `12.14/7.14/14.29/13.57/10.00`).
2. **Given** only block `B3` is currently indexed in PostgreSQL, **When** a candidate starts a
   `simulacro` with `exam_profile="age_c1_parte1"`, **Then** the allocator automatically
   renormalizes weights over available blocks (`B3 = 100%`) and builds the session cleanly without
   failing.
3. **Given** a candidate starts a `supuesto_practico` session (`num_questions=5`), **When** the
   LangGraph `exam` branch executes, **Then** it restricts candidate articles strictly to Blocks
   II–V (`B1` and `B6` excluded), generates a coherent Spanish ministerial `case_scenario`, produces
   5 applied 4-option questions tied to that scenario and verified against exact `chunk_id`s, and
   scores submission on both the **0–50 INAP scale** (`>= 25.0` pass indicator) and **0–10 scale**.
4. **Given** a 6-question `simulacro` with `penalty = 1/3`, **When** the candidate gets 4 correct,
   1 wrong, and 1 blank, **Then** `raw_score = 3.6667`, `score_over_10 = 6.11`, `score_over_50 =
   30.56`, and `passed_cutoff_25 = true`; if 0 correct and 3 wrong, `raw_score = -1.0`,
   `score_over_10 = 0.0`, `score_over_50 = 0.0`, and `passed_cutoff_25 = false`.

---

### User Story 3 - Persistent Study Progress and Targeted Weak-Spot Review Sessions (Priority: P1)

As the candidate completes Practice questions and Simulacros over days or weeks, PostgreSQL persists every answer and maintains live mastery metrics per `(law_code, article)`. The candidate inspects their progress dashboard (overall accuracy, average score over 10, mastery per block and law, ranked weak spots) and launches a **Targeted Weak-Spot Review** session via LangGraph `mode = "review"` that specifically pulls their lowest-mastery articles and builds a focused study summary + reinforcement quiz.

**Why this priority**: Turning raw exam history into an adaptive spaced/weak-spot study loop is what makes this a practical AGE C1 study companion and a true stateful AI agent.

**Independent Test**: Can be fully tested by recording mixed correct/wrong answers across multiple articles in PostgreSQL, verifying weak-spot ranking (`accuracy_pct ASC, wrong_count DESC`), and running `POST /api/v1/review/session` to confirm the generated review questions target the weakest articles with explicit selection reasons.

**Acceptance Scenarios**:

1. **Given** a candidate answered `Ley 39/2015, art. 47` wrongly 3 times (0/3, 0%) and `Ley 39/2015, art. 122` correctly 3 times (3/3, 100%), **When** querying `GET /api/v1/progress/weak-spots`, **Then** `Ley 39/2015, art. 47` ranks ahead of `art. 122` with accurate attempt, error, blank, and accuracy counts.
2. **Given** recorded weak articles in PostgreSQL, **When** the candidate triggers `POST /api/v1/review/session` (optionally filtered by `block` or `law_code`), **Then** LangGraph routes through `mode = "review"` (`analyze_weak_spots -> generate_exam_question <-> verify_exam_question`), generates a reinforcement quiz strictly grounded in those weak articles' active (`vigente = true`) chunks, and returns a concise Spanish diagnosis explaining which weak articles are being reinforced and why.
3. **Given** a brand-new candidate with zero recorded answers (or 100% accuracy across all attempted articles), **When** requesting a weak-spot review, **Then** the agent responds cleanly with a helpful Spanish message explaining there are no weak spots yet (never returning a 500 error).

---

### Edge Cases

- **Insufficient indexed chunks for requested `num_questions`**: If a student asks for 20 questions on a narrow `law_code` that only has 4 active articles, the generator caps the session cleanly to the available distinct active chunks (up to 4) and reports the actual count rather than repeating identical articles or failing.
- **Re-answering an already answered question or re-submitting a completed session**: Answering an already graded question returns HTTP `409 Conflict` (preventing score manipulation or double-counting in `article_mastery`); re-submitting a completed session returns the finalized result idempotently or HTTP `409`.
- **Law reform invalidates an old chunk (`vigente = false`)**: Weak-spot review queries resolve weak `(law_code, article_number)` against currently **active (`vigente = true`)** chunks so review sessions always test the up-to-date consolidated text rather than a repealed revision.
- **Empty corpus or block with 0 indexed documents**: Creating an exam session on an empty block returns a clean HTTP `400` with an actionable Spanish message prompting the user to ingest that block first.
- **Syllabus scope exclusions (`alcance.txt`)**: When a `block` has an indexed `syllabus_scope` document, the prompt includes relevant scope notes so the generator focuses on examinable content and avoids explicitly excluded titles (such as Ley 40/2015 Titles I–III when practicing Block 3).

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST extend the existing LangGraph `StateGraph` (`route_mode`) to support `mode = "exam"` and `mode = "review"` alongside `mode = "tutor"`, keeping all modes inspectable in the live Mermaid topology and local `agent_runs` trace log.
- **FR-002**: System MUST implement grounded 4-option (`A`/`B`/`C`/`D`) AGE C1 question generation driven by active (`vigente = true`) legal chunks, supporting configurable `difficulty` (`facil` | `medio` | `dificil`), `block`, `law_code`, and optional `topic` focus, while incorporating block `syllabus_scope` (`alcance.txt`) hints when available.
- **FR-003**: System MUST implement a deterministic `verify_exam_question` LangGraph node validating 4 distinct options `A`–`D`, valid `correct_option`, non-empty citation binding to the exact source `chunk_id`, and non-empty option-by-option explanations (`A`, `B`, `C`, `D`), with a bounded 1-retry self-correction edge before rejecting/skipping malformed output.
- **FR-004**: System MUST support **Practice** (`practice`, immediate question-by-question grading), **Weighted Simulacro** (`simulacro`, N-question block using `exam_profile` in `age_c1_parte1` | `age_c1_parte2` | `uniform` or `custom_weights` with automatic renormalization over loaded blocks), and **Supuesto Práctico** (`supuesto_practico`, generating a Spanish ministerial case narrative restricted to Blocks II–V plus chained applied 4-option questions grounded in exact BOE chunks), hiding answer keys and explanations for unanswered questions until graded.
- **FR-005**: System MUST implement deterministic official INAP AGE C1 exam scoring: `+1.0` per correct answer, `-penalty` per wrong answer (configurable, defaulting to `1/3` = `0.3333`), `0.0` per blank answer, transparent `raw_score`, `score_over_10 = max(0.0, round(raw_score / total_questions * 10, 2))`, `score_over_50 = max(0.0, round(raw_score / total_questions * 50, 2))`, and `passed_cutoff_25 = (score_over_50 >= 25.0)`.
- **FR-006**: System MUST persist exam sessions (`exam_sessions`, including `exam_profile`, `block_weights_json`, `case_scenario`, `score_over_50`, `passed_cutoff_25`), generated questions and student responses (`exam_questions`), and per-article mastery aggregates (`article_mastery`) in PostgreSQL 16 (port `5435`).
- **FR-007**: System MUST atomically update `article_mastery` keyed by `(law_code, article_key)` whenever questions are graded, and expose a **Weighted AGE C1 Readiness Score** (`weighted_readiness_pct`) alongside per-law and per-block accuracy in `/api/v1/progress/summary`.
- **FR-008**: System MUST implement weak-spot analysis ranking articles by weakness (`accuracy_pct` / `mastery_score` ascending, `wrong_count` descending) with optional `block` and `law_code` filters, and a targeted **Weak-Spot Review** workflow (`mode = "review"`) that generates reinforcement questions strictly from the active (`vigente = true`) chunks of those weak articles.
- **FR-009**: System MUST expose versioned FastAPI v1 endpoints for exam session creation/listing/retrieval, single-question answering, batch simulacro submission, progress summary, weak-spot listing, and weak-spot review session generation.
- **FR-010**: System MUST extend the CLI (`boe-agent`) with `boe-agent exam` (interactive terminal Practice/Simulacro runner) and `boe-agent progress` (summary and weak spots table).

### Key Entities *(include if feature involves data)*

- **ExamSession (`exam_sessions`)**: Stores session metadata (`id`, `session_type`, `status`, `block`, `law_code`, `difficulty`, `penalty_per_wrong`, `total_questions`, `correct_count`, `wrong_count`, `blank_count`, `raw_score`, `score_over_10`, `started_at`, `completed_at`).
- **ExamQuestion (`exam_questions`)**: Stores one grounded 4-option question (`id`, `session_id`, `question_index`, `chunk_id`, `law_code`, `law_title`, `article_number`, `citation_label`, `hierarchy_path`, `page_start`, `page_end`, `difficulty`, `stem`, `options`, `correct_option`, `explanation`, `option_explanations`, `selected_option`, `is_correct`, `answered_at`).
- **ArticleMastery (`article_mastery`)**: Stores persistent mastery per `(law_code, article_key)` (`law_code`, `law_title`, `article_key`, `citation_label`, `blocks`, `attempts`, `correct_count`, `wrong_count`, `blank_count`, `accuracy_pct`, `mastery_score`, `last_answered_at`, `last_was_correct`).
- **WeakSpotReviewPlan**: Structured output of `mode = "review"` pairing weak-article diagnostics (`citation_label`, `accuracy_pct`, `wrong_count`, `reason`) with a freshly generated targeted `ExamSession`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of persisted exam questions pass structural and citation verification (4 distinct options `A`–`D`, valid `correct_option`, exact `chunk_id` pointing to an active `vigente = true` legal chunk, and non-empty explanations for all 4 options).
- **SC-002**: Official AGE C1 scoring (`+1`, `-1/3`, `0` blank, floor at `0.0` for `score_over_10`) is 100% exact across all boundary combinations (all correct, all wrong, all blank, mixed).
- **SC-003**: Unanswered questions returned by API endpoints leak `0%` of answer keys (`correct_option = null`, `explanation = null`, `option_explanations = null`) until answered or submitted.
- **SC-004**: Weak-spot review sessions select `100%` of their source chunks from the candidate's lowest-mastery active (`vigente = true`) articles in PostgreSQL when weak spots exist.
- **SC-005**: All offline unit/contract tests (scoring, question verification, LangGraph `exam`/`review` routing, FastAPI exam/progress endpoints) and live PostgreSQL 16 (`boe_study_test`, port `5435`) integration tests pass with `ruff check .` clean (0 errors).

## Assumptions

- Generating large mock exams (e.g., 20 questions) with a local 7B model takes proportionally more wall-clock time (~3–8s per question); Spec 003 supports clean `num_questions` bounds (`1..30`, default `5` for simulacro and `3` for practice) and Spec 004 UI will show clear loading progress while generating a session.
- Single-user local study scope (matching Constitution Non-Goals: no multi-tenant auth layer needed).
