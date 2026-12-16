# Data Model: Spec 003 — Exam Sessions, Grounded Questions, and Article Mastery

**Feature**: `003-exam-simulator-and-study-progress`
**Database**: PostgreSQL 16 + `pgvector` (port `5435`, DB `boe_study`)

## New PostgreSQL Tables

### 1. `exam_sessions`
| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Session identifier |
| `session_type` | `TEXT` | `NOT NULL CHECK IN ('practice', 'simulacro', 'supuesto_practico', 'weak_review')` | Study mode |
| `exam_profile` | `TEXT` | `NOT NULL DEFAULT 'age_c1_parte1'` | Weighting profile (`age_c1_parte1`, `age_c1_parte2`, `uniform`, `custom`) |
| `block_weights_json` | `JSONB` | `NOT NULL DEFAULT '{}'::jsonb` | Effective renormalized block weights used for this session |
| `case_scenario` | `TEXT` | `NULL` | Ministerial narrative case text for `supuesto_practico` sessions |
| `status` | `TEXT` | `NOT NULL CHECK IN ('in_progress', 'completed')` | Lifecycle state |
| `block` | `TEXT` | `NULL` | Optional AGE C1 block filter |
| `law_code` | `TEXT` | `NULL` | Optional law code filter |
| `topic` | `TEXT` | `NULL` | Optional semantic topic query |
| `difficulty` | `TEXT` | `NOT NULL CHECK IN ('facil', 'medio', 'dificil')` | Requested exam difficulty |
| `penalty_per_wrong` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 0.3333` | Wrong-answer penalty (`1/3` default) |
| `total_questions` | `INTEGER` | `NOT NULL CHECK (total_questions >= 1)` | Number of verified questions |
| `answered_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Questions answered or explicitly skipped |
| `correct_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Correct answers |
| `wrong_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Wrong answers |
| `blank_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Blank/skipped answers |
| `raw_score` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 0.0` | `correct - wrong * penalty` |
| `score_over_10` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 0.0` | `max(0, round(raw_score / total * 10, 2))` |
| `score_over_50` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 0.0` | Official INAP scale `max(0, round(raw_score / total * 50, 2))` |
| `passed_cutoff_25` | `BOOLEAN` | `NOT NULL DEFAULT FALSE` | True when `score_over_50 >= 25.0` |
| `review_summary` | `TEXT` | `NULL` | Spanish diagnosis for `weak_review` sessions |
| `started_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Start timestamp |
| `completed_at` | `TIMESTAMPTZ` | `NULL` | Completion timestamp |

### 2. `exam_questions`
| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Question identifier |
| `session_id` | `UUID` | `NOT NULL REFERENCES exam_sessions(id) ON DELETE CASCADE` | Owning exam session |
| `question_index` | `INTEGER` | `NOT NULL CHECK (question_index >= 0)` | 0-based order within session |
| `chunk_id` | `BIGINT` | `NULL REFERENCES legal_chunks(id) ON DELETE SET NULL` | Exact source legal chunk |
| `law_code` | `TEXT` | `NOT NULL` | Source law code |
| `law_title` | `TEXT` | `NOT NULL` | Source law title |
| `article_number` | `TEXT` | `NULL` | Normalized article/provision number |
| `citation_label` | `TEXT` | `NOT NULL` | Exact citation label (e.g. `Ley 39/2015, art. 122`) |
| `hierarchy_path` | `TEXT` | `NOT NULL` | Structural breadcrumb |
| `page_start` | `INTEGER` | `NOT NULL` | Source page start |
| `page_end` | `INTEGER` | `NOT NULL` | Source page end |
| `blocks` | `TEXT[]` | `NOT NULL DEFAULT '{}'::text[]` | Source document block tags |
| `difficulty` | `TEXT` | `NOT NULL` | Question difficulty |
| `stem` | `TEXT` | `NOT NULL` | Spanish exam question text |
| `options_json` | `JSONB` | `NOT NULL` | `{"A": "...", "B": "...", "C": "...", "D": "..."}` |
| `correct_option` | `CHAR(1)` | `NOT NULL CHECK IN ('A', 'B', 'C', 'D')` | Correct choice |
| `explanation` | `TEXT` | `NOT NULL` | Grounded legal rationale citing exact article |
| `option_explanations_json` | `JSONB` | `NOT NULL` | Per-option explanation for `A`, `B`, `C`, `D` |
| `selected_option` | `CHAR(1)` | `NULL CHECK (selected_option IS NULL OR selected_option IN ('A','B','C','D'))` | Student's selected option (`NULL` if unanswered or blank) |
| `is_blank` | `BOOLEAN` | `NOT NULL DEFAULT FALSE` | True when student explicitly left blank |
| `is_correct` | `BOOLEAN` | `NULL` | Grading result (`NULL` until answered/submitted) |
| `answered_at` | `TIMESTAMPTZ` | `NULL` | Grading timestamp |

**Constraints & Indexes**:
- `UNIQUE (session_id, question_index)`
- `idx_exam_questions_session`: `(session_id, question_index)`
- `idx_exam_questions_law_article`: `(law_code, article_number)`

### 3. `article_mastery`
| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `law_code` | `TEXT` | `NOT NULL` | Canonical law identifier |
| `article_key` | `TEXT` | `NOT NULL` | Normalized `article_number` or fallback `citation_label` |
| `law_title` | `TEXT` | `NOT NULL` | Human law title |
| `citation_label` | `TEXT` | `NOT NULL` | Latest citation label |
| `hierarchy_path` | `TEXT` | `NOT NULL DEFAULT ''` | Structural hierarchy |
| `blocks` | `TEXT[]` | `NOT NULL DEFAULT '{}'::text[]` | Associated study blocks |
| `attempts` | `INTEGER` | `NOT NULL DEFAULT 0` | Total graded appearances (correct + wrong + blank) |
| `correct_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Cumulative correct answers |
| `wrong_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Cumulative wrong answers |
| `blank_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Cumulative blank skips |
| `accuracy_pct` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 0.0` | `round(correct_count / attempts * 100, 1)` |
| `mastery_score` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 50.0` | Laplace-smoothed mastery `0..100` |
| `last_was_correct` | `BOOLEAN` | `NULL` | Most recent outcome |
| `last_answered_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Last graded timestamp |

**Constraints & Indexes**:
- `PRIMARY KEY (law_code, article_key)`
- `idx_article_mastery_weakest`: `(mastery_score ASC, wrong_count DESC, last_answered_at ASC)`
- `idx_article_mastery_blocks_gin`: `USING GIN (blocks)`

## Unified LangGraph Topology (Specs 002 + 003)

```mermaid
flowchart TD
    START([START]) --> route_mode
    route_mode -->|tutor| rewrite_query
    route_mode -->|exam| select_exam_sources
    route_mode -->|review| analyze_weak_spots
    analyze_weak_spots -->|has_weak_spots| select_exam_sources
    analyze_weak_spots -->|no_weak_spots| finalize_turn
    select_exam_sources -->|supuesto_practico| generate_case_scenario
    select_exam_sources -->|standard_quiz| generate_exam_question
    select_exam_sources -->|no_sources| finalize_turn
    generate_case_scenario --> generate_exam_question
    generate_exam_question --> verify_exam_question
    verify_exam_question -->|valid_more_needed| generate_exam_question
    verify_exam_question -->|retry_question| generate_exam_question
    verify_exam_question -->|done| finalize_turn
    rewrite_query --> retrieve_legal_context
    retrieve_legal_context --> assess_evidence
    assess_evidence -->|sufficient| generate_tutor_answer
    assess_evidence -->|insufficient| abstain
    generate_tutor_answer --> verify_citations
    verify_citations -->|valid| finalize_turn
    verify_citations -->|retry_once| generate_tutor_answer
    verify_citations -->|failed_or_abstain| abstain
    abstain --> finalize_turn
    finalize_turn --> END([END])
```
