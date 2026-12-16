# FastAPI v1 Contract Extensions: Spec 003 (Exam Simulator & Study Progress)

**Feature**: `003-exam-simulator-and-study-progress`
**Base Prefix**: `/api/v1`

## 1. Exam Simulator Endpoints

### `POST /api/v1/exam/sessions`
Creates a `practice`, `simulacro`, or `supuesto_practico` exam session using the LangGraph `mode="exam"` branch.
- **Request Body**:
  ```json
  {
    "session_type": "simulacro",
    "exam_profile": "age_c1_parte1",
    "custom_weights": null,
    "num_questions": 10,
    "difficulty": "medio",
    "block": null,
    "law_code": null,
    "topic": null,
    "penalty_per_wrong": 0.3333
  }
  ```
  *(For `session_type="supuesto_practico"`, `exam_profile` defaults to `"age_c1_parte2"` restricting sources to Blocks II–V and generating a ministerial `case_scenario` narrative.)*
- **201 Created Response**: `ExamSessionDetail` (unanswered questions omit `correct_option`, `explanation`, and `option_explanations`).
- **400 Bad Request**: Returned cleanly if no active legal chunks match the requested filters.

### `GET /api/v1/exam/sessions`
Query params: `limit=20`, `session_type` (optional). Returns recent `ExamSessionSummary` records.

### `GET /api/v1/exam/sessions/{session_id}`
Returns `ExamSessionDetail` (hiding solutions for unanswered questions while `status == "in_progress"`, revealing all solutions once answered or `status == "completed"`).

### `POST /api/v1/exam/sessions/{session_id}/answer`
Grades one question immediately (primary endpoint for **Practice** mode).
- **Request Body**:
  ```json
  {
    "question_id": "uuid",
    "selected_option": "B",
    "leave_blank": false
  }
  ```
- **200 Response**: `AnswerFeedbackResponse` containing graded `ExamQuestionView` (with revealed `correct_option`, exact BOE citation, `explanation`, `option_explanations`), updated session running scores (`correct_count`, `wrong_count`, `blank_count`, `raw_score`, `score_over_10`, `status`), and updated `ArticleMasteryRecord`.
- **409 Conflict**: If the question was already graded.

### `POST /api/v1/exam/sessions/{session_id}/submit`
Submits and finalizes a **Simulacro** (or finishes any in-progress session) in one atomic call.
- **Request Body**:
  ```json
  {
    "answers": [
      {"question_id": "uuid-1", "selected_option": "A", "leave_blank": false},
      {"question_id": "uuid-2", "selected_option": null, "leave_blank": true}
    ]
  }
  ```
  *(Any question omitted from `answers` is treated as blank = `0.0`.)*
- **200 Response**: `ExamSessionSubmissionResult` containing finalized `ExamSessionDetail` (all answers & explanations revealed), `by_law_breakdown`, and updated `ArticleMasteryRecord` entries.

## 2. Study Progress & Weak-Spot Review Endpoints

### `GET /api/v1/progress/summary`
Returns `StudyProgressSummary`:
- `total_sessions`, `completed_sessions`, `total_answered`, `total_correct`, `total_wrong`, `total_blank`
- `overall_accuracy_pct`, `weighted_readiness_pct` (using official INAP Part 1 weights renormalized over attempted blocks), `average_score_over_10`, `average_score_over_50`
- `by_law`: list of `{law_code, law_title, attempts, correct_count, wrong_count, accuracy_pct}`
- `by_block`: list of `{block, official_weight, attempts, correct_count, wrong_count, accuracy_pct}`
- `weak_spots`: top 10 weakest `ArticleMasteryRecord` items

### `GET /api/v1/progress/weak-spots`
Query params: `block`, `law_code`, `limit=15`, `max_accuracy_pct=85.0`. Returns ranked `list[ArticleMasteryRecord]`.

### `POST /api/v1/review/session`
Invokes LangGraph `mode="review"` to analyze weak spots and build a targeted reinforcement session.
- **Request Body**:
  ```json
  {
    "num_questions": 5,
    "difficulty": "medio",
    "block": null,
    "law_code": null,
    "penalty_per_wrong": 0.3333
  }
  ```
- **200 Response**: `WeakSpotReviewResponse`:
  - `has_weak_spots: bool`
  - `diagnosis: str` (Spanish summary of targeted weak articles or friendly message if none exist yet)
  - `targeted_articles: list[ArticleMasteryRecord]`
  - `session: ExamSessionDetail | null`
  - `trace: list[TraceStep]`
