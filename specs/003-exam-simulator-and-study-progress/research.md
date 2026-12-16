# Research & Architectural Decisions: Spec 003

**Feature**: `003-exam-simulator-and-study-progress`
**Date**: 2026-12-16

## 1. Unified Multi-Mode LangGraph `StateGraph` (`tutor` | `exam` | `review`)

- **Decision**: Extend the existing compiled `StateGraph` in `src/boe_study_agent/graph/workflow.py` so `route_mode` branches into three clean pipelines sharing the same `StudyAgentState`, PostgreSQL checkpointer (`PostgresSaver`), and `agent_runs` trace recorder:
  - `tutor` → `rewrite_query -> retrieve_legal_context -> assess_evidence -> generate_tutor_answer <-> verify_citations -> abstain -> finalize_turn`
  - `exam` → `select_exam_sources -> generate_exam_question <-> verify_exam_question -> finalize_turn`
  - `review` → `analyze_weak_spots -> select_exam_sources -> generate_exam_question <-> verify_exam_question -> finalize_turn`
- **Rationale**: Showcases a genuine multi-branch, stateful, self-correcting LangGraph architecture where every mode (Tutor, Exam Generator, Weak-Spot Review) is visible in a single unified Mermaid diagram and emits uniform node-level traces in `agent_runs`.
- **Alternatives considered**: Separate independent graphs per mode (fragments Mermaid visualization and duplicates trace/checkpointer plumbing).

## 2. One-Article-Per-Question Grounding & Distractor Quality

- **Decision**: Generate each 4-option (`A`/`B`/`C`/`D`) exam question from **one primary active (`vigente = true`) legal chunk** at a time (plus optional `alcance.txt` scope note for the active block), rather than asking a local 7B model to generate 10 questions in a single massive JSON response.
- **Rationale**: Local 7B models (`qwen2.5:7b-instruct`) produce dramatically higher legal accuracy, tighter distractor explanations, and near-100% valid JSON when focused on one article per call, and our `verify_exam_question` cyclical retry node can cleanly verify/retry each question independently without throwing away 9 good questions if 1 fails.
- **Alternatives considered**: Single-shot N-question JSON batch (high JSON truncation rate and cross-article confusion on 7B models).

## 3. Official AGE C1 Scoring Formula & Mastery Metric

- **Decision**:
  - Exam scoring: `raw_score = correct_count - (wrong_count * penalty)` (default `penalty = 1/3 ≈ 0.3333`, configurable per session, `blank = 0.0`), `score_over_10 = max(0.0, round((raw_score / total_questions) * 10.0, 2))`.
  - Article mastery (`article_mastery`): tracks `attempts`, `correct_count`, `wrong_count`, `blank_count`, `accuracy_pct = round(correct_count / attempts * 100, 1)`, and Laplace-smoothed `mastery_score = round((correct_count + 0.5) / (attempts + 1.0) * 100.0, 1)` so an article missed `0/4` (`10.0`) ranks weaker than an article missed `0/1` (`25.0`), while both rank far below `4/4` (`90.0`).
- **Rationale**: Pure raw accuracy ties `0/1` with `0/5`; Laplace smoothing naturally prioritizes repeatedly missed articles for targeted review while keeping `accuracy_pct` human-intuitive in the UI.

## 4. Answer-Key Non-Leakage Contract

- **Decision**: Separate internal persisted `ExamQuestionRecord` (full solution + explanations) from public API view `ExamQuestionView`: when `selected_option is None` AND `session.status != "completed"`, `correct_option`, `is_correct`, `explanation`, and `option_explanations` are serialized as `None`. Once the question is answered (in Practice) or the session is submitted (in Simulacro), the full solution and per-option explanations are returned.
- **Rationale**: Prevents accidental spoiler leakage in browser network responses during mock exams while keeping the UI logic simple in Spec 004.
