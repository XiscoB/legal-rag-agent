# Quickstart Validation Guide: Spec 003

**Feature**: `003-exam-simulator-and-study-progress`

## 1. Offline Verification

```powershell
uv run ruff check .
uv run pytest -m "not integration" -v
```

Expected: All Spec 001 + 002 + 003 unit/graph/scoring/API tests pass offline.

## 2. Live PostgreSQL 16 (`5435`, isolated `boe_study_test`) Integration Verification

```powershell
docker compose up -d
uv run pytest -m integration -v
```

Expected: Verifies `exam_sessions`, `exam_questions`, and `article_mastery` tables, Practice immediate grading, Simulacro `-1/3` scoring, weak-spot ranking, and targeted Weak-Spot Review session generation.

## 3. Live Local Ollama Study Smoke Test (Block 5)

```powershell
uv run boe-agent exam --block B3 --mode practice --questions 2 --difficulty medio
uv run boe-agent progress
```
