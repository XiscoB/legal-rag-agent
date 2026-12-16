# Tasks: Automated Evals Suite, GitHub Actions CI, and Portfolio Documentation

- [x] T001 Create Spanish AGE C1 golden dataset over public BOE `sample_docs/` in `evals/golden_dataset.json`
- [x] T002 Implement reproducible evaluation runner (`Recall@1`, `Recall@5`, `MRR`, citation validity, abstention accuracy, exam validity) in `evals/run_evals.py`
- [x] T003 [P] Add unit tests for eval metric calculation and golden dataset integrity in `tests/unit/test_evals_metrics.py`
- [x] T004 [P] Add GitHub Actions CI workflow (lint, offline tests, live `pgvector/pgvector:pg16` integration job) in `.github/workflows/ci.yml`
- [x] T005 Run `uv run python -m evals.run_evals` against real PostgreSQL 16 (`boe_study_eval`) + Ollama (`bge-m3` + `qwen2.5:7b-instruct`) and persist `evals/results/latest_eval.json`
- [x] T006 Author portfolio-grade English `README.md` embedding real measured eval results, LangGraph Mermaid diagram, INAP exam blueprint link, and local BOE PDF / `user_docs/` setup guide
- [x] T007 Run final `uv run ruff check .`, full `uv run pytest -v`, verify git hygiene, and commit Spec 005
