# Feature Specification: Automated Evals Suite, GitHub Actions CI, and Portfolio Documentation

**Feature Branch**: `005-evals-ci-and-portfolio-polish`

**Created**: 2026-12-16

**Status**: Approved

**Input**: User description: "Automated Spanish BOE evaluation suite (Recall@k, MRR, verified citation validity, abstention accuracy, exam question structural validity), GitHub Actions CI running ruff, offline unit/contract tests, and live pgvector/pg16 integration tests, and portfolio-grade English README.md with architecture, LangGraph Mermaid diagram, real measured eval results, local/LAN/cloud setup, and BOE PDF download guide."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Reproducible Automated Legal RAG & Agent Evaluation Suite (Priority: P1)

An AI Engineer or recruiter runs a single command (`uv run python -m evals.run_evals`) against the
committed public BOE `sample_docs/` corpus to measure exact retrieval recall (`Recall@1`,
`Recall@5`, `MRR` by exact law + article), verified citation rate, mandatory abstention accuracy on
both off-topic and unloaded-law queries, and exam question verification rate, outputting a machine-
readable JSON report.

**Independent Test**: Verified by unit tests validating the golden dataset schema & metric
calculations, and by executing a real evaluation run against PostgreSQL 16 (`boe_study_eval`) +
Ollama (`bge-m3` + `qwen2.5:7b-instruct`).

### User Story 2 - Continuous Integration with Live `pgvector/pg16` Service (Priority: P1)

Every push and pull request to `main` automatically runs `ruff check .`, the offline unit/API/UI-
security test suite, and the live PostgreSQL 16 + `pgvector` integration test suite in GitHub
Actions without requiring a GPU or external API keys.

**Independent Test**: Validated locally by running the exact CI commands and verifying workflow
YAML syntax and service configuration.

### User Story 3 - Portfolio-Ready README & Local Corpus Setup Guide (Priority: P1)

A visitor on GitHub (`XiscoB/boe-study-agent`) immediately understands the problem, LangGraph
stateful architecture, INAP AGE C1 exam weighting/Supuesto Práctico capabilities, real measured
evaluation results, zero-cost Ollama setup, LAN/cloud OpenAI-compatible portability, and exactly
where to drop downloaded BOE PDFs (`data/boe_pdfs/`) and private study notes (`user_docs/`).

## Functional Requirements

- **FR-001**: System MUST provide a Spanish golden evaluation dataset (`evals/golden_dataset.json`)
  built strictly on official public BOE excerpts in `sample_docs/` plus out-of-corpus/unloaded-law
  abstention cases.
- **FR-002**: System MUST provide `evals/run_evals.py` computing exact `Recall@1`, `Recall@5`,
  `MRR`, verified citation rate, abstention accuracy, and exam/Supuesto Práctico structural
  validity rate, saving reproducible JSON results to `evals/results/latest_eval.json`.
- **FR-003**: System MUST include `.github/workflows/ci.yml` running `ruff check .`, offline
  `pytest`, and PostgreSQL 16 + `pgvector` integration tests on Python 3.12 (`uv`).
- **FR-004**: `README.md` MUST be written in English, include the real LangGraph Mermaid topology,
  report ONLY real measured metrics from `evals/results/latest_eval.json`, document local/LAN/cloud
  `.env` deployment, and explain clearly where to place BOE PDFs (`data/boe_pdfs/`) and private
  notes (`user_docs/`) to keep the repo lightweight and copyright-clean.

## Success Criteria

- **SC-001**: Real `evals/run_evals.py` completes cleanly against PostgreSQL 16 + Ollama (`bge-m3`
  + `qwen2.5:7b-instruct`) and persists `evals/results/latest_eval.json`.
- **SC-002**: `uv run ruff check .` passes with 0 errors and all offline + integration `pytest` tests
  pass with 0 failures.
- **SC-003**: `git status` confirms zero private notes or heavy local PDFs are tracked in git.
