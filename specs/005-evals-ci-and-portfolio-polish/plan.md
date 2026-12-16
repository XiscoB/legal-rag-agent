# Implementation Plan: Automated Evals Suite, GitHub Actions CI, and Portfolio Documentation

**Branch**: `005-evals-ci-and-portfolio-polish` | **Date**: 2026-12-16 | **Spec**: [spec.md](spec.md)

## Summary

Deliver the final portfolio quality layer: a reproducible Spanish AGE C1 evaluation harness
(`evals/golden_dataset.json` + `evals/run_evals.py`), an automated GitHub Actions CI pipeline
(`.github/workflows/ci.yml`) covering `ruff`, offline tests, and `pgvector/pgvector:pg16`
integration tests, unit tests validating eval metrics, real execution against PostgreSQL 16 +
Ollama, and a comprehensive English `README.md`.

## Project Structure

```text
evals/
├── __init__.py
├── golden_dataset.json
├── run_evals.py
└── results/
    └── latest_eval.json

.github/
└── workflows/
    └── ci.yml

tests/unit/
└── test_evals_metrics.py

README.md
```
