# legal-rag-agent

[![CI](https://github.com/XiscoB/legal-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/XiscoB/legal-rag-agent/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab.svg)](https://www.python.org/downloads/release/python-3120/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c3c3c.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL 16 + pgvector](https://img.shields.io/badge/Postgres%2016-pgvector%20%2B%20FTS-336791.svg)](https://github.com/pgvector/pgvector)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e.svg)](LICENSE)

**Stateful LangGraph agent for verifiable legal RAG and adaptive domain assessment**, demonstrated on a demanding real-world statutory corpus: public Spanish consolidated legislation (**BOE** / **DOUE**) and the official **AGE C1** (*Cuerpo General Administrativo*) regulatory blueprint.

Built from scratch with **Spec-Driven Development** ([GitHub Spec Kit](specs/)) to showcase production-grade AI Engineering patterns for high-stakes compliance and legal knowledge systems: hierarchical statutory chunking, temporal regulatory validity (`vigente = true`), persistent PostgreSQL 16 checkpointing, hybrid vector + lexical RRF retrieval, zero-hallucination citation verification with mandatory abstention, and reproducible automated evaluations.

---

## Engineering Highlights (At a Glance)

- **Stateful Multi-Mode LangGraph Orchestration:** Single unified `StateGraph` (`tutor`, `exam`, `review`) backed by `langgraph-checkpoint-postgres` for persistent multi-turn threads and per-node execution telemetry (`agent_runs`).
- **Zero-Hallucination Grounding Gate:** Two-layer abstention (deterministic vector/RRF threshold + semantic check) plus a cyclical `verify_citations` node that retries once on invalid chunk IDs and fails closed to abstention (`0%` fabricated citations in evals).
- **Hybrid Legal Retrieval in PostgreSQL 16:** Combines `pgvector` HNSW cosine similarity with accent-insensitive Spanish full-text search (`public.boe_unaccent` + GIN `tsvector`), fused via **Reciprocal Rank Fusion (RRF)** and scoped to `vigente = true`.
- **Real Statutory PDF Ingestion (Benchmarked on 39 PDFs / 3,007 Pages):** Pluggable `PyMuPDF` / optional `Docling` parsers, BOE/DOUE header/footer & `ÍNDICE` stripping, Spanish legal hierarchy chunking, SHA-256 idempotency, multi-block deduplication (`blocks TEXT[]`), and atomic validity superseding.
- **Reproducible Automated Evals & Live Postgres CI:** Real local evaluation run achieving **`100%` Recall@1, `100%` Recall@5, `1.0` MRR, `0%` fabricated citations, and `100%` abstention accuracy**, plus GitHub Actions running both offline contract/security suites and live `pgvector/pgvector:pg16` integration tests.
- **100% Local-First, Cloud-Portable & Zero-Build UI:** Runs free with local **Ollama** (`bge-m3` + `qwen2.5:7b-instruct`) or switches via server-side `.env` to any LAN/cloud OpenAI-compatible API with adaptive HTTP 400 fallback; FastAPI serves a responsive light/dark Web UI with zero Node build step, zero `innerHTML`, and zero browser-side API keys.

---

## Web UI Preview (Dark & Light Modes)

### 1. Verifiable Legal Tutor with BOE Citation Proof & 7-Node LangGraph Trace Inspector
![Verifiable Legal Tutor in Dark Mode showing BOE citation hierarchy, RRF/vector scores, and 7-node LangGraph trace inspector](docs/screenshots/tutor-verified-trace.png)

### 2. Adaptive Assessment & Applied Case Simulator (*Supuesto Práctico*)
![Adaptive Exam Simulator in Light Mode showing an applied ministerial case study, weighted domain profile, and verified questions](docs/screenshots/exam-supuesto-practico.png)

---

## Architecture & Unified LangGraph Topology

```mermaid
flowchart TD
    START([START]) --> route_mode

    %% Legal Tutor branch
    route_mode -->|tutor| rewrite_query
    rewrite_query --> retrieve_legal_context
    retrieve_legal_context --> assess_evidence
    assess_evidence -->|sufficient| generate_tutor_answer
    assess_evidence -->|insufficient| abstain
    generate_tutor_answer --> verify_citations
    verify_citations -->|valid| finalize_turn
    verify_citations -->|retry_once| generate_tutor_answer
    verify_citations -->|failed_or_abstain| abstain
    abstain --> finalize_turn

    %% Exam, Supuesto Practico & Weak-Spot Review branches
    route_mode -->|exam| select_exam_sources
    route_mode -->|review| analyze_weak_spots
    analyze_weak_spots -->|has_weak_spots| select_exam_sources
    analyze_weak_spots -->|no_weak_spots| finalize_turn
    select_exam_sources -->|supuesto_practico| generate_case_scenario
    select_exam_sources -->|standard_quiz| generate_exam_question
    select_exam_sources -->|no_sources| finalize_turn
    generate_case_scenario --> generate_exam_question
    generate_exam_question --> verify_exam_question
    verify_exam_question -->|next_or_retry| generate_exam_question
    verify_exam_question -->|done| finalize_turn

    finalize_turn --> END([END])
```

All LangGraph node transitions, per-node millisecond timings, retrieval scores (`vector`, `lexical`, `rrf`), and verified citations are persisted locally in PostgreSQL (`agent_runs` + `langgraph-checkpoint-postgres` tables) and inspectable directly inside the Web UI. Optional LangSmith tracing can be toggled via `.env`.

---

## Why Spanish Statutory Law (BOE / AGE C1) as the Reference Domain?

Generic toy RAG demos break down on real legislation. Spanish consolidated statutes (BOE) and the official INAP AGE C1 domain blueprint enforce hard, measurable engineering constraints:

- **Deep nested hierarchy & multi-hundred-page PDFs:** `Libro > Título > Capítulo > Sección > Artículo > Disposición > Anexo`, repetitive BOE/DOUE running headers/footers, and front Table of Contents pages (`ÍNDICE` / `Sumario`) that corrupt naive splitters.
- **Temporal validity & superseding reforms:** Laws are amended frequently; ingestion atomically marks superseded versions `vigente = false` while retrieval filters `WHERE vigente = true` by default and preserves historical auditability.
- **Strict verifiable grounding:** Legal responses require exact statute + article citations and **mandatory abstention** when the indexed corpus does not support a claim.
- **Complex domain rules for adaptive assessment:** Official weighted topic distributions across 6 regulatory blocks (B1–B6), configurable negative marking (`-1/3`), Laplace-smoothed per-article mastery tracking, and multi-question applied administrative case scenarios (*Supuesto Práctico*, restricted to Blocks II–V). See [docs/age-c1-exam-blueprint.md](docs/age-c1-exam-blueprint.md).

---

## Automated Evaluation Results (Real Local Run)

Measured directly by running `uv run python -m evals.run_evals` against PostgreSQL 16 + `pgvector` and local **Ollama (`bge-m3` + `qwen2.5:7b-instruct`)** over the committed Spanish BOE golden dataset ([evals/golden_dataset.json](evals/golden_dataset.json), 16 cases across CE 1978, Ley 39/2015, Ley 40/2015, off-topic queries, and unloaded Spanish laws). Full machine-readable report: [evals/results/latest_eval.json](evals/results/latest_eval.json).

| Metric | Measured Result | Scope |
| :--- | :---: | :--- |
| **Retrieval `Recall@1`** (exact law + article) | **100.0%** (`11/11`) | In-corpus Spanish & unaccented queries |
| **Retrieval `Recall@5`** (exact law + article) | **100.0%** (`11/11`) | In-corpus Spanish & unaccented queries |
| **Retrieval `MRR`** | **1.0000** | Exact `(law_code, article_number)` match |
| **Grounded Answer Rate** | **100.0%** (`11/11`) | Tutor mode (`qwen2.5:7b-instruct`) |
| **Verified Citation Rate** | **100.0%** (`0%` fabricated) | Post-generation `verify_citations` gate |
| **Exact Expected-Article Citation Rate** | **100.0%** (`11/11`) | Tutor cites the exact expected BOE article |
| **Abstention Accuracy** | **100.0%** (`5/5`) | 2 off-topic + 3 unloaded laws (LCSP, TREBEP, LGP) |
| **Practice MCQ Verification** | **3/3 verified** | 4 distinct options + per-option rationale + `chunk_id` |
| **Supuesto Práctico Verification** | **2/2 verified** | Ministerial narrative generated; `B1`/`B6` excluded |

---

## REST API Surface (FastAPI v1)

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` · `GET /api/v1/health` · `GET /api/v1/graph/mermaid` | Zero-build Web UI, redacted runtime health, and live LangGraph Mermaid topology |
| `POST /api/v1/tutor/chat` · `GET /api/v1/threads/{thread_id}/history` | Stateful multi-turn Legal Tutor with verified citations, trace, and Postgres history |
| `POST /api/v1/exam/sessions` · `POST /api/v1/exam/sessions/{id}/answer` · `.../submit` | Practice, Weighted Simulacro, and *Supuesto Práctico* generation with `409` double-answer guard & INAP grading |
| `GET /api/v1/progress/summary` · `POST /api/v1/review/session` | Per-block readiness index, Laplace-smoothed weak articles, and targeted review sessions |
| `GET /api/v1/corpus/documents` · `POST /api/v1/corpus/upload` · `POST /api/v1/corpus/ingest` | Corpus browser, safe upload validation (50 MB / path-traversal guard), and background ingestion jobs |

---

## Quickstart (100% Local & Free)

### 1. Prerequisites

- Python **3.12** managed with [`uv`](https://docs.astral.sh/uv/)
- **Docker** (PostgreSQL 16 + `pgvector` runs on host port **`5435`** to avoid collisions with default local Postgres instances)
- **Ollama** running locally with:
  ```bash
  ollama pull bge-m3
  ollama pull qwen2.5:7b-instruct
  ```

### 2. Install & Start PostgreSQL 16 (`5435`)

```bash
uv sync --python 3.12
cp .env.example .env
docker compose up -d
uv run legal-rag-agent init-db
```

*(Optional OCR/complex table parser extra: `uv sync --python 3.12 --extra docling` and set `PDF_PARSER_BACKEND=docling` in `.env`.)*

### 3. Corpus Layout & Copyright Hygiene

To keep the public repository lightweight and strictly copyright-compliant, large PDFs and third-party materials are **gitignored**:

- **`sample_docs/`** — Small official public BOE excerpts (~10 KB) committed for reproducible offline/integration tests, GitHub Actions CI, and `evals/`.
- **`data/boe_pdfs/`** — Drop downloaded official consolidated BOE PDFs from [boe.es](https://www.boe.es/) here (optionally organized by domain block folders like `1. B1 - Constitución Española/`, `5. B3 - Procedimiento (39 + 40)/`, plus optional `alcance.txt` scope guides). See [data/boe_pdfs/README.md](data/boe_pdfs/README.md).
- **`user_docs/`** — Drop any private or proprietary notes here for local-only ingestion (`source_type = "private_notes"`). Never tracked by git. See [user_docs/README.md](user_docs/README.md).

### 4. Ingest & Launch the Web UI

```bash
# Ingest the included public BOE sample corpus (or your own `data/boe_pdfs` folder)
uv run legal-rag-agent ingest sample_docs

# Launch FastAPI + zero-build Web UI on http://127.0.0.1:8000
uv run legal-rag-agent serve --port 8000
```

### 5. Useful CLI Commands

```bash
uv run legal-rag-agent stats
uv run legal-rag-agent search "plazo recurso de alzada acto expreso" --block B3
uv run legal-rag-agent ask "¿Cuál es el plazo para interponer el recurso de alzada?" --block B3 --thread session-1 --show-trace
uv run legal-rag-agent exam --mode supuesto_practico --questions 3 --difficulty medio --show-trace
uv run legal-rag-agent progress
uv run legal-rag-agent inspect-pdf "sample_docs/5. B3 - Procedimiento (39 + 40)/ley_39_2015_extracto.txt"
```

---

## Remote LAN or Cloud Model Configuration (`.env`)

All provider settings live strictly server-side in `.env` (never in the browser):

```env
# Example: LAN vLLM / llama.cpp / Ollama server or OpenAI-compatible cloud endpoint
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=http://192.168.1.50:8000/v1
LLM_MODEL=Qwen/Qwen2.5-14B-Instruct
LLM_API_KEY=your-server-side-key
```

If an endpoint returns HTTP `400` rejecting `temperature` or `response_format`, `OpenAICompatChatClient` automatically strips the unsupported parameter, retries immediately, and caches the downgrade.

---

## Testing, Linting & CI

```bash
# Linter
uv run ruff check .

# Offline unit, LangGraph, FastAPI contract, and Web UI security tests (no Docker/Ollama needed)
uv run pytest -m "not integration" -v

# Live PostgreSQL 16 + pgvector + LangGraph PostgresSaver integration tests (uses isolated boe_study_test DB)
uv run pytest -m integration -v

# Full automated Spanish BOE evaluation suite
uv run python -m evals.run_evals
```

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs both the offline lint/unit/security suite and the live `pgvector/pgvector:pg16` integration suite on every push and pull request.

---

## Spec-Driven Development History

This project was built incrementally through 5 GitHub Spec Kit specifications:
1. [001-legal-pdf-ingestion-and-hybrid-rag](specs/001-legal-pdf-ingestion-and-hybrid-rag/spec.md)
2. [002-langgraph-tutor-and-grounding](specs/002-langgraph-tutor-and-grounding/spec.md)
3. [003-exam-simulator-and-study-progress](specs/003-exam-simulator-and-study-progress/spec.md)
4. [004-study-web-ui-and-corpus-manager](specs/004-study-web-ui-and-corpus-manager/spec.md)
5. [005-evals-ci-and-portfolio-polish](specs/005-evals-ci-and-portfolio-polish/spec.md)

## License

MIT License — Copyright (c) 2026 **XiscoB**. See [LICENSE](LICENSE).
