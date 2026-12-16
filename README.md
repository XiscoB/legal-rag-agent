# boe-study-agent

[![CI](https://github.com/XiscoB/boe-study-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/XiscoB/boe-study-agent/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c3c3c.svg)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Stateful **LangGraph** study agent and verifiable Spanish legal RAG assistant built for **AGE C1** (*Cuerpo General Administrativo de la Administración del Estado — Ingreso Libre*) civil service exam preparation, grounded in official **BOE** (*Boletín Oficial del Estado*) and **DOUE** consolidated legislation.

Built cleanly from scratch using **Spec-Driven Development** ([GitHub Spec Kit](specs/)) as a practical daily study workbench and an AI Engineering portfolio project showcasing stateful multi-mode **LangGraph** orchestration, PostgreSQL 16 checkpointing, large legal PDF ingestion, hybrid vector + Spanish lexical retrieval, and verifiable automated evaluations.

---

## Key Capabilities

- **Unified Stateful LangGraph Agent (3 Real Study Modes):**
  1. **Legal Tutor (`tutor`)**: Multi-turn legal Q&A with PostgreSQL checkpointing (`langgraph-checkpoint-postgres`), automatic follow-up query rewriting, two-layer mandatory abstention (deterministic score gate + semantic sufficiency check), and a cyclical post-generation citation verifier (`verify_citations`) that retries once on invalid IDs or fails closed to abstention.
  2. **AGE C1 Exam Simulator & Grader (`exam`)**: Supports **Practice** (immediate question-by-question feedback with 4-option distractor explanations), **Weighted Simulacro** (official INAP Part 1 split: 40 legal B1–B5 + 30 IT B6, configurable `-1/3` penalty, `0` blank, dual `/50` cutoff and `/10` scoring), and **Supuesto Práctico** (generates a realistic Spanish ministerial administrative case narrative restricted to Blocks II–V plus chained applied questions verified against exact BOE chunks). See [docs/age-c1-exam-blueprint.md](docs/age-c1-exam-blueprint.md).
  3. **Persistent Study Progress & Weak-Spot Review (`review`)**: Tracks accuracy and Laplace-smoothed mastery per `(law_code, article)` in PostgreSQL, computes an INAP-weighted AGE C1 readiness index, and generates targeted reinforcement quizzes from active (`vigente = true`) chunks of the candidate's weakest articles.
- **Large Legal PDF Ingestion Pipeline (Audited on 39 Real PDFs / 3,007 Pages):**
  - Pluggable `DocumentParser` interface: fast CPU-friendly **PyMuPDF** (`pymupdf`) by default, with optional lazy-loaded **Docling** (`uv sync --extra docling`) for scanned PDFs or dense tables.
  - Cleans repetitive BOE/DOUE running headers & footers and strips front Table of Contents (`ÍNDICE` / `Sumario`) entries before chunking.
  - Spanish legal hierarchy chunker (`Libro > Título > Capítulo > Sección > Artículo > Disposición > Anexo`) with oversized-article paragraph splitting and structured fallback for `alcance.txt` syllabus scope guides (`source_type = "syllabus_scope"`) and private notes (`source_type = "private_notes"`).
  - Strict **SHA-256 idempotency**, **multi-block tagging (`blocks TEXT[]`)** so shared laws (e.g., Ley 40/2015 in both B1 and B3) are embedded once, atomic **regulatory validity superseding (`vigente = true -> false`)**, batched embeddings, and persistent job progress tracking (`ingestion_jobs`).
- **Verifiable Hybrid Legal RAG:** PostgreSQL 16 + `pgvector` (HNSW cosine) + accent-insensitive Spanish full-text search (`public.boe_unaccent` + GIN `tsvector` with weighted `citation_label`/`hierarchy_path`) fused with **Reciprocal Rank Fusion (RRF)** and filtered `WHERE vigente = true` by default.
- **100% Local-First & Adaptive Model Portability:** Runs free locally with **Ollama** (`bge-m3` + `qwen2.5:7b-instruct`), or points via server-side `.env` variables to any LAN server (`Ollama`, `llama.cpp`, `vLLM`) or OpenAI-compatible cloud API — with adaptive HTTP 400 fallback when strict/reasoning models reject `temperature` or `response_format`.
- **Zero-Build Study Web UI:** Served directly by **FastAPI** at `GET /`, light/dark theme (`color-scheme: light dark` + `light-dark()`), zero Node/npm build step, zero `innerHTML` DOM sinks, and zero browser-side API key inputs.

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

## Quickstart (100% Local & Free)

### 1. Prerequisites

- Python **3.12** managed with [`uv`](https://docs.astral.sh/uv/)
- **Docker** (PostgreSQL 16 + `pgvector` runs on host port **`5435`** to avoid collisions with local Postgres on `5432`/`5433`/`5434`)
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
uv run boe-agent init-db
```

*(Optional OCR/complex table parser extra: `uv sync --python 3.12 --extra docling` and set `PDF_PARSER_BACKEND=docling` in `.env`.)*

### 3. Place Your Official BOE PDFs & Private Notes (Copyright Hygiene)

To keep the public repository lightweight and strictly copyright-compliant, large PDFs and third-party academy notes are **gitignored**:

- **`data/boe_pdfs/`** — Download official consolidated BOE PDFs from [boe.es](https://www.boe.es/) (optionally organized by AGE C1 block folders like `1. B1 - Constitución Española/`, `5. B3 - Procedimiento (39 + 40)/`, plus optional `alcance.txt` scope guides) and drop them here. See [data/boe_pdfs/README.md](data/boe_pdfs/README.md).
- **`user_docs/`** — Drop any private or copyrighted academy study notes here for local-only ingestion (`source_type = "private_notes"`). Never tracked by git. See [user_docs/README.md](user_docs/README.md).
- **`sample_docs/`** — Small official public BOE excerpts committed for reproducible tests, CI, and `evals/`.

### 4. Ingest & Launch the Web UI

```bash
# Ingest your local BOE folder (or start with `sample_docs`)
uv run boe-agent ingest data/boe_pdfs

# Launch FastAPI + zero-build Spanish Web UI on http://127.0.0.1:8000
uv run boe-agent serve --port 8000
```

### 5. Useful CLI Commands

```bash
uv run boe-agent stats
uv run boe-agent search "plazo recurso de alzada acto expreso" --block B3
uv run boe-agent ask "¿Cuál es el plazo para interponer el recurso de alzada?" --block B3 --thread study-1 --show-trace
uv run boe-agent exam --mode supuesto_practico --questions 3 --difficulty medio --show-trace
uv run boe-agent progress
uv run boe-agent inspect-pdf "data/boe_pdfs/5. B3 - Procedimiento (39 + 40)/BOE-A-2015-10565-consolidado.pdf"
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
