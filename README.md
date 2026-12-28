# legal-rag-agent

[![CI](https://github.com/XiscoB/legal-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/XiscoB/legal-rag-agent/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c3c3c.svg)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Stateful **LangGraph** agent for **verifiable legal RAG and adaptive domain assessment**, demonstrated on a demanding real-world statutory corpus: public Spanish consolidated legislation (**BOE** / **DOUE**) and the official **AGE C1** (*Cuerpo General Administrativo*) regulatory blueprint.

Designed from scratch with **Spec-Driven Development** ([GitHub Spec Kit](specs/)) to showcase production-grade AI Engineering patterns for high-stakes compliance and legal knowledge systems: hierarchical statutory chunking, temporal regulatory validity (`vigente = true`), persistent PostgreSQL 16 checkpointing, hybrid vector + lexical RRF retrieval, zero-hallucination citation verification with mandatory abstention, and reproducible automated evaluations.

---

## Why Spanish Statutory Law (BOE / AGE C1) as the Reference Domain?

Generic toy RAG demos break down on real legislation. Spanish consolidated statutes (BOE) and the official INAP AGE C1 domain blueprint enforce hard, measurable engineering constraints:

- **Deep nested hierarchy & multi-hundred-page PDFs:** `Libro > Título > Capítulo > Sección > Artículo > Disposición > Anexo`, repetitive BOE/DOUE headers/footers, and front Table of Contents pages that pollute naive splitters.
- **Temporal validity & superseding reforms:** Laws are amended frequently; retrieval must filter out superseded versions (`vigente = false`) while preserving historical auditability.
- **Strict verifiable grounding:** Legal answers require exact statute + article citations and **mandatory abstention** when the corpus does not support a claim.
- **Complex domain rules for adaptive assessment:** Official weighted topic distributions across 6 regulatory blocks (B1–B6), negative marking (`-1/3`), and multi-question applied administrative case scenarios (*Supuesto Práctico*, restricted to Blocks II–V). See [docs/age-c1-exam-blueprint.md](docs/age-c1-exam-blueprint.md).

---

## Key Capabilities

- **Unified Stateful LangGraph Agent (3 Orchestrated Modes):**
  1. **Verifiable Legal Tutor (`tutor`)**: Multi-turn legal Q&A with PostgreSQL checkpointing (`langgraph-checkpoint-postgres`), automatic follow-up query rewriting, two-layer mandatory abstention (deterministic score gate + semantic sufficiency check), and a cyclical post-generation citation verifier (`verify_citations`) that retries once on invalid chunk IDs or fails closed to abstention.
  2. **Adaptive Assessment & Case Simulator (`exam`)**: Supports **Practice** (immediate question-by-question grading with 4-option distractor rationales), **Weighted Simulacro** (official INAP Part 1 distribution: 40 legal B1–B5 + 30 IT B6, configurable `-1/3` penalty, `0` blank, dual `/50` cutoff and `/10` scoring), and **Supuesto Práctico** (generates an applied ministerial administrative case narrative restricted to Blocks II–V plus chained questions verified against exact statutory chunks).
  3. **Persistent Mastery Tracking & Weak-Spot Review (`review`)**: Tracks accuracy and Laplace-smoothed mastery per `(law_code, article)` in PostgreSQL, computes a weighted domain readiness index, and generates targeted reinforcement sessions from active (`vigente = true`) chunks of the user's lowest-mastery articles.
- **Large Legal PDF Ingestion Pipeline (Benchmarked on 39 Real PDFs / 3,007 Pages):**
  - Pluggable `DocumentParser` interface: fast CPU-friendly **PyMuPDF** (`pymupdf`) by default, with optional lazy-loaded **Docling** (`uv sync --extra docling`) for scanned PDFs or complex tables.
  - Cleans repetitive BOE/DOUE running headers & footers and strips front Table of Contents (`ÍNDICE` / `Sumario`) pages before chunking.
  - Spanish legal hierarchy chunker (`Libro > Título > Capítulo > Sección > Artículo > Disposición > Anexo`) with oversized-article paragraph splitting and structured fallbacks for syllabus scope guides (`source_type = "syllabus_scope"`) and user notes (`source_type = "private_notes"`).
  - Strict **SHA-256 idempotency**, **multi-block tagging (`blocks TEXT[]`)** so cross-cutting laws (e.g., Ley 40/2015 in both B1 and B3) are embedded once, atomic **regulatory validity superseding (`vigente = true -> false`)**, batched embeddings, and persistent job progress tracking (`ingestion_jobs`).
- **Verifiable Hybrid Legal RAG:** PostgreSQL 16 + `pgvector` (HNSW cosine) + accent-insensitive Spanish full-text search (`public.boe_unaccent` + GIN `tsvector` with weighted `citation_label`/`hierarchy_path`) fused with **Reciprocal Rank Fusion (RRF)** and filtered `WHERE vigente = true` by default.
- **100% Local-First & Adaptive Model Portability:** Runs free locally with **Ollama** (`bge-m3` + `qwen2.5:7b-instruct`), or points via server-side `.env` variables to any LAN server (`Ollama`, `llama.cpp`, `vLLM`) or OpenAI-compatible cloud API — with adaptive HTTP 400 fallback when strict/reasoning models reject `temperature` or `response_format`.
- **Zero-Build Web UI:** Served directly by **FastAPI** at `GET /`, light/dark theme (`color-scheme: light dark` + `light-dark()`), zero Node/npm build step, zero `innerHTML` DOM sinks, and zero browser-side API key inputs.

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
