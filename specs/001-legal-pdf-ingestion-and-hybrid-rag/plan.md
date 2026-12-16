# Implementation Plan: Legal PDF Ingestion and Hybrid Retrieval Core

**Branch**: `001-legal-pdf-ingestion-and-hybrid-rag` | **Date**: 2026-12-16 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-legal-pdf-ingestion-and-hybrid-rag/spec.md`

## Summary

Build the foundational legal ingestion, persistence, model-provider, and hybrid retrieval core for
`boe-study-agent`. The system parses multi-hundred-page Spanish BOE and EU DOUE legal PDFs through
a pluggable `DocumentParser` interface (fast `pymupdf` default + optional lazy-loaded `docling`
extra), strips front Table of Contents (`ÍNDICE`) and repetitive headers/footers, chunks by Spanish
legal hierarchy (`Libro > Título > Capítulo > Sección > Artículo > Disposición` with heading
fallback for `alcance.txt` syllabus guides and private notes), enforces SHA-256 idempotency,
multi-block tagging (`blocks TEXT[]`), and atomic `vigente = true` superseding in PostgreSQL 16 +
`pgvector` (port `5435`), embeds in configurable batches with persistent job progress tracking, and
executes accent-insensitive Spanish hybrid retrieval (`pgvector` HNSW + `tsvector`/`unaccent` GIN +
RRF fusion) backed by local-first Ollama and adaptive OpenAI-compatible clients.

## Technical Context

**Language/Version**: Python 3.12 (`uv`, pinned via `.python-version`)

**Primary Dependencies**: `pymupdf`, `pymupdf4llm`, `psycopg[binary,pool]`, `pgvector`, `pydantic`, `pydantic-settings`, `httpx`, optional `[docling]` extra

**Storage**: PostgreSQL 16 with `pgvector` and `unaccent` extensions on host port `5435` (`docker-compose.yml`)

**Testing**: `pytest` (offline unit/contract tests + `integration` marker for live PostgreSQL 16), `ruff check .`

**Target Platform**: Local Windows/Linux developer workstations and Linux CI runners (GitHub Actions)

**Project Type**: Modular Python package (`src/boe_study_agent`) with CLI (`boe-agent`) and reusable services for Specs `002`–`004`

**Performance Goals**: Parse and structure-chunk a 300+ page consolidated BOE/DOUE PDF in <15 seconds on CPU; batch embeddings with continuous progress reporting

**Constraints**: 100% local zero-cost default (Ollama `bge-m3` + `qwen2.5:7b-instruct`), zero copyrighted materials in git, offline CI without GPU/Ollama/API keys

**Scale/Scope**: Real AGE C1 corpus of ~40 PDFs (~3,000+ pages, ~5,000–12,000 legal chunks) across 11 study block folders

## Constitution Check

*GATE: Checked pre-design and post-design against `.specify/memory/constitution.md`.*

- [x] **I. Verifiable Legal Grounding**: Retrieval returns transparent scores (`vector_score`, `lexical_score`, `rrf_score`) and supports evidence thresholds for downstream abstention.
- [x] **II. Exact Spanish Legal Citations**: Every `LegalChunk` stores `law_code`, `law_title`, `unit_type`, `article_number`, `citation_label`, `hierarchy_path`, and `page_start`–`page_end`.
- [x] **III. Stateful LangGraph Orchestration**: Clean service boundaries and LangChain-ready model config prepare seamless wiring into Spec 002's LangGraph state graph.
- [x] **IV. Structure-Aware Large PDF Ingestion**: Pluggable `DocumentParser` (`PyMuPDFParser` default + lazy `DoclingParser` extra), BOE/DOUE cleaner, hierarchy chunker, batched embeddings, and persistent `ingestion_jobs`.
- [x] **V. Idempotency & Regulatory Validity**: `UNIQUE (sha256)`, multi-block `blocks[]` merging, atomic `vigente = FALSE` superseding, and default SQL `WHERE d.vigente = TRUE`.
- [x] **VI. Local-First & Adaptive Portability**: Ollama defaults (`bge-m3` / `qwen2.5:7b-instruct`), server-side `.env` configuration, and adaptive HTTP 400 omission of `temperature` / `response_format`.
- [x] **VII. Copyright Hygiene**: Real PDFs stay in gitignored `data/boe_pdfs/` and `user_docs/`; only small official public BOE excerpts enter `sample_docs/`.
- [x] **VIII. Offline-Testable & Clean CI**: Deterministic `MockEmbeddingClient`, `MockChatClient`, offline unit/contract tests, and PostgreSQL integration tests on port `5435`.

## Project Structure

### Documentation (this feature)

```text
specs/001-legal-pdf-ingestion-and-hybrid-rag/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   └── cli-and-services.md
├── checklists/
│   └── requirements.md
└── tasks.md
```

### Source Code (repository root)

```text
src/boe_study_agent/
├── __init__.py
├── config.py
├── schemas.py
├── cli.py
├── db/
│   ├── __init__.py
│   ├── schema.py
│   └── repository.py
├── ingestion/
│   ├── __init__.py
│   ├── cleaner.py
│   ├── chunker.py
│   ├── discovery.py
│   ├── service.py
│   └── parsers/
│       ├── __init__.py
│       ├── base.py
│       ├── pymupdf_parser.py
│       ├── docling_parser.py
│       └── factory.py
├── models/
│   ├── __init__.py
│   ├── base.py
│   ├── embeddings.py
│   ├── chat.py
│   └── factory.py
└── retrieval/
    ├── __init__.py
    ├── rrf.py
    └── hybrid.py

sample_docs/
├── README.md
├── 1. B1 - Constitución Española/
│   └── ce_1978_extracto.txt
└── 5. B3 - Procedimiento (39 + 40)/
    ├── ley_39_2015_extracto.txt
    ├── ley_40_2015_extracto.txt
    └── alcance.txt

tests/
├── conftest.py
├── unit/
│   ├── test_cleaner_and_metadata.py
│   ├── test_legal_chunker.py
│   ├── test_discovery.py
│   ├── test_parsers.py
│   ├── test_rrf.py
│   └── test_model_clients.py
└── integration/
    └── test_postgres_ingestion_and_retrieval.py
```

**Structure Decision**: Single cohesive Python package under `src/boe_study_agent/` with clear domain subpackages (`db`, `ingestion`, `models`, `retrieval`) so Spec 002 (`graph/`, `api/`) and Spec 004 (`web/`) slot cleanly alongside without reorganizing existing modules.

## Complexity Tracking

No constitution violations. All components map directly to explicit functional requirements and constitution principles.
