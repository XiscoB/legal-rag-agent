---

description: "Actionable, dependency-ordered task list for Spec 001 — Legal PDF Ingestion and Hybrid Retrieval Core"
---

# Tasks: Legal PDF Ingestion and Hybrid Retrieval Core

**Input**: Design documents from `/specs/001-legal-pdf-ingestion-and-hybrid-rag/`
**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/cli-and-services.md`, `quickstart.md`

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Maps task to User Story (`[US1]`, `[US2]`, `[US3]`, `[US4]`)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Package entry points, settings, core Pydantic schemas, and public BOE sample excerpts.

- [x] T001 Register CLI script entry point `boe-agent = "boe_study_agent.cli:main"` in `pyproject.toml`
- [x] T002 [P] Implement server-side `Settings` configuration (`pydantic-settings`) in `src/boe_study_agent/config.py`
- [x] T003 [P] Implement shared domain models (`SourceType`, `UnitType`, `ParsedPage`, `ParsedDocument`, `ChunkDraft`, `LegalDocumentRecord`, `IngestionProgressEvent`, `IngestionJobRecord`, `RetrievalResult`) in `src/boe_study_agent/schemas.py`
- [x] T004 [P] Add lightweight official public BOE sample excerpts (`sample_docs/1. B1 - Constitución Española/ce_1978_extracto.txt`, `sample_docs/5. B3 - Procedimiento (39 + 40)/ley_39_2015_extracto.txt`, `sample_docs/5. B3 - Procedimiento (39 + 40)/ley_40_2015_extracto.txt`, `sample_docs/5. B3 - Procedimiento (39 + 40)/alcance.txt`)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: PostgreSQL 16 + `pgvector` + Spanish `unaccent` schema and repository foundation required by all user stories.

- [x] T005 Implement idempotent PostgreSQL DDL (`vector`, `unaccent`, `public.boe_unaccent`, `legal_documents`, `legal_chunks` with HNSW + GIN `tsv`, `ingestion_jobs`) in `src/boe_study_agent/db/schema.py`
- [x] T006 Implement `LegalCorpusRepository` (document SHA-256 lookup, multi-block `blocks[]` merge, atomic `vigente = FALSE` superseding, bulk chunk insertion, corpus stats, and `ingestion_jobs` lifecycle persistence) in `src/boe_study_agent/db/repository.py` (depends on T003, T005)
- [x] T007 [P] Create package `__init__.py` exports for `src/boe_study_agent/db/`, `src/boe_study_agent/ingestion/`, `src/boe_study_agent/ingestion/parsers/`, `src/boe_study_agent/models/`, and `src/boe_study_agent/retrieval/`

**Checkpoint**: Database schema and repository layer ready for User Stories 1–4.

---

## Phase 3: User Story 4 — Local-First & Adaptive Model & Parser Configuration (Priority: P2, foundational for US1/US3)

**Goal**: Pluggable `DocumentParser` (`PyMuPDF` default + lazy optional `Docling`) and configurable local/cloud `EmbeddingClient` + `ChatModelClient` with adaptive HTTP 400 fallback.

**Independent Test**: Offline unit tests verify default Ollama config, batched embeddings, HTTP 400 omission of `temperature`/`response_format`, `PyMuPDFParser` extraction, and graceful `ParserUnavailableError` when `docling` extra is missing.

- [x] T008 [P] [US4] Implement `DocumentParser` protocol, `ParserUnavailableError`, and `EmptyDocumentError` in `src/boe_study_agent/ingestion/parsers/base.py`
- [x] T009 [P] [US4] Implement `PyMuPDFParser` (plus plain text/Markdown reader) in `src/boe_study_agent/ingestion/parsers/pymupdf_parser.py`
- [x] T010 [P] [US4] Implement lazy-loaded optional `DoclingParser` in `src/boe_study_agent/ingestion/parsers/docling_parser.py`
- [x] T011 [US4] Implement parser factory in `src/boe_study_agent/ingestion/parsers/factory.py` (depends on T008, T009, T010)
- [x] T012 [P] [US4] Implement `EmbeddingClient` and `ChatModelClient` protocols plus deterministic `MockEmbeddingClient` and `MockChatClient` in `src/boe_study_agent/models/base.py`
- [x] T013 [P] [US4] Implement `OllamaEmbeddingClient` and `OpenAICompatEmbeddingClient` with batching and dimension validation in `src/boe_study_agent/models/embeddings.py`
- [x] T014 [P] [US4] Implement `OpenAICompatChatClient` with adaptive HTTP 400 omission of `temperature`/`response_format` and LangChain-compatible factory helper in `src/boe_study_agent/models/chat.py`
- [x] T015 [US4] Implement model provider factories (`create_embedding_client`, `create_chat_client`) in `src/boe_study_agent/models/factory.py` (depends on T002, T012, T013, T014)

---

## Phase 4: User Story 1 & User Story 2 — Legal PDF Cleaning, Structure-Aware Chunking, Multi-Block Idempotency & Validity Versioning (Priority: P1) 🎯 MVP

**Goal**: Parse block-organized BOE/DOUE PDFs, `alcance.txt` guides, and private notes; strip `ÍNDICE` and BOE/DOUE footers; chunk by Spanish legal hierarchy with fallback; ingest idempotently by SHA-256 with multi-block tagging, atomic `vigente = TRUE` superseding, batched embeddings, and persistent job progress.

**Independent Test**: Offline unit tests verify TOC stripping, footer cleaning, Spanish/DOUE legal hierarchy chunking, oversized article splitting, `alcance.txt` fallback chunking, block inference, and SHA-256/validity state transitions; dry-run `inspect-pdf` validates real consolidated BOE PDFs.

- [x] T016 [P] [US1] Implement recursive file discovery, block code/label extraction, and `source_type` classification (`boe_official`, `syllabus_scope`, `private_notes`) in `src/boe_study_agent/ingestion/discovery.py`
- [x] T017 [P] [US1] Implement BOE/DOUE text cleaner (`ÍNDICE`/`Sumario` skipping, dotted-leader filtering, BOE & DOUE footer stripping, `law_code` and `law_title` extraction) in `src/boe_study_agent/ingestion/cleaner.py`
- [x] T018 [US1] Implement Spanish legal hierarchy chunker (`Libro > Título > Capítulo > Sección > Artículo > Disposición > Anexo`, oversized article paragraph splitting with context prefix, and heading/window fallback for `alcance.txt` and private notes) in `src/boe_study_agent/ingestion/chunker.py` (depends on T003, T017)
- [x] T019 [US1] [US2] Implement `IngestionService` orchestrating discovery, parsing, cleaning, chunking, SHA-256 deduplication, multi-block merging, atomic `vigente` superseding, batched embeddings, and persistent `ingestion_jobs` progress reporting in `src/boe_study_agent/ingestion/service.py` (depends on T006, T011, T015, T016, T018)

---

## Phase 5: User Story 3 — Hybrid Vector + Spanish Lexical Retrieval with RRF & CLI (Priority: P1)

**Goal**: Accent-insensitive Spanish hybrid retrieval (`pgvector` HNSW + `tsvector`/`boe_unaccent` GIN + RRF fusion) with `vigente = TRUE` default filtering, block/law/source filters, and complete CLI.

**Independent Test**: Offline RRF unit tests plus live PostgreSQL 16 (`5435`) integration tests verify exact-article, unaccented Spanish, conceptual, multi-block filtered, and historical vs active queries.

- [x] T020 [P] [US3] Implement Reciprocal Rank Fusion (`fuse_rrf`) and score normalization helpers in `src/boe_study_agent/retrieval/rrf.py`
- [x] T021 [US3] Implement `HybridRetriever` executing filtered vector and Spanish `boe_unaccent` lexical queries in PostgreSQL and fusing results via RRF in `src/boe_study_agent/retrieval/hybrid.py` (depends on T003, T006, T012, T020)
- [x] T022 [US1] [US2] [US3] Implement CLI (`init-db`, `ingest`, `stats`, `search`, `inspect-pdf`) in `src/boe_study_agent/cli.py` (depends on T002, T005, T006, T011, T015, T019, T021)

---

## Phase 6: Verification, Tests & Polish

**Purpose**: Comprehensive offline unit/contract tests, live PostgreSQL 16 integration tests on port `5435`, real BOE PDF dry-run validation, and `ruff` quality gate.

- [x] T023 [P] Add shared pytest fixtures in `tests/conftest.py`
- [x] T024 [P] Add unit tests for BOE/DOUE cleaning, `ÍNDICE` stripping, and metadata extraction in `tests/unit/test_cleaner_and_metadata.py`
- [x] T025 [P] Add unit tests for Spanish legal hierarchy chunker, oversized article splitting, and `alcance.txt` fallback in `tests/unit/test_legal_chunker.py`
- [x] T026 [P] Add unit tests for recursive discovery, block inference, and `source_type` classification in `tests/unit/test_discovery.py`
- [x] T027 [P] Add unit tests for `PyMuPDFParser`, `DoclingParser` unavailable error, RRF fusion, and adaptive HTTP 400 fallback in `tests/unit/test_parsers_and_models.py`
- [x] T028 Add PostgreSQL 16 (`5435`) integration test suite verifying schema, SHA-256 idempotency, multi-block tagging, atomic `vigente` superseding, `ingestion_jobs`, and Spanish hybrid RRF retrieval on `sample_docs/` in `tests/integration/test_postgres_ingestion_and_retrieval.py`
- [x] T029 Run `uv run ruff check .`, offline `uv run pytest -m "not integration"`, live Docker Postgres (`5435`) `uv run pytest -m integration`, and `boe-agent inspect-pdf` against real consolidated BOE & DOUE PDFs (CE 1978, Ley 39/2015, LCSP 274pp, AI Act 144pp)
