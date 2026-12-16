# Research & Architectural Decisions: Spec 001

**Feature**: `001-legal-pdf-ingestion-and-hybrid-rag`
**Date**: 2026-12-16

## 1. Dual PDF Parser Architecture (PyMuPDF Default + Optional Docling)

- **Decision**: Define a clean `DocumentParser` protocol returning structured page records (`ParsedPage(page_number, text, is_toc_candidate)`) and document metadata. Implement `PyMuPDFParser` (`pymupdf` / `pymupdf4llm`) as the fast default backend and `DoclingParser` as a lazy-imported optional backend enabled via `uv sync --extra docling` and `PDF_PARSER_BACKEND=docling`.
- **Rationale**: Auditing the real 39-PDF AGE C1 corpus (3,007 pages total, including 412-page EU Treaties, 300-page V Plan, 277-page TRLGSS, and 274-page LCSP) confirmed 100% digital extractable text and 0 scanned-only files. PyMuPDF parses 300+ pages in seconds on CPU with minimal dependencies, while keeping Docling pluggable behind the same interface for future scanned PDFs or complex tables.
- **Alternatives considered**: Docling-only (too heavy/slow on CPU for 3,000 pages); pypdf-only (less robust on layout extraction and margin cropping).

## 2. BOE / DOUE Text Cleaning & Front `ÍNDICE` Removal

- **Decision**: Apply deterministic page-level cleaning prior to structural chunking:
  1. Strip recurring BOE footers/headers (`BOLETÍN OFICIAL DEL ESTADO`, `LEGISLACIÓN CONSOLIDADA`, `Página N`, `cve: BOE-...`) and DOUE footers (`ELI: http://data.europa.eu/...`, `Diario Oficial de la Unión Europea`, `DO L de ...`, `N/M`).
  2. Detect and skip front Table of Contents (`ÍNDICE` / `Sumario`) pages or lines matching dotted page leaders (`. . . . 20`), stopping TOC mode as soon as substantive body text (e.g., `Preámbulo`, `TEXTO CONSOLIDADO`, or non-TOC article paragraphs) begins.
  3. Extract canonical `law_code` from PDF text/filename (`BOE-A-YYYY-NNNNN`, `CE-1978`, `EU-2024-1689`, `DOUE-2016-C202`, or slugified filename fallback) and document title from the first substantive header block.
- **Rationale**: Real consolidated BOE PDFs (e.g., Ley 39/2015) start with 2–8 pages of `ÍNDICE` listing every `Artículo N.` with dotted leaders. Without stripping the TOC, naive regex chunkers generate false-positive empty article chunks that pollute both lexical and vector search.
- **Alternatives considered**: Relying purely on font-size heuristics (brittle across BOE, DOUE, and vintage 1987/1989 BOE bulletins).

## 3. Spanish Legal Hierarchy Chunking + Fallback Strategy

- **Decision**: Implement a two-mode deterministic chunker:
  - **Legal Statute Mode** (used when ≥ 3 Spanish/EU legal article headings are detected): Tracks active hierarchy (`Libro`, `Título`, `Capítulo`, `Sección`, `Preámbulo`, `Artículo N [bis/ter/quáter]`, `Disposición adicional/transitoria/derogatoria/final`, `Anexo`). Each article or provision becomes one semantic chunk prefixed with `[Law Title | Hierarchy Path | Article/Provision]` so embeddings and lexical search always carry full legal context. Oversized articles (> ~2,400 chars) split cleanly at numbered sub-items (`1.`, `2.`, `a)`, paragraphs) with configurable overlap while preserving identical `citation_label` and `hierarchy_path` (annotated with part `k/n`).
  - **Structured Study Guide / Fallback Mode** (for `alcance.txt`, `V PLAN.pdf`, and private academy notes): Splits by Markdown/section headings (`#`, `##`, `Tema N`, `PARTE A`) and sliding token/character windows with overlap, preserving section heading metadata.
- **Rationale**: Articles are the atomic unit of Spanish civil service exams; keeping an entire article intact (when within context budget) maximizes legal accuracy and exact citation quality.
- **Alternatives considered**: Fixed-size recursive character splitting (cuts across article boundaries, mixes two articles in one chunk, degrades citation precision).

## 4. Multi-Block Deduplication & Regulatory Validity Versioning

- **Decision**: Store `blocks TEXT[]` (indexed with GIN) on `legal_documents`, enforce `UNIQUE (sha256)`, and enforce a partial unique index `UNIQUE (law_code) WHERE vigente = TRUE AND source_type = 'boe_official'`.
  - Re-ingesting the same `sha256` in a different block folder merges the new block tag into `blocks` without creating duplicate chunks or invoking embeddings.
  - Ingesting a new `sha256` for an existing `law_code` atomically sets `vigente = FALSE, superseded_by = <new_id>` on the previous active row inside the same DB transaction before inserting the new active row (preserving any existing `blocks` tags unioned with the new block).
- **Rationale**: Auditing `data/boe_pdfs/` revealed that `BOE-A-2015-10566-consolidado.pdf` (Ley 40/2015) legitimately belongs to both Block 1 (`2. B1 - Gobierno, AGE y Local`) and Block 3 (`5. B3 - Procedimiento (39 + 40)`). Array tagging + SHA-256 deduplication eliminates redundant storage and embedding cost while supporting accurate per-block filtering.
- **Alternatives considered**: Single `block` string column (would either duplicate embeddings or break Block 1/Block 3 filtering).

## 5. PostgreSQL 16 Hybrid Search (`pgvector` HNSW + Spanish `unaccent` GIN + RRF)

- **Decision**:
  - Enable `vector` and `unaccent` extensions.
  - Define an `IMMUTABLE PARALLEL SAFE` wrapper `public.boe_unaccent(text)` calling `public.unaccent('public.unaccent'::regdictionary, coalesce(input_text, ''))` so PostgreSQL accepts it inside a `GENERATED ALWAYS AS (...) STORED` `tsvector` column.
  - Weight `citation_label` + `hierarchy_path` as `'A'` and `content` as `'B'` in the generated `tsv` column, indexed with `GIN`.
  - Index `embedding vector(1024)` with `HNSW (vector_cosine_ops)`.
  - Execute vector top-N and Spanish lexical (`websearch_to_tsquery` + `plainto_tsquery` fallback over `boe_unaccent`) top-N with `WHERE d.vigente = TRUE` (unless `include_historical=True`) and optional `block`, `law_code`, and `source_type` SQL predicates, then fuse in Python via standard Reciprocal Rank Fusion (`1 / (rrf_k + rank)`).
- **Rationale**: Proven pattern in PostgreSQL 16; accent-insensitive Spanish stemming handles real queries like `"articulo 24 resolucion silencio"` reliably alongside semantic similarity.
- **Alternatives considered**: Pure dense search (misses exact article numbers and legal acronyms like `LPACAP`, `TREBEP`, `IGAE`).

## 6. Adaptive Local/Cloud Model Clients & LangChain Compatibility

- **Decision**:
  - Provide clean `EmbeddingClient` (`OllamaEmbeddingClient`, `OpenAICompatEmbeddingClient`, `MockEmbeddingClient`) and `ChatModelClient` (`OpenAICompatChatClient` supporting local Ollama `/v1`, LAN `llama.cpp`/`vLLM`, and cloud OpenAI-compatible APIs, plus `MockChatClient`).
  - Implement adaptive HTTP 400 fallback in `OpenAICompatChatClient` (detecting rejected `temperature` or `response_format`, immediately retrying without the rejected parameter, and caching the omission per client instance).
  - Also provide a clean factory returning a LangChain-compatible `ChatOpenAI` wrapper (configured from the same server-side `.env` settings) so Spec 002's LangGraph nodes seamlessly reuse the exact same provider configuration.
- **Rationale**: Delivers 100% local zero-cost Ollama execution (`bge-m3` + `qwen2.5:7b-instruct`) by default while remaining resilient to strict reasoning/cloud models and 100% testable offline via deterministic mocks.
