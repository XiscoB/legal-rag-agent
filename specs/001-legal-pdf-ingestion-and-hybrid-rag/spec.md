# Feature Specification: Legal PDF Ingestion and Hybrid Retrieval Core

**Feature Branch**: `001-legal-pdf-ingestion-and-hybrid-rag`

**Created**: 2026-12-16

**Status**: Approved

**Input**: User description: "Large Spanish BOE/DOUE legal PDF ingestion with pluggable PyMuPDF default and optional Docling backend, structure-aware Spanish legal chunking (Título/Capítulo/Sección/Artículo/Disposición + heading fallback + syllabus scope files), SHA-256 idempotency, multi-block tagging, regulatory validity control (vigente = true), batched embeddings with visible progress tracking, adaptive local/cloud model client (Ollama defaults + OpenAI-compatible HTTP 400 fallback), and hybrid vector + Spanish lexical retrieval with Reciprocal Rank Fusion."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Batch-Ingest Block-Organized Legal PDFs and Syllabus Scope Files (Priority: P1)

An AGE C1 civil service candidate has a local directory of official BOE and EU legislation organized
into study-block folders (such as `1. B1 - Constitución Española` through `11. B6 - Informática y
Ofimática`), together with block scope guides (`alcance.txt`) and optional private study notes in a
separate private folder. The candidate runs a single ingestion command to parse, clean, chunk,
embed, and store all documents while seeing clear per-document and overall progress across
multi-hundred-page PDFs.

**Why this priority**: Without reliable, structure-preserving ingestion of large real-world BOE PDFs
(ranging from 1 to 400+ pages), neither the Legal Tutor nor the Exam Simulator can operate on
authentic study material.

**Independent Test**: Can be fully tested by ingesting sample BOE excerpts and real local PDFs,
inspecting the resulting document and chunk records, verifying that table-of-contents entries and
repetitive BOE/DOUE headers/footers were excluded, confirming hierarchy metadata (`Título`,
`Capítulo`, `Sección`, `Artículo`, `Disposición`), and verifying progress events and batch counts.

**Acceptance Scenarios**:

1. **Given** a multi-page consolidated BOE PDF containing a front Table of Contents (`ÍNDICE`),
   repetitive running headers/footers (`BOLETÍN OFICIAL DEL ESTADO / LEGISLACIÓN CONSOLIDADA /
   Página X`), titles, chapters, numbered articles, and additional/transitional/final provisions,
   **When** the candidate ingests the PDF, **Then** the Table of Contents and repetitive page
   headers/footers are stripped, each legal unit is chunked cleanly with its full hierarchical path
   and exact article/provision citation label preserved, and oversized articles are split along
   paragraph/sub-item boundaries without losing their parent law and article context.
2. **Given** a study folder organized into block subfolders where the same consolidated law PDF
   appears in two different blocks (for example, Ley 40/2015 appearing in both Block 1 and Block 3),
   **When** the candidate ingests the directory, **Then** the file is embedded and stored once
   (deduplicated by content hash) while both block identifiers are attached to the document's block
   metadata so searches filtered by either block retrieve it.
3. **Given** a block folder containing a syllabus scope file (`alcance.txt` or similar `.txt`/`.md`
   scope guide) or a private study folder containing non-BOE notes, **When** ingested, **Then**
   scope files are indexed with a dedicated syllabus-scope source classification and private notes
   are indexed with a private-notes classification using heading-based fallback chunking, kept
   clearly distinct from official BOE legislation.
4. **Given** a large legal document with hundreds of pages and hundreds of chunks, **When**
   ingestion runs, **Then** embeddings are requested in configurable batches and progress updates
   (current file, pages parsed, chunks created, embedding batches completed, elapsed status) are
   reported continuously and persisted in an ingestion job record.

---

### User Story 2 - Enforce Idempotency and Regulatory Validity Across Legal Reforms (Priority: P1)

As Spanish laws are amended in the BOE over time, the candidate downloads updated consolidated PDFs
for laws already in their study base. Re-ingesting unchanged files must be a fast no-op, while
ingesting a newer consolidated revision of the same law must automatically supersede the outdated
version so searches return only currently valid legislation by default.

**Why this priority**: Studying outdated articles (e.g., repealed deadlines or old procedures) causes
direct exam failures; idempotency also ensures re-running directory ingestion after adding one new
PDF is safe and fast.

**Independent Test**: Can be fully tested by ingesting Law v1, re-ingesting the exact same file
(confirming zero duplicate documents or chunks), then ingesting Law v2 with the same law code and
different content hash (confirming v1 becomes `vigente = false` and v2 becomes `vigente = true`),
and verifying that default search returns only v2 while historical search can still inspect v1.

**Acceptance Scenarios**:

1. **Given** a law PDF that has already been ingested, **When** the exact same file (identical
   SHA-256 hash) is submitted for ingestion again in the same block, **Then** no duplicate document
   or chunk records are created, no redundant embedding calls are made, and the ingestion summary
   reports the file as skipped/unchanged.
2. **Given** a law PDF with `law_code = "BOE-A-2015-10565"` already active (`vigente = true`),
   **When** an updated revision with the same `law_code` and a different SHA-256 hash is ingested,
   **Then** the previous revision is atomically marked `vigente = false` with a reference to the
   superseding document, and the new revision is stored with `vigente = true`.
3. **Given** both a superseded revision (`vigente = false`) and an active revision (`vigente = true`)
   of a law exist in the store, **When** a student runs a standard search without opting into
   historical records, **Then** only chunks from active (`vigente = true`) documents are considered
   and returned.

---

### User Story 3 - Hybrid Legal Search with Exact Spanish Citations and Flexible Filters (Priority: P1)

A candidate or downstream study agent searches the indexed corpus using either natural-language
conceptual queries (e.g., "plazo para interponer recurso de alzada contra acto expreso") or exact
legal references (e.g., "artículo 47 nulidad de pleno derecho Ley 39/2015", with or without Spanish
accents). The retrieval engine combines semantic vector similarity with accent-insensitive Spanish
lexical matching via Reciprocal Rank Fusion and returns ranked chunks with transparent scores and
exact citation metadata.

**Why this priority**: Legal queries require both exact term/article matching (where pure dense
embeddings often miss specific article numbers or acronyms like LPACAP/LRJSP/IGAE) and semantic
recall (where wording differs from the statute).

**Independent Test**: Can be fully tested by indexing official public BOE excerpts (Constitution,
Ley 39/2015, Ley 40/2015) and running conceptual, exact-article, unaccented Spanish, and filtered
queries to verify top-k recall, RRF ranking, transparent score breakdown, and filter accuracy.

**Acceptance Scenarios**:

1. **Given** indexed BOE legislation containing articles with accented Spanish terms and specific
   article numbers, **When** a user searches using unaccented terms (e.g., "resolucion silencio
   administrativo articulo 24") or exact article numbers, **Then** hybrid search retrieves the
   matching article among the top results and returns its semantic score, lexical score, fused RRF
   score, law name, exact article/provision label, hierarchical path, and page range.
2. **Given** multiple laws across study blocks and source types (`boe_official`, `syllabus_scope`,
   `private_notes`), **When** a user filters retrieval by block (e.g., `B3`), specific law code, or
   source type, **Then** only active chunks matching all requested filters are returned.
3. **Given** a query with no relevant legislation in the corpus, **When** retrieval executes, **Then**
   the search returns scores below the evidence threshold (or empty results) so downstream agent
   nodes can cleanly trigger mandatory abstention.

---

### User Story 4 - Flexible Local-First and Cloud-Compatible Model & Parser Configuration (Priority: P2)

The candidate runs the entire system locally at zero cost by default, yet may also point the server
configuration to a faster inference server on their local network or an OpenAI-compatible cloud
provider whose models occasionally reject optional sampling or formatting parameters (`temperature`
or `response_format`), or switch PDF extraction to an optional layout/OCR parser for complex PDFs.

**Why this priority**: Portfolio reproducibility requires zero-cost local execution by default while
real-world study workflows benefit from seamless switching to LAN or cloud endpoints without code
changes.

**Independent Test**: Can be fully tested offline with simulated HTTP responses verifying default
local configuration, batching behavior, adaptive retry when a model returns HTTP 400 rejecting
`temperature` or `response_format`, and graceful error messaging if the optional Docling backend is
requested when not installed.

**Acceptance Scenarios**:

1. **Given** default environment settings, **When** the application initializes its embedding and
   chat clients and PDF parser, **Then** it connects to local Ollama defaults and uses the fast
   built-in PDF parser without requiring any external API keys or optional heavy ML extras.
2. **Given** a remote OpenAI-compatible LLM endpoint that returns HTTP 400 rejecting `temperature`
   or `response_format`, **When** a generation request is sent, **Then** the client automatically
   detects the rejected parameter, retries cleanly without it, and caches that capability downgrade
   for the model endpoint to avoid repeated failed requests.
3. **Given** the PDF parser backend is configured to the optional Docling adapter, **When** Docling
   is installed, parsing delegates cleanly through the same document interface; **When** Docling is
   not installed, the system raises a clear, actionable installation hint without breaking core
   startup.

---

### Edge Cases

- **Front Table of Contents false-positive headings**: Consolidated BOE PDFs begin with a multi-page
  `ÍNDICE` listing every `Título`, `Capítulo`, and `Artículo` with dotted page leaders (`. . . 20`).
  The chunker must not treat TOC entries as real legal articles.
- **Vintage non-consolidated BOE pages**: Older single-issue BOE PDFs (e.g., 1987/1989 decrees) may
  lack an `ÍNDICE`, use dense multi-column text, or start with trailing lines from the previous
  notice in that day's bulletin. Parsing must still extract clean readable text and recognize
  articles cleanly.
- **EU Official Journal (DOUE) legislation**: Treaties and EU Regulations (e.g., AI Act 2024/1689,
  TUE/TFUE) use slightly different headers (`REGLAMENTO (UE)...`, `Artículo 5` without a trailing
  period or with `(antiguo artículo X)` on the next line) and ELI footers (`ELI:
  http://data.europa.eu/...`). Cleaning and chunking must recognize both Spanish BOE and Spanish
  DOUE article patterns.
- **Very long articles or annexes**: Some articles (e.g., definitions in LCSP or AI Act art. 3) span
  several pages. Oversized articles must be split deterministically into overlapping sub-chunks at
  numbered paragraph/letter boundaries while preserving the full citation header (`Law > Title >
  Chapter > Article X (part k/n)`).
- **Zero-text / corrupted PDFs**: If a PDF has zero extractable text (e.g., pure image scan when
  using the default parser) or is unreadable, ingestion must record the failure cleanly in the job
  progress log, report an actionable message suggesting the optional OCR parser, and continue
  processing remaining files in a batch.
- **Partial batch failure or empty corpus**: Searching an empty index must return an empty result
  set cleanly rather than raising SQL errors; embedding dimension mismatches must fail fast with a
  clear diagnostic error.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST provide a pluggable PDF parsing interface with a fast CPU-friendly default
  parser and an optional lazy-loaded layout/OCR parser selectable via server configuration.
- **FR-002**: System MUST support recursive ingestion of block-organized local directories as well
  as single-file ingestion for `.pdf`, `.txt`, and `.md` study documents.
- **FR-003**: System MUST automatically infer study block metadata from parent directory names
  (e.g., extracting block codes like `B1`–`B6` and full block labels) and attach multiple block tags
  to a single deduplicated document when identical files appear in more than one block folder.
- **FR-004**: System MUST classify every ingested document by `source_type` (`boe_official`,
  `syllabus_scope`, or `private_notes`) based on source directory and filename/metadata conventions.
- **FR-005**: System MUST clean extracted legal text by removing repetitive BOE running headers and
  footers, DOUE ELI/page footers, and front Table of Contents (`ÍNDICE` / `Sumario`) sections
  before chunking.
- **FR-006**: System MUST segment legal documents using structure-aware Spanish legal chunking that
  tracks and preserves the active hierarchy (`Libro`, `Título`, `Capítulo`, `Sección`, `Artículo`,
  `Disposición adicional/transitoria/derogatoria/final`, `Preámbulo`, `Anexo`), prefixes each chunk
  with its contextual header, and splits oversized units cleanly without breaking exact article
  attribution.
- **FR-007**: System MUST provide a heading/paragraph fallback chunker for non-statute documents
  (such as `alcance.txt` syllabus guides, plans like `V PLAN.pdf`, and private academy notes).
- **FR-008**: System MUST compute a SHA-256 content hash for every ingested document and guarantee
  strict idempotency (skipping re-embedding when the same content hash already exists, while
  merging any newly observed block tags).
- **FR-009**: System MUST extract or accept a canonical `law_code` (e.g., `BOE-A-2015-10565`,
  `CE-1978`, `EU-2024-1689`) and enforce atomic regulatory validity versioning: ingesting a newer
  revision with the same `law_code` and a different SHA-256 hash MUST set `vigente = false` on prior
  revisions and `vigente = true` on the new revision.
- **FR-010**: System MUST generate embeddings in configurable batches and track ingestion job state
  (pending, running, completed, partial/failed, total/processed files, pages, chunks, batches, and
  per-file errors) persistently so both CLI and future Web UI callers can monitor progress on
  multi-hundred-page PDFs.
- **FR-011**: System MUST store documents, chunks, vector embeddings, Spanish accent-insensitive
  full-text search indexes, and ingestion job records in PostgreSQL 16 with vector similarity and
  lexical GIN indexing.
- **FR-012**: System MUST execute hybrid retrieval combining vector similarity search and
  accent-insensitive Spanish lexical search filtered by `vigente = true` (unless historical lookup
  is explicitly enabled) plus optional filters (`block`, `law_code`, `source_type`), fused with
  Reciprocal Rank Fusion (RRF), returning per-chunk `vector_score`, `lexical_score`, `rrf_score`,
  and complete citation metadata.
- **FR-013**: System MUST provide configurable embedding and chat-completion model clients
  defaulting to local Ollama (`bge-m3` and `qwen2.5:7b-instruct`), supporting LAN/cloud
  OpenAI-compatible endpoints via server-side `.env` variables, and implementing adaptive HTTP 400
  fallback when an endpoint rejects `temperature` or `response_format`.
- **FR-014**: System MUST provide a CLI entry point to initialize the database schema, ingest a
  single file or block directory with live progress output, inspect corpus statistics, and run test
  hybrid search queries.
- **FR-015**: System MUST include lightweight official public BOE sample excerpts in `sample_docs/`
  (committed to git) sufficient to run deterministic offline unit tests, PostgreSQL integration
  tests, and CI verification without committing large PDFs.

### Key Entities *(include if feature involves data)*

- **LegalDocument**: Represents a single versioned source file. Attributes: unique ID, `law_code`,
  `title`, `source_type` (`boe_official` | `syllabus_scope` | `private_notes`), `source_path`,
  `sha256`, `blocks` (array of study block labels/codes), `page_count`, `parser_backend`,
  `vigente` (boolean), `superseded_by` (nullable reference), `consolidation_date` / `ingested_at`,
  and extensible JSON metadata.
- **LegalChunk**: Represents an indexable legal or study unit belonging to a `LegalDocument`.
  Attributes: unique ID, `document_id`, `chunk_index`, `law_code`, `law_title`, `unit_type`
  (`articulo` | `disposicion` | `preambulo` | `anexo` | `seccion` | `alcance`), `article_number` /
  `citation_label` (e.g., `Ley 39/2015, art. 21`), `hierarchy_path` (e.g., `Título II > Capítulo I
  > Artículo 21`), `page_start`, `page_end`, `content`, `embedding`, and accent-insensitive Spanish
  full-text search vector.
- **IngestionJob**: Represents an asynchronous or batch ingestion run. Attributes: unique ID,
  `status` (`pending` | `running` | `completed` | `completed_with_errors` | `failed`), target path
  or label, `total_files`, `processed_files`, `skipped_files`, `failed_files`, `total_pages`,
  `total_chunks`, `embedded_batches`, `current_file`, error details list, `started_at`, and
  `finished_at`.
- **RetrievalResult**: Represents a ranked search hit returned by hybrid retrieval. Attributes:
  `chunk_id`, `document_id`, `law_code`, `law_title`, `citation_label`, `hierarchy_path`,
  `source_type`, `blocks`, `page_start`, `page_end`, `content`, `vector_score`, `lexical_score`,
  `rrf_score`, `vigente`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Re-ingesting an already indexed directory of documents performs zero redundant
  embedding requests and creates zero duplicate document or chunk rows (100% idempotency).
- **SC-002**: Ingesting an updated revision of an existing law atomically marks 100% of prior
  revisions for that `law_code` as `vigente = false`, and 100% of default retrieval queries return
  only chunks from `vigente = true` revisions.
- **SC-003**: Structure-aware legal chunking accurately identifies articles and provisions with
  non-empty `citation_label` and `hierarchy_path` across official BOE consolidated PDFs (including
  Constitution, Ley 39/2015, Ley 40/2015, and 250+ page laws like LCSP) while excluding 100% of
  front Table of Contents (`ÍNDICE`) entries and repetitive BOE/DOUE page footers.
- **SC-004**: On a real 300+ page legal PDF, text extraction and structure-aware chunking complete
  in under 15 seconds on a standard CPU using the default parser, with continuous progress updates
  reported per file and per embedding batch.
- **SC-005**: Hybrid retrieval achieves at least 90% top-5 article recall across a verification set
  of exact-article, unaccented Spanish, and conceptual queries against the committed `sample_docs/`
  BOE excerpts.
- **SC-006**: 100% of offline unit and contract tests (parsing, cleaning, legal chunking, RRF
  fusion, validity logic, adaptive HTTP 400 fallback) and `ruff check .` pass without requiring
  Ollama, a GPU, or external API keys, and PostgreSQL integration tests pass against PostgreSQL 16 +
  `pgvector` on port `5435`.

## Assumptions

- Local PostgreSQL 16 + `pgvector` runs via `docker-compose.yml` on host port `5435` (`boe_study`
  database) to avoid colliding with local Windows PostgreSQL (`5432`/`5433`) or
  `civic-rag-assistant` (`5434`).
- Default embedding dimensions are `1024` matching Ollama `bge-m3`, configurable via
  `EMBEDDING_DIMENSIONS` when a user chooses a different embedding model.
- Official BOE/DOUE PDFs and `alcance.txt` guides reside locally in gitignored `data/boe_pdfs/`
  (organized into block folders), while private copyrighted study notes reside in gitignored
  `user_docs/`.
- Web UI upload endpoints and LangGraph agent workflows will consume the exact ingestion, progress,
  and hybrid retrieval services built in this specification in Specs `002` through `004`.
