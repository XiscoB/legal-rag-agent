# Interface & CLI Contracts: Spec 001

**Feature**: `001-legal-pdf-ingestion-and-hybrid-rag`

## 1. Python Service Interfaces (consumed by Specs 002–004)

### `DocumentParser` Protocol (`src/boe_study_agent/ingestion/parsers/base.py`)
- `backend_name: str`
- `parse(file_path: Path) -> ParsedDocument`
  - Returns `ParsedDocument(source_path, page_count, pages: list[ParsedPage], parser_backend, raw_metadata)`
  - Raises `ParserUnavailableError` if optional backend (e.g. `docling`) is not installed.
  - Raises `EmptyDocumentError` if a PDF yields zero extractable text.

### `IngestionService` (`src/boe_study_agent/ingestion/service.py`)
- `ingest_path(target_path: Path, *, source_type: SourceType | None = None, block: str | None = None, law_code: str | None = None, progress_callback: Callable[[IngestionProgressEvent], None] | None = None) -> IngestionJobRecord`
  - Accepts either a single file (`.pdf`, `.txt`, `.md`) or a directory (recursively discovering `.pdf`, `.txt`, `.md`, skipping `README.md`).
  - Automatically classifies `alcance*.txt` / `*alcance*.txt` files as `source_type = "syllabus_scope"`, files under `USER_DOCS_DIR` as `source_type = "private_notes"`, and files under `BOE_PDF_DIR` / `sample_docs/` as `source_type = "boe_official"` (unless explicitly overridden).
  - Persists job progress in `ingestion_jobs` and invokes `progress_callback` per file and per embedding batch.

### `HybridRetriever` (`src/boe_study_agent/retrieval/hybrid.py`)
- `search(query: str, *, top_k: int = 8, block: str | None = None, law_code: str | None = None, source_type: SourceType | None = None, include_historical: bool = False, rrf_k: int = 60) -> list[RetrievalResult]`
  - Returns ranked `RetrievalResult` items with `vector_score`, `lexical_score`, `rrf_score`, `citation_label`, `hierarchy_path`, `law_code`, `law_title`, `source_type`, `blocks`, `page_start`, `page_end`, `content`, `vigente`.

### `EmbeddingClient` & `ChatModelClient` (`src/boe_study_agent/models/`)
- `EmbeddingClient.embed_texts(texts: Sequence[str], *, batch_size: int | None = None) -> list[list[float]]`
- `EmbeddingClient.embed_query(text: str) -> list[float]`
- `ChatModelClient.generate_text(messages: Sequence[dict[str, str]], *, json_mode: bool = False) -> str`
  - Handles HTTP 400 rejection of `temperature` or `response_format` by dropping the rejected parameter, retrying immediately, and recording it in `omitted_params`.

## 2. CLI Contract (`uv run boe-agent ...` / `python -m boe_study_agent.cli`)

| Command | Arguments / Options | Output / Exit Code |
| :--- | :--- | :--- |
| `boe-agent init-db` | `--drop-existing` (optional, dev only) | Initializes PostgreSQL extensions, `boe_unaccent`, tables, and indexes idempotently. Exit 0 on success. |
| `boe-agent ingest <path>` | `--source-type [boe_official\|syllabus_scope\|private_notes]` `--block <label>` `--law-code <code>` `--parser [pymupdf\|docling]` `--mock-embeddings` | Runs batch/single ingestion with live progress lines (`[i/N] file | pages | chunks | batches`) and prints final summary table + Job ID. |
| `boe-agent stats` | `--json` | Prints document count (active vs superseded), chunk count, breakdown by `source_type` and `block`, and recent ingestion jobs. |
| `boe-agent search "<query>"` | `--top-k 8` `--block <code\|label>` `--law-code <code>` `--source-type <type>` `--include-historical` `--mock-embeddings` `--json` | Runs hybrid RRF search and prints ranked citations with `rrf_score`, `vector_score`, `lexical_score`, `hierarchy_path`, and content snippet. |
| `boe-agent inspect-pdf <path>` | `--max-chunks 10` | Dry-run parse + clean + legal chunk without DB or embeddings — useful for quickly validating BOE/DOUE chunk boundaries on any local PDF. |
