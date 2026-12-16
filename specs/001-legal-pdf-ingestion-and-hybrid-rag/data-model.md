# Data Model: Spec 001 — Legal PDF Ingestion & Hybrid Retrieval Core

**Feature**: `001-legal-pdf-ingestion-and-hybrid-rag`
**Database**: PostgreSQL 16 + `pgvector` (default port `5435`, DB `boe_study`)

## PostgreSQL Tables

### 1. `legal_documents`
Represents a versioned, deduplicated ingested legal or study file.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `BIGSERIAL` | `PRIMARY KEY` | Surrogate document ID |
| `law_code` | `TEXT` | `NOT NULL` | Canonical identifier (e.g. `BOE-A-2015-10565`, `CE-1978`, `SCOPE-B3-5`) |
| `title` | `TEXT` | `NOT NULL` | Human-readable law or study document title |
| `source_type` | `TEXT` | `NOT NULL CHECK IN ('boe_official', 'syllabus_scope', 'private_notes')` | Corpus provenance & copyright separation |
| `source_path` | `TEXT` | `NOT NULL` | Relative or logical path of primary ingested file |
| `sha256` | `CHAR(64)` | `NOT NULL UNIQUE` | Content hash for strict idempotency |
| `blocks` | `TEXT[]` | `NOT NULL DEFAULT '{}'` | Study block codes/labels (e.g. `['B1', '2. B1 - Gobierno, AGE y Local', 'B3', '5. B3 - Procedimiento (39 + 40)']`) |
| `page_count` | `INTEGER` | `NOT NULL CHECK (page_count >= 1)` | Number of parsed pages (1 for plain text/markdown) |
| `parser_backend` | `TEXT` | `NOT NULL DEFAULT 'pymupdf'` | Parser used (`pymupdf`, `docling`, `text`) |
| `vigente` | `BOOLEAN` | `NOT NULL DEFAULT TRUE` | Active regulatory validity flag |
| `superseded_by` | `BIGINT` | `NULL REFERENCES legal_documents(id) ON DELETE SET NULL` | Points to newer revision when superseded |
| `consolidation_date` | `DATE` | `NULL` | Optional BOE consolidation date if extracted or supplied |
| `metadata_json` | `JSONB` | `NOT NULL DEFAULT '{}'::jsonb` | Extra metadata (original filename, BOE ref, notes) |
| `ingested_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Ingestion timestamp |

**Indexes**:
- `uq_legal_documents_active_law_code`: `UNIQUE (law_code, source_type) WHERE vigente = TRUE`
- `idx_legal_documents_blocks_gin`: `GIN (blocks)`
- `idx_legal_documents_vigente_source`: `(vigente, source_type, law_code)`

---

### 2. `legal_chunks`
Represents an atomic legal article, provision, or study guide section ready for hybrid search.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `BIGSERIAL` | `PRIMARY KEY` | Surrogate chunk ID |
| `document_id` | `BIGINT` | `NOT NULL REFERENCES legal_documents(id) ON DELETE CASCADE` | Owning document |
| `chunk_index` | `INTEGER` | `NOT NULL CHECK (chunk_index >= 0)` | Deterministic order within document |
| `unit_type` | `TEXT` | `NOT NULL CHECK IN ('articulo', 'disposicion', 'preambulo', 'anexo', 'seccion', 'alcance')` | Legal/structural unit type |
| `article_number` | `TEXT` | `NULL` | Normalized article/provision identifier (e.g. `21`, `47`, `DA 1`, `DT 3`) |
| `citation_label` | `TEXT` | `NOT NULL` | Exact human citation label (e.g. `Ley 39/2015, art. 21`) |
| `hierarchy_path` | `TEXT` | `NOT NULL` | Breadcrumb path (e.g. `Título II > Capítulo I > Artículo 21`) |
| `page_start` | `INTEGER` | `NOT NULL CHECK (page_start >= 1)` | Starting PDF page (1-based) |
| `page_end` | `INTEGER` | `NOT NULL CHECK (page_end >= page_start)` | Ending PDF page (1-based) |
| `content` | `TEXT` | `NOT NULL` | Full contextualized chunk text |
| `embedding` | `vector(N)` | `NOT NULL` | Dense embedding (default `N = 1024` for `bge-m3`) |
| `tsv` | `tsvector` | `GENERATED ALWAYS AS (...) STORED` | Weighted accent-insensitive Spanish FTS (`A`: `citation_label` + `hierarchy_path`, `B`: `content`) |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Creation timestamp |

**Constraints & Indexes**:
- `UNIQUE (document_id, chunk_index)`
- `idx_legal_chunks_document_id`: `(document_id)`
- `idx_legal_chunks_article_number`: `(article_number)`
- `idx_legal_chunks_tsv_gin`: `USING GIN (tsv)`
- `idx_legal_chunks_embedding_hnsw`: `USING hnsw (embedding vector_cosine_ops)`

---

### 3. `ingestion_jobs`
Tracks batch and single-document ingestion progress for multi-hundred-page PDFs (used by CLI now and Web UI/API in Specs 002 & 004).

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Job identifier |
| `status` | `TEXT` | `NOT NULL CHECK IN ('pending', 'running', 'completed', 'completed_with_errors', 'failed')` | Job lifecycle state |
| `target_path` | `TEXT` | `NOT NULL` | File or directory path being ingested |
| `source_type` | `TEXT` | `NOT NULL` | Requested default `source_type` |
| `parser_backend` | `TEXT` | `NOT NULL` | Active parser backend |
| `total_files` | `INTEGER` | `NOT NULL DEFAULT 0` | Discovered files count |
| `processed_files` | `INTEGER` | `NOT NULL DEFAULT 0` | Newly ingested / updated files |
| `skipped_files` | `INTEGER` | `NOT NULL DEFAULT 0` | Unchanged SHA-256 files |
| `failed_files` | `INTEGER` | `NOT NULL DEFAULT 0` | Files that errored |
| `total_pages` | `INTEGER` | `NOT NULL DEFAULT 0` | Cumulative parsed pages |
| `total_chunks` | `INTEGER` | `NOT NULL DEFAULT 0` | Cumulative chunks created |
| `embedded_batches` | `INTEGER` | `NOT NULL DEFAULT 0` | Cumulative embedding batches completed |
| `current_file` | `TEXT` | `NULL` | File currently being processed |
| `errors_json` | `JSONB` | `NOT NULL DEFAULT '[]'::jsonb` | List of `{file, error}` entries |
| `started_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Start timestamp |
| `finished_at` | `TIMESTAMPTZ` | `NULL` | Completion timestamp |

## State Transitions

1. **Document Ingestion**:
   - Compute `sha256`.
   - If `sha256` exists in `legal_documents`: merge any new `blocks` into existing `blocks` array → return `status = "skipped"` (0 embedding calls).
   - Else if active (`vigente = TRUE`) row exists for `(law_code, source_type)`: inside one transaction, insert new document (`vigente = TRUE`, merging prior `blocks` if desired), mark old active row `vigente = FALSE, superseded_by = new_id` (update old row first to satisfy partial unique index `uq_legal_documents_active_law_code`, then insert new row and back-fill `superseded_by`), insert new `legal_chunks` → return `status = "superseded"`.
   - Else: insert new `legal_documents` + `legal_chunks` → return `status = "ingested"`.
2. **Ingestion Job**:
   - `pending` → `running` (updates `current_file`, `processed_files`, `skipped_files`, `failed_files`, `total_pages`, `total_chunks`, `embedded_batches` after each file/batch) → `completed` | `completed_with_errors` | `failed`.
