# FastAPI v1 HTTP Contract: Spec 002

**Feature**: `002-langgraph-tutor-and-grounding`
**Base Prefix**: `/api/v1`

## 1. System & Graph Introspection

### `GET /api/v1/health`
Returns service readiness and active non-secret configuration.
- **200 Response**:
  ```json
  {
    "status": "ok",
    "database_ok": true,
    "checkpointer": "postgres",
    "llm_provider": "ollama",
    "llm_model": "qwen2.5:7b-instruct",
    "embedding_provider": "ollama",
    "embedding_model": "bge-m3",
    "parser_backend": "pymupdf",
    "langsmith_enabled": false,
    "active_documents": 4,
    "active_chunks": 310
  }
  ```

### `GET /api/v1/graph/mermaid`
Returns the compiled LangGraph topology as Mermaid syntax.
- **200 Response**: `{"mermaid": "graph TD; ..."}`

## 2. Legal Tutor & Execution Traces

### `POST /api/v1/tutor/chat`
Executes one multi-turn Tutor cycle on the LangGraph state graph.
- **Request Body**:
  ```json
  {
    "message": "¿Cuál es el plazo para interponer el recurso de alzada?",
    "thread_id": "optional-uuid-or-string",
    "block": "B3",
    "law_code": null,
    "source_type": null,
    "include_historical": false,
    "top_k": 8
  }
  ```
- **200 Response**:
  ```json
  {
    "run_id": "uuid",
    "thread_id": "string",
    "mode": "tutor",
    "standalone_query": "string",
    "answer": "string (Spanish with exact law + article citations)",
    "study_tip": "optional concise AGE C1 exam tip",
    "abstained": false,
    "abstention_reason": null,
    "retry_count": 0,
    "total_latency_ms": 1420.5,
    "citations": [
      {
        "chunk_id": 42,
        "law_code": "BOE-A-2015-10565",
        "law_title": "Ley 39/2015...",
        "citation_label": "Ley 39/2015, art. 122",
        "hierarchy_path": "TÍTULO V > CAPÍTULO II > SECCIÓN 2.ª > Artículo 122",
        "page_start": 65,
        "page_end": 65,
        "source_type": "boe_official",
        "excerpt": "...",
        "vector_score": 0.84,
        "lexical_score": 0.62,
        "rrf_score": 0.0327
      }
    ],
    "retrieved_chunks": [],
    "trace": [
      {"node": "route_mode", "latency_ms": 0.2, "status": "ok", "summary": "Routed to tutor", "metadata": {}}
    ]
  }
  ```

### `GET /api/v1/threads/{thread_id}/history`
Lists persisted turns and traces for `thread_id` ordered chronologically (`created_at ASC`).

### `GET /api/v1/runs/{run_id}`
Returns the full persisted `AgentRunRecord` (404 if not found).

## 3. Corpus Management & Async Ingestion

### `GET /api/v1/corpus/stats`
Returns `CorpusStats` (`active_documents`, `superseded_documents`, `active_chunks`, `by_source_type`, `by_block`, `recent_jobs`).

### `GET /api/v1/corpus/documents`
Query params: `block`, `source_type`, `include_historical=false`. Returns `list[LegalDocumentRecord]`.

### `POST /api/v1/corpus/ingest/upload`
Multipart form upload: `file` (`.pdf`, `.txt`, `.md`, max 50 MB), `source_type` (`boe_official` | `syllabus_scope` | `private_notes`), optional `block`, optional `law_code`.
- Saves file into gitignored `data/uploads/<uuid>_<safe_name>` and starts background ingestion.
- **202 Accepted**: `{"job_id": "uuid", "status": "pending", "filename": "..."}`

### `POST /api/v1/corpus/ingest/path`
JSON body: `{"target": "boe_pdfs" | "user_docs" | "sample_docs", "subpath": "optional/subfolder", "source_type": null, "block": null}`.
- Strictly resolves path inside whitelisted roots; rejects traversal with HTTP `400`.
- **202 Accepted**: `{"job_id": "uuid", "status": "pending", "target_path": "..."}`

### `GET /api/v1/corpus/jobs` & `GET /api/v1/corpus/jobs/{job_id}`
Returns recent ingestion jobs or live progress for a specific `job_id` (404 if not found).
