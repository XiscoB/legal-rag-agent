# Feature Specification: Stateful LangGraph Legal Tutor, Grounding Verification, and FastAPI v1

**Feature Branch**: `002-langgraph-tutor-and-grounding`

**Created**: 2026-12-16

**Status**: Approved

**Input**: User description: "Stateful LangGraph study agent with persistent PostgreSQL checkpointing, multi-turn Legal Tutor mode citing exact BOE law and article/paragraph with mandatory abstention and post-generation citation verification, local node-level execution traceability persisted in PostgreSQL (plus optional LangSmith hook), and FastAPI v1 endpoints for Tutor chat, corpus management, and async PDF ingestion progress."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Multi-Turn Legal Tutor Grounded in Exact BOE Articles (Priority: P1)

An AGE C1 civil service candidate asks legal study questions in Spanish (for example, "What is the deadline to file a recurso de alzada against an express administrative act?" followed by "And how long does the Administration have to resolve it?"). The agent resolves multi-turn context across the conversation thread, retrieves active (`vigente = true`) legal chunks, explains the rule clearly for an exam candidate, cites the exact law and article/paragraph, and persists conversation memory across restarts.

**Why this priority**: The grounded Legal Tutor is the primary daily study workflow and establishes the stateful LangGraph spine reused by the Exam Simulator and Weak-Spot Review modes in Spec 003.

**Independent Test**: Can be fully tested offline with deterministic mock LLM/embeddings and in-memory checkpointer, and end-to-end against PostgreSQL 16 (port `5435`) + local Ollama (`bge-m3` + `qwen2.5:7b-instruct`), verifying single-turn citations, follow-up query rewriting, and conversation persistence across graph reloads.

**Acceptance Scenarios**:

1. **Given** an indexed corpus containing Ley 39/2015, **When** a student asks "¿Cuál es el plazo para interponer el recurso de alzada contra un acto expreso?" on a new `thread_id`, **Then** the agent retrieves `Ley 39/2015, art. 122`, explains the 1-month deadline clearly in Spanish, returns verified citation metadata (`law_code`, `citation_label`, `hierarchy_path`, `page_start`–`page_end`, excerpt), and sets `abstained = false`.
2. **Given** an existing `thread_id` where the student just asked about the *recurso de alzada*, **When** the student asks a follow-up question "¿Y cuál es el plazo máximo para resolverlo y qué pasa si no contestan?", **Then** the graph rewrites the follow-up into a standalone legal query, retrieves `Ley 39/2015, art. 122`, answers with the 3-month resolution deadline and negative silence rule (with exception), and preserves both turns in the PostgreSQL checkpoint store.
3. **Given** a student filters by a study block (e.g., `B3`), **When** the Tutor runs, **Then** retrieval restricts legal chunks to that block and optionally surfaces any matching `syllabus_scope` (`alcance.txt`) scope reminder for that block without confusing scope notes for statutory articles.

---

### User Story 2 - Mandatory Abstention and Post-Generation Citation Verification (Priority: P1)

When a student asks a question outside the indexed legislation (e.g., municipal traffic fines or a law not yet ingested), or when an LLM attempts to cite a chunk ID that was not retrieved, the agent enforces fail-closed grounding: it either retries generation once with corrective feedback or cleanly abstains (`abstained = true`), stating clearly what is missing from the loaded corpus without hallucinating articles.

**Why this priority**: In civil service exam preparation, a single hallucinated deadline or fabricated article number actively harms the student; verifiable abstention is a non-negotiable project constitution principle.

**Independent Test**: Can be fully tested offline by simulating (a) empty or below-threshold retrieval results, (b) an LLM fabricating a non-existent `chunk_id` on attempt 1 and correcting itself on attempt 2, and (c) an LLM persistently fabricating citations across both attempts (forcing fail-closed abstention).

**Acceptance Scenarios**:

1. **Given** a question whose topic is absent from the indexed corpus (or whose top retrieval evidence score falls below `RAG_MIN_EVIDENCE_SCORE`), **When** the graph executes the evidence assessment node, **Then** it bypasses answer generation, routes directly to the abstention node, returns `abstained = true`, provides a helpful Spanish explanation indicating no supporting legislation was found in the loaded corpus, and returns an empty `citations` list.
2. **Given** sufficient retrieved chunks, **When** the generator emits a `cited_chunk_id` that is not in the retrieved set (or omits citations altogether), **Then** the citation verifier rejects the draft, routes back to generation once with corrective instructions, and if the retry still fails validation, forces fail-closed abstention (`abstained = true`).
3. **Given** a valid grounded response, **When** citation verification succeeds, **Then** every returned citation corresponds 1-to-1 with an actual retrieved chunk ID from that turn.

---

### User Story 3 - Local Node-Level LangGraph Traceability & Graph Introspection (Priority: P1)

For every Tutor interaction, the student or reviewer (including portfolio evaluators) can inspect the exact LangGraph execution path: which nodes ran (`route_mode`, `rewrite_query`, `retrieve_legal_context`, `assess_evidence`, `generate_tutor_answer`, `verify_citations`, `abstain`, `finalize_turn`), latency per node, retrieved chunks with `vector_score`/`lexical_score`/`rrf_score`, grounding decisions, and the live Mermaid topology of the graph—100% locally in PostgreSQL without requiring any external SaaS.

**Why this priority**: Transparent agent orchestration and inspectable traces are core to both debugging legal accuracy and showcasing production LangGraph engineering.

**Independent Test**: Can be fully tested by executing a graph turn, verifying every visited node is recorded with latency and metadata in the response and in PostgreSQL `agent_runs`, and fetching the Mermaid graph definition via API.

**Acceptance Scenarios**:

1. **Given** any completed Tutor turn (grounded or abstained), **When** the turn finishes, **Then** a structured run record is persisted in `agent_runs` containing `run_id`, `thread_id`, visited node traces with per-node millisecond timings, retrieved chunks with score breakdowns, verified citations, and total latency.
2. **Given** a `run_id` or `thread_id`, **When** a caller requests run details or thread history via API, **Then** the service returns the complete persisted turns and node traces cleanly.
3. **Given** optional LangSmith environment variables (`LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`) are configured server-side, **When** the graph runs, **Then** LangChain tracing activates automatically while local PostgreSQL tracing remains fully functional when LangSmith is disabled.

---

### User Story 4 - FastAPI v1 Backend for Tutor Chat, Corpus Inspection, and Async PDF Ingestion (Priority: P2)

A web client (built in Spec 004) or API user interacts with the study assistant over clean versioned HTTP endpoints: chatting with the Legal Tutor, listing indexed laws and blocks, uploading a new PDF/TXT/MD file or triggering ingestion of local `data/boe_pdfs/` or `user_docs/` folders asynchronously, and polling live ingestion job progress.

**Why this priority**: Establishes the stable HTTP contract consumed by the Spec 004 Web UI and decouples long-running multi-hundred-page PDF ingestion from HTTP request timeouts.

**Independent Test**: Can be fully tested offline with FastAPI `TestClient` and mocked providers/repositories, plus live tests against PostgreSQL 16 on port `5435`.

**Acceptance Scenarios**:

1. **Given** the FastAPI server is running, **When** a client calls `GET /api/v1/health`, **Then** it returns database readiness, checkpointer readiness, corpus document/chunk totals, and active provider/model names without ever exposing API keys or secrets.
2. **Given** a client uploads a PDF to `POST /api/v1/corpus/ingest/upload` (with `source_type` and optional `block`/`law_code`), **When** the upload is accepted, **Then** the file is saved inside a gitignored local upload staging area, a background ingestion job starts immediately returning HTTP `202` with `job_id`, and `GET /api/v1/corpus/jobs/{job_id}` reports live progress (`status`, `total_pages`, `total_chunks`, `embedded_batches`, `errors`).
3. **Given** a client triggers local folder ingestion via `POST /api/v1/corpus/ingest/path`, **When** the requested target is outside allowed configured corpus roots (`BOE_PDF_DIR`, `USER_DOCS_DIR`, `sample_docs`), **Then** the API rejects the path traversal attempt with HTTP `400`.

---

### Edge Cases

- **LLM returns malformed JSON or prose instead of structured JSON**: Defensive JSON parsing extracts JSON from code fences; if parsing still fails, the verifier triggers the single retry pass, and falls back to fail-closed abstention if unparseable on retry.
- **Empty corpus on first startup**: Asking the Tutor a question when 0 documents are indexed cleanly returns `abstained = true` with a clear Spanish prompt to ingest legislation first (never a 500 error).
- **Follow-up question that changes topic completely**: `rewrite_query` keeps standalone queries intact when the user introduces a brand-new law/article rather than polluting the search with the previous topic.
- **Oversized upload or unsupported extension**: `POST /api/v1/corpus/ingest/upload` rejects unsupported extensions (anything other than `.pdf`, `.txt`, `.md`) with HTTP `400` and enforces a sane max upload size limit (e.g., 50 MB).
- **Path traversal on local path ingestion**: `POST /api/v1/corpus/ingest/path` resolves symlinks/paths strictly under whitelisted roots only.
- **Invalid `mode` reserved for Spec 003**: Requesting `"exam"` or `"review"` before Spec 003 returns a clean structured response/HTTP `501` rather than crashing.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST implement the study agent as a typed **LangGraph** `StateGraph` with an explicit router (`route_mode`) supporting `mode = "tutor"` now and cleanly extensible for `"exam"` and `"review"` in Spec 003.
- **FR-002**: System MUST persist multi-turn conversation state per `thread_id` in PostgreSQL 16 (port `5435`) via `langgraph-checkpoint-postgres` (`PostgresSaver`), while supporting an in-memory checkpointer (`MemorySaver`) for deterministic offline unit tests.
- **FR-003**: System MUST implement a multi-turn `rewrite_query` node that condenses follow-up questions using prior thread messages when history exists, while skipping unnecessary LLM calls on first-turn questions.
- **FR-004**: System MUST implement a `retrieve_legal_context` node calling `HybridRetriever.search(...)` on active (`vigente = true`) documents with optional `block`, `law_code`, `source_type`, and `include_historical` filters, plus optional `syllabus_scope` hints when a `block` filter is provided.
- **FR-005**: System MUST implement an `assess_evidence` grounding gate that routes to mandatory abstention whenever retrieved chunks are empty or top evidence fails the configured threshold (`RAG_MIN_EVIDENCE_SCORE`).
- **FR-006**: System MUST implement `generate_tutor_answer` using the adaptive `ChatModelClient` (with HTTP 400 fallback for `temperature` and `response_format`), producing clear Spanish explanations tailored to AGE C1 candidates along with structured `cited_chunk_ids` and an optional concise `study_tip`.
- **FR-007**: System MUST implement a deterministic `verify_citations` node validating that every emitted `cited_chunk_id` exists in that turn's `retrieved_chunks`; on validation failure, it MUST retry generation at most once with corrective feedback and force fail-closed abstention if the retry fails.
- **FR-008**: System MUST record node-level execution traces (`node`, `latency_ms`, `summary`, `metadata`) for every graph execution and persist completed runs in a PostgreSQL `agent_runs` table.
- **FR-009**: System MUST expose the compiled graph's live Mermaid topology for inspection and documentation.
- **FR-010**: System MUST provide a FastAPI v1 application (`src/boe_study_agent/api/app.py`) exposing health, Tutor chat, thread history, run trace inspection, Mermaid graph, corpus stats/documents, upload ingestion (202 Accepted), safe local-root folder ingestion, and job status polling endpoints.
- **FR-011**: System MUST NEVER expose LLM or embedding API keys in health, trace, or error responses, and MUST validate all uploaded filenames and local ingestion paths against traversal attacks.
- **FR-012**: System MUST provide CLI commands (`boe-agent ask "<question>"` and `boe-agent serve`) to test the LangGraph Tutor directly from the terminal and launch the FastAPI server.

### Key Entities *(include if feature involves data)*

- **StudyAgentState**: LangGraph state dictionary holding conversation `messages`, `mode`, `user_query`, `standalone_query`, retrieval `filters`, `retrieved_chunks`, `scope_notes`, `evidence_sufficient`, `draft_answer`, `study_tip`, `cited_chunk_ids`, `verified_citations`, `abstained`, `abstention_reason`, `retry_count`, and `trace_steps`.
- **AgentRunRecord (`agent_runs` table)**: Persisted execution log linking `run_id`, `thread_id`, `mode`, `user_query`, `standalone_query`, `answer`, `study_tip`, `abstained`, `abstention_reason`, `verified_citations_json`, `retrieved_chunks_json`, `trace_steps_json`, `total_latency_ms`, `model_name`, and `created_at`.
- **VerifiedCitation**: Structured citation returned to clients containing `chunk_id`, `law_code`, `law_title`, `citation_label`, `hierarchy_path`, `page_start`, `page_end`, `source_type`, `excerpt`, `vector_score`, `lexical_score`, and `rrf_score`.
- **TraceStep**: Node execution record containing `node`, `latency_ms`, `status`, `summary`, and structured `metadata`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of verified citations returned by `/api/v1/tutor/chat` reference real `chunk_id`s retrieved during that exact turn (0% fabricated citations accepted).
- **SC-002**: 100% of out-of-corpus queries (zero or below-threshold evidence) return `abstained = true` with zero hallucinated articles.
- **SC-003**: Multi-turn follow-up queries on the same `thread_id` persist state in PostgreSQL 16 (`langgraph-checkpoint-postgres`) and survive service restarts with full conversation recall.
- **SC-004**: 100% of completed graph runs record node-level execution traces (`trace_steps`) in `agent_runs` and return them via API without requiring LangSmith.
- **SC-005**: All offline unit, graph-routing, citation-verification, and FastAPI contract tests pass with `ruff check .` clean (0 errors) without requiring Ollama or external API keys, and PostgreSQL integration tests pass against port `5435`.

## Assumptions

- Spec 002 focuses on the LangGraph spine, Legal Tutor mode, local traceability, and FastAPI v1 backend; Exam Simulator & Study Progress nodes (`mode = "exam" | "review"`) will plug into the same graph in Spec 003, and the SPA Web UI will be built on top of these exact FastAPI v1 endpoints in Spec 004.
- Background ingestion jobs run via FastAPI `BackgroundTasks` (or thread pool) writing progress to `ingestion_jobs`, avoiding external broker infrastructure (no Redis/Celery needed for single-user local study).
