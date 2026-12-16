# boe-study-agent Constitution

## Core Principles

### I. Verifiable Legal Grounding and Mandatory Abstention (NON-NEGOTIABLE)
Every legal explanation, exam question, distractor explanation, and study recommendation generated
by `boe-study-agent` MUST be strictly grounded in retrieved chunks from the indexed corpus. If no
retrieved chunk satisfies the configured evidence threshold, or if the indexed legislation does not
support a definitive legal answer, the agent MUST explicitly abstain (`abstained = true`) and
inform the student which law or topic is missing from the loaded corpus. Fabricated articles,
invented deadlines, or unsupported legal interpretations are strictly forbidden.

### II. Exact Spanish Legal Citations
Every normative claim in Tutor answers, exam questions, and correction rationales MUST include a
verifiable citation specifying the exact law and legal unit (e.g., `Ley 39/2015, art. 21.2` or
`CE 1978, art. 103.1`, plus Disposición adicional/transitoria/final when applicable). Post-generation
validation MUST verify that all cited chunk IDs belong to the actual retrieved context for that
turn; invalid or ungrounded citations MUST be rejected and trigger re-grounding or abstention.

### III. Stateful LangGraph Orchestration with Transparent Traceability
Agent workflows (Legal Tutor, AGE C1 Exam Simulator & Grader, and Weak-Spot Review Planner) MUST be
implemented as an explicit, inspectable **LangGraph** state graph with persistent PostgreSQL
checkpointing (`langgraph-checkpoint-postgres`). Every graph run MUST record structured execution
traces locally (visited nodes, latencies, retrieved chunks, RRF/vector/lexical scores, grounding
decisions, and tool invocations) persisted in PostgreSQL and inspectable in the Web UI. Optional
LangSmith tracing MAY be enabled via server-side `.env` variables, but full observability MUST work
100% locally with zero external SaaS dependencies.

### IV. Structure-Aware Ingestion for Large Legal PDFs
PDF ingestion MUST sit behind a clean `DocumentParser` adapter interface with **PyMuPDF /
`pymupdf4llm`** as the fast, CPU-friendly default backend and **Docling** available as an optional
extra (`[docling]`) with lazy imports for scanned PDFs or complex layouts. Ingestion MUST strip
repetitive BOE headers/footers, preserve Spanish legal hierarchy (`Título > Capítulo > Sección >
Artículo > Disposición` with graceful heading fallback for private study notes), batch embedding
requests, and expose progress tracking for multi-hundred-page documents.

### V. Idempotent Ingestion and Regulatory Validity Control
Document ingestion MUST be strictly idempotent by SHA-256 content hash: re-ingesting an identical
file MUST NOT create duplicate document or chunk rows. Uploading a newer consolidated revision of
the same law (`law_code`) MUST atomically supersede prior versions by setting `vigente = false` on
older revisions and `vigente = true` on the active revision. Default hybrid retrieval (`pgvector`
HNSW + Spanish `tsvector`/`unaccent` GIN + RRF fusion) MUST filter `WHERE vigente = true` in SQL
prior to ranking unless historical lookup is explicitly requested.

### VI. Local-First Execution and Adaptive Provider Portability
The complete system MUST run 100% locally at zero cost using Docker (`pgvector/pgvector:pg16` on
port `5435`) and Ollama (`bge-m3` for embeddings and `qwen2.5:7b-instruct` for generation). LLM and
embedding clients MUST be configurable exclusively through server-side `.env` variables to target
local LAN inference servers (`Ollama`, `llama.cpp`, `vLLM`) or OpenAI-compatible cloud APIs,
including adaptive HTTP 400 fallback when a model rejects `temperature` or `response_format`. The
browser UI MUST NEVER request, store, or transmit third-party API keys.

### VII. Copyright Hygiene and Lightweight Repository
The public GitHub repository MUST NEVER contain copyrighted third-party academy syllabi or heavy
binary PDF blobs. Official public BOE consolidated PDFs are placed locally in `data/boe_pdfs/`
(gitignored) and private study notes in `user_docs/` (gitignored, tagged `source_type =
"private_notes"`). Only lightweight official public BOE text excerpts (`sample_docs/`) may be
committed to git for reproducible tests, CI, and evaluation baselines.

### VIII. Offline-Testable Architecture, Real Evals, and Clean UI Security
All deterministic logic (PDF cleaning, Spanish legal chunking, SHA-256 idempotency, validity
versioning, RRF fusion, citation validation, exam scoring with `-1/3` penalty, LangGraph routing,
and FastAPI contracts with deterministic mock providers) MUST pass `ruff check` and `pytest`
offline in GitHub Actions without a GPU, Ollama, or paid API keys. Reported evaluation metrics in
`evals/` and documentation MUST come exclusively from real automated evaluation runs. The FastAPI-
served Web UI MUST require zero Node build tooling, support light/dark themes, and avoid unsafe
`innerHTML` DOM injection.

## Technical Constraints & Architectural Standards

- **Runtime & Stack**: Python 3.12+ managed with `uv`, FastAPI, Pydantic v2, `psycopg` (v3),
  `pgvector`, `httpx`, `langgraph`, `langgraph-checkpoint-postgres`, `langchain-core`,
  `langchain-openai`, `pymupdf` / `pymupdf4llm`, and optional `[docling]` extra.
- **Database**: PostgreSQL 16 with `pgvector` extension on host port **`5435`** via
  `docker-compose.yml` (`boe-study-postgres`, DB `boe_study`), compatible with managed PostgreSQL
  via `DATABASE_URL`.
- **Exam Simulation Standards**: AGE C1 multiple-choice questions MUST use 4 options (`A`/`B`/`C`/`D`),
  support both **Practice** (immediate question-by-question feedback) and **Mock Exam / Simulacro**
  (N-question timed/scored blocks with configurable `-1/3` penalty for wrong answers, `+1` correct,
  `0` blank), explain why distractors are wrong with exact article citations, and persist accuracy
  per `law_code` and `article` for targeted weak-spot review sessions.
- **Language Convention**: Code, comments, git commit messages, Spec Kit artifacts, and `README.md`
  MUST be written in English; the Web UI copy, Spanish BOE legislation corpus, exam questions, and
  `evals/` dataset MUST be written in Spanish.
- **Non-Goals**: Multi-user SaaS authentication, Kubernetes deployment manifests, frontend Node/npm
  build pipelines, browser-side API key forms, and storing copyrighted third-party materials in git.

## Development Workflow & Quality Gates

- **Spec-Driven Development**: All features MUST follow the GitHub Spec Kit lifecycle
  (`constitution -> specify -> clarify -> plan -> tasks -> analyze -> implement`) across five
  incremental specs (`001` through `005`):
  1. `001-legal-pdf-ingestion-and-hybrid-rag`
  2. `002-langgraph-tutor-and-grounding`
  3. `003-exam-simulator-and-study-progress`
  4. `004-study-web-ui-and-corpus-manager`
  5. `005-evals-ci-and-portfolio-polish`
- **Atomic Git History**: Commits MUST be atomic and use English Conventional Commits (`feat:`,
  `fix:`, `test:`, `docs:`, `chore:`).
- **Quality Gates Before Completing a Spec**:
  1. `ruff check .` passes with zero errors.
  2. Offline `pytest` unit and contract suites pass with zero failures.
  3. PostgreSQL integration tests pass against the `pgvector/pgvector:pg16` container on port `5435`.
  4. No `.env`, `data/boe_pdfs/*.pdf`, `user_docs/*`, or private prompt files are tracked by git.

## Governance

This Constitution governs all specifications, architectural plans, tasks, and pull requests in
`boe-study-agent`.

- **Compliance Check**: Every `spec.md` and `plan.md` MUST verify compliance with all eight Core
  Principles before implementation begins. Intentional exceptions require explicit written
  justification and maintainer approval.
- **Amendment Procedure**: Changes to this Constitution require updating
  `.specify/memory/constitution.md`, incrementing the semantic version (`MAJOR` for breaking
  principle changes, `MINOR` for new principles or expanded constraints, `PATCH` for clarifications),
  updating `Last Amended`, and documenting the rationale in the commit message.

**Version**: 1.0.0 | **Ratified**: 2026-12-16 | **Last Amended**: 2026-12-16
