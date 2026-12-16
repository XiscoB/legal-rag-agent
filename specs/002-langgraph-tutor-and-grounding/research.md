# Research & Architectural Decisions: Spec 002

**Feature**: `002-langgraph-tutor-and-grounding`
**Date**: 2026-12-16

## 1. LangGraph Checkpointing Strategy (`PostgresSaver` + `MemorySaver`)

- **Decision**: Use `langgraph.checkpoint.postgres.PostgresSaver` backed by a `psycopg_pool.ConnectionPool` (with `autocommit=True, prepare_threshold=0` as required by LangGraph's Postgres checkpointer `setup()`). Provide a `MemorySaver` option injected cleanly during offline unit/API tests.
- **Rationale**: Keeps all application state (corpus, chunks, ingestion jobs, LangGraph checkpoints, and agent run traces) inside the single PostgreSQL 16 container on port `5435`, while keeping offline tests 100% fast and Docker-free.
- **Alternatives considered**: SQLite checkpointer (splits state across two databases); stateless history passed from browser (loses server-side graph state and checkpoint replay capabilities).

## 2. Synchronous Graph Execution inside FastAPI (`def` / threadpool)

- **Decision**: Build LangGraph nodes using synchronous calls to our existing `HybridRetriever` and `OpenAICompatChatClient` (which use synchronous `psycopg` and `httpx.Client`) and execute graph invocations inside FastAPI synchronous endpoints or `anyio.to_thread.run_sync`.
- **Rationale**: Avoids Windows `ProactorEventLoop` incompatibilities with `psycopg` async on Windows while keeping concurrency clean via Starlette's worker threadpool.
- **Alternatives considered**: Rewriting all Spec 001 repositories and clients to async (`AsyncPostgresSaver` + `AsyncConnectionPool`), which requires `WindowsSelectorEventLoopPolicy` workarounds on Windows.

## 3. Adaptive Model Invocation Inside LangGraph

- **Decision**: Invoke our Spec 001 `ChatModelClient` (`OpenAICompatChatClient` / `MockChatClient`) inside `rewrite_query` and `generate_tutor_answer` nodes rather than binding directly to raw `ChatOpenAI`.
- **Rationale**: Guarantees 100% consistent HTTP 400 adaptive fallback (`temperature` and `response_format` omission) across Ollama, LAN `llama.cpp`/`vLLM`, and strict OpenAI-compatible reasoning models, while keeping LangGraph state transitions, conditional edges, and checkpointing 100% native to `langgraph`. Optional LangSmith env vars (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`) are still honored cleanly by LangGraph's runtime.

## 4. Citation Grounding & Fail-Closed Self-Correction Loop

- **Decision**: Assign each retrieved chunk an explicit stable ID (`chunk_id`) in the prompt context (`[chunk_id=42 | Ley 39/2015, art. 122 | pág. 65]`). Require JSON output (`{answer, cited_chunk_ids, study_tip, abstain, abstention_reason}`). The deterministic `verify_citations` node checks:
  1. If `abstain` is true → route to `abstain`.
  2. Otherwise, filter/verify `cited_chunk_ids` against the retrieved set. If any invalid ID was hallucinated OR `cited_chunk_ids` is empty:
     - If `retry_count < 1`: append explicit corrective feedback to state and loop back to `generate_tutor_answer`.
     - Else: route to `abstain` (fail-closed!).
- **Rationale**: Demonstrates a real cyclical LangGraph self-correction edge (not just a linear chain) while guaranteeing 0% fabricated citations.

## 5. Evidence Threshold Calibration for Hybrid RRF (Empirically Calibrated on Real `bge-m3`)

- **Decision**: Gate evidence with a **two-layer defense**:
  1. **Fast deterministic gate (`assess_evidence`)**: Requires `len(retrieved_chunks) > 0`, `top_rrf >= rag_min_evidence_score` (default `0.015`), AND `(top_lexical > 0.0 or top_vector >= rag_min_vector_score)` with `rag_min_vector_score = 0.45`.
  2. **Model-level legal sufficiency check (`generate_tutor_answer`)**: Even when general Spanish legal prose clears cosine `0.45` (e.g., asking about CE 1978 when only Block 3 is loaded), the Tutor prompt explicitly requires returning `abstain: true` if no retrieved chunk directly supports the specific legal question.
- **Rationale**: Live calibration against 773 real Block 5 BOE chunks embedded with Ollama `bge-m3` showed genuine legal matches scoring `vec = 0.61–0.73` (usually with `lex > 0`), whereas completely unrelated queries ("receta de paella valenciana") hit a `bge-m3` noise floor of `vec = 0.315, lex = 0.000`. Setting `rag_min_vector_score = 0.45` cleanly rejects off-topic queries at zero LLM cost while preserving high recall on genuine legal queries.
