# Data Model: Spec 002 — LangGraph Checkpoints & Local Run Traceability

**Feature**: `002-langgraph-tutor-and-grounding`
**Database**: PostgreSQL 16 + `pgvector` (port `5435`, DB `boe_study`)

## New PostgreSQL Tables

### 1. LangGraph Checkpointer Tables (managed by `langgraph-checkpoint-postgres`)
Created idempotently via `PostgresSaver.setup()`:
- `checkpoints`
- `checkpoint_blobs`
- `checkpoint_writes`
- `checkpoint_migrations`

Stores serialized `StudyAgentState` snapshots keyed by `thread_id` and `checkpoint_ns`.

### 2. `agent_runs` (Local Execution Traceability Store)
Persists full inspectable traces for every graph run (consumed by `/api/v1/runs/{run_id}`, `/api/v1/threads/{thread_id}/history`, and Spec 004 UI trace inspector).

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Unique run identifier (`run_id`) |
| `thread_id` | `TEXT` | `NOT NULL` | Conversation thread ID matching LangGraph `configurable.thread_id` |
| `mode` | `TEXT` | `NOT NULL CHECK IN ('tutor', 'exam', 'review')` | Active agent mode |
| `user_query` | `TEXT` | `NOT NULL` | Original student question/input |
| `standalone_query` | `TEXT` | `NOT NULL` | Query after multi-turn rewrite (or identical to `user_query`) |
| `filters_json` | `JSONB` | `NOT NULL DEFAULT '{}'::jsonb` | Applied `block`, `law_code`, `source_type`, `include_historical` filters |
| `answer` | `TEXT` | `NOT NULL` | Final Spanish response (or abstention message) |
| `study_tip` | `TEXT` | `NULL` | Optional concise AGE C1 exam mnemonic/tip |
| `abstained` | `BOOLEAN` | `NOT NULL DEFAULT FALSE` | True if agent abstained |
| `abstention_reason` | `TEXT` | `NULL` | Machine/human reason for abstention |
| `verified_citations_json` | `JSONB` | `NOT NULL DEFAULT '[]'::jsonb` | Verified citations with exact law/article/page/excerpt |
| `retrieved_chunks_json` | `JSONB` | `NOT NULL DEFAULT '[]'::jsonb` | Top retrieved chunks with `vector_score`, `lexical_score`, `rrf_score` |
| `trace_steps_json` | `JSONB` | `NOT NULL DEFAULT '[]'::jsonb` | Ordered list of visited LangGraph nodes with latencies & summaries |
| `retry_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Number of citation re-grounding retries triggered |
| `model_name` | `TEXT` | `NOT NULL` | Configured LLM model identifier |
| `total_latency_ms` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 0.0` | End-to-end graph execution duration |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Run timestamp |

**Indexes**:
- `idx_agent_runs_thread_created`: `(thread_id, created_at ASC)`
- `idx_agent_runs_created`: `(created_at DESC)`
- `idx_agent_runs_mode_abstained`: `(mode, abstained, created_at DESC)`

## LangGraph Topology (Spec 002)

```mermaid
flowchart TD
    START([START]) --> route_mode
    route_mode -->|tutor| rewrite_query
    rewrite_query --> retrieve_legal_context
    retrieve_legal_context --> assess_evidence
    assess_evidence -->|sufficient| generate_tutor_answer
    assess_evidence -->|insufficient| abstain
    generate_tutor_answer --> verify_citations
    verify_citations -->|valid| finalize_turn
    verify_citations -->|retry_once| generate_tutor_answer
    verify_citations -->|failed_or_abstain| abstain
    abstain --> finalize_turn
    finalize_turn --> END([END])
```
