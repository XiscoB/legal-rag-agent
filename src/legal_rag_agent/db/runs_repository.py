"""PostgreSQL and in-memory repositories for local LangGraph run traceability (`agent_runs`)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from legal_rag_agent.schemas import (
    AgentRunRecord,
    RetrievalResult,
    TraceStep,
    VerifiedCitation,
)


class RunsStore(Protocol):
    """Protocol implemented by PostgreSQL and in-memory run trace stores."""

    def save_run(self, run: AgentRunRecord) -> AgentRunRecord: ...

    def get_run(self, run_id: UUID) -> AgentRunRecord | None: ...

    def list_thread_history(self, thread_id: str, limit: int = 50) -> list[AgentRunRecord]: ...

    def list_recent_runs(self, limit: int = 20) -> list[AgentRunRecord]: ...


class InMemoryRunsRepository:
    """Fast in-memory run store for deterministic offline unit and API contract tests."""

    def __init__(self) -> None:
        self._runs: dict[UUID, AgentRunRecord] = {}
        self._order: list[UUID] = []

    def save_run(self, run: AgentRunRecord) -> AgentRunRecord:
        stored = run.model_copy(
            update={"created_at": run.created_at or datetime.now(UTC)},
            deep=True,
        )
        self._runs[stored.run_id] = stored
        self._order.append(stored.run_id)
        return stored

    def get_run(self, run_id: UUID) -> AgentRunRecord | None:
        item = self._runs.get(run_id)
        return item.model_copy(deep=True) if item else None

    def list_thread_history(self, thread_id: str, limit: int = 50) -> list[AgentRunRecord]:
        matches = [self._runs[rid] for rid in self._order if self._runs[rid].thread_id == thread_id]
        return [m.model_copy(deep=True) for m in matches[-limit:]]

    def list_recent_runs(self, limit: int = 20) -> list[AgentRunRecord]:
        return [self._runs[rid].model_copy(deep=True) for rid in reversed(self._order[-limit:])]


class AgentRunsRepository:
    """PostgreSQL repository persisting every LangGraph execution trace in `agent_runs`."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        return psycopg.connect(self._database_url, row_factory=dict_row, autocommit=False)

    def save_run(self, run: AgentRunRecord) -> AgentRunRecord:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO agent_runs (
                        id, thread_id, mode, user_query, standalone_query, filters_json,
                        answer, study_tip, abstained, abstention_reason,
                        verified_citations_json, retrieved_chunks_json, trace_steps_json,
                        retry_count, model_name, total_latency_ms
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s::jsonb,
                        %s, %s, %s, %s,
                        %s::jsonb, %s::jsonb, %s::jsonb,
                        %s, %s, %s
                    )
                    RETURNING *;
                    """,
                    (
                        run.run_id,
                        run.thread_id,
                        run.mode,
                        run.user_query,
                        run.standalone_query,
                        json.dumps(run.filters, ensure_ascii=False),
                        run.answer,
                        run.study_tip,
                        run.abstained,
                        run.abstention_reason,
                        json.dumps(
                            [c.model_dump() for c in run.citations], ensure_ascii=False
                        ),
                        json.dumps(
                            [r.model_dump() for r in run.retrieved_chunks], ensure_ascii=False
                        ),
                        json.dumps([t.model_dump() for t in run.trace], ensure_ascii=False),
                        run.retry_count,
                        run.model_name,
                        run.total_latency_ms,
                    ),
                )
                row = cur.fetchone()
            conn.commit()
            assert row is not None
            return self._row_to_run(row)

    def get_run(self, run_id: UUID) -> AgentRunRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM agent_runs WHERE id = %s;", (run_id,))
            row = cur.fetchone()
            return self._row_to_run(row) if row else None

    def list_thread_history(self, thread_id: str, limit: int = 50) -> list[AgentRunRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM agent_runs
                WHERE thread_id = %s
                ORDER BY created_at ASC
                LIMIT %s;
                """,
                (thread_id, limit),
            )
            return [self._row_to_run(r) for r in cur.fetchall()]

    def list_recent_runs(self, limit: int = 20) -> list[AgentRunRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM agent_runs
                ORDER BY created_at DESC
                LIMIT %s;
                """,
                (limit,),
            )
            return [self._row_to_run(r) for r in cur.fetchall()]

    @staticmethod
    def _row_to_run(row: dict[str, Any]) -> AgentRunRecord:
        return AgentRunRecord(
            run_id=row["id"],
            thread_id=str(row["thread_id"]),
            mode=row["mode"],
            user_query=str(row["user_query"]),
            standalone_query=str(row["standalone_query"]),
            filters=dict(row.get("filters_json") or {}),
            answer=str(row["answer"]),
            study_tip=row.get("study_tip"),
            abstained=bool(row["abstained"]),
            abstention_reason=row.get("abstention_reason"),
            citations=[VerifiedCitation(**c) for c in (row.get("verified_citations_json") or [])],
            retrieved_chunks=[
                RetrievalResult(**c) for c in (row.get("retrieved_chunks_json") or [])
            ],
            trace=[TraceStep(**t) for t in (row.get("trace_steps_json") or [])],
            retry_count=int(row.get("retry_count") or 0),
            model_name=str(row.get("model_name") or ""),
            total_latency_ms=float(row.get("total_latency_ms") or 0.0),
            created_at=row.get("created_at"),
        )
