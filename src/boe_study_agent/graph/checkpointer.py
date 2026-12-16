"""LangGraph checkpointer lifecycle management (`PostgresSaver` + `MemorySaver`)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool


class CheckpointerManager:
    """Manages either a pooled PostgreSQL checkpointer or an in-memory checkpointer for tests."""

    def __init__(
        self,
        *,
        backend: str,
        saver: Any,
        pool: ConnectionPool[Any] | None = None,
    ) -> None:
        self.backend = backend
        self.saver = saver
        self._pool = pool

    @classmethod
    def create_memory(cls) -> CheckpointerManager:
        """Create an in-memory LangGraph checkpointer (ideal for offline unit/API tests)."""
        return cls(backend="memory", saver=MemorySaver(), pool=None)

    @classmethod
    def create_postgres(cls, database_url: str) -> CheckpointerManager:
        """Create and initialize a PostgreSQL 16 `PostgresSaver` backed by `psycopg_pool`."""
        pool: ConnectionPool[Any] = ConnectionPool(
            conninfo=database_url,
            max_size=10,
            open=True,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        saver = PostgresSaver(pool)
        saver.setup()
        return cls(backend="postgres", saver=saver, pool=pool)

    def close(self) -> None:
        """Close underlying PostgreSQL pool if active."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None
