"""Shared pytest fixtures for offline unit tests and isolated Postgres 16 integration tests."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import psycopg
import pytest

from legal_rag_agent.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS_DIR = REPO_ROOT / "sample_docs"


def _ensure_test_database(test_db_url: str) -> None:
    """Create the isolated `boe_study_test` database on port 5435 if it does not exist yet."""
    parsed = urlparse(test_db_url)
    db_name = parsed.path.lstrip("/")
    if not db_name or db_name == "postgres":
        return
    admin_url = urlunparse(parsed._replace(path="/postgres"))
    try:
        with (
            psycopg.connect(admin_url, autocommit=True, connect_timeout=3) as conn,
            conn.cursor() as cur,
        ):
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (db_name,))
            if cur.fetchone() is None:
                cur.execute(f'CREATE DATABASE "{db_name}";')
    except Exception:
        # Individual integration tests handle unreachable PostgreSQL via pytest.skip
        return


@pytest.fixture
def sample_docs_dir() -> Path:
    return SAMPLE_DOCS_DIR


@pytest.fixture
def integration_database_url() -> str:
    url = os.environ.get(
        "TEST_DATABASE_URL",
        "postgresql://boe:boe@localhost:5435/boe_study_test",
    )
    _ensure_test_database(url)
    return url


@pytest.fixture
def test_settings(integration_database_url: str, tmp_path: Path) -> Settings:
    return Settings(
        DATABASE_URL=integration_database_url,
        EMBEDDING_PROVIDER="mock",
        EMBEDDING_DIMENSIONS=64,
        EMBEDDING_BATCH_SIZE=4,
        LLM_PROVIDER="mock",
        BOE_PDF_DIR=tmp_path / "boe_pdfs",
        USER_DOCS_DIR=tmp_path / "user_docs",
        UPLOADS_DIR=tmp_path / "uploads",
    )
