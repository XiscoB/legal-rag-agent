"""Shared pytest fixtures for offline unit tests and PostgreSQL 16 integration tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from boe_study_agent.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS_DIR = REPO_ROOT / "sample_docs"


@pytest.fixture
def sample_docs_dir() -> Path:
    return SAMPLE_DOCS_DIR


@pytest.fixture
def integration_database_url() -> str:
    return os.environ.get(
        "TEST_DATABASE_URL",
        os.environ.get("DATABASE_URL", "postgresql://boe:boe@localhost:5435/boe_study"),
    )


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
    )
