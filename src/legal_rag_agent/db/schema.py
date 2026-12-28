"""PostgreSQL 16 + pgvector + Spanish unaccent schema definitions."""

from __future__ import annotations

import psycopg


def build_schema_sql(embedding_dimensions: int = 1024) -> list[str]:
    """Return ordered, idempotent DDL statements for legal-rag-agent."""
    if embedding_dimensions < 8 or embedding_dimensions > 4096:
        raise ValueError(
            f"embedding_dimensions must be between 8 and 4096, got {embedding_dimensions}"
        )

    return [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        "CREATE EXTENSION IF NOT EXISTS unaccent;",
        """
        CREATE OR REPLACE FUNCTION public.boe_unaccent(input_text text)
        RETURNS text
        LANGUAGE sql
        IMMUTABLE
        PARALLEL SAFE
        AS $$
            SELECT public.unaccent('public.unaccent'::regdictionary, coalesce(input_text, ''));
        $$;
        """,
        """
        CREATE TABLE IF NOT EXISTS legal_documents (
            id BIGSERIAL PRIMARY KEY,
            law_code TEXT NOT NULL,
            title TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK (
                source_type IN ('boe_official', 'syllabus_scope', 'private_notes')
            ),
            source_path TEXT NOT NULL,
            sha256 CHAR(64) NOT NULL UNIQUE,
            blocks TEXT[] NOT NULL DEFAULT '{}'::text[],
            page_count INTEGER NOT NULL CHECK (page_count >= 1),
            parser_backend TEXT NOT NULL DEFAULT 'pymupdf',
            vigente BOOLEAN NOT NULL DEFAULT TRUE,
            superseded_by BIGINT NULL REFERENCES legal_documents(id) ON DELETE SET NULL,
            consolidation_date DATE NULL,
            metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_legal_documents_active_law_code
            ON legal_documents (law_code, source_type)
            WHERE vigente = TRUE;
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_legal_documents_blocks_gin
            ON legal_documents USING GIN (blocks);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_legal_documents_vigente_source
            ON legal_documents (vigente, source_type, law_code);
        """,
        f"""
        CREATE TABLE IF NOT EXISTS legal_chunks (
            id BIGSERIAL PRIMARY KEY,
            document_id BIGINT NOT NULL REFERENCES legal_documents(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
            unit_type TEXT NOT NULL CHECK (
                unit_type IN (
                    'articulo', 'disposicion', 'preambulo', 'anexo', 'seccion', 'alcance'
                )
            ),
            article_number TEXT NULL,
            citation_label TEXT NOT NULL,
            hierarchy_path TEXT NOT NULL,
            page_start INTEGER NOT NULL CHECK (page_start >= 1),
            page_end INTEGER NOT NULL CHECK (page_end >= page_start),
            content TEXT NOT NULL,
            embedding vector({embedding_dimensions}) NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (
                setweight(
                    to_tsvector(
                        'spanish',
                        public.boe_unaccent(citation_label || ' ' || hierarchy_path)
                    ),
                    'A'
                ) ||
                setweight(
                    to_tsvector('spanish', public.boe_unaccent(content)),
                    'B'
                )
            ) STORED,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (document_id, chunk_index)
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_legal_chunks_document_id
            ON legal_chunks (document_id);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_legal_chunks_article_number
            ON legal_chunks (article_number);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_legal_chunks_tsv_gin
            ON legal_chunks USING GIN (tsv);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_legal_chunks_embedding_hnsw
            ON legal_chunks USING hnsw (embedding vector_cosine_ops);
        """,
        """
        CREATE TABLE IF NOT EXISTS ingestion_jobs (
            id UUID PRIMARY KEY,
            status TEXT NOT NULL CHECK (
                status IN ('pending', 'running', 'completed', 'completed_with_errors', 'failed')
            ),
            target_path TEXT NOT NULL,
            source_type TEXT NOT NULL,
            parser_backend TEXT NOT NULL,
            total_files INTEGER NOT NULL DEFAULT 0,
            processed_files INTEGER NOT NULL DEFAULT 0,
            skipped_files INTEGER NOT NULL DEFAULT 0,
            failed_files INTEGER NOT NULL DEFAULT 0,
            total_pages INTEGER NOT NULL DEFAULT 0,
            total_chunks INTEGER NOT NULL DEFAULT 0,
            embedded_batches INTEGER NOT NULL DEFAULT 0,
            current_file TEXT NULL,
            errors_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            finished_at TIMESTAMPTZ NULL
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_started_at
            ON ingestion_jobs (started_at DESC);
        """,
        """
        CREATE TABLE IF NOT EXISTS agent_runs (
            id UUID PRIMARY KEY,
            thread_id TEXT NOT NULL,
            mode TEXT NOT NULL CHECK (mode IN ('tutor', 'exam', 'review')),
            user_query TEXT NOT NULL,
            standalone_query TEXT NOT NULL,
            filters_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            answer TEXT NOT NULL,
            study_tip TEXT NULL,
            abstained BOOLEAN NOT NULL DEFAULT FALSE,
            abstention_reason TEXT NULL,
            verified_citations_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            retrieved_chunks_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            trace_steps_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            retry_count INTEGER NOT NULL DEFAULT 0,
            model_name TEXT NOT NULL DEFAULT '',
            total_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_agent_runs_thread_created
            ON agent_runs (thread_id, created_at ASC);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_agent_runs_created
            ON agent_runs (created_at DESC);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_agent_runs_mode_abstained
            ON agent_runs (mode, abstained, created_at DESC);
        """,
        """
        CREATE TABLE IF NOT EXISTS exam_sessions (
            id UUID PRIMARY KEY,
            session_type TEXT NOT NULL CHECK (
                session_type IN ('practice', 'simulacro', 'supuesto_practico', 'weak_review')
            ),
            status TEXT NOT NULL CHECK (status IN ('in_progress', 'completed')),
            exam_profile TEXT NOT NULL DEFAULT 'age_c1_parte1',
            block_weights_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            case_scenario TEXT NULL,
            block TEXT NULL,
            law_code TEXT NULL,
            topic TEXT NULL,
            difficulty TEXT NOT NULL CHECK (difficulty IN ('facil', 'medio', 'dificil')),
            penalty_per_wrong DOUBLE PRECISION NOT NULL DEFAULT 0.3333,
            total_questions INTEGER NOT NULL CHECK (total_questions >= 1),
            answered_count INTEGER NOT NULL DEFAULT 0,
            correct_count INTEGER NOT NULL DEFAULT 0,
            wrong_count INTEGER NOT NULL DEFAULT 0,
            blank_count INTEGER NOT NULL DEFAULT 0,
            raw_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            score_over_10 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            score_over_50 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            passed_cutoff_25 BOOLEAN NOT NULL DEFAULT FALSE,
            review_summary TEXT NULL,
            started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            completed_at TIMESTAMPTZ NULL
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_exam_sessions_started_at
            ON exam_sessions (started_at DESC);
        """,
        """
        CREATE TABLE IF NOT EXISTS exam_questions (
            id UUID PRIMARY KEY,
            session_id UUID NOT NULL REFERENCES exam_sessions(id) ON DELETE CASCADE,
            question_index INTEGER NOT NULL CHECK (question_index >= 0),
            chunk_id BIGINT NULL REFERENCES legal_chunks(id) ON DELETE SET NULL,
            law_code TEXT NOT NULL,
            law_title TEXT NOT NULL,
            article_number TEXT NULL,
            citation_label TEXT NOT NULL,
            hierarchy_path TEXT NOT NULL,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            blocks TEXT[] NOT NULL DEFAULT '{}'::text[],
            difficulty TEXT NOT NULL,
            stem TEXT NOT NULL,
            options_json JSONB NOT NULL,
            correct_option CHAR(1) NOT NULL CHECK (correct_option IN ('A', 'B', 'C', 'D')),
            explanation TEXT NOT NULL,
            option_explanations_json JSONB NOT NULL,
            selected_option CHAR(1) NULL CHECK (
                selected_option IS NULL OR selected_option IN ('A', 'B', 'C', 'D')
            ),
            is_blank BOOLEAN NOT NULL DEFAULT FALSE,
            is_correct BOOLEAN NULL,
            answered_at TIMESTAMPTZ NULL,
            UNIQUE (session_id, question_index)
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_exam_questions_session
            ON exam_questions (session_id, question_index);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_exam_questions_law_article
            ON exam_questions (law_code, article_number);
        """,
        """
        CREATE TABLE IF NOT EXISTS article_mastery (
            law_code TEXT NOT NULL,
            article_key TEXT NOT NULL,
            law_title TEXT NOT NULL,
            citation_label TEXT NOT NULL,
            hierarchy_path TEXT NOT NULL DEFAULT '',
            blocks TEXT[] NOT NULL DEFAULT '{}'::text[],
            attempts INTEGER NOT NULL DEFAULT 0,
            correct_count INTEGER NOT NULL DEFAULT 0,
            wrong_count INTEGER NOT NULL DEFAULT 0,
            blank_count INTEGER NOT NULL DEFAULT 0,
            accuracy_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            mastery_score DOUBLE PRECISION NOT NULL DEFAULT 50.0,
            last_was_correct BOOLEAN NULL,
            last_answered_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (law_code, article_key)
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_article_mastery_weakest
            ON article_mastery (mastery_score ASC, wrong_count DESC, last_answered_at ASC);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_article_mastery_blocks_gin
            ON article_mastery USING GIN (blocks);
        """,
    ]


def drop_schema(database_url: str) -> None:
    """Drop application tables (intended strictly for test/dev resets)."""
    with psycopg.connect(database_url, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS exam_questions CASCADE;")
            cur.execute("DROP TABLE IF EXISTS exam_sessions CASCADE;")
            cur.execute("DROP TABLE IF EXISTS article_mastery CASCADE;")
            cur.execute("DROP TABLE IF EXISTS agent_runs CASCADE;")
            cur.execute("DROP TABLE IF EXISTS legal_chunks CASCADE;")
            cur.execute("DROP TABLE IF EXISTS legal_documents CASCADE;")
            cur.execute("DROP TABLE IF EXISTS ingestion_jobs CASCADE;")
        conn.commit()


def ensure_schema(database_url: str, embedding_dimensions: int = 1024) -> None:
    """Create extensions, helper functions, tables, and indexes idempotently."""
    statements = build_schema_sql(embedding_dimensions=embedding_dimensions)
    with psycopg.connect(database_url, autocommit=False) as conn:
        with conn.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)
        conn.commit()
