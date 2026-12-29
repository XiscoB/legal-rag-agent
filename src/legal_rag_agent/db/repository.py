"""PostgreSQL repository for versioned legal documents, chunks, and ingestion jobs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from legal_rag_agent.schemas import (
    ChunkDraft,
    CorpusStats,
    FileIngestOutcome,
    IngestionErrorItem,
    IngestionJobRecord,
    JobStatus,
    LegalDocumentRecord,
    SourceType,
)


def _merge_blocks(existing: Sequence[str], new_blocks: Sequence[str]) -> list[str]:
    """Deterministically union and deduplicate study block tags preserving order."""
    seen: set[str] = set()
    merged: list[str] = []
    for item in [*existing, *new_blocks]:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            merged.append(clean)
    return merged


class LegalCorpusRepository:
    """Data-access layer for `legal_documents`, `legal_chunks`, and `ingestion_jobs`."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url
        self._catalog_cache: tuple[float, list[dict[str, str]]] | None = None

    @property
    def database_url(self) -> str:
        return self._database_url

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        conn = psycopg.connect(self._database_url, row_factory=dict_row, autocommit=False)
        register_vector(conn)
        return conn

    # ------------------------------------------------------------------
    # Document lookup, multi-block deduplication, and atomic superseding
    # ------------------------------------------------------------------

    def get_document_by_sha256(self, sha256: str) -> LegalDocumentRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM legal_documents WHERE sha256 = %s;", (sha256,))
            row = cur.fetchone()
            return self._row_to_document(row) if row else None

    def merge_document_blocks(self, document_id: int, blocks: Sequence[str]) -> LegalDocumentRecord:
        """Attach additional study block tags to an already-ingested document."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT blocks FROM legal_documents WHERE id = %s FOR UPDATE;",
                    (document_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise ValueError(f"Document id={document_id} not found")
                merged = _merge_blocks(row["blocks"] or [], blocks)
                cur.execute(
                    """
                    UPDATE legal_documents
                    SET blocks = %s
                    WHERE id = %s
                    RETURNING *;
                    """,
                    (merged, document_id),
                )
                updated = cur.fetchone()
            conn.commit()
            assert updated is not None
            return self._row_to_document(updated)

    def upsert_document_with_chunks(
        self,
        *,
        law_code: str,
        title: str,
        source_type: SourceType,
        source_path: str,
        sha256: str,
        blocks: Sequence[str],
        page_count: int,
        parser_backend: str,
        chunks: Sequence[ChunkDraft],
        embeddings: Sequence[Sequence[float]],
        consolidation_date: date | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> tuple[LegalDocumentRecord, FileIngestOutcome]:
        """Atomically persist a document and its chunks, superseding prior active revisions."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})"
            )

        with self._connect() as conn:
            with conn.cursor() as cur:
                # 1. Exact SHA-256 idempotency check inside transaction
                cur.execute(
                    "SELECT * FROM legal_documents WHERE sha256 = %s FOR UPDATE;",
                    (sha256,),
                )
                existing_same = cur.fetchone()
                if existing_same is not None:
                    merged_blocks = _merge_blocks(existing_same["blocks"] or [], blocks)
                    if merged_blocks != list(existing_same["blocks"] or []):
                        cur.execute(
                            """
                            UPDATE legal_documents
                            SET blocks = %s
                            WHERE id = %s
                            RETURNING *;
                            """,
                            (merged_blocks, existing_same["id"]),
                        )
                        existing_same = cur.fetchone()
                    conn.commit()
                    assert existing_same is not None
                    return self._row_to_document(existing_same), "skipped"

                # 2. Check for an active prior revision of the same (law_code, source_type)
                cur.execute(
                    """
                    SELECT id, blocks
                    FROM legal_documents
                    WHERE law_code = %s AND source_type = %s AND vigente = TRUE
                    FOR UPDATE;
                    """,
                    (law_code, source_type),
                )
                prior_active = cur.fetchone()
                prior_id: int | None = None
                effective_blocks = _merge_blocks([], blocks)
                outcome: FileIngestOutcome = "ingested"

                if prior_active is not None:
                    prior_id = int(prior_active["id"])
                    effective_blocks = _merge_blocks(prior_active["blocks"] or [], blocks)
                    # Deactivate prior row first to satisfy partial unique index
                    cur.execute(
                        "UPDATE legal_documents SET vigente = FALSE WHERE id = %s;",
                        (prior_id,),
                    )
                    outcome = "superseded"

                # 3. Insert new active document
                cur.execute(
                    """
                    INSERT INTO legal_documents (
                        law_code, title, source_type, source_path, sha256, blocks,
                        page_count, parser_backend, vigente, consolidation_date, metadata_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, TRUE, %s, %s::jsonb)
                    RETURNING *;
                    """,
                    (
                        law_code,
                        title,
                        source_type,
                        source_path,
                        sha256,
                        effective_blocks,
                        page_count,
                        parser_backend,
                        consolidation_date,
                        json.dumps(metadata_json or {}, ensure_ascii=False),
                    ),
                )
                new_doc_row = cur.fetchone()
                assert new_doc_row is not None
                new_doc_id = int(new_doc_row["id"])

                # 4. Link superseded_by on the previous revision
                if prior_id is not None:
                    cur.execute(
                        "UPDATE legal_documents SET superseded_by = %s WHERE id = %s;",
                        (new_doc_id, prior_id),
                    )

                # 5. Bulk insert chunks
                if chunks:
                    chunk_rows = [
                        (
                            new_doc_id,
                            chunk.chunk_index,
                            chunk.unit_type,
                            chunk.article_number,
                            chunk.citation_label,
                            chunk.hierarchy_path,
                            chunk.page_start,
                            chunk.page_end,
                            chunk.content,
                            list(embedding),
                        )
                        for chunk, embedding in zip(chunks, embeddings, strict=True)
                    ]
                    cur.executemany(
                        """
                        INSERT INTO legal_chunks (
                            document_id, chunk_index, unit_type, article_number,
                            citation_label, hierarchy_path, page_start, page_end,
                            content, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        chunk_rows,
                    )

            conn.commit()
            self._catalog_cache = None
            return self._row_to_document(new_doc_row), outcome

    def list_documents(
        self,
        *,
        include_historical: bool = False,
        source_type: SourceType | None = None,
        block: str | None = None,
    ) -> list[LegalDocumentRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_historical:
            clauses.append("vigente = TRUE")
        if source_type is not None:
            clauses.append("source_type = %s")
            params.append(source_type)
        if block is not None:
            clauses.append("%s = ANY(blocks)")
            params.append(block)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT * FROM legal_documents {where_sql} ORDER BY law_code, ingested_at DESC;",
                params,
            )
            return [self._row_to_document(r) for r in cur.fetchall()]

    # ------------------------------------------------------------------
    # Active Legal Chunk Sampling for Exam Simulator & Weak-Spot Review
    # ------------------------------------------------------------------

    def get_available_block_codes(self) -> list[str]:
        """Return sorted AGE C1 block codes (`B1`..`B6`) present in active documents."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT blk
                FROM legal_documents, unnest(blocks) AS blk
                WHERE vigente = TRUE AND blk ~ '^B[0-9]+$'
                ORDER BY blk;
                """
            )
            return [str(r["blk"]) for r in cur.fetchall()]

    def sample_active_exam_chunks(
        self,
        *,
        limit: int = 5,
        block: str | None = None,
        law_code: str | None = None,
        exclude_chunk_ids: Sequence[int] = (),
        include_alcance: bool = False,
    ) -> list[dict[str, Any]]:
        """Sample distinct active (`vigente = TRUE`) legal chunks suitable for AGE C1 questions."""
        clauses = ["d.vigente = TRUE"]
        params: list[Any] = []

        if include_alcance:
            clauses.append("c.unit_type IN ('articulo', 'disposicion', 'alcance', 'seccion')")
        else:
            clauses.append("c.unit_type IN ('articulo', 'disposicion')")

        if block and block.strip():
            clauses.append("%s = ANY(d.blocks)")
            params.append(block.strip())
        if law_code and law_code.strip():
            clauses.append("d.law_code = %s")
            params.append(law_code.strip().upper())
        if exclude_chunk_ids:
            clauses.append("NOT (c.id = ANY(%s))")
            params.append(list(exclude_chunk_ids))

        where_sql = " AND ".join(clauses)
        params.append(max(1, limit))

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    d.law_code,
                    d.title AS law_title,
                    c.unit_type,
                    c.article_number,
                    c.citation_label,
                    c.hierarchy_path,
                    d.source_type,
                    d.blocks,
                    c.page_start,
                    c.page_end,
                    c.content,
                    d.vigente
                FROM legal_chunks c
                JOIN legal_documents d ON d.id = c.document_id
                WHERE {where_sql}
                ORDER BY
                    CASE c.unit_type
                        WHEN 'articulo' THEN 0
                        WHEN 'alcance' THEN 1
                        WHEN 'disposicion' THEN 2
                        ELSE 3
                    END,
                    RANDOM()
                LIMIT %s;
                """,
                params,
            )
            return [dict(r) for r in cur.fetchall()]

    def get_active_chunks_for_articles(
        self,
        targets: Sequence[tuple[str, str]],
    ) -> list[dict[str, Any]]:
        """Resolve `(law_code, article_key)` weak spots against active `vigente=TRUE` chunks."""
        resolved: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        with self._connect() as conn, conn.cursor() as cur:
            for law_code, article_key in targets:
                cur.execute(
                    """
                    SELECT
                        c.id AS chunk_id,
                        c.document_id,
                        d.law_code,
                        d.title AS law_title,
                        c.unit_type,
                        c.article_number,
                        c.citation_label,
                        c.hierarchy_path,
                        d.source_type,
                        d.blocks,
                        c.page_start,
                        c.page_end,
                        c.content,
                        d.vigente
                    FROM legal_chunks c
                    JOIN legal_documents d ON d.id = c.document_id
                    WHERE d.vigente = TRUE
                      AND d.law_code = %s
                      AND (c.article_number = %s OR c.citation_label = %s)
                    ORDER BY c.chunk_index ASC
                    LIMIT 1;
                    """,
                    (law_code, article_key, article_key),
                )
                row = cur.fetchone()
                if row and int(row["chunk_id"]) not in seen_ids:
                    seen_ids.add(int(row["chunk_id"]))
                    resolved.append(dict(row))
        return resolved

    def get_active_chunks_for_reference(
        self,
        law_code: str,
        article_number: str,
        *,
        section_hint: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch the best active chunk for a legal cross-reference `(law_code, article_number)`.

        When an article spans multiple chunks (e.g. `parte 1/2`, `parte 2/2`) and `section_hint`
        is given (e.g. `'1'` from `artículo 24.1`), prioritizes the chunk containing that numbered
        section, falling back to the first chunk (`parte 1/2`).
        """
        import re

        article_key = article_number.strip().lower()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    d.law_code,
                    d.title AS law_title,
                    c.unit_type,
                    c.article_number,
                    c.citation_label,
                    c.hierarchy_path,
                    d.source_type,
                    d.blocks,
                    c.page_start,
                    c.page_end,
                    c.content,
                    d.vigente
                FROM legal_chunks c
                JOIN legal_documents d ON d.id = c.document_id
                WHERE d.vigente = TRUE
                  AND d.law_code = %s
                  AND lower(COALESCE(c.article_number, '')) = %s
                ORDER BY c.chunk_index ASC;
                """,
                (law_code, article_key),
            )
            rows = [dict(r) for r in cur.fetchall()]

        if not rows:
            return None

        chosen = rows[0]
        if section_hint and len(rows) > 1:
            sec = re.escape(section_hint.strip())
            sec_re = re.compile(
                rf"(?:^|\n)\s*{sec}\.\s|\bapartado\s+{sec}\b",
                re.IGNORECASE,
            )
            for candidate in rows:
                if sec_re.search(str(candidate.get("content", ""))):
                    chosen = candidate
                    break

        chosen.setdefault("vector_score", 0.0)
        chosen.setdefault("lexical_score", 0.0)
        chosen.setdefault("rrf_score", 0.0)
        return chosen

    def list_active_law_catalog(self, *, ttl_seconds: float = 60.0) -> list[dict[str, str]]:
        """Return active normative documents (`law_code`, `title`) cached briefly in memory."""
        import time

        now = time.monotonic()
        if self._catalog_cache is not None and (now - self._catalog_cache[0]) < ttl_seconds:
            return list(self._catalog_cache[1])

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT law_code, title, source_type
                FROM legal_documents
                WHERE vigente = TRUE
                  AND source_type <> 'syllabus_scope'
                ORDER BY law_code ASC;
                """
            )
            rows = [
                {
                    "law_code": str(r["law_code"]),
                    "law_title": str(r["title"]),
                    "source_type": str(r["source_type"]),
                }
                for r in cur.fetchall()
            ]
        self._catalog_cache = (now, rows)
        return list(rows)

    def get_scope_notes_for_block(self, block: str, limit: int = 2) -> list[dict[str, Any]]:
        """Fetch active `syllabus_scope` (`alcance.txt`) chunks for a given AGE C1 block."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    d.law_code,
                    c.citation_label,
                    c.hierarchy_path,
                    c.content
                FROM legal_chunks c
                JOIN legal_documents d ON d.id = c.document_id
                WHERE d.vigente = TRUE
                  AND d.source_type = 'syllabus_scope'
                  AND %s = ANY(d.blocks)
                ORDER BY c.chunk_index ASC
                LIMIT %s;
                """,
                (block.strip(), limit),
            )
            return [dict(r) for r in cur.fetchall()]

    # ------------------------------------------------------------------
    # Ingestion Job Tracking
    # ------------------------------------------------------------------

    def create_ingestion_job(
        self,
        *,
        job_id: UUID,
        target_path: str,
        source_type: str,
        parser_backend: str,
        total_files: int = 0,
        status: JobStatus = "running",
    ) -> IngestionJobRecord:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO ingestion_jobs (
                        id, status, target_path, source_type, parser_backend, total_files
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING *;
                    """,
                    (job_id, status, target_path, source_type, parser_backend, total_files),
                )
                row = cur.fetchone()
            conn.commit()
            assert row is not None
            return self._row_to_job(row)

    def update_ingestion_job(
        self,
        *,
        job_id: UUID,
        status: JobStatus | None = None,
        total_files: int | None = None,
        processed_files: int | None = None,
        skipped_files: int | None = None,
        failed_files: int | None = None,
        total_pages: int | None = None,
        total_chunks: int | None = None,
        embedded_batches: int | None = None,
        current_file: str | None = None,
        clear_current_file: bool = False,
        errors: Sequence[IngestionErrorItem] | None = None,
        finished: bool = False,
    ) -> IngestionJobRecord:
        updates: list[str] = []
        params: list[Any] = []

        if status is not None:
            updates.append("status = %s")
            params.append(status)
        if total_files is not None:
            updates.append("total_files = %s")
            params.append(total_files)
        if processed_files is not None:
            updates.append("processed_files = %s")
            params.append(processed_files)
        if skipped_files is not None:
            updates.append("skipped_files = %s")
            params.append(skipped_files)
        if failed_files is not None:
            updates.append("failed_files = %s")
            params.append(failed_files)
        if total_pages is not None:
            updates.append("total_pages = %s")
            params.append(total_pages)
        if total_chunks is not None:
            updates.append("total_chunks = %s")
            params.append(total_chunks)
        if embedded_batches is not None:
            updates.append("embedded_batches = %s")
            params.append(embedded_batches)
        if clear_current_file:
            updates.append("current_file = NULL")
        elif current_file is not None:
            updates.append("current_file = %s")
            params.append(current_file)
        if errors is not None:
            updates.append("errors_json = %s::jsonb")
            params.append(
                json.dumps([e.model_dump() for e in errors], ensure_ascii=False)
            )
        if finished:
            updates.append("finished_at = %s")
            params.append(datetime.now(UTC))

        if not updates:
            return self.get_ingestion_job(job_id)

        params.append(job_id)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE ingestion_jobs SET {', '.join(updates)} WHERE id = %s RETURNING *;",
                    params,
                )
                row = cur.fetchone()
            conn.commit()
            if row is None:
                raise ValueError(f"Ingestion job {job_id} not found")
            return self._row_to_job(row)

    def get_ingestion_job(self, job_id: UUID) -> IngestionJobRecord:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM ingestion_jobs WHERE id = %s;", (job_id,))
            row = cur.fetchone()
            if row is None:
                raise ValueError(f"Ingestion job {job_id} not found")
            return self._row_to_job(row)

    def list_recent_jobs(self, limit: int = 10) -> list[IngestionJobRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM ingestion_jobs ORDER BY started_at DESC LIMIT %s;",
                (limit,),
            )
            return [self._row_to_job(r) for r in cur.fetchall()]

    # ------------------------------------------------------------------
    # Aggregate Stats
    # ------------------------------------------------------------------

    def get_corpus_stats(self, recent_jobs_limit: int = 5) -> CorpusStats:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE vigente = TRUE) AS active_documents,
                    COUNT(*) FILTER (WHERE vigente = FALSE) AS superseded_documents
                FROM legal_documents;
                """
            )
            doc_counts = cur.fetchone() or {}

            cur.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE d.vigente = TRUE) AS active_chunks,
                    COUNT(*) AS total_chunks
                FROM legal_chunks c
                JOIN legal_documents d ON d.id = c.document_id;
                """
            )
            chunk_counts = cur.fetchone() or {}

            cur.execute(
                """
                SELECT source_type, COUNT(*) AS cnt
                FROM legal_documents
                WHERE vigente = TRUE
                GROUP BY source_type
                ORDER BY source_type;
                """
            )
            by_source_type = {r["source_type"]: int(r["cnt"]) for r in cur.fetchall()}

            cur.execute(
                """
                SELECT blk, COUNT(*) AS cnt
                FROM legal_documents, unnest(blocks) AS blk
                WHERE vigente = TRUE AND blk ~ '^B[0-9]+$'
                GROUP BY blk
                ORDER BY blk;
                """
            )
            by_block = {r["blk"]: int(r["cnt"]) for r in cur.fetchall()}

            cur.execute(
                "SELECT * FROM ingestion_jobs ORDER BY started_at DESC LIMIT %s;",
                (recent_jobs_limit,),
            )
            recent_jobs = [self._row_to_job(r) for r in cur.fetchall()]

        return CorpusStats(
            active_documents=int(doc_counts.get("active_documents") or 0),
            superseded_documents=int(doc_counts.get("superseded_documents") or 0),
            active_chunks=int(chunk_counts.get("active_chunks") or 0),
            total_chunks=int(chunk_counts.get("total_chunks") or 0),
            by_source_type=by_source_type,
            by_block=by_block,
            recent_jobs=recent_jobs,
        )

    @staticmethod
    def _row_to_document(row: dict[str, Any]) -> LegalDocumentRecord:
        return LegalDocumentRecord(
            id=int(row["id"]),
            law_code=str(row["law_code"]),
            title=str(row["title"]),
            source_type=row["source_type"],
            source_path=str(row["source_path"]),
            sha256=str(row["sha256"]),
            blocks=list(row["blocks"] or []),
            page_count=int(row["page_count"]),
            parser_backend=str(row["parser_backend"]),
            vigente=bool(row["vigente"]),
            superseded_by=int(row["superseded_by"]) if row["superseded_by"] is not None else None,
            consolidation_date=row.get("consolidation_date"),
            metadata_json=dict(row.get("metadata_json") or {}),
            ingested_at=row.get("ingested_at"),
        )

    @staticmethod
    def _row_to_job(row: dict[str, Any]) -> IngestionJobRecord:
        raw_errors = row.get("errors_json") or []
        errors = [IngestionErrorItem(**e) for e in raw_errors]
        return IngestionJobRecord(
            id=row["id"],
            status=row["status"],
            target_path=str(row["target_path"]),
            source_type=str(row["source_type"]),
            parser_backend=str(row["parser_backend"]),
            total_files=int(row["total_files"]),
            processed_files=int(row["processed_files"]),
            skipped_files=int(row["skipped_files"]),
            failed_files=int(row["failed_files"]),
            total_pages=int(row["total_pages"]),
            total_chunks=int(row["total_chunks"]),
            embedded_batches=int(row["embedded_batches"]),
            current_file=row.get("current_file"),
            errors=errors,
            started_at=row.get("started_at"),
            finished_at=row.get("finished_at"),
        )
