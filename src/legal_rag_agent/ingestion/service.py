"""End-to-end idempotent ingestion pipeline with batching and persistent job progress."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from uuid import UUID, uuid4

from legal_rag_agent.config import Settings
from legal_rag_agent.db.repository import LegalCorpusRepository
from legal_rag_agent.ingestion.chunker import chunk_document
from legal_rag_agent.ingestion.cleaner import clean_pages, extract_document_metadata
from legal_rag_agent.ingestion.discovery import discover_files
from legal_rag_agent.ingestion.parsers.base import DocumentParser, EmptyDocumentError, ParserError
from legal_rag_agent.models.base import EmbeddingClient
from legal_rag_agent.schemas import (
    IngestionErrorItem,
    IngestionJobRecord,
    IngestionProgressEvent,
    JobStatus,
    SourceType,
)

ProgressCallback = Callable[[IngestionProgressEvent], None]


def compute_file_sha256(file_path: Path) -> str:
    """Stream-compute hex SHA-256 hash of a file for strict idempotency."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


class IngestionService:
    """Orchestrates discovery, parsing, BOE cleaning, legal chunking, batching, and persistence."""

    def __init__(
        self,
        *,
        repository: LegalCorpusRepository,
        parser: DocumentParser,
        embedding_client: EmbeddingClient,
        settings: Settings,
    ) -> None:
        self._repo = repository
        self._parser = parser
        self._embedder = embedding_client
        self._settings = settings

    def ingest_path(
        self,
        target_path: Path,
        *,
        source_type: SourceType | None = None,
        block: str | None = None,
        law_code: str | None = None,
        batch_size: int | None = None,
        job_id: UUID | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> IngestionJobRecord:
        """Ingest a single file or block-organized directory with persistent progress tracking."""
        discovered = discover_files(
            target_path,
            user_docs_dir=self._settings.user_docs_dir,
            explicit_source_type=source_type,
            explicit_block=block,
        )

        if job_id is None:
            job_id = uuid4()
            job = self._repo.create_ingestion_job(
                job_id=job_id,
                target_path=str(target_path),
                source_type=source_type or "auto",
                parser_backend=self._parser.backend_name,
                total_files=len(discovered),
            )
        else:
            job = self._repo.update_ingestion_job(
                job_id=job_id,
                status="running",
                total_files=len(discovered),
            )

        def emit(event: IngestionProgressEvent) -> None:
            if progress_callback is not None:
                progress_callback(event)

        emit(
            IngestionProgressEvent(
                job_id=job_id,
                stage="discover",
                total_files=len(discovered),
                message=f"Discovered {len(discovered)} files in {target_path}",
            )
        )

        processed_files = 0
        skipped_files = 0
        failed_files = 0
        total_pages = 0
        total_chunks = 0
        embedded_batches = 0
        errors: list[IngestionErrorItem] = []
        effective_batch_size = batch_size or self._settings.embedding_batch_size

        for file_idx, item in enumerate(discovered, start=1):
            file_path = Path(item.path)
            display_name = item.path
            self._repo.update_ingestion_job(job_id=job_id, current_file=display_name)
            emit(
                IngestionProgressEvent(
                    job_id=job_id,
                    stage="file_start",
                    current_file=display_name,
                    file_index=file_idx,
                    total_files=len(discovered),
                )
            )

            try:
                sha256 = compute_file_sha256(file_path)

                # Fast-path idempotency: skip parsing & embeddings when exact SHA-256 already exists
                existing = self._repo.get_document_by_sha256(sha256)
                if existing is not None:
                    if item.blocks:
                        self._repo.merge_document_blocks(existing.id, item.blocks)
                    skipped_files += 1
                    self._repo.update_ingestion_job(
                        job_id=job_id,
                        skipped_files=skipped_files,
                    )
                    emit(
                        IngestionProgressEvent(
                            job_id=job_id,
                            stage="file_done",
                            current_file=display_name,
                            file_index=file_idx,
                            total_files=len(discovered),
                            outcome="skipped",
                            message="Unchanged SHA-256 (merged block tags if needed)",
                        )
                    )
                    continue

                parsed = self._parser.parse(file_path)
                cleaned = clean_pages(
                    parsed.pages,
                    strip_toc=(item.source_type == "boe_official"),
                )
                if not cleaned:
                    raise EmptyDocumentError(
                        f"No substantive text remained after cleaning '{file_path.name}'."
                    )

                metadata = extract_document_metadata(
                    file_path=file_path,
                    pages=parsed.pages,
                    source_type=item.source_type,
                    block_label=item.block_label,
                    explicit_law_code=law_code if len(discovered) == 1 else None,
                )

                chunks = chunk_document(
                    pages=cleaned,
                    metadata=metadata,
                    source_type=item.source_type,
                )
                if not chunks:
                    raise EmptyDocumentError(
                        f"Chunker produced 0 chunks for '{file_path.name}'."
                    )

                emit(
                    IngestionProgressEvent(
                        job_id=job_id,
                        stage="parsed",
                        current_file=display_name,
                        file_index=file_idx,
                        total_files=len(discovered),
                        pages=parsed.page_count,
                        chunks=len(chunks),
                        message=f"{metadata.law_code} ({metadata.short_title})",
                    )
                )

                def _on_batch(
                    batch_idx: int,
                    total_batches: int,
                    _file: str = display_name,
                    _idx: int = file_idx,
                    _pages: int = parsed.page_count,
                    _chunks: int = len(chunks),
                ) -> None:
                    nonlocal embedded_batches
                    embedded_batches += 1
                    self._repo.update_ingestion_job(
                        job_id=job_id,
                        embedded_batches=embedded_batches,
                    )
                    emit(
                        IngestionProgressEvent(
                            job_id=job_id,
                            stage="embedding_batch",
                            current_file=_file,
                            file_index=_idx,
                            total_files=len(discovered),
                            pages=_pages,
                            chunks=_chunks,
                            batch_index=batch_idx,
                            total_batches=total_batches,
                        )
                    )

                embeddings = self._embedder.embed_texts(
                    [c.content for c in chunks],
                    batch_size=effective_batch_size,
                    on_batch_complete=_on_batch,
                )

                _, outcome = self._repo.upsert_document_with_chunks(
                    law_code=metadata.law_code,
                    title=metadata.title,
                    source_type=item.source_type,
                    source_path=str(file_path),
                    sha256=sha256,
                    blocks=item.blocks,
                    page_count=parsed.page_count,
                    parser_backend=parsed.parser_backend,
                    chunks=chunks,
                    embeddings=embeddings,
                    consolidation_date=metadata.consolidation_date,
                    metadata_json={
                        "short_title": metadata.short_title,
                        "boe_reference": metadata.boe_reference,
                        "filename": file_path.name,
                    },
                )

                if outcome == "skipped":
                    skipped_files += 1
                else:
                    processed_files += 1
                    total_pages += parsed.page_count
                    total_chunks += len(chunks)

                self._repo.update_ingestion_job(
                    job_id=job_id,
                    processed_files=processed_files,
                    skipped_files=skipped_files,
                    total_pages=total_pages,
                    total_chunks=total_chunks,
                    embedded_batches=embedded_batches,
                )
                emit(
                    IngestionProgressEvent(
                        job_id=job_id,
                        stage="file_done",
                        current_file=display_name,
                        file_index=file_idx,
                        total_files=len(discovered),
                        pages=parsed.page_count,
                        chunks=len(chunks),
                        outcome=outcome,
                        message=f"{metadata.law_code}: {outcome}",
                    )
                )

            except (ParserError, EmptyDocumentError, Exception) as exc:
                failed_files += 1
                errors.append(IngestionErrorItem(file=display_name, error=str(exc)))
                self._repo.update_ingestion_job(
                    job_id=job_id,
                    failed_files=failed_files,
                    errors=errors,
                )
                emit(
                    IngestionProgressEvent(
                        job_id=job_id,
                        stage="file_done",
                        current_file=display_name,
                        file_index=file_idx,
                        total_files=len(discovered),
                        outcome="failed",
                        message=str(exc),
                    )
                )

        final_status: JobStatus
        if failed_files == 0:
            final_status = "completed"
        elif processed_files > 0 or skipped_files > 0:
            final_status = "completed_with_errors"
        else:
            final_status = "failed"

        job = self._repo.update_ingestion_job(
            job_id=job_id,
            status=final_status,
            processed_files=processed_files,
            skipped_files=skipped_files,
            failed_files=failed_files,
            total_pages=total_pages,
            total_chunks=total_chunks,
            embedded_batches=embedded_batches,
            clear_current_file=True,
            errors=errors,
            finished=True,
        )
        emit(
            IngestionProgressEvent(
                job_id=job_id,
                stage="job_done",
                total_files=len(discovered),
                pages=total_pages,
                chunks=total_chunks,
                message=f"Job finished with status={final_status}",
            )
        )
        return job
