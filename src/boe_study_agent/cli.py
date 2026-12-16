"""CLI (`boe-agent`) for DB init, PDF ingestion, inspection, and hybrid search."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from boe_study_agent.config import Settings, get_settings
from boe_study_agent.db.repository import LegalCorpusRepository
from boe_study_agent.db.runs_repository import AgentRunsRepository
from boe_study_agent.db.schema import drop_schema, ensure_schema
from boe_study_agent.graph.checkpointer import CheckpointerManager
from boe_study_agent.graph.workflow import TutorAgentService
from boe_study_agent.ingestion.chunker import chunk_document
from boe_study_agent.ingestion.cleaner import clean_pages, extract_document_metadata
from boe_study_agent.ingestion.discovery import classify_source_type, infer_blocks_from_path
from boe_study_agent.ingestion.parsers.factory import create_parser
from boe_study_agent.ingestion.service import IngestionService
from boe_study_agent.models.factory import create_chat_client, create_embedding_client
from boe_study_agent.retrieval.hybrid import HybridRetriever
from boe_study_agent.schemas import IngestionProgressEvent


def _print_progress(event: IngestionProgressEvent) -> None:
    if event.stage == "discover":
        print(f"[discover] {event.message}")
    elif event.stage == "parsed":
        print(
            f"  [{event.file_index}/{event.total_files}] parsed {event.pages} pp -> "
            f"{event.chunks} chunks | {event.message}"
        )
    elif event.stage == "embedding_batch":
        print(
            f"    embedding batch {event.batch_index}/{event.total_batches} "
            f"({Path(event.current_file or '').name})"
        )
    elif event.stage == "file_done":
        name = Path(event.current_file or "").name
        print(
            f"  [{event.file_index}/{event.total_files}] {event.outcome}: {name} "
            f"({event.message})"
        )
    elif event.stage == "job_done":
        print(f"[done] {event.message}")


def _cmd_init_db(args: argparse.Namespace, settings: Settings) -> int:
    if args.drop_existing:
        drop_schema(settings.database_url)
    ensure_schema(settings.database_url, embedding_dimensions=settings.embedding_dimensions)
    print(
        f"Schema ready on {settings.database_url} "
        f"(embedding_dimensions={settings.embedding_dimensions})."
    )
    return 0


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    target = Path(args.path)
    ensure_schema(settings.database_url, embedding_dimensions=settings.embedding_dimensions)
    parser = create_parser(args.parser or settings.pdf_parser_backend)
    embedder = create_embedding_client(settings, force_mock=args.mock_embeddings)
    repo = LegalCorpusRepository(settings.database_url)
    service = IngestionService(
        repository=repo,
        parser=parser,
        embedding_client=embedder,
        settings=settings,
    )
    job = service.ingest_path(
        target,
        source_type=args.source_type,
        block=args.block,
        law_code=args.law_code,
        batch_size=args.batch_size,
        progress_callback=_print_progress,
    )
    print("\n--- Ingestion Summary ---")
    print(f"Job ID:          {job.id}")
    print(f"Status:          {job.status}")
    print(f"Total files:     {job.total_files}")
    print(f"Processed:       {job.processed_files}")
    print(f"Skipped (same):  {job.skipped_files}")
    print(f"Failed:          {job.failed_files}")
    print(f"Pages parsed:    {job.total_pages}")
    print(f"Chunks stored:   {job.total_chunks}")
    print(f"Embed batches:   {job.embedded_batches}")
    if job.errors:
        print("Errors:")
        for err in job.errors:
            print(f"  - {err.file}: {err.error}")
    return 0 if job.status in {"completed", "completed_with_errors"} else 1


def _cmd_stats(args: argparse.Namespace, settings: Settings) -> int:
    repo = LegalCorpusRepository(settings.database_url)
    stats = repo.get_corpus_stats()
    if args.json:
        print(stats.model_dump_json(indent=2))
        return 0
    print(f"Active documents:     {stats.active_documents}")
    print(f"Superseded documents: {stats.superseded_documents}")
    print(f"Active chunks:        {stats.active_chunks}")
    print(f"Total chunks:         {stats.total_chunks}")
    print(f"By source_type:       {stats.by_source_type}")
    print(f"By block:             {stats.by_block}")
    return 0


def _cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    embedder = create_embedding_client(settings, force_mock=args.mock_embeddings)
    retriever = HybridRetriever(
        database_url=settings.database_url,
        embedding_client=embedder,
        default_top_k=settings.rag_top_k,
        default_rrf_k=settings.rag_rrf_k,
    )
    results = retriever.search(
        args.query,
        top_k=args.top_k,
        block=args.block,
        law_code=args.law_code,
        source_type=args.source_type,
        include_historical=args.include_historical,
    )
    if args.json:
        print(json.dumps([r.model_dump() for r in results], ensure_ascii=False, indent=2))
        return 0
    if not results:
        print("No matching legal chunks found.")
        return 0
    for idx, hit in enumerate(results, start=1):
        snippet = hit.content.replace("\n", " ")[:220]
        print(
            f"{idx}. [{hit.citation_label}] ({hit.law_code}, pp. {hit.page_start}-{hit.page_end}) "
            f"rrf={hit.rrf_score:.4f} vec={hit.vector_score:.3f} lex={hit.lexical_score:.3f}"
        )
        print(f"   Path: {hit.hierarchy_path} | Blocks: {hit.blocks}")
        print(f"   {snippet}...")
    return 0


def _cmd_inspect_pdf(args: argparse.Namespace, settings: Settings) -> int:
    file_path = Path(args.path)
    parser = create_parser(args.parser or settings.pdf_parser_backend)
    parsed = parser.parse(file_path)
    _, block_label, blocks = infer_blocks_from_path(file_path)
    source_type = classify_source_type(file_path, user_docs_dir=settings.user_docs_dir)
    cleaned = clean_pages(parsed.pages, strip_toc=(source_type == "boe_official"))
    metadata = extract_document_metadata(
        file_path=file_path,
        pages=parsed.pages,
        source_type=source_type,
        block_label=block_label,
    )
    chunks = chunk_document(pages=cleaned, metadata=metadata, source_type=source_type)

    print(f"File:        {file_path}")
    print(
        f"Parser:      {parsed.parser_backend} | "
        f"Pages: {parsed.page_count} (cleaned: {len(cleaned)})"
    )
    print(f"Source type: {source_type} | Blocks: {blocks}")
    print(f"Law code:    {metadata.law_code} | Short title: {metadata.short_title}")
    print(f"Title:       {metadata.title}")
    print(f"Chunks:      {len(chunks)}")
    for chunk in chunks[: args.max_chunks]:
        preview = chunk.content.replace("\n", " ")[:150]
        print(
            f"  #{chunk.chunk_index:03d} [{chunk.unit_type}] {chunk.citation_label} "
            f"(pp. {chunk.page_start}-{chunk.page_end}) | {chunk.hierarchy_path}"
        )
        print(f"       {preview}...")
    return 0


def _cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    ensure_schema(settings.database_url, embedding_dimensions=settings.embedding_dimensions)
    embedder = create_embedding_client(settings, force_mock=args.mock)
    chat_client = create_chat_client(settings, force_mock=args.mock)
    retriever = HybridRetriever(
        database_url=settings.database_url,
        embedding_client=embedder,
        default_top_k=settings.rag_top_k,
        default_rrf_k=settings.rag_rrf_k,
    )
    runs_store = AgentRunsRepository(settings.database_url)
    checkpointer_mgr = CheckpointerManager.create_postgres(settings.database_url)
    try:
        tutor = TutorAgentService(
            retriever=retriever,
            chat_client=chat_client,
            runs_store=runs_store,
            settings=settings,
            checkpointer=checkpointer_mgr.saver,
        )
        run = tutor.ask(
            args.question,
            thread_id=args.thread,
            block=args.block,
            law_code=args.law_code,
            top_k=args.top_k,
        )
    finally:
        checkpointer_mgr.close()

    if args.json:
        print(run.model_dump_json(indent=2))
        return 0

    status_badge = "ABSTAINED" if run.abstained else "GROUNDED"
    print(f"[{status_badge}] thread={run.thread_id} | run={run.run_id} | {run.total_latency_ms}ms")
    if run.standalone_query != run.user_query:
        print(f"Rewritten query: {run.standalone_query}")
    print("\n" + run.answer)
    if run.study_tip:
        print(f"\nConsejo AGE C1: {run.study_tip}")
    if run.citations:
        print("\nCitas verificadas:")
        for c in run.citations:
            print(
                f"  - [{c.citation_label}] ({c.law_code}, pp. {c.page_start}-{c.page_end}) "
                f"| {c.hierarchy_path}"
            )
    if args.show_trace:
        print("\nTraza LangGraph:")
        for step in run.trace:
            print(f"  -> {step.node} ({step.latency_ms}ms, {step.status}): {step.summary}")
    return 0


def _cmd_serve(args: argparse.Namespace, _settings: Settings) -> int:
    uvicorn.run(
        "boe_study_agent.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="boe-agent",
        description="CLI for boe-study-agent legal PDF ingestion and hybrid RAG.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="Initialize PostgreSQL 16 + pgvector schema.")
    p_init.add_argument(
        "--drop-existing",
        action="store_true",
        help="Drop existing Spec 001 corpus tables before recreating (dev/test only).",
    )

    p_ingest = sub.add_parser("ingest", help="Ingest a single file or block directory.")
    p_ingest.add_argument("path", help="Path to file or directory.")
    p_ingest.add_argument(
        "--source-type",
        choices=["boe_official", "syllabus_scope", "private_notes"],
        default=None,
    )
    p_ingest.add_argument("--block", default=None, help="Explicit study block tag.")
    p_ingest.add_argument("--law-code", default=None, help="Explicit law_code (single file).")
    p_ingest.add_argument("--parser", choices=["pymupdf", "docling"], default=None)
    p_ingest.add_argument("--batch-size", type=int, default=None)
    p_ingest.add_argument(
        "--mock-embeddings",
        action="store_true",
        help="Use deterministic local mock embeddings (no Ollama required).",
    )

    p_stats = sub.add_parser("stats", help="Show indexed corpus statistics.")
    p_stats.add_argument("--json", action="store_true")

    p_search = sub.add_parser("search", help="Run hybrid RRF legal search.")
    p_search.add_argument("query", help="Search query in Spanish.")
    p_search.add_argument("--top-k", type=int, default=8)
    p_search.add_argument("--block", default=None)
    p_search.add_argument("--law-code", default=None)
    p_search.add_argument(
        "--source-type",
        choices=["boe_official", "syllabus_scope", "private_notes"],
        default=None,
    )
    p_search.add_argument("--include-historical", action="store_true")
    p_search.add_argument("--mock-embeddings", action="store_true")
    p_search.add_argument("--json", action="store_true")

    p_inspect = sub.add_parser(
        "inspect-pdf",
        help="Dry-run parse, clean, and legal chunk a PDF/text file without DB or embeddings.",
    )
    p_inspect.add_argument("path", help="Path to PDF or text file.")
    p_inspect.add_argument("--parser", choices=["pymupdf", "docling"], default=None)
    p_inspect.add_argument("--max-chunks", type=int, default=10)

    p_ask = sub.add_parser("ask", help="Ask the stateful LangGraph Legal Tutor a question.")
    p_ask.add_argument("question", help="Legal study question in Spanish.")
    p_ask.add_argument("--thread", default=None, help="Thread ID for multi-turn memory.")
    p_ask.add_argument("--block", default=None, help="Optional block filter (e.g. B3).")
    p_ask.add_argument("--law-code", default=None, help="Optional law code filter.")
    p_ask.add_argument("--top-k", type=int, default=8)
    p_ask.add_argument("--show-trace", action="store_true", help="Print LangGraph node trace.")
    p_ask.add_argument("--mock", action="store_true", help="Use offline mock providers.")
    p_ask.add_argument("--json", action="store_true")

    p_serve = sub.add_parser("serve", help="Run the FastAPI v1 server with Uvicorn.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "init-db":
        return _cmd_init_db(args, settings)
    if args.command == "ingest":
        return _cmd_ingest(args, settings)
    if args.command == "stats":
        return _cmd_stats(args, settings)
    if args.command == "search":
        return _cmd_search(args, settings)
    if args.command == "inspect-pdf":
        return _cmd_inspect_pdf(args, settings)
    if args.command == "ask":
        return _cmd_ask(args, settings)
    if args.command == "serve":
        return _cmd_serve(args, settings)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
