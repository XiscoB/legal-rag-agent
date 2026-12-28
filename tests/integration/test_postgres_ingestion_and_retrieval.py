"""Live PostgreSQL 16 + pgvector (port 5435) integration tests for Spec 001."""

from __future__ import annotations

from pathlib import Path

import psycopg
import pytest

from legal_rag_agent.config import Settings
from legal_rag_agent.db.repository import LegalCorpusRepository
from legal_rag_agent.db.schema import drop_schema, ensure_schema
from legal_rag_agent.ingestion.parsers.pymupdf_parser import PyMuPDFParser
from legal_rag_agent.ingestion.service import IngestionService
from legal_rag_agent.models.base import MockEmbeddingClient
from legal_rag_agent.retrieval.hybrid import HybridRetriever

pytestmark = pytest.mark.integration


def _check_postgres_reachable(database_url: str) -> None:
    try:
        with psycopg.connect(database_url, connect_timeout=3) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL 16 not reachable at {database_url}: {exc}")


def test_full_ingestion_idempotency_multiblock_validity_and_hybrid_search(
    sample_docs_dir: Path,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    _check_postgres_reachable(test_settings.database_url)
    drop_schema(test_settings.database_url)
    ensure_schema(
        test_settings.database_url,
        embedding_dimensions=test_settings.embedding_dimensions,
    )

    repo = LegalCorpusRepository(test_settings.database_url)
    embedder = MockEmbeddingClient(
        dimensions=test_settings.embedding_dimensions,
        default_batch_size=test_settings.embedding_batch_size,
    )
    service = IngestionService(
        repository=repo,
        parser=PyMuPDFParser(),
        embedding_client=embedder,
        settings=test_settings,
    )

    # 1. Ingest committed sample_docs (CE 1978, Ley 39/2015, Ley 40/2015, B3 alcance.txt)
    job1 = service.ingest_path(sample_docs_dir)
    assert job1.status == "completed"
    assert job1.processed_files == 4
    assert job1.skipped_files == 0
    assert job1.failed_files == 0
    assert job1.total_chunks >= 10
    assert job1.embedded_batches >= 4
    calls_after_first = embedder.call_count

    # 2. Strict SHA-256 idempotency: re-ingesting performs ZERO new embedding calls
    job2 = service.ingest_path(sample_docs_dir)
    assert job2.status == "completed"
    assert job2.processed_files == 0
    assert job2.skipped_files == 4
    assert embedder.call_count == calls_after_first

    # 3. Multi-block deduplication: same Ley 40/2015 content placed inside B1 merges block tags
    b1_copy_dir = tmp_path / "2. B1 - Gobierno, AGE y Local"
    b1_copy_dir.mkdir(parents=True)
    ley40_src = sample_docs_dir / "5. B3 - Procedimiento (39 + 40)" / "ley_40_2015_extracto.txt"
    ley40_copy = b1_copy_dir / "ley_40_2015_extracto.txt"
    ley40_copy.write_bytes(ley40_src.read_bytes())

    job3 = service.ingest_path(ley40_copy)
    assert job3.skipped_files == 1
    assert embedder.call_count == calls_after_first
    active_b1 = repo.list_documents(block="B1")
    active_b3 = repo.list_documents(block="B3")
    assert any(d.law_code == "BOE-A-2015-10566" for d in active_b1)
    assert any(d.law_code == "BOE-A-2015-10566" for d in active_b3)

    # 4. Hybrid search (unaccented Spanish + exact article + conceptual + filtered)
    retriever = HybridRetriever(
        database_url=test_settings.database_url,
        embedding_client=embedder,
        default_top_k=5,
    )
    alzada_hits = retriever.search("plazo recurso de alzada acto expreso", block="B3")
    assert alzada_hits
    assert any(
        h.article_number == "122" and h.law_code == "BOE-A-2015-10565" for h in alzada_hits[:3]
    )

    unaccented_hits = retriever.search("resolucion silencio administrativo articulo 24")
    assert unaccented_hits
    assert any(h.article_number == "24" for h in unaccented_hits[:3])

    scope_hits = retriever.search("convenios titulo preliminar", source_type="syllabus_scope")
    assert scope_hits
    assert all(h.source_type == "syllabus_scope" for h in scope_hits)

    # 5. Atomic regulatory validity superseding (v2 replaces v1 for BOE-A-2015-10565)
    v2_dir = tmp_path / "reforma" / "5. B3 - Procedimiento (39 + 40)"
    v2_dir.mkdir(parents=True)
    v2_file = v2_dir / "ley_39_2015_reforma.txt"
    v2_file.write_text(
        "Ley 39/2015, de 1 de octubre, del Procedimiento Administrativo Común.\n"
        "Referencia: BOE-A-2015-10565\n\n"
        "TÍTULO V\n"
        "Artículo 122. Plazos.\n"
        "1. Versión reformada de prueba: el plazo especial de alzada es de dos meses.\n"
        "Artículo 123. Objeto.\n"
        "Texto actualizado de verificación.\n"
        "Artículo 124. Reposición.\n"
        "Texto actualizado de reposición.\n",
        encoding="utf-8",
    )

    job4 = service.ingest_path(v2_file)
    assert job4.status == "completed"
    assert job4.processed_files == 1

    # Default search MUST return ONLY v2 (vigente = TRUE)
    active_after_reform = retriever.search(
        "plazo especial de alzada",
        law_code="BOE-A-2015-10565",
    )
    assert active_after_reform
    assert all(h.vigente for h in active_after_reform)
    assert any("dos meses" in h.content for h in active_after_reform)
    assert not any("un mes, si el acto fuera expreso" in h.content for h in active_after_reform)

    # Historical search can still retrieve superseded v1
    historical_docs = repo.list_documents(include_historical=True)
    ley39_docs = [d for d in historical_docs if d.law_code == "BOE-A-2015-10565"]
    assert len(ley39_docs) == 2
    inactive = [d for d in ley39_docs if not d.vigente]
    active = [d for d in ley39_docs if d.vigente]
    assert len(inactive) == 1 and len(active) == 1
    assert inactive[0].superseded_by == active[0].id

    # 6. Corpus stats reflect active, superseded, blocks, and jobs
    stats = repo.get_corpus_stats()
    assert stats.active_documents == 4
    assert stats.superseded_documents == 1
    assert stats.by_block["B1"] >= 2
    assert stats.by_block["B3"] >= 3
    assert len(stats.recent_jobs) >= 4
