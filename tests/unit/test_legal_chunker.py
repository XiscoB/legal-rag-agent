"""Unit tests for Spanish legal hierarchy chunking, oversized splitting, and fallback chunking."""

from __future__ import annotations

from legal_rag_agent.ingestion.chunker import chunk_document
from legal_rag_agent.schemas import DocumentMetadata, ParsedPage


def test_legal_statute_chunking_preserves_hierarchy_and_disposiciones() -> None:
    pages = [
        ParsedPage(
            page_number=1,
            text=(
                "TÍTULO II\n"
                "De la actividad de las Administraciones Públicas\n"
                "CAPÍTULO I\n"
                "Normas generales\n"
                "Artículo 21. Obligación de resolver.\n"
                "1. La Administración está obligada a dictar resolución expresa.\n"
                "2. El plazo máximo no podrá exceder de seis meses.\n"
                "Artículo 22 bis. Suspensión especial.\n"
                "El plazo podrá suspenderse en los supuestos legalmente previstos.\n"
            ),
        ),
        ParsedPage(
            page_number=2,
            text=(
                "Artículo 24. Silencio administrativo.\n"
                "En procedimientos iniciados a solicitud del interesado el silencio es positivo.\n"
                "Disposición adicional primera. Especialidades.\n"
                "Los procedimientos regulados en leyes especiales se regirán por su normativa.\n"
            ),
        ),
    ]
    meta = DocumentMetadata(
        law_code="BOE-A-2015-10565",
        title="Ley 39/2015, del Procedimiento Administrativo Común",
        short_title="Ley 39/2015",
    )

    chunks = chunk_document(pages=pages, metadata=meta, source_type="boe_official")
    assert len(chunks) == 4

    art21 = chunks[0]
    assert art21.unit_type == "articulo"
    assert art21.article_number == "21"
    assert art21.citation_label == "Ley 39/2015, art. 21"
    assert "TÍTULO II" in art21.hierarchy_path
    assert "CAPÍTULO I" in art21.hierarchy_path
    assert art21.hierarchy_path.endswith("Artículo 21")
    assert art21.content.startswith("[Ley 39/2015 | ")

    art22bis = chunks[1]
    assert art22bis.article_number == "22 bis"
    assert art22bis.citation_label == "Ley 39/2015, art. 22 bis"

    disp = chunks[3]
    assert disp.unit_type == "disposicion"
    assert disp.article_number == "DA primera"
    assert "Disposición adicional primera" in disp.citation_label
    assert disp.page_start == 2


def test_oversized_article_splits_cleanly_keeping_citation_and_hierarchy() -> None:
    paragraphs = "\n".join(
        f"{i}. Apartado normativo número {i} con contenido suficientemente extenso para verificar "
        f"el particionado determinista de artículos largos sin perder su cita exacta."
        for i in range(1, 25)
    )
    pages = [
        ParsedPage(
            page_number=1,
            text=(
                "TÍTULO I\n"
                "Artículo 1. Objeto.\n"
                "Objeto general de la ley.\n"
                "Artículo 2. Ámbito.\n"
                "Ámbito de aplicación.\n"
                f"Artículo 3. Definiciones extensas.\n{paragraphs}\n"
            ),
        )
    ]
    meta = DocumentMetadata(
        law_code="EU-REG-2024-1689",
        title="Reglamento (UE) 2024/1689",
        short_title="Reglamento (UE) 2024/1689",
    )

    chunks = chunk_document(
        pages=pages,
        metadata=meta,
        source_type="boe_official",
        max_chunk_chars=600,
        overlap_chars=80,
    )
    art3_chunks = [c for c in chunks if c.article_number == "3"]
    assert len(art3_chunks) >= 3
    for idx, ch in enumerate(art3_chunks, start=1):
        assert ch.citation_label == "Reglamento (UE) 2024/1689, art. 3"
        assert f"(parte {idx}/{len(art3_chunks)})" in ch.content


def test_syllabus_scope_uses_alcance_fallback_chunker() -> None:
    pages = [
        ParsedPage(
            page_number=1,
            text=(
                "# ALCANCE BLOQUE 3\n"
                "Guía de alcance oficial del bloque.\n\n"
                "## 1. Ley 39/2015 (LPACAP)\n"
                "- Alcance: Íntegra, arts. 1 a 133.\n\n"
                "## 2. Ley 40/2015 (LRJSP)\n"
                "- Exclusivamente Título Preliminar.\n"
            ),
        )
    ]
    meta = DocumentMetadata(
        law_code="SCOPE-B3",
        title="ALCANCE BLOQUE 3",
        short_title="Alcance B3",
    )

    chunks = chunk_document(pages=pages, metadata=meta, source_type="syllabus_scope")
    assert len(chunks) == 3
    assert all(c.unit_type == "alcance" for c in chunks)
    assert any("Ley 39/2015" in c.hierarchy_path for c in chunks)
    assert any("Ley 40/2015" in c.hierarchy_path for c in chunks)


def test_lowercase_prose_titulo_reference_does_not_corrupt_hierarchy() -> None:
    pages = [
        ParsedPage(
            page_number=1,
            text=(
                "Considerando que las medidas adoptadas en virtud del\n"
                "título V, capítulos 4 o 5, de dicho Tratado, no vincularán a Dinamarca.\n"
                "CAPÍTULO I\n"
                "DISPOSICIONES GENERALES\n"
                "Artículo 1\n"
                "Objeto del Reglamento.\n"
                "Artículo 2\n"
                "Ámbito de aplicación.\n"
                "Artículo 3\n"
                "Definiciones.\n"
            ),
        )
    ]
    meta = DocumentMetadata(
        law_code="EU-REG-2024-1689",
        title="Reglamento (UE) 2024/1689",
        short_title="Reglamento (UE) 2024/1689",
    )
    chunks = chunk_document(pages=pages, metadata=meta, source_type="boe_official")
    assert len(chunks) == 3
    assert "Dinamarca" not in chunks[0].hierarchy_path
    assert chunks[0].hierarchy_path == "CAPÍTULO I. DISPOSICIONES GENERALES > Artículo 1"
