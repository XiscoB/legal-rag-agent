"""Unit tests for BOE/DOUE cleaning, ÍNDICE removal, and metadata extraction."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from boe_study_agent.ingestion.cleaner import (
    clean_pages,
    extract_document_metadata,
    is_boilerplate_line,
    is_toc_leader_line,
)
from boe_study_agent.schemas import ParsedPage


def test_strips_boe_and_doue_boilerplate_lines() -> None:
    assert is_boilerplate_line("BOLETÍN OFICIAL DEL ESTADO")
    assert is_boilerplate_line("LEGISLACIÓN CONSOLIDADA")
    assert is_boilerplate_line("Página 12")
    assert is_boilerplate_line("cve: BOE-A-2015-10565")
    assert is_boilerplate_line("ELI: http://data.europa.eu/eli/reg/2024/1689/oj")
    assert is_boilerplate_line("Diario Oficial de la Unión Europea")
    assert is_boilerplate_line("DO L de 12.7.2024")
    assert is_boilerplate_line("46/144")
    assert not is_boilerplate_line("Artículo 21. Obligación de resolver.")


def test_detects_dotted_toc_leaders() -> None:
    assert is_toc_leader_line("Artículo 13. Derechos de las personas . . . . . . . . 20")
    assert is_toc_leader_line("Preámbulo . . . . . . . . . . .")
    assert not is_toc_leader_line("Artículo 13. Derechos de las personas.")


def test_clean_pages_removes_front_indice_and_preserves_body() -> None:
    pages = [
        ParsedPage(
            page_number=1,
            text=(
                "Ley 39/2015, de 1 de octubre, del Procedimiento Administrativo Común.\n"
                "Referencia: BOE-A-2015-10565\n"
                "ÍNDICE\n"
                "TÍTULO I. De los interesados . . . . . . . .\n"
                "15\n"
                "Artículo 21. Obligación de resolver . . . . . . . .\n"
                "25\n"
                "BOLETÍN OFICIAL DEL ESTADO\n"
                "LEGISLACIÓN CONSOLIDADA\n"
                "Página 1\n"
            ),
        ),
        ParsedPage(
            page_number=2,
            text=(
                "TEXTO CONSOLIDADO\n"
                "Última modificación: 28 de diciembre de 2022\n"
                "TÍTULO II\n"
                "Artículo 21. Obligación de resolver.\n"
                "1. La Administración está obligada a dictar resolución expresa.\n"
                "BOLETÍN OFICIAL DEL ESTADO\n"
                "Página 2\n"
            ),
        ),
    ]

    cleaned = clean_pages(pages, strip_toc=True)
    joined = "\n".join(p.text for p in cleaned)
    assert "BOLETÍN OFICIAL DEL ESTADO" not in joined
    assert "LEGISLACIÓN CONSOLIDADA" not in joined
    assert "Página 2" not in joined
    assert ". . . ." not in joined
    assert "Artículo 21. Obligación de resolver." in joined
    assert "1. La Administración está obligada" in joined


def test_extract_metadata_boe_eu_and_syllabus_scope() -> None:
    boe_pages = [
        ParsedPage(
            page_number=1,
            text=(
                "Ley 39/2015, de 1 de octubre, del Procedimiento Administrativo Común.\n"
                "Jefatura del Estado\n"
                "Referencia: BOE-A-2015-10565\n"
                "Última modificación: 20 de marzo de 2024\n"
            ),
        )
    ]
    boe_meta = extract_document_metadata(
        file_path=Path("BOE-A-2015-10565-consolidado.pdf"),
        pages=boe_pages,
        source_type="boe_official",
    )
    assert boe_meta.law_code == "BOE-A-2015-10565"
    assert boe_meta.short_title == "Ley 39/2015"
    assert boe_meta.consolidation_date == date(2024, 3, 20)

    eu_pages = [
        ParsedPage(
            page_number=1,
            text="REGLAMENTO (UE) 2024/1689 DEL PARLAMENTO EUROPEO Y DEL CONSEJO\n",
        )
    ]
    eu_meta = extract_document_metadata(
        file_path=Path("L00001-00144.pdf"),
        pages=eu_pages,
        source_type="boe_official",
    )
    assert eu_meta.law_code == "EU-REG-2024-1689"
    assert eu_meta.short_title == "Reglamento (UE) 2024/1689"

    scope_meta = extract_document_metadata(
        file_path=Path("5. B3 - Procedimiento (39 + 40)/alcance.txt"),
        pages=[ParsedPage(page_number=1, text="# ALCANCE BLOQUE 3\nContenido...")],
        source_type="syllabus_scope",
        block_label="5. B3 - Procedimiento (39 + 40)",
    )
    assert scope_meta.law_code.startswith("SCOPE-5-B3")
