"""Unit tests for block folder discovery and source_type classification."""

from __future__ import annotations

from pathlib import Path

from boe_study_agent.ingestion.discovery import (
    classify_source_type,
    discover_files,
    infer_blocks_from_path,
)


def test_infer_blocks_extracts_code_and_full_label() -> None:
    p = Path("data/boe_pdfs/5. B3 - Procedimiento (39 + 40)/BOE-A-2015-10565-consolidado.pdf")
    code, label, blocks = infer_blocks_from_path(p)
    assert code == "B3"
    assert label == "5. B3 - Procedimiento (39 + 40)"
    assert blocks == ["B3", "5. B3 - Procedimiento (39 + 40)"]


def test_classify_source_type_separates_boe_scope_and_private_notes(tmp_path: Path) -> None:
    user_dir = tmp_path / "user_docs"
    boe_dir = tmp_path / "data" / "boe_pdfs" / "5. B3 - Procedimiento"
    user_dir.mkdir(parents=True)
    boe_dir.mkdir(parents=True)

    boe_pdf = boe_dir / "BOE-A-2015-10565-consolidado.pdf"
    scope_txt = boe_dir / "alcance.txt"
    private_pdf = user_dir / "academia_tema5.pdf"
    boe_pdf.write_bytes(b"%PDF-1.4")
    scope_txt.write_text("alcance", encoding="utf-8")
    private_pdf.write_bytes(b"%PDF-1.4")

    assert classify_source_type(boe_pdf, user_docs_dir=user_dir) == "boe_official"
    assert classify_source_type(scope_txt, user_docs_dir=user_dir) == "syllabus_scope"
    assert classify_source_type(private_pdf, user_docs_dir=user_dir) == "private_notes"


def test_discover_files_skips_readme_and_hidden_files(tmp_path: Path) -> None:
    b1 = tmp_path / "1. B1 - Constitución Española"
    b1.mkdir(parents=True)
    (b1 / "README.md").write_text("ignore", encoding="utf-8")
    (b1 / ".hidden.txt").write_text("ignore", encoding="utf-8")
    (b1 / "ce_1978.txt").write_text("Artículo 1.", encoding="utf-8")
    (b1 / "alcance.txt").write_text("# Alcance", encoding="utf-8")

    found = discover_files(tmp_path)
    names = [Path(f.path).name for f in found]
    assert names == ["alcance.txt", "ce_1978.txt"]
    assert found[0].source_type == "syllabus_scope"
    assert found[1].source_type == "boe_official"
    assert "B1" in found[1].blocks
