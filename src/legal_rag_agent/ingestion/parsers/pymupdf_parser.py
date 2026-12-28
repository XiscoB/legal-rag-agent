"""Fast CPU-friendly default parser using PyMuPDF for PDFs and UTF-8 reader for text/markdown."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from legal_rag_agent.ingestion.parsers.base import EmptyDocumentError, ParserError
from legal_rag_agent.schemas import ParsedDocument, ParsedPage

_TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}


class PyMuPDFParser:
    """Default document parser powered by PyMuPDF (`pymupdf`) for native digital PDFs."""

    @property
    def backend_name(self) -> str:
        return "pymupdf"

    def parse(self, file_path: Path) -> ParsedDocument:
        if not file_path.exists():
            raise ParserError(f"File not found: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix in _TEXT_EXTENSIONS:
            return self._parse_text_file(file_path)
        if suffix == ".pdf":
            return self._parse_pdf(file_path)
        raise ParserError(f"Unsupported file extension '{suffix}' for {file_path}")

    def _parse_text_file(self, file_path: Path) -> ParsedDocument:
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = file_path.read_text(encoding="latin-1")
        if not text.strip():
            raise EmptyDocumentError(f"Text file is empty: {file_path}")
        return ParsedDocument(
            source_path=str(file_path),
            page_count=1,
            pages=[ParsedPage(page_number=1, text=text)],
            parser_backend="text",
            raw_metadata={"filename": file_path.name},
        )

    def _parse_pdf(self, file_path: Path) -> ParsedDocument:
        try:
            doc = pymupdf.open(file_path)
        except Exception as exc:
            raise ParserError(f"Failed to open PDF '{file_path}': {exc}") from exc

        try:
            pages: list[ParsedPage] = []
            non_empty_chars = 0
            raw_meta = dict(doc.metadata or {})
            for idx, page in enumerate(doc, start=1):
                # `sort=True` preserves natural reading order on multi-column BOE/DOUE layouts
                text = page.get_text("text", sort=False)
                non_empty_chars += len(text.strip())
                pages.append(ParsedPage(page_number=idx, text=text))
            page_count = len(doc)
        finally:
            doc.close()

        if page_count == 0 or non_empty_chars == 0:
            raise EmptyDocumentError(
                f"PDF '{file_path.name}' contains no extractable text (possibly a scanned image). "
                "Install the optional OCR backend (`uv sync --extra docling`) and set "
                "PDF_PARSER_BACKEND=docling."
            )

        return ParsedDocument(
            source_path=str(file_path),
            page_count=page_count,
            pages=pages,
            parser_backend=self.backend_name,
            raw_metadata=raw_meta,
        )
