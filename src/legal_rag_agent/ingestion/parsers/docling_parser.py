"""Optional lazy-loaded Docling parser for scanned PDFs and complex legal tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from legal_rag_agent.ingestion.parsers.base import (
    EmptyDocumentError,
    ParserError,
    ParserUnavailableError,
)
from legal_rag_agent.ingestion.parsers.pymupdf_parser import PyMuPDFParser
from legal_rag_agent.schemas import ParsedDocument, ParsedPage

_TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}


class DoclingParser:
    """Lazy-imported Docling adapter (`uv sync --extra docling`)."""

    def __init__(self) -> None:
        self._converter: Any = None

    @property
    def backend_name(self) -> str:
        return "docling"

    def _ensure_converter(self) -> Any:
        if self._converter is not None:
            return self._converter
        try:
            from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ParserUnavailableError(
                "Docling backend requested (PDF_PARSER_BACKEND=docling) but 'docling' is not "
                "installed. Install it with: `uv sync --extra docling`."
            ) from exc
        self._converter = DocumentConverter()
        return self._converter

    def parse(self, file_path: Path) -> ParsedDocument:
        if not file_path.exists():
            raise ParserError(f"File not found: {file_path}")

        if file_path.suffix.lower() in _TEXT_EXTENSIONS:
            return PyMuPDFParser().parse(file_path)

        converter = self._ensure_converter()
        try:
            result = converter.convert(str(file_path))
            markdown = result.document.export_to_markdown()
            page_count = max(1, len(getattr(result.document, "pages", {}) or {}) or 1)
        except Exception as exc:
            raise ParserError(f"Docling failed to convert '{file_path}': {exc}") from exc

        if not markdown or not markdown.strip():
            raise EmptyDocumentError(f"Docling extracted zero text from '{file_path.name}'.")

        return ParsedDocument(
            source_path=str(file_path),
            page_count=page_count,
            pages=[ParsedPage(page_number=1, text=markdown)],
            parser_backend=self.backend_name,
            raw_metadata={"filename": file_path.name},
        )
