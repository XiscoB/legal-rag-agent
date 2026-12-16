"""Factory for instantiating the configured DocumentParser backend."""

from __future__ import annotations

from boe_study_agent.ingestion.parsers.base import DocumentParser, ParserError
from boe_study_agent.ingestion.parsers.docling_parser import DoclingParser
from boe_study_agent.ingestion.parsers.pymupdf_parser import PyMuPDFParser


def create_parser(backend: str = "pymupdf") -> DocumentParser:
    """Create a document parser for the requested backend (`pymupdf` or `docling`)."""
    normalized = backend.strip().lower()
    if normalized == "pymupdf":
        return PyMuPDFParser()
    if normalized == "docling":
        return DoclingParser()
    raise ParserError(f"Unsupported PDF parser backend '{backend}'. Choose 'pymupdf' or 'docling'.")
