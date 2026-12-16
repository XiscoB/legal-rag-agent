"""DocumentParser protocol and parser exception hierarchy."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from boe_study_agent.schemas import ParsedDocument


class ParserError(RuntimeError):
    """Base error raised when a document cannot be parsed."""


class ParserUnavailableError(ParserError):
    """Raised when an optional parser backend (such as Docling) is not installed."""


class EmptyDocumentError(ParserError):
    """Raised when a document produces zero extractable text (e.g., pure image scan)."""


class DocumentParser(Protocol):
    """Pluggable document parsing interface supporting PDF, TXT, and Markdown files."""

    @property
    def backend_name(self) -> str: ...

    def parse(self, file_path: Path) -> ParsedDocument: ...
