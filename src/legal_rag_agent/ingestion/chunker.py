"""Structure-aware Spanish/EU legal chunker with heading fallback for syllabus guides & notes."""

from __future__ import annotations

import re
from dataclasses import dataclass

from legal_rag_agent.schemas import ChunkDraft, DocumentMetadata, ParsedPage, SourceType, UnitType

# Hierarchy & legal unit regex patterns covering BOE consolidated laws and EU DOUE statutes.
# Structural headings require an uppercase leading keyword (`TÍTULO`/`Título`, `CAPÍTULO`)
# so wrapped lowercase prose references (e.g., "título V, capítulos 4 o 5...") never match.
_LIBRO_RE = re.compile(r"^(?:LIBRO|Libro)\s+[A-ZÁÉÍÓÚ0-9]+(?:\s+.*)?$")
_TITULO_RE = re.compile(
    r"^(?:T[ÍI]TULO|T[íi]tulo)\s+"
    r"(?:PRELIMINAR|Preliminar|[IVXLCDM]+|\d+|"
    r"PRIMERO|Primero|SEGUNDO|Segundo|TERCERO|Tercero|CUARTO|Cuarto|QUINTO|Quinto|"
    r"SEXTO|Sexto|S[ÉE]PTIMO|S[ée]ptimo|OCTAVO|Octavo|NOVENO|Noveno|D[ÉE]CIMO|D[ée]cimo|"
    r"[ÚU]NICO|[Úú]nico)(?:$|\s*[.:\-–]\s*.*$)"
)
_CAPITULO_RE = re.compile(
    r"^(?:CAP[ÍI]TULO|Cap[íi]tulo)\s+"
    r"(?:[IVXLCDM]+|\d+|PRIMERO|Primero|SEGUNDO|Segundo|TERCERO|Tercero|CUARTO|Cuarto|"
    r"QUINTO|Quinto|SEXTO|Sexto|S[ÉE]PTIMO|S[ée]ptimo|OCTAVO|Octavo|NOVENO|Noveno|"
    r"D[ÉE]CIMO|D[ée]cimo|[ÚU]NICO|[Úú]nico)(?:$|\s*[.:\-–]\s*.*$)"
)
_SECCION_RE = re.compile(
    r"^(?:SECCI[ÓO]N|Secci[óo]n)\s+"
    r"(?:\d+[.ªº]?|[IVXLCDM]+|PRIMERA|Primera|SEGUNDA|Segunda|TERCERA|Tercera|"
    r"CUARTA|Cuarta|QUINTA|Quinta|[ÚU]NICA|[Úú]nica)(?:$|\s*[.:\-–]\s*.*$)"
)
_ARTICLE_RE = re.compile(
    r"^(?:Art[íi]culo|Art\.)\s+(\d+(?:\s*(?:bis|ter|qu[áa]ter|quinquies|sexies|septies|octies|nonies|decies))?|[úu]nico)(?:\.(?:\s+(.*))?|\s*)$",
    re.IGNORECASE,
)
_DISPOSICION_RE = re.compile(
    r"^(Disposici[óo]n\s+(adicional|transitoria|derogatoria|final)(?:\s+([a-záéíóúñ0-9ªº]+))?)(?:\.(?:\s+(.*))?|\s*)$",
    re.IGNORECASE,
)
_PREAMBULO_RE = re.compile(r"^(PRE[ÁA]MBULO|EXPOSICI[ÓO]N\s+DE\s+MOTIVOS)\s*$", re.IGNORECASE)
_ANEXO_RE = re.compile(r"^(ANEXO(?:\s+[IVXLCDM0-9]+)?(?:\s*[-.:]\s*.*)?)$", re.IGNORECASE)

# Fallback Markdown / study-guide heading patterns (alcance.txt, plans, academy notes)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_STUDY_HEADING_RE = re.compile(
    r"^((?:PARTE\s+[A-Z0-9]+|TEMA\s+\d+|BLOQUE\s+[IVX0-9]+)\b.*)$",
    re.IGNORECASE,
)
_SUBITEM_SPLIT_RE = re.compile(r"(?=\n(?:\d+\.\s|\d+[.ºª]\s|[a-z]\)\s))")


@dataclass
class _RawUnit:
    unit_type: UnitType
    article_number: str | None
    unit_heading: str
    hierarchy_path: str
    page_start: int
    page_end: int
    lines: list[str]


def _normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_is_legal_statute(pages: list[ParsedPage], source_type: SourceType) -> bool:
    """Return True when document contains structured Spanish/EU legal articles."""
    if source_type == "syllabus_scope":
        return False
    article_hits = 0
    for page in pages:
        for line in page.text.splitlines():
            if _ARTICLE_RE.match(line.strip()):
                article_hits += 1
                if article_hits >= 3:
                    return True
    return False


def chunk_document(
    *,
    pages: list[ParsedPage],
    metadata: DocumentMetadata,
    source_type: SourceType,
    max_chunk_chars: int = 2400,
    overlap_chars: int = 240,
) -> list[ChunkDraft]:
    """Chunk a cleaned legal statute or study document into structured `ChunkDraft` items."""
    if not pages:
        return []

    if _detect_is_legal_statute(pages, source_type):
        return _chunk_legal_statute(
            pages=pages,
            metadata=metadata,
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
        )

    return _chunk_structured_fallback(
        pages=pages,
        metadata=metadata,
        source_type=source_type,
        max_chunk_chars=max_chunk_chars,
        overlap_chars=overlap_chars,
    )


def _format_disposicion_code(kind: str, ordinal: str | None) -> str:
    prefixes = {
        "adicional": "DA",
        "transitoria": "DT",
        "derogatoria": "DD",
        "final": "DF",
    }
    prefix = prefixes.get(kind.lower(), "DISP")
    return f"{prefix} {ordinal.strip()}" if ordinal else prefix


def _build_hierarchy(
    libro: str | None,
    titulo: str | None,
    capitulo: str | None,
    seccion: str | None,
    leaf: str,
) -> str:
    parts = [p for p in (libro, titulo, capitulo, seccion, leaf) if p]
    return " > ".join(parts)


def _chunk_legal_statute(
    *,
    pages: list[ParsedPage],
    metadata: DocumentMetadata,
    max_chunk_chars: int,
    overlap_chars: int,
) -> list[ChunkDraft]:
    libro: str | None = None
    titulo: str | None = None
    capitulo: str | None = None
    seccion: str | None = None

    units: list[_RawUnit] = []
    current: _RawUnit | None = None

    def flush_current() -> None:
        nonlocal current
        if current is not None:
            body = _normalize_whitespace("\n".join(current.lines))
            if body:
                units.append(current)
            current = None

    for page in pages:
        lines = page.text.splitlines()
        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                if current is not None:
                    current.lines.append("")
                continue

            # Hierarchy structural headers (close current unit before advancing)
            if _LIBRO_RE.match(line) and len(line) <= 140:
                flush_current()
                libro = line
                titulo = capitulo = seccion = None
                continue

            if _TITULO_RE.match(line) and len(line) <= 160:
                flush_current()
                titulo = line
                capitulo = seccion = None
                continue

            if _CAPITULO_RE.match(line) and len(line) <= 160:
                flush_current()
                capitulo = line
                seccion = None
                continue

            if _SECCION_RE.match(line) and len(line) <= 160:
                flush_current()
                seccion = line
                continue

            if _PREAMBULO_RE.match(line):
                flush_current()
                current = _RawUnit(
                    unit_type="preambulo",
                    article_number=None,
                    unit_heading="Preámbulo",
                    hierarchy_path="Preámbulo",
                    page_start=page.page_number,
                    page_end=page.page_number,
                    lines=[line],
                )
                continue

            anexo_match = _ANEXO_RE.match(line)
            if anexo_match and len(line) <= 140:
                flush_current()
                heading = anexo_match.group(1).strip()
                current = _RawUnit(
                    unit_type="anexo",
                    article_number=None,
                    unit_heading=heading,
                    hierarchy_path=heading,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    lines=[line],
                )
                continue

            art_match = _ARTICLE_RE.match(line)
            if art_match:
                flush_current()
                art_num = re.sub(r"\s+", " ", art_match.group(1).strip())
                art_heading = f"Artículo {art_num}"
                current = _RawUnit(
                    unit_type="articulo",
                    article_number=art_num,
                    unit_heading=art_heading,
                    hierarchy_path=_build_hierarchy(libro, titulo, capitulo, seccion, art_heading),
                    page_start=page.page_number,
                    page_end=page.page_number,
                    lines=[line],
                )
                continue

            disp_match = _DISPOSICION_RE.match(line)
            if disp_match:
                flush_current()
                disp_title = disp_match.group(1).strip()
                disp_kind = disp_match.group(2)
                disp_ord = disp_match.group(3)
                disp_code = _format_disposicion_code(disp_kind, disp_ord)
                current = _RawUnit(
                    unit_type="disposicion",
                    article_number=disp_code,
                    unit_heading=disp_title,
                    hierarchy_path=disp_title,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    lines=[line],
                )
                continue

            # Regular content line: attach to active unit or append descriptive subtitle
            if current is not None:
                current.lines.append(line)
                current.page_end = page.page_number
            elif seccion is not None and len(seccion) < 60 and len(line) < 120:
                seccion = f"{seccion}. {line}"
            elif capitulo is not None and len(capitulo) < 60 and len(line) < 120:
                capitulo = f"{capitulo}. {line}"
            elif titulo is not None and len(titulo) < 60 and len(line) < 120:
                titulo = f"{titulo}. {line}"

    flush_current()

    # Convert _RawUnits into contextualized ChunkDrafts, splitting oversized units cleanly
    chunks: list[ChunkDraft] = []
    chunk_index = 0
    for unit in units:
        body = _normalize_whitespace("\n".join(unit.lines))
        if not body or len(body) < 15:
            continue

        if unit.unit_type == "articulo" and unit.article_number:
            citation_label = f"{metadata.short_title}, art. {unit.article_number}"
        elif unit.unit_type == "disposicion":
            citation_label = f"{metadata.short_title}, {unit.unit_heading}"
        else:
            citation_label = f"{metadata.short_title}, {unit.unit_heading}"

        pieces = _split_text_intelligently(
            body,
            max_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
        )
        total_parts = len(pieces)
        for part_idx, piece in enumerate(pieces, start=1):
            part_suffix = f" (parte {part_idx}/{total_parts})" if total_parts > 1 else ""
            header = f"[{metadata.short_title} | {unit.hierarchy_path}{part_suffix}]"
            chunks.append(
                ChunkDraft(
                    chunk_index=chunk_index,
                    unit_type=unit.unit_type,
                    article_number=unit.article_number,
                    citation_label=citation_label,
                    hierarchy_path=unit.hierarchy_path,
                    page_start=unit.page_start,
                    page_end=unit.page_end,
                    content=f"{header}\n{piece}",
                )
            )
            chunk_index += 1

    return chunks


def _chunk_structured_fallback(
    *,
    pages: list[ParsedPage],
    metadata: DocumentMetadata,
    source_type: SourceType,
    max_chunk_chars: int,
    overlap_chars: int,
) -> list[ChunkDraft]:
    """Heading-aware fallback chunker for `alcance.txt`, policy plans, and private study notes."""
    unit_type: UnitType = "alcance" if source_type == "syllabus_scope" else "seccion"

    sections: list[tuple[str, int, int, list[str]]] = []
    current_heading = metadata.short_title
    current_start = pages[0].page_number
    current_end = pages[0].page_number
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        body = _normalize_whitespace("\n".join(current_lines))
        if body:
            sections.append((current_heading, current_start, current_end, [body]))
        current_lines = []

    for page in pages:
        for raw_line in page.text.splitlines():
            line = raw_line.strip()
            if not line:
                if current_lines:
                    current_lines.append("")
                continue

            md_match = _MD_HEADING_RE.match(line)
            study_match = _STUDY_HEADING_RE.match(line) if not md_match else None
            if md_match or (study_match and len(line) <= 140):
                flush()
                current_heading = (
                    md_match.group(2).strip() if md_match else study_match.group(1).strip()  # type: ignore[union-attr]
                )
                current_start = page.page_number
                current_end = page.page_number
                current_lines = [line]
            else:
                if not current_lines:
                    current_start = page.page_number
                current_lines.append(line)
                current_end = page.page_number

    flush()

    chunks: list[ChunkDraft] = []
    chunk_index = 0
    for heading, page_start, page_end, body_parts in sections:
        body = "\n".join(body_parts)
        pieces = _split_text_intelligently(
            body,
            max_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
        )
        total_parts = len(pieces)
        citation_label = (
            f"{metadata.short_title} — {heading[:80]}"
            if heading != metadata.short_title
            else metadata.short_title
        )
        for part_idx, piece in enumerate(pieces, start=1):
            part_suffix = f" (parte {part_idx}/{total_parts})" if total_parts > 1 else ""
            header = f"[{metadata.short_title} | {heading}{part_suffix}]"
            chunks.append(
                ChunkDraft(
                    chunk_index=chunk_index,
                    unit_type=unit_type,
                    article_number=None,
                    citation_label=citation_label,
                    hierarchy_path=heading,
                    page_start=page_start,
                    page_end=page_end,
                    content=f"{header}\n{piece}",
                )
            )
            chunk_index += 1

    return chunks


def _split_text_intelligently(text: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    """Split oversized articles/sections along numbered paragraphs, paragraphs, or sentences."""
    if len(text) <= max_chars:
        return [text]

    # Prefer splitting at Spanish legal sub-items (`1. `, `2. `, `a) `) or paragraph breaks
    segments = [seg.strip() for seg in _SUBITEM_SPLIT_RE.split(text) if seg.strip()]
    if len(segments) <= 1:
        segments = [seg.strip() for seg in text.split("\n\n") if seg.strip()]
    if len(segments) <= 1:
        segments = [seg.strip() for seg in text.split("\n") if seg.strip()]

    chunks: list[str] = []
    buffer = ""

    for segment in segments:
        if len(segment) > max_chars:
            if buffer:
                chunks.append(buffer.strip())
                buffer = ""
            # Hard window split with word-boundary safety for extraordinarily long paragraphs
            start = 0
            while start < len(segment):
                end = min(len(segment), start + max_chars)
                if end < len(segment):
                    space_idx = segment.rfind(" ", start + max_chars // 2, end)
                    if space_idx > start:
                        end = space_idx
                piece = segment[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(segment):
                    break
                start = max(start + 1, end - overlap_chars)
            continue

        candidate = f"{buffer}\n\n{segment}" if buffer else segment
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer.strip())
            tail = buffer[-overlap_chars:].strip() if overlap_chars > 0 and buffer else ""
            if tail and len(tail) + len(segment) + 2 <= max_chars:
                buffer = f"{tail}\n\n{segment}"
            else:
                buffer = segment

    if buffer.strip():
        chunks.append(buffer.strip())

    return chunks or [text[:max_chars]]
