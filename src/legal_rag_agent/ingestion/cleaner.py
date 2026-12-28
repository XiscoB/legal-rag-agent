"""BOE and DOUE legal text cleaning, TOC (`ÍNDICE`) removal, and metadata extraction."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from pathlib import Path

from legal_rag_agent.schemas import DocumentMetadata, ParsedPage, SourceType

# Running headers/footers in BOE consolidated PDFs, vintage BOE pages, and EU DOUE PDFs
_BOILERPLATE_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^BOLET[ÍI]N OFICIAL DEL ESTADO\s*$", re.IGNORECASE),
    re.compile(r"^LEGISLACI[ÓO]N CONSOLIDADA\s*$", re.IGNORECASE),
    re.compile(r"^P[áa]gina\s+\d+(?:\s+de\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^cve:\s*BOE-[A-Z]-\d{4}-\d+\s*$", re.IGNORECASE),
    re.compile(r"^Verificable en https?://www\.boe\.es.*$", re.IGNORECASE),
    re.compile(r"^\d+\s*_{4,}.*BOE\s+n[úu]m\..*$", re.IGNORECASE),
    re.compile(r"^Diario Oficial de la Uni[óo]n Europea\s*$", re.IGNORECASE),
    re.compile(r"^DO\s+[LC]\s+de\s+\d{1,2}\.\d{1,2}\.\d{4}\s*$", re.IGNORECASE),
    re.compile(r"^ELI:\s*https?://data\.europa\.eu/\S+\s*$", re.IGNORECASE),
    re.compile(r"^[CL]\s+\d+/\d+\s*$"),
    re.compile(r"^\d{1,3}/\d{1,4}\s*$"),
    re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}\s*$"),
    re.compile(r"^(?:ES|en lengua espa[ñn]ola)\s*$"),
)

# Dotted page leaders typical of BOE ÍNDICE and DOUE Sumario entries: `. . . .` or `....`
_DOTTED_LEADER_RE = re.compile(r"(?:\.\s*){4,}\s*\d*\s*$")
_TOC_START_RE = re.compile(r"^(?:[ÍI]NDICE|SUMARIO)\s*$", re.IGNORECASE)
_TEXTO_CONSOLIDADO_RE = re.compile(
    r"^(?:TEXTO\s+CONSOLIDADO|[ÚU]ltima\s+modificaci[óo]n:|PRE[ÁA]MBULO\s*$|EXPOSICI[ÓO]N\s+DE\s+MOTIVOS\s*$)",
    re.IGNORECASE,
)
_STANDALONE_PAGE_NUM_RE = re.compile(r"^\d{1,4}\s*$")
_BOE_REF_RE = re.compile(r"\b(BOE-[A-Z]-\d{4}-\d+)\b")
_EU_REG_RE = re.compile(r"REGLAMENTO\s+\(UE\)\s+(\d{4}/\d+)", re.IGNORECASE)
_DOUE_REF_RE = re.compile(r"\b(\d{4}/[CL]\s*\d+/\d+)\b")
_CONSOLIDATION_DATE_RE = re.compile(
    r"[ÚU]ltima\s+modificaci[óo]n:\s*(\d{1,2})\s+de\s+([a-záéíóú]+)\s+de\s+(\d{4})",
    re.IGNORECASE,
)
_SPANISH_MONTHS = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}

_SHORT_LAW_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Constituci[óo]n\s+Espa[ñn]ola", re.IGNORECASE), "CE 1978"),
    (re.compile(r"Ley\s+Org[áa]nica\s+(\d+/\d{4})", re.IGNORECASE), "LO {}"),
    (re.compile(r"Real\s+Decreto\s+Legislativo\s+(\d+/\d{4})", re.IGNORECASE), "RDL {}"),
    (re.compile(r"Real\s+Decreto-ley\s+(\d+/\d{4})", re.IGNORECASE), "RD-ley {}"),
    (re.compile(r"Real\s+Decreto\s+(\d+/\d{4})", re.IGNORECASE), "RD {}"),
    (re.compile(r"\bLey\s+(\d+/\d{4})", re.IGNORECASE), "Ley {}"),
    (re.compile(r"Reglamento\s+\(UE\)\s+(\d{4}/\d+)", re.IGNORECASE), "Reglamento (UE) {}"),
)


def is_boilerplate_line(line: str) -> bool:
    """Return True if a single line is a repetitive BOE or DOUE header/footer artifact."""
    stripped = line.strip()
    if not stripped:
        return False
    return any(pattern.match(stripped) for pattern in _BOILERPLATE_LINE_PATTERNS)


def is_toc_leader_line(line: str) -> bool:
    """Return True if a line looks like a Table of Contents dotted-leader entry."""
    return bool(_DOTTED_LEADER_RE.search(line.strip()))


def clean_pages(pages: list[ParsedPage], *, strip_toc: bool = True) -> list[ParsedPage]:
    """Remove repetitive BOE/DOUE headers/footers and front Table of Contents (`ÍNDICE`) entries."""
    cleaned_pages: list[ParsedPage] = []
    in_toc = False
    skip_next_page_num = False

    for page in pages:
        raw_lines = page.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

        # Count dotted leader lines on this page to detect TOC-heavy pages reliably
        dotted_count = sum(1 for ln in raw_lines if is_toc_leader_line(ln))
        non_empty_lines = [
            ln.strip() for ln in raw_lines if ln.strip() and not is_boilerplate_line(ln)
        ]

        # If we are inside TOC and this entire page is clearly TOC (lots of dotted leaders), skip it
        if strip_toc and in_toc and dotted_count >= 4 and page.page_number <= 35:
            # Check whether substantive body starts mid-page after the last dotted leader
            last_dotted_idx = max(i for i, ln in enumerate(raw_lines) if is_toc_leader_line(ln))
            trailing = [
                ln.strip()
                for ln in raw_lines[last_dotted_idx + 1 :]
                if ln.strip()
                and not is_boilerplate_line(ln)
                and not _STANDALONE_PAGE_NUM_RE.match(ln.strip())
            ]
            if not trailing or not any(_TEXTO_CONSOLIDADO_RE.match(t) for t in trailing):
                continue

        out_lines: list[str] = []
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                if out_lines and out_lines[-1] != "":
                    out_lines.append("")
                continue

            if is_boilerplate_line(stripped):
                continue

            if skip_next_page_num and _STANDALONE_PAGE_NUM_RE.match(stripped):
                skip_next_page_num = False
                continue
            skip_next_page_num = False

            if strip_toc:
                # Detect entry into front ÍNDICE / Sumario (only in opening section of doc)
                if not in_toc and page.page_number <= 5 and _TOC_START_RE.match(stripped):
                    in_toc = True
                    continue

                if is_toc_leader_line(stripped):
                    if page.page_number <= 35:
                        in_toc = True
                    skip_next_page_num = True
                    continue

                if in_toc:
                    if _TEXTO_CONSOLIDADO_RE.match(stripped):
                        in_toc = False
                        out_lines.append(stripped)
                        continue
                    # Inside TOC, skip wrapped TOC title lines and bare page numbers;
                    # exit TOC if we encounter a long body paragraph (> 120 chars without dots)
                    # or if the page has zero dotted leaders and we already passed TOC pages.
                    if (dotted_count == 0 and len(non_empty_lines) > 0) or (
                        len(stripped) > 130 and not is_toc_leader_line(stripped)
                    ):
                        in_toc = False
                    else:
                        continue

            out_lines.append(stripped)

        cleaned_text = "\n".join(out_lines).strip()
        if cleaned_text:
            cleaned_pages.append(ParsedPage(page_number=page.page_number, text=cleaned_text))

    return cleaned_pages


def _slugify(value: str, max_len: int = 48) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", ascii_only).strip("-").upper()
    return slug[:max_len] or "DOCUMENT"


def extract_document_metadata(
    *,
    file_path: Path,
    pages: list[ParsedPage],
    source_type: SourceType,
    block_label: str | None = None,
    explicit_law_code: str | None = None,
) -> DocumentMetadata:
    """Extract canonical `law_code`, title, `short_title`, and optional consolidation date."""
    head_text = "\n".join(p.text for p in pages[:3])[:8000]
    filename = file_path.stem

    # 1. Syllabus scope documents get block-scoped deterministic law_code so blocks never collide
    if source_type == "syllabus_scope":
        scope_slug = _slugify(block_label or file_path.parent.name, max_len=36)
        law_code = explicit_law_code or f"SCOPE-{scope_slug}"
        first_heading = _extract_first_heading(head_text) or f"Alcance {block_label or filename}"
        short_title = f"Alcance {block_label}" if block_label else first_heading[:60]
        return DocumentMetadata(
            law_code=law_code,
            title=first_heading,
            short_title=short_title,
        )

    # 2. Extract BOE / EU reference
    boe_match = _BOE_REF_RE.search(head_text) or _BOE_REF_RE.search(filename)
    boe_ref = boe_match.group(1).upper() if boe_match else None

    eu_reg_match = _EU_REG_RE.search(head_text)
    doue_match = _DOUE_REF_RE.search(head_text)

    if explicit_law_code:
        law_code = explicit_law_code.strip().upper()
    elif boe_ref:
        law_code = boe_ref
    elif (
        "constitucion" in _slugify(filename).lower()
        or "constitucion espanola" in _slugify(head_text[:400]).lower()
    ):
        law_code = "BOE-A-1978-31229"
        boe_ref = "BOE-A-1978-31229"
    elif eu_reg_match:
        law_code = f"EU-REG-{eu_reg_match.group(1).replace('/', '-')}"
    elif doue_match:
        law_code = f"DOUE-{_slugify(doue_match.group(1), max_len=24)}"
    else:
        law_code = _slugify(filename, max_len=40)

    # 3. Extract title from opening lines (ignoring boilerplate)
    title = _extract_document_title(head_text) or filename
    short_title = _derive_short_title(title, filename, law_code)
    consolidation_date = _extract_consolidation_date(head_text)

    return DocumentMetadata(
        law_code=law_code,
        title=title,
        short_title=short_title,
        consolidation_date=consolidation_date,
        boe_reference=boe_ref,
    )


def _extract_first_heading(text: str) -> str | None:
    for line in text.splitlines():
        clean = line.strip().lstrip("#").strip()
        if len(clean) >= 5:
            return clean[:200]
    return None


def _extract_document_title(head_text: str) -> str | None:
    lines = [
        ln.strip()
        for ln in head_text.splitlines()
        if ln.strip() and not is_boilerplate_line(ln) and not is_toc_leader_line(ln)
    ]
    if not lines:
        return None
    # Join first 1–3 title lines up to metadata delimiters (Jefatura, «BOE», Referencia)
    title_parts: list[str] = []
    delimiter_re = re.compile(
        r"^(?:Jefatura del Estado|Cortes Generales|Ministerio\b|Presidencia\b|"
        r"«BOE»|Referencia:|ÍNDICE|Sumario|TEXTO CONSOLIDADO)",
        re.IGNORECASE,
    )
    for ln in lines[:5]:
        if delimiter_re.match(ln):
            break
        title_parts.append(ln)
        if ln.endswith(".") and len(" ".join(title_parts)) >= 20:
            break
    joined = " ".join(title_parts).strip().rstrip(".")
    return joined[:220] if joined else lines[0][:220]


def _derive_short_title(title: str, filename: str, law_code: str) -> str:
    combined = f"{title} {filename}"
    for pattern, template in _SHORT_LAW_PATTERNS:
        match = pattern.search(combined)
        if match:
            if "{}" in template:
                return template.format(match.group(1))
            return template
    if len(title) <= 55:
        return title
    return f"{title[:52].rstrip()}..." if title else law_code


def _extract_consolidation_date(head_text: str) -> date | None:
    match = _CONSOLIDATION_DATE_RE.search(head_text)
    if not match:
        return None
    day = int(match.group(1))
    month_name = match.group(2).lower()
    year = int(match.group(3))
    month = _SPANISH_MONTHS.get(month_name)
    if not month:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None
