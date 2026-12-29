"""Deterministic evidence grading, cross-reference resolution, and citation verification."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from legal_rag_agent.schemas import VerifiedCitation


def _normalize_text(text: str) -> str:
    """Lowercase and strip Spanish diacritics for robust deterministic matching."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _is_scope_chunk(chunk: dict[str, Any]) -> bool:
    """Return True if chunk is a syllabus index/scope summary rather than statutory law text."""
    return (
        str(chunk.get("unit_type", "")).strip().lower() == "alcance"
        or str(chunk.get("source_type", "")).strip().lower() == "syllabus_scope"
    )


@dataclass(frozen=True)
class LawMention:
    """Normalized statute or legal code reference detected in a query or answer."""

    key: str
    display_name: str
    match_tokens: tuple[str, ...]


# Canonical Spanish / EU legal aliases & major codes (case-insensitive phrase match + uppercase
# acronym patterns to avoid false triggers on common Spanish words).
_LAW_ALIAS_SPECS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    # (key, display_name, phrase_patterns_normalized, case_sensitive_acronyms, chunk_match_tokens)
    (
        "ce_1978",
        "Constitución Española",
        ("constitucion espanola", "constitucion de 1978", "la constitucion"),
        ("CE",),
        ("boe-a-1978-31229", "ce 1978", "constitucion espanola"),
    ),
    (
        "ley_39_2015",
        "Ley 39/2015 (LPACAP)",
        ("procedimiento administrativo comun",),
        ("LPACAP", "LPAC"),
        ("boe-a-2015-10565", "39/2015", "procedimiento administrativo comun"),
    ),
    (
        "ley_40_2015",
        "Ley 40/2015 (LRJSP)",
        ("regimen juridico del sector publico",),
        ("LRJSP",),
        ("boe-a-2015-10566", "40/2015", "regimen juridico del sector publico"),
    ),
    (
        "rdl_5_2015",
        "TREBEP (RDL 5/2015)",
        ("estatuto basico del empleado publico",),
        ("TREBEP", "EBEP"),
        ("boe-a-2015-11719", "5/2015", "estatuto basico del empleado publico", "trebep"),
    ),
    (
        "ley_9_2017",
        "Ley 9/2017 (LCSP)",
        ("contratos del sector publico",),
        ("LCSP",),
        ("boe-a-2017-12902", "9/2017", "contratos del sector publico"),
    ),
    (
        "ley_47_2003",
        "Ley 47/2003 (LGP)",
        ("ley general presupuestaria",),
        ("LGP",),
        ("boe-a-2003-21614", "47/2003", "ley general presupuestaria"),
    ),
    (
        "lo_3_2018",
        "LO 3/2018 (LOPDGDD)",
        ("proteccion de datos personales y garantia de los derechos digitales",),
        ("LOPDGDD", "LOPD"),
        ("boe-a-2018-16673", "3/2018", "proteccion de datos personales"),
    ),
    (
        "rgpd_2016_679",
        "Reglamento (UE) 2016/679 (RGPD)",
        ("reglamento general de proteccion de datos",),
        ("RGPD", "GDPR"),
        ("2016/679", "reglamento (ue) 2016/679", "proteccion de las personas fisicas"),
    ),
    (
        "ley_19_2013",
        "Ley 19/2013 (Transparencia)",
        ("ley de transparencia", "transparencia, acceso a la informacion publica"),
        ("LTAIBG",),
        ("boe-a-2013-12887", "19/2013", "transparencia"),
    ),
    (
        "rdl_8_2015",
        "Ley General de la Seguridad Social (LGSS)",
        ("ley general de la seguridad social",),
        ("LGSS",),
        ("8/2015", "seguridad social"),
    ),
    (
        "ley_29_1998",
        "Ley 29/1998 (LJCA)",
        ("jurisdiccion contencioso-administrativa", "jurisdiccion contencioso administrativa"),
        ("LJCA",),
        ("29/1998", "jurisdiccion contencioso"),
    ),
    (
        "lo_6_1985",
        "LO 6/1985 (LOPJ)",
        ("ley organica del poder judicial",),
        ("LOPJ",),
        ("6/1985", "poder judicial"),
    ),
    (
        "lo_2_1979",
        "LO 2/1979 (LOTC)",
        ("ley organica del tribunal constitucional",),
        ("LOTC",),
        ("2/1979", "tribunal constitucional"),
    ),
    (
        "ley_58_2003",
        "Ley 58/2003 (LGT)",
        ("ley general tributaria",),
        ("LGT",),
        ("58/2003", "general tributaria"),
    ),
    (
        "codigo_penal",
        "Código Penal",
        ("codigo penal",),
        ("CP",),
        ("boe-a-1995-25444", "10/1995", "codigo penal"),
    ),
    (
        "codigo_civil",
        "Código Civil",
        ("codigo civil",),
        (),
        ("boe-a-1889-4763", "codigo civil"),
    ),
    (
        "codigo_comercio",
        "Código de Comercio",
        ("codigo de comercio",),
        (),
        ("codigo de comercio",),
    ),
    (
        "lecrim",
        "Ley de Enjuiciamiento Criminal (LECrim)",
        ("enjuiciamiento criminal",),
        ("LECrim", "LECRIM"),
        ("enjuiciamiento criminal",),
    ),
    (
        "lec",
        "Ley de Enjuiciamiento Civil (LEC)",
        ("enjuiciamiento civil",),
        ("LEC",),
        ("1/2000", "enjuiciamiento civil"),
    ),
    (
        "estatuto_trabajadores",
        "Estatuto de los Trabajadores",
        ("estatuto de los trabajadores",),
        (),
        ("2/2015", "estatuto de los trabajadores"),
    ),
    (
        "ley_hipotecaria",
        "Ley Hipotecaria",
        ("ley hipotecaria",),
        (),
        ("ley hipotecaria",),
    ),
    (
        "ley_concursal",
        "Ley Concursal",
        ("ley concursal",),
        (),
        ("1/2020", "ley concursal"),
    ),
)

_NUMBERED_LAW_RE = re.compile(
    r"\b("
    r"ley\s+org[áa]nica|ley|real\s+decreto\s+legislativo|real\s+decreto(?:-ley|\s+ley)?|"
    r"rdl|rd|lo|reglamento\s*\(ue\)"
    r")\s+(\d{1,4}/\d{4})\b",
    re.IGNORECASE,
)

_ARTICLE_MENTION_RE = re.compile(
    r"\bart(?:[íi]culos?|\.)\s*(\d+)(?:\.\d+)*(\s*(?:bis|ter|quater|quinquies))?\b",
    re.IGNORECASE,
)

_PART_N_OF_M_RE = re.compile(r"\(parte\s+(\d+)/(\d+)\)", re.IGNORECASE)

# Clauses that introduce a normative cross-reference to another article of the same statute.
_CROSS_REF_RE = re.compile(
    r"(?:salvo|excepto|previst[oa]s?\s+en|conforme\s+a(?:l|\s+lo\s+dispuesto\s+en)|"
    r"establecid[oa]s?\s+en|dispuesto\s+en|supuesto\s+(?:previsto\s+)?en|"
    r"t[ée]rminos\s+(?:previstos\s+)?en|a\s+que\s+se\s+refiere\s+el|"
    r"se\s+regir[áa]\s+por\s+el|seg[úu]n\s+el)\s+"
    r"(?:el\s+|los\s+)?(?:apartado\s+(\d+)\s+del\s+)?art[íi]culos?\s+"
    r"(\d+)(?:\.(\d+))?(?:\s*(bis|ter|quater|quinquies))?",
    re.IGNORECASE,
)

# Specific legal procedures/figures that must never be hallucinated into `study_tip` when absent
# from both the cited chunks and the user's question.
_SENSITIVE_TIP_CONCEPTS: tuple[str, ...] = (
    "revision de oficio",
    "recurso de casacion",
    "recurso de reposicion",
    "recurso de alzada",
    "recurso extraordinario de revision",
    "declaracion de lesividad",
    "avocacion",
    "encomienda de gestion",
    "delegacion de firma",
    "suplencia",
    "responsabilidad patrimonial",
    "codigo penal",
    "codigo civil",
    "prevaricacion",
    "cohecho",
    "malversacion",
)


_ARTICLE_PREFIX_STRIP_RE = re.compile(
    r"\bart(?:[íi]culos?|\.)\s*\d+(?:\.\d+)*(?:\s*(?:bis|ter|quater|quinquies))?\s+"
    r"(?:de\s+|del\s+)?",
    re.IGNORECASE,
)

_EXPLICIT_ARTICLE_REQUEST_RE = re.compile(
    r"\bart(?:[íi]culos?|\.)\s*(\d+)(?:\.(\d+))?(?:\s*(bis|ter|quater|quinquies))?\b",
    re.IGNORECASE,
)


def extract_explicit_article_requests(
    query: str,
    *,
    max_articles: int = 3,
) -> list[tuple[str, str | None]]:
    """Extract explicit `(article_number, section_hint)` targets from a user query.

    Supports direct lookups such as '¿cuál es el artículo 5 de la Constitución?' -> `[('5', None)]`
    or 'art. 24.1 y art. 122.2 de la LPACAP' -> `[('24', '1'), ('122', '2')]`.
    """
    if not query or not query.strip():
        return []
    found: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    for m in _EXPLICIT_ARTICLE_REQUEST_RE.finditer(query):
        num = m.group(1).strip()
        sec = m.group(2)
        suffix = (m.group(3) or "").strip().lower()
        art_key = f"{num} {suffix}".strip() if suffix else num
        if art_key.lower() not in seen:
            seen.add(art_key.lower())
            found.append((art_key, sec))
            if len(found) >= max_articles:
                break
    return found


def extract_explicit_law_mentions(text: str) -> list[LawMention]:
    """Extract canonical explicit statute and legal-code references from Spanish text."""
    if not text or not text.strip():
        return []

    # Strip 'Artículo N de ' prefixes so article pointers are never mistaken for statute names
    cleaned_text = _ARTICLE_PREFIX_STRIP_RE.sub(" ", text)
    norm = _normalize_text(cleaned_text)
    found: dict[str, LawMention] = {}

    # 1) Canonical aliases & major codes
    for key, display_name, phrases, acronyms, match_tokens in _LAW_ALIAS_SPECS:
        matched = False
        for phrase in phrases:
            if re.search(rf"\b{re.escape(phrase)}\b", norm):
                matched = True
                break
        if not matched and acronyms:
            for acr in acronyms:
                pat = rf"(?<![A-Za-z0-9ÁÉÍÓÚÑáéíóúñ]){re.escape(acr)}(?![A-Za-z0-9ÁÉÍÓÚÑáéíóúñ])"
                if re.search(pat, cleaned_text):
                    matched = True
                    break
        if matched:
            found[key] = LawMention(
                key=key,
                display_name=display_name,
                match_tokens=match_tokens,
            )

    # 2) Explicit numbered statutes (e.g. "Ley 39/2015", "LO 10/1995", "RD 203/2021")
    for m in _NUMBERED_LAW_RE.finditer(cleaned_text):
        kind = re.sub(r"\s+", " ", m.group(1)).strip()
        number = m.group(2).strip()
        # Avoid duplicate entries when an alias already registered this exact statute number
        if any(number in existing.match_tokens for existing in found.values()):
            continue
        key = f"statute_{number.replace('/', '_')}"
        found[key] = LawMention(
            key=key,
            display_name=f"{kind} {number}",
            match_tokens=(number.lower(),),
        )

    return list(found.values())


def chunk_matches_law_mention(chunk: dict[str, Any], mention: LawMention) -> bool:
    """Return True iff a chunk's metadata (`law_code`, `law_title`, `citation_label`) matches."""
    meta = _normalize_text(
        " ".join(
            [
                str(chunk.get("law_code", "")),
                str(chunk.get("law_title", "")),
                str(chunk.get("citation_label", "")),
            ]
        )
    )
    return any(tok in meta for tok in mention.match_tokens)


def extract_legal_cross_references(
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    max_source_chunks: int = 4,
    max_refs: int = 2,
    include_present: bool = False,
) -> list[tuple[str, str, str | None]]:
    """Detect explicit intra-statute article cross-references inside top retrieved chunks.

    Returns up to `max_refs` unique `(law_code, article_number, section_hint)` tuples.
    When `include_present=False` (default), skips articles already present in `retrieved_chunks`.
    """
    present_keys: set[tuple[str, str]] = set()
    for ch in retrieved_chunks:
        law_code = str(ch.get("law_code", "")).strip().upper()
        art = str(ch.get("article_number", "") or "").strip().lower()
        if law_code and art:
            present_keys.add((law_code, art))

    refs: list[tuple[str, str, str | None]] = []
    seen_targets: set[tuple[str, str]] = set()

    for ch in list(retrieved_chunks)[:max_source_chunks]:
        if ch.get("source_type") == "syllabus_scope":
            continue
        law_code = str(ch.get("law_code", "")).strip().upper()
        own_art = str(ch.get("article_number", "") or "").strip().lower()
        content = str(ch.get("content", ""))
        if not law_code or not content:
            continue

        for match in _CROSS_REF_RE.finditer(content):
            # Ignore references explicitly pointing to another law right after the article number
            tail = content[match.end() : match.end() + 45].lower()
            if re.match(r"^\s*(?:de\s+la\s+constituci[óo]n|de\s+la\s+ley|del\s+c[óo]digo)", tail):
                continue

            sec_before = match.group(1)
            base_num = match.group(2)
            sec_after = match.group(3)
            suffix = (match.group(4) or "").strip().lower()
            target_art = f"{base_num} {suffix}".strip() if suffix else base_num
            section_hint = sec_after or sec_before

            key = (law_code, target_art.lower())
            if target_art.lower() == own_art or key in seen_targets:
                continue
            if not include_present and key in present_keys:
                continue

            seen_targets.add(key)
            refs.append((law_code, target_art, section_hint))
            if len(refs) >= max_refs:
                return refs

    return refs


def build_cross_reference_hints(
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    max_source_chunks: int = 4,
    max_hints: int = 3,
) -> list[str]:
    """Build explicit deterministic cross-reference pointers linking already-loaded chunks.

    Helps small local 7B models avoid lost-in-the-middle errors when one chunk contains an
    exception clause (e.g. 'salvo en el supuesto previsto en el artículo 24.1') pointing to
    another chunk already present in context.
    """
    by_law_art: dict[tuple[str, str], dict[str, Any]] = {}
    for ch in retrieved_chunks:
        law_code = str(ch.get("law_code", "")).strip().upper()
        art = str(ch.get("article_number", "") or "").strip().lower()
        if law_code and art and (law_code, art) not in by_law_art:
            by_law_art[(law_code, art)] = ch

    hints: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for ch in list(retrieved_chunks)[:max_source_chunks]:
        if ch.get("source_type") == "syllabus_scope":
            continue
        law_code = str(ch.get("law_code", "")).strip().upper()
        own_art = str(ch.get("article_number", "") or "").strip().lower()
        src_label = str(ch.get("citation_label", ""))
        src_cid = int(ch["chunk_id"])
        content = str(ch.get("content", ""))
        for match in _CROSS_REF_RE.finditer(content):
            tail = content[match.end() : match.end() + 45].lower()
            if re.match(r"^\s*(?:de\s+la\s+constituci[óo]n|de\s+la\s+ley|del\s+c[óo]digo)", tail):
                continue
            sec_before = match.group(1)
            base_num = match.group(2)
            sec_after = match.group(3)
            suffix = (match.group(4) or "").strip().lower()
            target_art = f"{base_num} {suffix}".strip() if suffix else base_num
            section_hint = sec_after or sec_before
            if target_art.lower() == own_art:
                continue
            target_chunk = by_law_art.get((law_code, target_art.lower()))
            if not target_chunk:
                continue
            sig = (law_code, own_art, target_art.lower())
            if sig in seen:
                continue
            seen.add(sig)
            snippet = re.sub(r"\s+", " ", match.group(0)).strip()
            sec_note = f" (apartado {section_hint})" if section_hint else ""
            hints.append(
                f"{src_label} [chunk_id={src_cid}] contiene la remisión «{snippet}» -> "
                f"consulta {target_chunk.get('citation_label', target_art)}{sec_note} "
                f"[chunk_id={int(target_chunk['chunk_id'])}]."
            )
            if len(hints) >= max_hints:
                return hints
    return hints


def extract_missing_part_one_articles(
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    max_source_chunks: int = 4,
    max_refs: int = 2,
) -> list[tuple[str, str, str]]:
    """Detect retrieved multi-part articles (`parte N/M`, N > 1) missing their `parte 1/M`.

    Ensures the opening definition (`art. X.1`) is always present alongside later paragraphs of
    oversized articles (e.g. `Ley 40/2015, art. 9 (parte 2/2)` -> inject `parte 1/2`).
    """
    has_part_one: set[tuple[str, str]] = set()
    for ch in retrieved_chunks:
        law_code = str(ch.get("law_code", "")).strip().upper()
        art = str(ch.get("article_number", "") or "").strip().lower()
        header = f"{ch.get('hierarchy_path', '')} {str(ch.get('content', ''))[:160]}"
        m = _PART_N_OF_M_RE.search(header)
        if law_code and art and (m is None or int(m.group(1)) == 1):
            has_part_one.add((law_code, art))

    missing: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ch in list(retrieved_chunks)[:max_source_chunks]:
        if ch.get("source_type") == "syllabus_scope":
            continue
        law_code = str(ch.get("law_code", "")).strip().upper()
        art = str(ch.get("article_number", "") or "").strip().lower()
        if not law_code or not art:
            continue
        header = f"{ch.get('hierarchy_path', '')} {str(ch.get('content', ''))[:160]}"
        m = _PART_N_OF_M_RE.search(header)
        if m and int(m.group(1)) > 1:
            key = (law_code, art)
            if key not in has_part_one and key not in seen:
                seen.add(key)
                missing.append((law_code, art, "1"))
                if len(missing) >= max_refs:
                    break
    return missing


_PRIMARY_LAW_LEAD_RE = re.compile(
    r"^\s*(?:seg[úu]n|de\s+acuerdo\s+con|conforme\s+a(?:l)?|en\s+virtud\s+de(?:l)?|en)\s+"
    r"(?:lo\s+dispuesto\s+en\s+)?(?:el|la)?\s*([^,?.:;]{2,90})",
    re.IGNORECASE,
)


def detect_primary_law_mention(query: str) -> LawMention | None:
    """Identify the primary statute targeted by a query (ignoring secondary comparison laws).

    Examples:
    - 'Según la LCSP, ... ¿igual que en la Ley 39/2015?' -> LawMention('ley_9_2017')
    - 'Según el TREBEP, ¿puede imponerse...?' -> LawMention('rdl_5_2015')
    - '¿Qué diferencia hay entre la Ley 39/2015 y la Ley 40/2015?' -> None (equal comparison)
    """
    mentions = extract_explicit_law_mentions(query)
    if not mentions:
        return None
    if len(mentions) == 1:
        return mentions[0]

    lead_match = _PRIMARY_LAW_LEAD_RE.match(query or "")
    if lead_match:
        lead_mentions = extract_explicit_law_mentions(lead_match.group(1))
        if len(lead_mentions) == 1:
            return lead_mentions[0]
    return None


def resolve_law_code_in_catalog(
    mention: LawMention,
    catalog: Sequence[dict[str, Any]],
) -> str | None:
    """Match a `LawMention` against the real active `legal_documents` catalog."""
    for entry in catalog:
        if chunk_matches_law_mention(entry, mention):
            code = str(entry.get("law_code", "")).strip()
            if code:
                return code
    return None


def grade_and_filter_chunks(
    query: str,
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    primary_law: LawMention | None = None,
) -> tuple[list[dict[str, Any]], list[LawMention]]:
    """Prioritize chunks belonging to explicitly named statutes when present in the retrieval set.

    Returns `(filtered_chunks, missing_explicit_laws)`. When `primary_law` is specified (e.g.
    'Según la LCSP... igual que en la Ley 39/2015'), filters strictly to `primary_law` when
    matched so secondary comparison statutes never crowd out the target law.
    """
    chunks = list(retrieved_chunks)
    if not query.strip() or not chunks:
        return chunks, []

    target_laws = [primary_law] if primary_law is not None else extract_explicit_law_mentions(query)
    if not target_laws:
        return chunks, []

    missing: list[LawMention] = []
    matching_ids: set[int] = set()
    for mention in target_laws:
        law_hits = [ch for ch in chunks if chunk_matches_law_mention(ch, mention)]
        if not law_hits:
            missing.append(mention)
        else:
            matching_ids.update(int(ch["chunk_id"]) for ch in law_hits)

    if missing:
        return chunks, missing

    matched = [ch for ch in chunks if int(ch["chunk_id"]) in matching_ids]
    return matched, []


def assess_evidence_quality(
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    query: str = "",
    active_catalog: Sequence[dict[str, Any]] | None = None,
    primary_law: LawMention | None = None,
    min_rrf_score: float = 0.015,
    min_vector_score: float = 0.45,
) -> tuple[bool, str]:
    """Gate whether retrieved chunks clear evidence thresholds and cover any explicitly named law.

    Deterministic two-stage gate:
    1. Out-of-corpus check against the REAL active `legal_documents` catalog (when supplied),
       distinguishing genuinely unindexed laws (e.g. `Código Penal`) from indexed laws whose
       retrieval simply lacked evidence.
    2. Threshold check calibrated on Ollama `bge-m3` scores (`rrf_score`, `lexical_score`,
       `vector_score`).
    """
    if query.strip() and active_catalog is not None:
        mentioned = extract_explicit_law_mentions(query)
        unindexed = [
            m for m in mentioned if resolve_law_code_in_catalog(m, active_catalog) is None
        ]
        if unindexed:
            names = ", ".join(m.display_name for m in unindexed)
            return (
                False,
                f"No dispongo de la norma solicitada ({names}) en mi base de conocimiento actual.",
            )

    if not retrieved_chunks:
        return False, "No se encontraron fragmentos en el temario cargado."

    normative_chunks = [ch for ch in retrieved_chunks if not _is_scope_chunk(ch)]
    if not normative_chunks:
        return (
            False,
            "Solo se recuperaron índices de alcance de temario (`alcance`) sin texto normativo "
            "vigente que permita responder con rigor jurídico.",
        )

    if query.strip():
        effective_primary = primary_law or detect_primary_law_mention(query)
        _, missing_in_topk = grade_and_filter_chunks(
            query,
            normative_chunks,
            primary_law=effective_primary,
        )
        if missing_in_topk:
            names = ", ".join(m.display_name for m in missing_in_topk)
            if active_catalog is not None:
                # We already confirmed every mentioned law IS in `active_catalog` above.
                return (
                    False,
                    f"La norma solicitada ({names}) sí está indexada, pero no se ha recuperado "
                    "evidencia suficiente en los fragmentos candidatos para responder con rigor.",
                )
            return (
                False,
                f"No dispongo de la norma solicitada ({names}) en mi base de conocimiento actual.",
            )

    top_rrf = max(float(c.get("rrf_score", 0.0)) for c in retrieved_chunks)
    top_vec = max(float(c.get("vector_score", 0.0)) for c in retrieved_chunks)
    top_lex = max(float(c.get("lexical_score", 0.0)) for c in retrieved_chunks)

    if top_rrf < min_rrf_score:
        return (
            False,
            f"Evidencia insuficiente: puntuación RRF máxima ({top_rrf:.4f}) "
            f"inferior al umbral ({min_rrf_score:.4f}).",
        )

    if top_lex <= 0.0 and top_vec < min_vector_score:
        return (
            False,
            f"Evidencia insuficiente: sin coincidencia léxica y similitud vectorial máxima "
            f"({top_vec:.3f}) inferior al umbral ({min_vector_score:.3f}).",
        )

    return (
        True,
        f"Evidencia suficiente ({len(retrieved_chunks)} fragmentos; "
        f"top_rrf={top_rrf:.4f}, top_vec={top_vec:.3f}, top_lex={top_lex:.3f}).",
    )


def _extract_article_numbers(text: str) -> list[str]:
    """Extract normalized article numbers (e.g. `'122'`, `'48'`, `'24'`) mentioned in text."""
    seen: set[str] = set()
    ordered: list[str] = []
    for m in _ARTICLE_MENTION_RE.finditer(text or ""):
        num = m.group(1).strip()
        suffix = (m.group(2) or "").strip().lower()
        key = f"{num} {suffix}".strip() if suffix else num
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def _article_supported_by_chunks(article_key: str, chunks: Sequence[dict[str, Any]]) -> bool:
    """Check whether `article_key` matches a normative cited chunk's `article_number` or text."""
    target = article_key.strip().lower()
    art_in_text_re = re.compile(
        rf"\bart(?:[íi]culos?|\.)\s*{re.escape(target)}(?:\.\d+)*\b",
        re.IGNORECASE,
    )
    for ch in chunks:
        if _is_scope_chunk(ch):
            continue
        ch_art = str(ch.get("article_number", "") or "").strip().lower()
        if ch_art == target:
            return True
        if art_in_text_re.search(str(ch.get("citation_label", ""))):
            return True
        if art_in_text_re.search(str(ch.get("content", ""))):
            return True
    return False


def verify_and_enrich_citations(
    cited_chunk_ids: Sequence[Any],
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    draft_answer: str = "",
) -> tuple[bool, list[VerifiedCitation], list[int], str]:
    """Validate post-generation chunk IDs AND cross-check answer law/article text against metadata.

    Returns `(is_valid, verified_citations, invalid_ids, reason)`.
    Fabricated chunk IDs, external laws not present in cited chunks, or unbacked article numbers
    ALWAYS fail validation so the graph retries once or abstains fail-closed.
    """
    by_id: dict[int, dict[str, Any]] = {int(c["chunk_id"]): c for c in retrieved_chunks}

    parsed_ids: list[int] = []
    invalid_ids: list[int] = []
    seen: set[int] = set()

    for raw_id in cited_chunk_ids:
        try:
            cid = int(raw_id)
        except (TypeError, ValueError):
            invalid_ids.append(-1)
            continue
        if cid in seen:
            continue
        seen.add(cid)
        if cid in by_id:
            parsed_ids.append(cid)
        else:
            invalid_ids.append(cid)

    if invalid_ids:
        return (
            False,
            [],
            invalid_ids,
            f"El modelo citó chunk_ids no presentes en el contexto recuperado: {invalid_ids}.",
        )

    if not parsed_ids:
        return (
            False,
            [],
            [],
            "La respuesta no incluyó ningún chunk_id verificable del temario recuperado.",
        )

    cited_chunks = [by_id[cid] for cid in parsed_ids]
    normative_cited = [ch for ch in cited_chunks if not _is_scope_chunk(ch)]
    if not normative_cited:
        return (
            False,
            [],
            [],
            "Los fragmentos de alcance/índice de temario (`alcance`) no pueden respaldar "
            "ni validar citas a artículos normativos.",
        )

    # Deterministic cross-check of laws & articles mentioned in the generated answer text
    if draft_answer.strip():
        answer_laws = extract_explicit_law_mentions(draft_answer)
        unmatched_laws = [
            law.display_name
            for law in answer_laws
            if not any(chunk_matches_law_mention(ch, law) for ch in normative_cited)
        ]
        if unmatched_laws:
            cited_labels = [str(ch.get("citation_label", "")) for ch in normative_cited]
            return (
                False,
                [],
                [],
                "La respuesta menciona normativa no respaldada por los fragmentos citados "
                f"({', '.join(unmatched_laws)} frente a {cited_labels}).",
            )

        answer_articles = _extract_article_numbers(draft_answer)
        unmatched_articles = [
            art for art in answer_articles if not _article_supported_by_chunks(art, normative_cited)
        ]
        if unmatched_articles:
            return (
                False,
                [],
                [],
                "La respuesta cita artículos no respaldados por los fragmentos citados: "
                f"{unmatched_articles}.",
            )

    verified: list[VerifiedCitation] = []
    for chunk in cited_chunks:
        cid = int(chunk["chunk_id"])
        content = str(chunk.get("content", "")).strip()
        excerpt = content[:360] + ("..." if len(content) > 360 else "")
        verified.append(
            VerifiedCitation(
                chunk_id=cid,
                law_code=str(chunk["law_code"]),
                law_title=str(chunk["law_title"]),
                citation_label=str(chunk["citation_label"]),
                hierarchy_path=str(chunk["hierarchy_path"]),
                page_start=int(chunk["page_start"]),
                page_end=int(chunk["page_end"]),
                source_type=chunk["source_type"],
                excerpt=excerpt,
                vector_score=float(chunk.get("vector_score", 0.0)),
                lexical_score=float(chunk.get("lexical_score", 0.0)),
                rrf_score=float(chunk.get("rrf_score", 0.0)),
            )
        )

    return (
        True,
        verified,
        [],
        f"{len(verified)} citas verificadas contra los fragmentos recuperados y sus metadatos.",
    )


def sanitize_study_tip(
    study_tip: str | None,
    cited_chunks: Sequence[dict[str, Any]],
    *,
    user_query: str = "",
) -> tuple[str | None, str | None]:
    """Deterministically strip `study_tip` if it introduces external laws, articles, or concepts.

    Returns `(clean_tip, rejection_reason)`. Prevents 7B models from leaking ungrounded legal
    figures (such as 'revisión de oficio' when only art. 125 is in context) into the study tip.
    """
    if not study_tip or not study_tip.strip():
        return None, None

    tip = study_tip.strip()

    # 1) Block external laws not in cited chunks
    for law in extract_explicit_law_mentions(tip):
        if not any(chunk_matches_law_mention(ch, law) for ch in cited_chunks):
            return None, f"study_tip descartado por citar norma externa ({law.display_name})."

    # 2) Block article numbers not backed by cited chunks
    for art in _extract_article_numbers(tip):
        if not _article_supported_by_chunks(art, cited_chunks):
            return None, f"study_tip descartado por citar artículo externo (art. {art})."

    # 3) Block sensitive legal procedures/concepts absent from both cited chunks and user query
    norm_tip = _normalize_text(tip)
    norm_context = _normalize_text(
        " ".join(
            [
                user_query,
                *[
                    f"{ch.get('citation_label', '')} {ch.get('hierarchy_path', '')} "
                    f"{ch.get('content', '')}"
                    for ch in cited_chunks
                ],
            ]
        )
    )
    for concept in _SENSITIVE_TIP_CONCEPTS:
        if concept in norm_tip and concept not in norm_context:
            return (
                None,
                f"study_tip descartado por introducir concepto externo no presente en el contexto "
                f"('{concept}').",
            )

    return tip, None


def build_abstention_message(
    *,
    user_query: str,
    reason: str,
    block: str | None = None,
    corpus_empty: bool = False,
) -> str:
    """Build a clear, transparent Spanish abstention reply for the AGE C1 student."""
    if corpus_empty:
        return (
            "No puedo responder todavía porque no hay normativa indexada en la base de estudio "
            "(o en el bloque seleccionado). Carga primero los PDFs oficiales del BOE en "
            "`data/boe_pdfs/` o mediante el gestor de temario y vuelve a preguntarme."
        )

    scope_hint = f" dentro del filtro de bloque `{block}`" if block else ""
    return (
        f"No dispongo de respaldo normativo suficiente en mi base de conocimiento actual"
        f"{scope_hint} para responder con rigor jurídico a tu pregunta "
        f"(«{user_query.strip()}»).\n\n"
        f"**Motivo:** {reason}\n\n"
        "Para evitar inventar artículos o plazos, me abstengo de responder. Comprueba si la ley "
        "correspondiente está ya ingesta en `data/boe_pdfs/` o prueba a quitar el filtro de bloque."
    )
