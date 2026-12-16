"""Deterministic evidence-sufficiency gating and post-generation citation verification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from boe_study_agent.schemas import VerifiedCitation


def assess_evidence_quality(
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    min_rrf_score: float = 0.015,
    min_vector_score: float = 0.45,
) -> tuple[bool, str]:
    """Gate whether retrieved chunks clear minimum evidence thresholds before calling the LLM.

    Two-signal check calibrated on real Ollama `bge-m3` scores:
    - Requires non-empty retrieval and top `rrf_score >= min_rrf_score`.
    - Requires at least one chunk with positive Spanish lexical match (`lexical_score > 0`) OR
      semantic similarity clearing `min_vector_score` (filtering pure cosine noise floors).
    """
    if not retrieved_chunks:
        return False, "No se encontraron fragmentos en el temario cargado."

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


def verify_and_enrich_citations(
    cited_chunk_ids: Sequence[Any],
    retrieved_chunks: Sequence[dict[str, Any]],
) -> tuple[bool, list[VerifiedCitation], list[int], str]:
    """Validate post-generation chunk IDs against the exact retrieved set for the current turn.

    Returns `(is_valid, verified_citations, invalid_ids, reason)`.
    Fabricated or unretrieved chunk IDs ALWAYS fail validation so the graph can retry once or
    abstain fail-closed.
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

    verified: list[VerifiedCitation] = []
    for cid in parsed_ids:
        chunk = by_id[cid]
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
        f"{len(verified)} citas verificadas contra los fragmentos recuperados.",
    )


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
        f"No encuentro respaldo suficiente en la normativa actualmente cargada{scope_hint} "
        f"para responder con rigor jurídico a tu pregunta («{user_query.strip()}»).\n\n"
        f"**Motivo:** {reason}\n\n"
        "Para evitar inventar artículos o plazos, me abstengo de responder. Comprueba si la ley "
        "correspondiente está ya ingesta en `data/boe_pdfs/` o prueba a quitar el filtro de bloque."
    )
