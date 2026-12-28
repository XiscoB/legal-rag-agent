"""Offline unit tests for deterministic evidence gating and citation verification."""

from __future__ import annotations

from legal_rag_agent.graph.grounding import (
    assess_evidence_quality,
    build_abstention_message,
    verify_and_enrich_citations,
)


def _sample_chunk(
    chunk_id: int = 42,
    *,
    rrf: float = 0.032,
    vec: float = 0.72,
    lex: float = 0.08,
) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "document_id": 1,
        "law_code": "BOE-A-2015-10565",
        "law_title": "Ley 39/2015, del Procedimiento Administrativo Común",
        "unit_type": "articulo",
        "article_number": "122",
        "citation_label": "Ley 39/2015, art. 122",
        "hierarchy_path": "TÍTULO V > CAPÍTULO II > Artículo 122",
        "source_type": "boe_official",
        "blocks": ["B3"],
        "page_start": 60,
        "page_end": 61,
        "content": "Artículo 122. Plazos. El plazo para interponer recurso de alzada es un mes.",
        "vector_score": vec,
        "lexical_score": lex,
        "rrf_score": rrf,
        "vigente": True,
    }


def test_evidence_gate_accepts_strong_match_and_rejects_empty_or_noise() -> None:
    ok, _ = assess_evidence_quality([_sample_chunk()], min_rrf_score=0.015, min_vector_score=0.45)
    assert ok is True

    empty_ok, empty_reason = assess_evidence_quality([])
    assert empty_ok is False
    assert "No se encontraron" in empty_reason

    # Simulates bge-m3 off-topic noise floor (vec=0.315, lex=0.0)
    noise_ok, noise_reason = assess_evidence_quality(
        [_sample_chunk(rrf=0.0164, vec=0.315, lex=0.0)],
        min_rrf_score=0.015,
        min_vector_score=0.45,
    )
    assert noise_ok is False
    assert "vectorial" in noise_reason

    # Positive lexical match passes even if vector score is modest
    lex_ok, _ = assess_evidence_quality(
        [_sample_chunk(rrf=0.0164, vec=0.30, lex=0.12)],
        min_rrf_score=0.015,
        min_vector_score=0.45,
    )
    assert lex_ok is True


def test_verify_citations_accepts_retrieved_ids_and_rejects_fabricated_or_empty() -> None:
    chunks = [_sample_chunk(42), _sample_chunk(43)]

    valid, verified, invalid, _ = verify_and_enrich_citations([42, 42], chunks)
    assert valid is True
    assert invalid == []
    assert len(verified) == 1
    assert verified[0].citation_label == "Ley 39/2015, art. 122"

    valid_bad, verified_bad, invalid_bad, _ = verify_and_enrich_citations([42, 999], chunks)
    assert valid_bad is False
    assert verified_bad == []
    assert invalid_bad == [999]

    valid_empty, _, _, _ = verify_and_enrich_citations([], chunks)
    assert valid_empty is False


def test_abstention_message_guides_student() -> None:
    msg_empty = build_abstention_message(user_query="test", reason="vacío", corpus_empty=True)
    assert "data/boe_pdfs/" in msg_empty

    msg_scoped = build_abstention_message(
        user_query="¿Cuál es la multa de tráfico?",
        reason="Evidencia insuficiente",
        block="B3",
    )
    assert "B3" in msg_scoped
    assert "abstengo" in msg_scoped.lower()
