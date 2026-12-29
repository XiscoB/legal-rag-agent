"""Offline unit tests for deterministic evidence gating and citation verification."""

from __future__ import annotations

from legal_rag_agent.graph.grounding import (
    assess_evidence_quality,
    build_abstention_message,
    detect_primary_law_mention,
    extract_explicit_law_mentions,
    extract_legal_cross_references,
    extract_missing_part_one_articles,
    resolve_law_code_in_catalog,
    sanitize_study_tip,
    verify_and_enrich_citations,
)
from legal_rag_agent.retrieval.hybrid import HybridRetriever
from legal_rag_agent.retrieval.rrf import extract_query_phrases, rerank_legal_candidates
from legal_rag_agent.schemas import RetrievalResult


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


def test_explicit_law_aliases_and_out_of_corpus_code_detection() -> None:
    # Aliases (LPACAP, LRJSP, TREBEP, CE) must match their statutory metadata cleanly
    lpacap_mentions = extract_explicit_law_mentions("Según la LPACAP, ¿qué plazo aplica?")
    assert [m.key for m in lpacap_mentions] == ["ley_39_2015"]
    ok_alias, _ = assess_evidence_quality(
        [_sample_chunk()],
        query="Según la LPACAP, ¿cuál es el plazo del recurso de alzada?",
    )
    assert ok_alias is True

    # Explicit out-of-corpus norm (Código Penal) must abstain BEFORE calling the LLM
    lo_chunk = _sample_chunk(chunk_id=99, rrf=0.0284, vec=0.61, lex=0.1)
    lo_chunk["law_code"] = "BOE-A-2004-21760"
    lo_chunk["law_title"] = "Ley Orgánica 1/2004, de Medidas de Protección Integral"
    lo_chunk["article_number"] = "40"
    lo_chunk["citation_label"] = "LO 1/2004, art. 40"

    ok_cp, reason_cp = assess_evidence_quality(
        [lo_chunk],
        query="¿Cuál es la pena de prisión por prevaricación administrativa según el Código Penal?",
    )
    assert ok_cp is False
    assert "Código Penal" in reason_cp


def test_verify_citations_rejects_mismatched_law_or_article_in_answer() -> None:
    lo_chunk = _sample_chunk(chunk_id=99, rrf=0.0284, vec=0.61, lex=0.1)
    lo_chunk["law_code"] = "BOE-A-2004-21760"
    lo_chunk["law_title"] = "Ley Orgánica 1/2004, de Medidas de Protección Integral"
    lo_chunk["article_number"] = "40"
    lo_chunk["citation_label"] = "LO 1/2004, art. 40"

    # Answer hallucinates Código Penal / art. 408 while citing chunk_id=99 (LO 1/2004, art. 40)
    valid, verified, _, reason = verify_and_enrich_citations(
        [99],
        [lo_chunk],
        draft_answer="Según el artículo 408 del Código Penal, la pena de prisión es...",
    )
    assert valid is False
    assert verified == []
    assert "Código Penal" in reason

    # Answer hallucinates article 408 without naming a law
    valid_art, _, _, reason_art = verify_and_enrich_citations(
        [99],
        [lo_chunk],
        draft_answer="Según el artículo 408, la sanción aplicable es inhabilitación.",
    )
    assert valid_art is False
    assert "408" in reason_art


def test_cross_reference_extractor_detects_art122_remission_to_art24_1() -> None:
    art122 = _sample_chunk(chunk_id=384)
    art122["content"] = (
        "Artículo 122. Plazos. 2. El plazo máximo para dictar y notificar la resolución será de "
        "tres meses. Transcurrido este plazo sin que recaiga resolución, se podrá entender "
        "desestimado el recurso, salvo en el supuesto previsto en el artículo 24.1, tercer párrafo."
    )
    refs = extract_legal_cross_references([art122], max_source_chunks=4, max_refs=2)
    assert refs == [("BOE-A-2015-10565", "24", "1")]


def test_sanitize_study_tip_strips_external_concept_like_revision_de_oficio() -> None:
    art125 = _sample_chunk(chunk_id=387)
    art125["article_number"] = "125"
    art125["citation_label"] = "Ley 39/2015, art. 125"
    art125["content"] = (
        "Artículo 125. Objeto y plazos. 1. Contra los actos firmes en vía administrativa podrá "
        "interponerse el recurso extraordinario de revisión ante el órgano administrativo."
    )

    clean_bad, reason_bad = sanitize_study_tip(
        "No confundir el recurso extraordinario de revisión con la revisión de oficio.",
        [art125],
        user_query="¿Cuándo cabe el recurso extraordinario de casación administrativa?",
    )
    assert clean_bad is None
    assert reason_bad is not None and "revision de oficio" in reason_bad

    clean_ok, reason_ok = sanitize_study_tip(
        "Solo procede contra actos firmes en vía administrativa según el art. 125.",
        [art125],
        user_query="¿Cuándo cabe el recurso extraordinario de casación administrativa?",
    )
    assert clean_ok is not None
    assert reason_ok is None


def test_missing_part_one_detector_flags_part_2_of_2_article() -> None:
    art9_p2 = _sample_chunk(chunk_id=464)
    art9_p2["law_code"] = "BOE-A-2015-10566"
    art9_p2["article_number"] = "9"
    art9_p2["citation_label"] = "Ley 40/2015, art. 9"
    art9_p2["hierarchy_path"] = "TÍTULO PRELIMINAR > Artículo 9 (parte 2/2)"
    art9_p2["content"] = "[Ley 40/2015 | Artículo 9 (parte 2/2)] 4. Las resoluciones..."

    missing = extract_missing_part_one_articles([art9_p2])
    assert missing == [("BOE-A-2015-10566", "9", "1")]

    art9_p1 = dict(art9_p2)
    art9_p1["chunk_id"] = 463
    art9_p1["hierarchy_path"] = "TÍTULO PRELIMINAR > Artículo 9 (parte 1/2)"
    art9_p1["content"] = "[Ley 40/2015 | Artículo 9 (parte 1/2)] 1. Los órganos..."
    assert extract_missing_part_one_articles([art9_p2, art9_p1]) == []


def test_alcance_chunks_excluded_in_tutor_filter_and_rejected_by_verifier() -> None:
    # 1) HybridRetriever._build_filters excludes `alcance` / `syllabus_scope` for Tutor searches
    clauses, _ = HybridRetriever._build_filters(
        block="B4",
        law_code=None,
        source_type=None,
        include_historical=False,
        exclude_alcance=True,
    )
    assert "c.unit_type <> 'alcance'" in clauses
    assert "d.source_type <> 'syllabus_scope'" in clauses

    # Explicit syllabus_scope queries (for scope hints / corpus tools) remain unaffected
    scope_clauses, _ = HybridRetriever._build_filters(
        block="B4",
        law_code=None,
        source_type="syllabus_scope",
        include_historical=False,
        exclude_alcance=True,
    )
    assert "c.unit_type <> 'alcance'" not in scope_clauses

    # 2) An `alcance` chunk cannot pass evidence gating or validate an article citation
    alcance_chunk = _sample_chunk(chunk_id=880, rrf=0.0300, vec=0.71, lex=0.8)
    alcance_chunk["law_code"] = "SCOPE-8-B4-FUNCIONARIOS"
    alcance_chunk["law_title"] = "Alcance 8. B4 - Funcionarios (TREBEP+)"
    alcance_chunk["unit_type"] = "alcance"
    alcance_chunk["source_type"] = "syllabus_scope"
    alcance_chunk["article_number"] = None
    alcance_chunk["citation_label"] = "Alcance 8. B4 - Funcionarios (TREBEP+)"
    alcance_chunk["content"] = (
        "TREBEP (RDL 5/2015): régimen disciplinario, art. 95 faltas y art. 96 sanciones."
    )

    ok_ev, reason_ev = assess_evidence_quality(
        [alcance_chunk],
        query="Según el TREBEP, ¿puede imponerse separación del servicio por falta grave?",
    )
    assert ok_ev is False
    assert "alcance" in reason_ev.lower()

    valid, verified, _, reason_cit = verify_and_enrich_citations(
        [880],
        [alcance_chunk],
        draft_answer="Sí, según el art. 95.2 del TREBEP puede imponerse separación del servicio.",
    )
    assert valid is False
    assert verified == []
    assert "alcance" in reason_cit.lower()


def test_real_catalog_prevents_false_out_of_corpus_and_detects_primary_law() -> None:
    catalog = [
        {
            "law_code": "BOE-A-2017-12902",
            "law_title": "Ley 9/2017, de 8 de noviembre, de Contratos del Sector Público",
            "source_type": "boe_official",
        },
        {
            "law_code": "BOE-A-2015-10565",
            "law_title": "Ley 39/2015, del Procedimiento Administrativo Común",
            "source_type": "boe_official",
        },
    ]

    q_compare = (
        "Según la LCSP, cuando un plazo se señala por días sin especificar si son hábiles "
        "o naturales, ¿se entienden como días hábiles igual que en la Ley 39/2015?"
    )
    primary = detect_primary_law_mention(q_compare)
    assert primary is not None
    assert primary.key == "ley_9_2017"
    assert resolve_law_code_in_catalog(primary, catalog) == "BOE-A-2017-12902"

    # Even if only Ley 39/2015 chunks landed in top-K, catalog check must NOT falsely claim
    # LCSP is unindexed ("No dispongo de la norma solicitada") — it must distinguish indexed vs
    # insufficient evidence.
    ley39_chunk = _sample_chunk(chunk_id=300, rrf=0.025, vec=0.62, lex=0.4)
    ok_missing_topk, reason_missing = assess_evidence_quality(
        [ley39_chunk],
        query=q_compare,
        active_catalog=catalog,
        primary_law=primary,
    )
    assert ok_missing_topk is False
    assert "sí está indexada" in reason_missing.lower()
    assert "no dispongo de la norma" not in reason_missing.lower()

    # When LCSP chunk (DA 12ª) IS retrieved (via SQL pre-filter), secondary Ley 39/2015 absence
    # in top-K must NOT trigger false abstention.
    da12 = _sample_chunk(chunk_id=4721, rrf=0.0289, vec=0.673, lex=0.853)
    da12["law_code"] = "BOE-A-2017-12902"
    da12["law_title"] = "Ley 9/2017, de 8 de noviembre, de Contratos del Sector Público"
    da12["unit_type"] = "disposicion"
    da12["article_number"] = "DA duodécima"
    da12["citation_label"] = "Ley 9/2017, Disposición adicional duodécima"
    ok_da12, _ = assess_evidence_quality(
        [da12],
        query=q_compare,
        active_catalog=catalog,
        primary_law=primary,
    )
    assert ok_da12 is True

    # Truly unindexed code (Código Penal) still triggers immediate out-of-corpus abstention
    ok_cp, reason_cp = assess_evidence_quality(
        [da12],
        query="¿Cuál es la pena por prevaricación según el Código Penal?",
        active_catalog=catalog,
    )
    assert ok_cp is False
    assert "código penal" in reason_cp.lower()
    assert "no dispongo" in reason_cp.lower()


def test_phrase_extraction_and_reranker_promotes_contrato_menor_and_caps_article_duplicates() -> (
    None
):
    q = (
        "Según la LCSP, ¿cuál es el valor estimado máximo para que un contrato de suministros "
        "o servicios sea considerado contrato menor, y puede ser objeto de prórroga?"
    )
    phrases = extract_query_phrases(q)
    assert "contrato menor" in phrases

    def _hit(cid: int, art: str, vec: float, rrf: float, content: str) -> RetrievalResult:
        return RetrievalResult(
            chunk_id=cid,
            document_id=10,
            law_code="BOE-A-2017-12902",
            law_title="Ley 9/2017, de Contratos del Sector Público",
            unit_type="articulo",
            article_number=art,
            citation_label=f"Ley 9/2017, art. {art}",
            hierarchy_path=f"Artículo {art}",
            source_type="boe_official",
            blocks=["B3"],
            page_start=1,
            page_end=1,
            content=content,
            vector_score=vec,
            lexical_score=1.6,
            rrf_score=rrf,
            vigente=True,
        )

    candidates = [
        _hit(1, "101", 0.56, 0.032, "Artículo 101. Valor estimado de los contratos parte 1."),
        _hit(2, "101", 0.55, 0.031, "Artículo 101. Valor estimado de los contratos parte 2."),
        _hit(3, "101", 0.54, 0.030, "Artículo 101. Valor estimado de los contratos parte 3."),
        _hit(
            4,
            "118",
            0.59,
            0.028,
            "Artículo 118. Expediente en contratos menores. Valor estimado inferior a 15.000 euros "
            "para suministro o servicios.",
        ),
    ]
    ranked = rerank_legal_candidates(q, candidates, top_k=3, max_per_article=2)
    assert ranked[0].article_number == "118"
    assert sum(1 for r in ranked if r.article_number == "101") == 2
