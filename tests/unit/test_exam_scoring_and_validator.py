"""Offline unit tests for INAP AGE C1 weights, scoring, mastery, and question validator."""

from __future__ import annotations

from boe_study_agent.exam.scoring import (
    ALL_AGE_C1_BLOCKS,
    allocate_block_quotas,
    compute_article_mastery,
    compute_exam_score,
    compute_weighted_readiness,
    resolve_profile_weights,
)
from boe_study_agent.exam.validator import validate_generated_question


def test_inap_parte1_70_question_allocation_matches_official_split() -> None:
    weights = resolve_profile_weights("age_c1_parte1", ALL_AGE_C1_BLOCKS)
    quotas = allocate_block_quotas(70, weights)
    assert sum(quotas.values()) == 70
    assert quotas["B6"] == 30
    assert sum(quotas[b] for b in ("B1", "B2", "B3", "B4", "B5")) == 40


def test_inap_parte2_excludes_b1_and_b6_and_partial_corpus_renormalizes() -> None:
    weights_p2 = resolve_profile_weights("age_c1_parte2", ALL_AGE_C1_BLOCKS)
    assert "B1" not in weights_p2
    assert "B6" not in weights_p2
    quotas_p2 = allocate_block_quotas(20, weights_p2)
    assert quotas_p2 == {"B3": 7, "B4": 6, "B5": 5, "B2": 2}

    # Partial corpus (only B3 indexed so far) renormalizes cleanly to B3=1.0
    partial = resolve_profile_weights("age_c1_parte1", ["B3"])
    assert partial == {"B3": 1.0}
    assert allocate_block_quotas(5, partial) == {"B3": 5}


def test_official_age_c1_scoring_penalty_and_zero_floor() -> None:
    # 4 correct, 1 wrong (-1/3), 1 blank -> raw 3.6667 -> 6.11/10 -> 30.56/50 (passes >= 25)
    res = compute_exam_score(
        total_questions=6,
        correct_count=4,
        wrong_count=1,
        blank_count=1,
        penalty_per_wrong=1 / 3,
    )
    assert res.raw_score == 3.6667
    assert res.score_over_10 == 6.11
    assert res.score_over_50 == 30.56
    assert res.passed_cutoff_25 is True

    # Negative raw score floors at 0.0 on /10 and /50
    neg = compute_exam_score(
        total_questions=3,
        correct_count=0,
        wrong_count=3,
        blank_count=0,
        penalty_per_wrong=1 / 3,
    )
    assert neg.raw_score == -1.0
    assert neg.score_over_10 == 0.0
    assert neg.score_over_50 == 0.0
    assert neg.passed_cutoff_25 is False


def test_laplace_mastery_and_weighted_readiness() -> None:
    acc_0_1, m_0_1 = compute_article_mastery(correct_count=0, wrong_count=1, blank_count=0)
    acc_0_4, m_0_4 = compute_article_mastery(correct_count=0, wrong_count=4, blank_count=0)
    acc_4_4, m_4_4 = compute_article_mastery(correct_count=4, wrong_count=0, blank_count=0)
    assert acc_0_1 == 0.0 and acc_0_4 == 0.0 and acc_4_4 == 100.0
    assert m_0_4 < m_0_1 < m_4_4

    # B6 weighs 42.86% vs B2 7.14%, so strong B6 dominates weighted readiness
    weighted = compute_weighted_readiness({"B6": 100.0, "B2": 0.0})
    assert weighted > 80.0


def test_question_validator_accepts_valid_and_rejects_malformed() -> None:
    good = {
        "stem": "¿Cuál es el plazo de interposición del recurso de alzada contra acto expreso?",
        "options": {"A": "1 mes", "B": "2 meses", "C": "3 meses", "D": "15 días"},
        "correct_option": "A",
        "explanation": "Según el art. 122.1 de la Ley 39/2015, el plazo es de un mes.",
        "option_explanations": {
            "A": "Correcta conforme al art. 122.1 Ley 39/2015.",
            "B": "Incorrecta: 2 meses es plazo del recurso contencioso.",
            "C": "Incorrecta: 3 meses es el plazo para resolver la alzada.",
            "D": "Incorrecta: 15 días no es el plazo de alzada.",
        },
        "source_chunk_id": 122,
    }
    ok, draft, _ = validate_generated_question(good, expected_chunk_id=122)
    assert ok is True
    assert draft is not None and draft.correct_option == "A"

    # Rejects duplicate option text
    dup = {**good, "options": {"A": "1 mes", "B": "1 mes", "C": "3 meses", "D": "15 días"}}
    ok_dup, _, msg_dup = validate_generated_question(dup, expected_chunk_id=122)
    assert ok_dup is False and "duplicada" in msg_dup

    # Rejects mismatched source_chunk_id
    wrong_cid = {**good, "source_chunk_id": 999}
    ok_cid, _, msg_cid = validate_generated_question(wrong_cid, expected_chunk_id=122)
    assert ok_cid is False and "source_chunk_id" in msg_cid
