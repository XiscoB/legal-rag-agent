"""Official INAP AGE C1 block weighting profiles, exam scoring, and Laplace mastery metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from legal_rag_agent.schemas import ExamProfile

# Verified INAP AGE C1 Part 1 weights (40/70 Blocks I-V + 30/70 Block VI = 100%)
# Source: docs/age-c1-exam-blueprint.md
INAP_PARTE1_WEIGHTS: dict[str, float] = {
    "B1": 8.5 / 70.0,   # 12.14% (Organización del Estado)
    "B2": 5.0 / 70.0,   #  7.14% (Oficinas Públicas y Electrónica)
    "B3": 10.0 / 70.0,  # 14.29% (Derecho Administrativo y Contratos)
    "B4": 9.5 / 70.0,   # 13.57% (Gestión de Personal — TREBEP y SS)
    "B5": 7.0 / 70.0,   # 10.00% (Gestión Financiera — LGP, LGS, Dietas)
    "B6": 30.0 / 70.0,  # 42.86% (Informática Básica y Ofimática — 30/70 fijas)
}

# Verified INAP AGE C1 Part 2 Supuesto Práctico weights (Blocks II-V only; B1 & B6 excluded)
INAP_PARTE2_WEIGHTS: dict[str, float] = {
    "B2": 0.10,  # Oficinas Públicas, Registro, LOPDGDD
    "B3": 0.35,  # Procedimiento Administrativo (39/40) y Contratos (LCSP)
    "B4": 0.30,  # Gestión de Personal (TREBEP, RD 364/1995)
    "B5": 0.25,  # Gestión Financiera (LGP, Subvenciones, ACF)
}

ALL_AGE_C1_BLOCKS: tuple[str, ...] = ("B1", "B2", "B3", "B4", "B5", "B6")
PARTE2_ELIGIBLE_BLOCKS: tuple[str, ...] = ("B2", "B3", "B4", "B5")


@dataclass(frozen=True)
class ExamScoreResult:
    """Deterministic official INAP AGE C1 scoring breakdown."""

    total_questions: int
    answered_count: int
    correct_count: int
    wrong_count: int
    blank_count: int
    raw_score: float
    score_over_10: float
    score_over_50: float
    passed_cutoff_25: bool


def resolve_profile_weights(
    profile: ExamProfile,
    available_blocks: Sequence[str],
    *,
    custom_weights: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Return normalized block weights restricted to `available_blocks`.

    Automatically renormalizes over currently indexed blocks so partial corpora (e.g., only B3
    ingested so far) allocate questions cleanly without failing.
    """
    avail = [b.strip().upper() for b in available_blocks if b and b.strip()]
    if not avail:
        return {}

    if custom_weights:
        base = {k.strip().upper(): max(0.0, float(v)) for k, v in custom_weights.items()}
    elif profile == "age_c1_parte1":
        base = dict(INAP_PARTE1_WEIGHTS)
    elif profile == "age_c1_parte2":
        base = dict(INAP_PARTE2_WEIGHTS)
    else:
        base = {b: 1.0 for b in avail}

    filtered = {b: base.get(b, 0.0) for b in avail if base.get(b, 0.0) > 0.0}
    if not filtered:
        # For age_c1_parte2 if no B2-B5 block exists, caller must know there are no eligible blocks
        if profile == "age_c1_parte2":
            return {}
        filtered = {b: 1.0 for b in avail}

    total = sum(filtered.values())
    return {b: round(w / total, 4) for b, w in filtered.items()}


def allocate_block_quotas(
    num_questions: int,
    normalized_weights: Mapping[str, float],
) -> dict[str, int]:
    """Allocate `num_questions` across blocks using largest-remainder (Hamilton) apportionment."""
    if num_questions <= 0 or not normalized_weights:
        return {}

    total_w = sum(max(0.0, w) for w in normalized_weights.values())
    if total_w <= 0.0:
        return {}

    exact = {b: (w / total_w) * num_questions for b, w in normalized_weights.items() if w > 0.0}
    quotas = {b: math.floor(val) for b, val in exact.items()}
    remainder = num_questions - sum(quotas.values())

    ranked = sorted(
        exact.keys(),
        key=lambda b: (exact[b] - quotas[b], exact[b], b),
        reverse=True,
    )
    for b in ranked[:remainder]:
        quotas[b] += 1

    return {b: q for b, q in quotas.items() if q > 0}


def compute_exam_score(
    *,
    total_questions: int,
    correct_count: int,
    wrong_count: int,
    blank_count: int,
    penalty_per_wrong: float = 0.3333,
) -> ExamScoreResult:
    """Compute official INAP AGE C1 raw score, 0-10 score, and 0-50 cutoff score."""
    if total_questions <= 0:
        raise ValueError("total_questions must be positive.")
    raw = round(correct_count - (wrong_count * penalty_per_wrong), 4)
    ratio = max(0.0, raw / total_questions)
    score_10 = round(ratio * 10.0, 2)
    score_50 = round(ratio * 50.0, 2)
    return ExamScoreResult(
        total_questions=total_questions,
        answered_count=correct_count + wrong_count + blank_count,
        correct_count=correct_count,
        wrong_count=wrong_count,
        blank_count=blank_count,
        raw_score=raw,
        score_over_10=score_10,
        score_over_50=score_50,
        passed_cutoff_25=(score_50 >= 25.0),
    )


def compute_article_mastery(
    *,
    correct_count: int,
    wrong_count: int,
    blank_count: int,
) -> tuple[float, float]:
    """Return `(accuracy_pct, laplace_mastery_score)` in `[0.0, 100.0]`.

    Laplace smoothing `(correct + 0.5) / (attempts + 1.0)` naturally ranks repeatedly missed
    articles (e.g. 0/4 -> 10.0) weaker than single-miss articles (0/1 -> 25.0).
    """
    attempts = correct_count + wrong_count + blank_count
    if attempts <= 0:
        return 0.0, 50.0
    accuracy = round((correct_count / attempts) * 100.0, 1)
    mastery = round(((correct_count + 0.5) / (attempts + 1.0)) * 100.0, 1)
    return accuracy, mastery


def compute_weighted_readiness(block_accuracies: Mapping[str, float]) -> float:
    """Compute AGE C1 readiness score weighted by official INAP Part 1 block weights."""
    weighted_sum = 0.0
    weight_total = 0.0
    for block_code, accuracy in block_accuracies.items():
        w = INAP_PARTE1_WEIGHTS.get(block_code.strip().upper(), 0.0)
        if w > 0.0:
            weighted_sum += accuracy * w
            weight_total += w
    if weight_total <= 0.0:
        if not block_accuracies:
            return 0.0
        return round(sum(block_accuracies.values()) / len(block_accuracies), 1)
    return round(weighted_sum / weight_total, 1)
