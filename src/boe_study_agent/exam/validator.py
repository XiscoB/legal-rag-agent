"""Deterministic post-generation validator for grounded 4-option AGE C1 exam questions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from boe_study_agent.schemas import OptionLetter

VALID_OPTIONS: tuple[OptionLetter, ...] = ("A", "B", "C", "D")


@dataclass(frozen=True)
class ValidatedExamDraft:
    """Clean, verified 4-option exam question ready for persistence."""

    stem: str
    options: dict[str, str]
    correct_option: OptionLetter
    explanation: str
    option_explanations: dict[str, str]
    source_chunk_id: int


def validate_generated_question(
    raw_payload: dict[str, Any],
    *,
    expected_chunk_id: int,
) -> tuple[bool, ValidatedExamDraft | None, str]:
    """Validate structure, distinctness, per-option rationale, and exact `source_chunk_id`."""
    if not isinstance(raw_payload, dict):
        return False, None, "La salida del modelo no es un objeto JSON válido."

    stem = str(raw_payload.get("stem") or "").strip()
    if len(stem) < 15:
        return False, None, "El enunciado de la pregunta (`stem`) está vacío o es demasiado corto."

    raw_options = raw_payload.get("options")
    if not isinstance(raw_options, dict):
        return False, None, "Falta el objeto `options` con claves A, B, C, D."

    options: dict[str, str] = {}
    normalized_texts: set[str] = set()
    for letter in VALID_OPTIONS:
        val = str(raw_options.get(letter) or raw_options.get(letter.lower()) or "").strip()
        if len(val) < 2:
            return False, None, f"La opción '{letter}' está vacía."
        norm = " ".join(val.lower().split())
        if norm in normalized_texts:
            return False, None, f"La opción '{letter}' está duplicada respecto a otra alternativa."
        normalized_texts.add(norm)
        options[letter] = val

    raw_correct = str(raw_payload.get("correct_option") or "").strip().upper()
    if raw_correct not in VALID_OPTIONS:
        return (
            False,
            None,
            f"`correct_option` inválido ('{raw_correct}'); debe ser A, B, C o D.",
        )
    correct_option: OptionLetter = raw_correct  # type: ignore[assignment]

    explanation = str(raw_payload.get("explanation") or "").strip()
    if len(explanation) < 15:
        return False, None, "Falta la explicación jurídica general (`explanation`) con cita."

    raw_opt_exp = raw_payload.get("option_explanations")
    if not isinstance(raw_opt_exp, dict):
        return (
            False,
            None,
            "Falta `option_explanations` explicando por qué cada opción A-D es válida o no.",
        )

    option_explanations: dict[str, str] = {}
    for letter in VALID_OPTIONS:
        exp_val = str(raw_opt_exp.get(letter) or raw_opt_exp.get(letter.lower()) or "").strip()
        if len(exp_val) < 6:
            return (
                False,
                None,
                f"Falta explicación para la opción '{letter}' en `option_explanations`.",
            )
        option_explanations[letter] = exp_val

    raw_cid = raw_payload.get("source_chunk_id")
    if raw_cid is not None:
        try:
            parsed_cid = int(raw_cid)
        except (TypeError, ValueError):
            return False, None, f"`source_chunk_id` no numérico: {raw_cid!r}."
        if parsed_cid != expected_chunk_id:
            return (
                False,
                None,
                f"`source_chunk_id` ({parsed_cid}) != fuente ({expected_chunk_id}).",
            )

    return (
        True,
        ValidatedExamDraft(
            stem=stem,
            options=options,
            correct_option=correct_option,
            explanation=explanation,
            option_explanations=option_explanations,
            source_chunk_id=expected_chunk_id,
        ),
        "Pregunta verificada (4 opciones distintas, explicación por opción y cita exacta).",
    )
