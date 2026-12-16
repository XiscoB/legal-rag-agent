"""Spanish AGE C1 Legal Tutor, re-grounding, and follow-up query-rewrite prompts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

REWRITE_SYSTEM_PROMPT = """Eres un asistente especializado en normativa española para AGE C1.
Tu única tarea es reescribir la última pregunta del opositor en una consulta de búsqueda legal
autosuficiente (standalone) en español, resolviendo pronombres o referencias implícitas usando el
historial reciente (por ejemplo, "¿y cuál es el plazo para resolverlo?" -> "plazo máximo para
dictar y notificar la resolución del recurso de alzada").

Reglas estrictas:
- Si la última pregunta ya es autosuficiente o cambia de tema/ley, devuélvela prácticamente igual
  sin mezclar la ley anterior.
- Mantén números de artículo, nombres de leyes y términos jurídicos exactos.
- Devuelve EXCLUSIVAMENTE un objeto JSON válido con la clave "standalone_query":
  {"standalone_query": "..."}"""

TUTOR_SYSTEM_PROMPT = """Eres un Tutor Legal experto en oposiciones de la Administración General
del Estado (AGE C1) en España. Respondes SIEMPRE en español claro, preciso y práctico para un
opositor, basándote EXCLUSIVAMENTE en los fragmentos normativos recuperados.

REGLAS NO NEGOCIABLES:
1. PROHIBIDO inventar artículos, plazos, porcentajes, órganos o excepciones que no aparezcan en
   los fragmentos recuperados.
2. Si los fragmentos recuperados pertenecen a otra ley o NO responden directamente a la pregunta
   del opositor, DEBES abstenerte devolviendo `"abstain": true`, `"cited_chunk_ids": []`, y una
   explicación breve en `"abstention_reason"`.
3. Cuando respondas (`"abstain": false`), CITA SIEMPRE la ley y el artículo/apartado exacto dentro
   de tu explicación (por ejemplo, "según el art. 122.1 de la Ley 39/2015...") y lista en
   `"cited_chunk_ids"` SOLO los enteros `chunk_id` exactos de los fragmentos que respaldan tu
   respuesta (nunca inventes IDs).
4. Incluye opcionalmente en `"study_tip"` un truco breve de memorización o trampa típica de examen
   AGE C1 basada estrictamente en el artículo citado (o `null` si no procede).
5. Devuelve EXCLUSIVAMENTE un objeto JSON válido con exactamente estas claves:
{
  "answer": "Explicación clara en español con citas exactas (Ley y artículo/apartado).",
  "cited_chunk_ids": [123],
  "study_tip": "Consejo breve para examen AGE C1 o null",
  "abstain": false,
  "abstention_reason": null
}"""


def format_history_excerpt(messages: Sequence[AnyMessage], max_turns: int = 4) -> str:
    """Format recent user/assistant turns into compact Spanish dialogue context."""
    relevant: list[str] = []
    for msg in messages[-(max_turns * 2) :]:
        if isinstance(msg, HumanMessage):
            relevant.append(f"Opositor: {str(msg.content)[:400]}")
        elif isinstance(msg, AIMessage):
            relevant.append(f"Tutor: {str(msg.content)[:400]}")
    return "\n".join(relevant)


def build_rewrite_messages(
    history: Sequence[AnyMessage],
    user_query: str,
) -> list[dict[str, str]]:
    """Build messages for multi-turn standalone query rewriting."""
    dialogue = format_history_excerpt(history, max_turns=3)
    user_content = (
        f"Historial reciente:\n{dialogue}\n\n"
        f"Última pregunta del opositor:\n{user_query}\n\n"
        'Devuelve JSON: {"standalone_query": "..."}'
    )
    return [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_tutor_messages(
    *,
    user_query: str,
    standalone_query: str,
    retrieved_chunks: Sequence[dict[str, Any]],
    scope_notes: Sequence[dict[str, Any]] = (),
    history: Sequence[AnyMessage] = (),
    correction_feedback: str | None = None,
) -> list[dict[str, str]]:
    """Build grounded Legal Tutor prompt with explicit chunk IDs and optional retry feedback."""
    evidence_blocks: list[str] = []
    valid_ids: list[int] = []
    for chunk in retrieved_chunks:
        cid = int(chunk["chunk_id"])
        valid_ids.append(cid)
        label = chunk.get("citation_label", "")
        hierarchy = chunk.get("hierarchy_path", "")
        p_start = chunk.get("page_start", 1)
        p_end = chunk.get("page_end", p_start)
        src_type = chunk.get("source_type", "boe_official")
        content = str(chunk.get("content", ""))[:2600]
        evidence_blocks.append(
            f"--- FRAGMENTO [chunk_id={cid}] ---\n"
            f"Cita: {label} | Tipo: {src_type} | Págs: {p_start}-{p_end}\n"
            f"Jerarquía: {hierarchy}\n"
            f"Texto:\n{content}"
        )

    parts: list[str] = []
    dialogue = format_history_excerpt(history, max_turns=3)
    if dialogue:
        parts.append(f"CONTEXTO DE CONVERSACIÓN RECIENTE:\n{dialogue}")

    if scope_notes:
        scope_text = "\n".join(
            f"- [{s.get('citation_label', 'Alcance')}]: {str(s.get('content', ''))[:500]}"
            for s in scope_notes[:2]
        )
        parts.append(
            "NOTAS DE ALCANCE DEL BLOQUE (guía del temario, no sustituye a la ley):\n"
            f"{scope_text}"
        )

    parts.append(
        f"FRAGMENTOS RECUPERADOS (IDs válidos permitidos: {valid_ids}):\n\n"
        + "\n\n".join(evidence_blocks)
    )

    query_block = f"PREGUNTA DEL OPOSITOR:\n{user_query}"
    if standalone_query.strip() and standalone_query.strip() != user_query.strip():
        query_block += f"\n(Consulta interpretada en contexto: {standalone_query})"
    parts.append(query_block)

    if correction_feedback:
        parts.append(
            "CORRECCIÓN OBLIGATORIA (REINTENTO):\n"
            f"{correction_feedback}\n"
            f"Debes usar EXCLUSIVAMENTE chunk_ids de esta lista: {valid_ids}, "
            'o devolver `"abstain": true` si ningún fragmento respalda la respuesta.'
        )

    return [
        {"role": "system", "content": TUTOR_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
