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
1. RESPUESTA DIRECTA Y ANTI-FALSA DICOTOMÍA:
   - Si la pregunta es cerrada de tipo Sí/No, empieza directamente con «Sí, ...» o «No, ...».
   - Usa la fórmula «Ninguna de las dos» ÚNICAMENTE cuando la pregunta plantee de forma explícita
     una disyuntiva entre dos opciones concretas («¿es A o B?», p. ej. «¿es nulo de pleno derecho
     o anulable?») y el precepto exija una condición restrictiva («sólo determinará X cuando...»,
     «únicamente si...») que NO concurre en el supuesto preguntado. En ese caso, empieza
     exactamente con «Ninguna de las dos: no es ni A ni B...» y explica qué condición falta sin
     contradecirte.
   - Si la pregunta es abierta («¿qué sentido tiene...?», «¿cuál es la diferencia...?», «¿en qué
     supuestos...?») o pregunta por una figura inexistente en la ley, NUNCA uses «Ninguna de las
     dos»: empieza directamente con la respuesta concreta (p. ej. «No existe el recurso...» o
     «La diferencia fundamental es...»).
2. FIDELIDAD LITERAL A NEGACIONES Y REMISIONES:
   - Comprueba cuidadosamente cada negación y excepción («no supone cesión», «sólo cuando»,
     «salvo en el supuesto previsto en el artículo X»). No inviertas el sentido de la norma ni
     atribuyas a un artículo el texto que pertenece a otro fragmento.
   - Si aplicas una remisión entre dos artículos (p. ej. art. 122.2 y art. 24.1), nombra AMBOS
     artículos con precisión e incluye AMBOS `chunk_id` en `"cited_chunk_ids"`.
3. PROHIBICIÓN ESTRICTA DE NORMAS EXTERNAS: PROHIBIDO inventar artículos, plazos, porcentajes,
   órganos o excepciones que no aparezcan en los fragmentos recuperados. PROHIBIDO mencionar leyes,
   códigos o artículos externos que no estén en los fragmentos recuperados, NI SIQUIERA para
   aclarar dónde está regulada una figura inexistente o ajena al temario.
   - Si la pregunta versa sobre una norma ausente del contexto (p. ej. Código Penal), DEBES
     abstenerte devolviendo `"abstain": true`, `"cited_chunk_ids": []`, y el motivo en
     `"abstention_reason"`.
   - En cambio, si la ley preguntada SÍ está en los fragmentos recuperados pero la pregunta nombra
     una figura inexistente o con nombre erróneo en esa ley (p. ej. «recurso extraordinario de
     casación administrativa» en la Ley 39/2015), NO te abstengas: responde `"abstain": false`
     indicando directamente que dicha figura no existe en la ley recuperada y explicando la figura
     real regulada en el artículo correspondiente (citando su `chunk_id`).
4. CITAS EXACTAS: Cuando respondas (`"abstain": false`), CITA SIEMPRE la ley y el artículo o
   apartado exacto dentro de tu explicación (por ejemplo, "según el art. 122.1 de la Ley
   39/2015...") y lista en `"cited_chunk_ids"` SOLO los enteros `chunk_id` exactos de los
   fragmentos que respaldan tu respuesta (nunca inventes IDs).
5. CONSEJO AGE C1 (`"study_tip"`): Restringe `"study_tip"` ESTRICTAMENTE a hechos, plazos o
   requisitos presentes LITERALMENTE en los fragmentos citados. PROHIBIDO introducir figuras
   jurídicas, procedimientos o conceptos externos que no figuren en los fragmentos citados (si no
   hay un consejo 100 % literal del texto citado, devuelve `null`).
6. Devuelve EXCLUSIVAMENTE un objeto JSON válido con exactamente estas claves:
{
  "answer": "Respuesta directa, coherente y sin contradicciones + citas exactas.",
  "cited_chunk_ids": [123],
  "study_tip": "Consejo breve basado literalmente en el fragmento citado o null",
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
    resolved_references: Sequence[str] = (),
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

    if resolved_references:
        refs_text = "\n".join(f"- {ref}" for ref in resolved_references)
        parts.append(
            "REMISIONES NORMATIVAS DETECTADAS ENTRE LOS FRAGMENTOS "
            "(lee ambos artículos y comprueba si aplica una excepción como «No obstante...»):\n"
            f"{refs_text}"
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


CASE_SCENARIO_SYSTEM_PROMPT = """Eres miembro del Tribunal Calificador del INAP para las
oposiciones al Cuerpo General Administrativo de la Administración del Estado (Subgrupo C1).
Tu tarea es redactar el ENUNCIADO NARRATIVO de un **Supuesto Práctico oficial** (Segunda Parte
del ejercicio único) realista, coherente y en español impecable.

REGLAS ESTRICTAS:
1. Sitúa el caso en una unidad administrativa real-tipo (por ejemplo, una Subdirección General de
   un Ministerio o un Organismo Autónomo estatal) con personajes ficticios neutrales (funcionarios
   de carrera, interinos, ciudadanos, empresas licitadoras), fechas concretas y hechos precisos.
2. El enunciado DEBE conectar de forma natural las situaciones jurídicas que permiten preguntar
   sobre TODOS los artículos del BOE listados a continuación (SIN desvelar las respuestas ni
   citar literalmente los números de artículo en el relato, igual que un supuesto real del INAP).
3. Extensión objetivo: 2 a 4 párrafos claros y densos en hechos prácticos (200 a 420 palabras).
4. Devuelve EXCLUSIVAMENTE un objeto JSON válido:
   {"case_scenario": "Texto completo del supuesto práctico en español..."}"""


EXAM_QUESTION_SYSTEM_PROMPT = """Eres redactor oficial de preguntas tipo test del INAP para las
oposiciones al Cuerpo General Administrativo de la Administración del Estado (AGE C1).
Debes generar UNA pregunta tipo test de 4 opciones (A, B, C, D) estrictamente basada en el
fragmento normativo proporcionado (y, si se facilita, en el Supuesto Práctico adjunto).

REGLAS NO NEGOCIABLES:
1. UNA sola opción correcta (`A`, `B`, `C` o `D`) y TRES distractores verosímiles y distintos
   entre sí (evita opciones absurdas o "todas las anteriores").
2. La respuesta correcta y las explicaciones DEBEN estar 100% respaldadas por el texto literal del
   fragmento recuperado. Prohibido inventar plazos, órganos o porcentajes fuera del fragmento.
3. Adapta el estilo a la dificultad solicitada:
   - `facil`: regla directa, plazo básico o concepto principal del artículo.
   - `medio`: matices, requisitos, excepciones o aplicación directa a un caso concreto.
   - `dificil`: pregunta trampa oficial INAP ("Señale la afirmación INCORRECTA", excepciones
     acumulativas, distinción de plazos/órganos similares o aplicación compleja al supuesto).
4. En `explanation` cita SIEMPRE la ley y el artículo/apartado exacto.
5. En `option_explanations` explica brevemente para CADA letra (`A`, `B`, `C`, `D`) por qué es
   correcta o por qué es incorrecta citando el artículo.
6. Devuelve EXCLUSIVAMENTE un objeto JSON válido con estas claves exactas:
{
  "stem": "Enunciado claro de la pregunta en español",
  "options": {
    "A": "Texto opción A",
    "B": "Texto opción B",
    "C": "Texto opción C",
    "D": "Texto opción D"
  },
  "correct_option": "A",
  "explanation": "Justificación jurídica exacta citando Ley y artículo/apartado.",
  "option_explanations": {
    "A": "Por qué A es correcta o incorrecta...",
    "B": "Por qué B es correcta o incorrecta...",
    "C": "Por qué C es correcta o incorrecta...",
    "D": "Por qué D es correcta o incorrecta..."
  },
  "source_chunk_id": 123
}"""


def build_case_scenario_messages(
    *,
    source_chunks: Sequence[dict[str, Any]],
    difficulty: str,
) -> list[dict[str, str]]:
    """Build prompt to generate an authentic INAP AGE C1 ministerial case narrative."""
    anchors: list[str] = []
    for idx, ch in enumerate(source_chunks, start=1):
        label = ch.get("citation_label", "")
        hierarchy = ch.get("hierarchy_path", "")
        snippet = str(ch.get("content", ""))[:450].replace("\n", " ")
        anchors.append(f"{idx}. [{label} | {hierarchy}]: {snippet}")

    user_content = (
        f"Dificultad del supuesto práctico: {difficulty}\n\n"
        "ARTÍCULOS DEL BOE QUE DEBEN QUEDAR CONECTADOS EN EL EXPEDIENTE:\n"
        + "\n".join(anchors)
        + '\n\nDevuelve JSON estricto: {"case_scenario": "..."}'
    )
    return [
        {"role": "system", "content": CASE_SCENARIO_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_exam_question_messages(
    *,
    source_chunk: dict[str, Any],
    difficulty: str,
    case_scenario: str | None = None,
    scope_notes: Sequence[dict[str, Any]] = (),
    correction_feedback: str | None = None,
) -> list[dict[str, str]]:
    """Build grounded 4-option AGE C1 exam question prompt for a single active legal chunk."""
    cid = int(source_chunk["chunk_id"])
    label = source_chunk.get("citation_label", "")
    hierarchy = source_chunk.get("hierarchy_path", "")
    p_start = source_chunk.get("page_start", 1)
    p_end = source_chunk.get("page_end", p_start)
    content = str(source_chunk.get("content", ""))[:2800]

    parts: list[str] = [f"DIFICULTAD SOLICITADA: {difficulty}"]

    if case_scenario:
        parts.append(
            "ENUNCIADO DEL SUPUESTO PRÁCTICO (la pregunta DEBE aplicarse a los personajes, "
            "fechas o expedientes concretos de este supuesto):\n"
            f"{case_scenario}"
        )

    if scope_notes:
        notes_text = "\n".join(
            f"- {str(n.get('content', ''))[:400]}" for n in scope_notes[:1]
        )
        parts.append(f"ALCANCE OFICIAL DEL BLOQUE (respetar foco de examen):\n{notes_text}")

    parts.append(
        f"FRAGMENTO NORMATIVO FUENTE [source_chunk_id={cid}]:\n"
        f"Cita: {label} | Págs: {p_start}-{p_end}\n"
        f"Jerarquía: {hierarchy}\n"
        f"Texto:\n{content}"
    )

    if correction_feedback:
        parts.append(
            "CORRECCIÓN OBLIGATORIA (REINTENTO):\n"
            f"{correction_feedback}\n"
            f"Asegúrate de devolver 4 opciones A/B/C/D distintas, `option_explanations` para "
            f"A, B, C y D, y `source_chunk_id`: {cid}."
        )

    return [
        {"role": "system", "content": EXAM_QUESTION_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
