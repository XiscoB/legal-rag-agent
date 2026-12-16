/**
 * Tests y Simulacros view: Práctica (immediate feedback), Simulacro Ponderado (INAP Part 1/2),
 * and Supuesto Práctico (ministerial narrative case + chained applied questions).
 */

import { api } from "../api.js";
import { badge, banner, clear, el } from "../dom.js";

const MODE_OPTIONS = [
  ["practice", "Práctica (corrección inmediata pregunta a pregunta)"],
  ["simulacro", "Simulacro ponderado INAP (entrega al final con -1/3)"],
  ["supuesto_practico", "Supuesto Práctico oficial (expediente ministerial B2–B5)"],
];

const PROFILE_OPTIONS = [
  ["age_c1_parte1", "INAP 1.ª Parte (40 B1–B5 + 30 B6 Informática)"],
  ["age_c1_parte2", "INAP 2.ª Parte (solo Bloques II–V)"],
  ["uniform", "Uniforme entre bloques cargados"],
];

const BLOCK_OPTIONS = [
  ["", "Según perfil oficial (todos los cargados)"],
  ["B1", "B1 — Organización del Estado"],
  ["B2", "B2 — Oficinas Públicas y LOPD"],
  ["B3", "B3 — Derecho Administrativo y Contratos"],
  ["B4", "B4 — Gestión de Personal (TREBEP+)"],
  ["B5", "B5 — Gestión Financiera"],
  ["B6", "B6 — Informática y Ofimática"],
];

export function createExamView(container, { onProgressChanged }) {
  let activeSession = null;
  let pendingSelections = new Map(); // question_id -> "A"|"B"|"C"|"D"|null
  let submissionBreakdown = null;
  let timerInterval = null;
  let elapsedSeconds = 0;

  const modeSelect = el(
    "select",
    { id: "exam-mode-select" },
    MODE_OPTIONS.map(([val, label]) => el("option", { value: val, text: label })),
  );
  const profileSelect = el(
    "select",
    { id: "exam-profile-select" },
    PROFILE_OPTIONS.map(([val, label]) => el("option", { value: val, text: label })),
  );
  const blockSelect = el(
    "select",
    { id: "exam-block-select" },
    BLOCK_OPTIONS.map(([val, label]) => el("option", { value: val, text: label })),
  );
  const difficultySelect = el("select", { id: "exam-diff-select" }, [
    el("option", { value: "facil", text: "Fácil" }),
    el("option", { value: "medio", text: "Medio (estándar INAP)", selected: true }),
    el("option", { value: "dificil", text: "Difícil (trampas y excepciones)" }),
  ]);
  const numInput = el("input", {
    id: "exam-num-input",
    type: "number",
    min: "1",
    max: "30",
    value: "3",
  });
  const penaltySelect = el("select", { id: "exam-penalty-select" }, [
    el("option", { value: "0.3333", text: "-1/3 (Oficial INAP)", selected: true }),
    el("option", { value: "0.25", text: "-1/4" }),
    el("option", { value: "0", text: "Sin penalización (0)" }),
  ]);
  const topicInput = el("input", {
    id: "exam-topic-input",
    type: "text",
    placeholder: "Opcional: silencio, contratos, excedencia…",
  });
  const timerCheckbox = el("input", { id: "exam-timer-check", type: "checkbox", checked: true });
  const generateBtn = el("button", {
    type: "submit",
    className: "btn btn-primary",
    text: "Generar test verificado",
  });

  modeSelect.addEventListener("change", () => {
    if (modeSelect.value === "supuesto_practico") {
      profileSelect.value = "age_c1_parte2";
    } else if (modeSelect.value === "simulacro") {
      profileSelect.value = "age_c1_parte1";
    }
  });

  const statusArea = el("div");
  const sessionHost = el("div", { className: "stack" });
  const timerPill = el("span", { className: "timer-pill", text: "00:00" });

  function stopTimer() {
    if (timerInterval) {
      clearInterval(timerInterval);
      timerInterval = null;
    }
  }

  function startTimer() {
    stopTimer();
    elapsedSeconds = 0;
    timerPill.textContent = "00:00";
    if (!timerCheckbox.checked) return;
    timerInterval = setInterval(() => {
      elapsedSeconds += 1;
      const mins = String(Math.floor(elapsedSeconds / 60)).padStart(2, "0");
      const secs = String(elapsedSeconds % 60).padStart(2, "0");
      timerPill.textContent = `${mins}:${secs}`;
    }, 1000);
  }

  function isImmediateMode(session) {
    return session.session_type === "practice" || session.session_type === "weak_review";
  }

  function renderSession() {
    clear(sessionHost);
    if (!activeSession) {
      sessionHost.appendChild(
        banner(
          "Configura arriba una Práctica, un Simulacro ponderado o un Supuesto Práctico oficial. " +
            "Todas las preguntas se generan y verifican contra artículos vigentes del BOE.",
        ),
      );
      return;
    }

    const sess = activeSession;
    const immediate = isImmediateMode(sess);
    const weightsText = Object.entries(sess.block_weights || {})
      .map(([k, v]) => `${k}: ${Math.round(Number(v) * 100)}%`)
      .join(" · ");

    const headerBadges = [
      badge(sess.session_type.replace("_", " ").toUpperCase(), "brand"),
      badge(`Perfil: ${sess.exam_profile}`, ""),
      badge(`Penalización: -${Number(sess.penalty_per_wrong).toFixed(2)}`, ""),
      sess.status === "completed" ? badge("Finalizado", "ok") : badge("En curso", "warn"),
    ];
    if (timerCheckbox.checked && sess.status !== "completed") {
      headerBadges.push(timerPill);
    }

    sessionHost.appendChild(
      el("div", { className: "card stack" }, [
        el("div", { className: "row-between" }, [
          el("div", { className: "row" }, headerBadges),
          el("span", {
            className: "muted",
            text: weightsText ? `Pesos aplicados: ${weightsText}` : `Preguntas: ${sess.total_questions}`,
          }),
        ]),
        sess.review_summary ? banner(sess.review_summary, "warn") : null,
        sess.status === "completed" || sess.answered_count > 0
          ? renderScoreStrip(sess)
          : null,
      ]),
    );

    if (sess.case_scenario) {
      sessionHost.appendChild(
        el("section", { className: "case-card" }, [
          el("div", { className: "row-between" }, [
            el("strong", { text: "Enunciado del Supuesto Práctico (INAP AGE C1 · Bloques II–V)" }),
            badge("Caso aplicado", "brand"),
          ]),
          el("p", { className: "case-text", text: sess.case_scenario }),
        ]),
      );
    }

    if (submissionBreakdown && submissionBreakdown.length > 0) {
      sessionHost.appendChild(
        el("div", { className: "card stack" }, [
          el("h3", { className: "section-title", text: "Desglose por ley" }),
          el(
            "div",
            { className: "row" },
            submissionBreakdown.map((item) =>
              badge(
                `${item.law_code}: ${item.correct_count}/${item.attempts} (${item.accuracy_pct.toFixed(0)}%)`,
                item.accuracy_pct >= 70 ? "ok" : item.accuracy_pct >= 50 ? "warn" : "err",
              ),
            ),
          ),
        ]),
      );
    }

    for (const q of sess.questions) {
      sessionHost.appendChild(renderQuestionCard(sess, q, immediate));
    }

    if (!immediate && sess.status !== "completed") {
      const submitBtn = el("button", {
        type: "button",
        className: "btn btn-primary",
        text: "Entregar examen y calcular nota oficial INAP (/50 y /10)",
        onClick: () => handleBatchSubmit(submitBtn),
      });
      sessionHost.appendChild(
        el("div", { className: "card row-between" }, [
          el("span", {
            className: "muted",
            text: "Las preguntas sin seleccionar se contarán en blanco (0 puntos, sin penalización).",
          }),
          submitBtn,
        ]),
      );
    }

    if (sess.trace && sess.trace.length > 0) {
      sessionHost.appendChild(
        el("details", { className: "disclosure" }, [
          el("summary", { text: `Traza LangGraph de generación (${sess.trace.length} pasos)` }),
          el(
            "ol",
            { className: "trace-list" },
            sess.trace.map((s) =>
              el("li", { text: `${s.node} (${s.latency_ms} ms · ${s.status}) — ${s.summary}` }),
            ),
          ),
        ]),
      );
    }
  }

  function renderScoreStrip(sess) {
    const cutoffBadge = sess.passed_cutoff_25
      ? badge("✓ Supera corte 25/50", "ok")
      : badge("✗ Por debajo del corte 25/50", "err");
    return el("div", { className: "grid-kpi" }, [
      el("div", { className: "kpi-card" }, [
        el("div", { className: "kpi-label", text: "Escala oficial INAP" }),
        el("div", { className: "kpi-value", text: `${sess.score_over_50.toFixed(2)} / 50` }),
        cutoffBadge,
      ]),
      el("div", { className: "kpi-card" }, [
        el("div", { className: "kpi-label", text: "Nota sobre 10" }),
        el("div", { className: "kpi-value", text: `${sess.score_over_10.toFixed(2)} / 10` }),
        el("div", { className: "kpi-sub", text: `Bruta: ${sess.raw_score.toFixed(2)}` }),
      ]),
      el("div", { className: "kpi-card" }, [
        el("div", { className: "kpi-label", text: "Balance" }),
        el("div", {
          className: "kpi-value",
          text: `${sess.correct_count} ✓ · ${sess.wrong_count} ✗ · ${sess.blank_count} —`,
        }),
        el("div", {
          className: "kpi-sub",
          text: `Respondidas: ${sess.answered_count}/${sess.total_questions}`,
        }),
      ]),
    ]);
  }

  function renderQuestionCard(sess, q, immediate) {
    const graded = q.answered_at !== null || sess.status === "completed";
    const selected = graded ? q.selected_option : (pendingSelections.get(q.id) ?? null);

    const statusBadges = [
      badge(`P${q.question_index + 1}`, "brand"),
      badge(q.difficulty, ""),
    ];
    if (graded) {
      statusBadges.push(badge(q.citation_label, ""));
      if (q.is_blank) {
        statusBadges.push(badge("— En blanco (0)", "warn"));
      } else if (q.is_correct) {
        statusBadges.push(badge("✓ Correcta (+1)", "ok"));
      } else {
        statusBadges.push(badge(`✗ Incorrecta (-${Number(sess.penalty_per_wrong).toFixed(2)})`, "err"));
      }
    }

    const optionButtons = ["A", "B", "C", "D"].map((letter) => {
      let cls = "option-btn";
      let prefix = `${letter})`;
      if (graded) {
        if (q.correct_option === letter) {
          cls += " is-correct";
          prefix = `✓ ${letter})`;
        } else if (q.selected_option === letter && !q.is_correct) {
          cls += " is-wrong";
          prefix = `✗ ${letter})`;
        }
      } else if (selected === letter) {
        cls += " is-selected";
      }

      return el(
        "button",
        {
          type: "button",
          className: cls,
          disabled: graded,
          onClick: () => {
            if (immediate) {
              handleImmediateAnswer(q.id, letter, false);
            } else {
              pendingSelections.set(q.id, selected === letter ? null : letter);
              renderSession();
            }
          },
        },
        [
          el("span", { className: "option-letter", text: prefix }),
          el("span", { text: q.options[letter] || "" }),
        ],
      );
    });

    const cardChildren = [
      el("div", { className: "row-between" }, [el("div", { className: "row" }, statusBadges)]),
      el("p", { className: "question-stem", text: q.stem }),
      el("div", { className: "options-grid" }, optionButtons),
    ];

    if (immediate && !graded) {
      cardChildren.push(
        el("div", { className: "row", style: "margin-top: 0.65rem;" }, [
          el("button", {
            type: "button",
            className: "btn btn-sm",
            text: "Dejar en blanco (0 pts)",
            onClick: () => handleImmediateAnswer(q.id, null, true),
          }),
        ]),
      );
    }

    if (graded && q.explanation) {
      const rationaleItems = ["A", "B", "C", "D"].map((letter) =>
        el("li", {
          text: `${letter}) ${(q.option_explanations && q.option_explanations[letter]) || ""}`,
        }),
      );
      cardChildren.push(
        el("div", { className: "explanation-box" }, [
          el("strong", {
            text: `Respuesta correcta: ${q.correct_option} · ${q.citation_label} (pp. ${q.page_start}-${q.page_end})`,
          }),
          el("div", { className: "muted", text: `${q.law_code} — ${q.hierarchy_path}` }),
          el("p", { text: q.explanation }),
          el("ul", { className: "option-rationale-list" }, rationaleItems),
        ]),
      );
    }

    return el("article", { className: "question-card" }, cardChildren);
  }

  async function handleImmediateAnswer(questionId, selectedOption, leaveBlank) {
    if (!activeSession) return;
    clear(statusArea);
    try {
      const resp = await api.answerExamQuestion(activeSession.id, {
        question_id: questionId,
        selected_option: selectedOption,
        leave_blank: leaveBlank,
      });
      const updatedQuestions = activeSession.questions.map((q) =>
        q.id === questionId ? resp.question : q,
      );
      activeSession = {
        ...activeSession,
        ...resp.session,
        questions: updatedQuestions,
      };
      if (activeSession.status === "completed") {
        stopTimer();
      }
      renderSession();
      onProgressChanged();
    } catch (err) {
      statusArea.appendChild(banner(`No se pudo corregir la pregunta: ${err.message}`, "err"));
    }
  }

  async function handleBatchSubmit(submitBtn) {
    if (!activeSession) return;
    submitBtn.disabled = true;
    submitBtn.textContent = "Corrigiendo examen…";
    clear(statusArea);
    try {
      const answers = activeSession.questions.map((q) => {
        const chosen = pendingSelections.get(q.id) ?? null;
        return {
          question_id: q.id,
          selected_option: chosen,
          leave_blank: chosen === null,
        };
      });
      const resp = await api.submitExamSession(activeSession.id, answers);
      activeSession = {
        ...resp.session,
        trace: activeSession.trace || [],
      };
      submissionBreakdown = resp.by_law || [];
      stopTimer();
      renderSession();
      onProgressChanged();
    } catch (err) {
      statusArea.appendChild(banner(`Error al entregar el examen: ${err.message}`, "err"));
      submitBtn.disabled = false;
      submitBtn.textContent = "Entregar examen y calcular nota oficial INAP (/50 y /10)";
    }
  }

  async function handleGenerate(evt) {
    evt.preventDefault();
    generateBtn.disabled = true;
    generateBtn.textContent =
      modeSelect.value === "supuesto_practico"
        ? "Redactando supuesto práctico y verificando preguntas…"
        : "Generando preguntas verificadas contra el BOE…";
    clear(statusArea);
    submissionBreakdown = null;
    pendingSelections = new Map();

    try {
      const created = await api.createExamSession({
        session_type: modeSelect.value,
        exam_profile: profileSelect.value,
        num_questions: Number(numInput.value) || 3,
        difficulty: difficultySelect.value,
        block: blockSelect.value || null,
        topic: topicInput.value.trim() || null,
        penalty_per_wrong: Number(penaltySelect.value),
      });
      activeSession = created;
      startTimer();
      renderSession();
    } catch (err) {
      statusArea.appendChild(banner(`No se pudo crear el examen: ${err.message}`, "err"));
    } finally {
      generateBtn.disabled = false;
      generateBtn.textContent = "Generar test verificado";
    }
  }

  const configForm = el("form", { className: "card stack", onSubmit: handleGenerate }, [
    el("h2", { className: "section-title", text: "Simulador y Corrector AGE C1 (INAP)" }),
    el("div", { className: "row" }, [
      el("div", { className: "field", style: "flex: 1.4" }, [
        el("label", { for: "exam-mode-select", text: "Modalidad" }),
        modeSelect,
      ]),
      el("div", { className: "field", style: "flex: 1.2" }, [
        el("label", { for: "exam-profile-select", text: "Perfil de pesos INAP" }),
        profileSelect,
      ]),
      el("div", { className: "field", style: "flex: 1" }, [
        el("label", { for: "exam-block-select", text: "Filtro de bloque" }),
        blockSelect,
      ]),
    ]),
    el("div", { className: "row" }, [
      el("div", { className: "field" }, [
        el("label", { for: "exam-num-input", text: "N.º preguntas" }),
        numInput,
      ]),
      el("div", { className: "field" }, [
        el("label", { for: "exam-diff-select", text: "Dificultad" }),
        difficultySelect,
      ]),
      el("div", { className: "field" }, [
        el("label", { for: "exam-penalty-select", text: "Penalización fallo" }),
        penaltySelect,
      ]),
      el("div", { className: "field", style: "flex: 1" }, [
        el("label", { for: "exam-topic-input", text: "Tema concreto (opcional)" }),
        topicInput,
      ]),
    ]),
    el("div", { className: "row-between" }, [
      el("label", { className: "row muted" }, [timerCheckbox, "Activar cronómetro de estudio"]),
      generateBtn,
    ]),
  ]);

  clear(container);
  container.appendChild(el("div", { className: "stack" }, [configForm, statusArea, sessionHost]));
  renderSession();

  return {
    refresh() {},
    loadExternalSession(sessionDetail) {
      activeSession = sessionDetail;
      submissionBreakdown = null;
      pendingSelections = new Map();
      startTimer();
      renderSession();
    },
  };
}
