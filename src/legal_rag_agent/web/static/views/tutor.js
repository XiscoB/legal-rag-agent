/**
 * Tutor Legal view: multi-turn grounded BOE chat, expandable citations, and LangGraph trace inspector.
 */

import { api } from "../api.js";
import { badge, banner, clear, el, sourceTypeBadge } from "../dom.js";

const BLOCK_OPTIONS = [
  ["", "Todos los bloques"],
  ["B1", "B1 — Organización del Estado"],
  ["B2", "B2 — Oficinas Públicas y LOPD"],
  ["B3", "B3 — Derecho Administrativo y Contratos"],
  ["B4", "B4 — Gestión de Personal (TREBEP+)"],
  ["B5", "B5 — Gestión Financiera"],
  ["B6", "B6 — Informática y Ofimática"],
];

const QUICK_PROMPTS = [
  "¿Cuál es el plazo para interponer el recurso de alzada contra un acto expreso?",
  "¿Cuáles son las causas de nulidad de pleno derecho del art. 47 de la Ley 39/2015?",
  "¿Cuál es la duración máxima de los convenios administrativos y su prórroga?",
];

export function createTutorView(container) {
  let threadId = null;
  let sending = false;

  const blockSelect = el(
    "select",
    { id: "tutor-block-select" },
    BLOCK_OPTIONS.map(([val, label]) => el("option", { value: val, text: label })),
  );
  const lawInput = el("input", {
    id: "tutor-law-input",
    type: "text",
    placeholder: "Ej. BOE-A-2015-10565",
  });
  const threadBadge = badge("Hilo nuevo", "");
  const mermaidBox = el("pre", { className: "code-block", text: "Pulsa para cargar topología…" });
  const mermaidDetails = el(
    "details",
    {
      className: "disclosure",
      onToggle: async (evt) => {
        if (!evt.target.open) return;
        try {
          const data = await api.getMermaid();
          mermaidBox.textContent = data.mermaid || "Sin diagrama disponible.";
        } catch (err) {
          mermaidBox.textContent = `Error cargando topología: ${err.message}`;
        }
      },
    },
    [
      el("summary", { text: "Ver topología del grafo LangGraph (Mermaid)" }),
      mermaidBox,
    ],
  );

  const chatLog = el("div", { className: "chat-log", role: "log", "aria-live": "polite" });
  const statusArea = el("div");
  const textarea = el("textarea", {
    id: "tutor-input",
    placeholder:
      "Escribe tu duda de AGE C1 (p. ej. plazos, silencio administrativo, recursos, TREBEP, LGP)…",
    rows: "3",
  });
  const sendBtn = el("button", {
    type: "submit",
    className: "btn btn-primary",
    text: "Consultar al Tutor",
  });
  const resetBtn = el("button", {
    type: "button",
    className: "btn btn-sm",
    text: "Nueva conversación",
    onClick: () => {
      threadId = null;
      threadBadge.textContent = "Hilo nuevo";
      clear(chatLog);
      renderEmptyWelcome();
    },
  });

  function renderEmptyWelcome() {
    clear(chatLog);
    const chips = el(
      "div",
      { className: "row" },
      QUICK_PROMPTS.map((q) =>
        el("button", {
          type: "button",
          className: "btn btn-sm",
          text: q,
          onClick: () => {
            textarea.value = q;
            textarea.focus();
          },
        }),
      ),
    );
    chatLog.appendChild(
      el("div", { className: "card stack" }, [
        el("h2", { className: "section-title", text: "Tutor Legal AGE C1 con citas verificables" }),
        el("p", {
          className: "muted",
          text:
            "Respondo exclusivamente con respaldo en los artículos vigentes indexados en PostgreSQL. " +
            "Si una ley no está cargada, me abstengo de responder para evitar alucinaciones.",
        }),
        el("div", { className: "muted", text: "Pruebas rápidas:" }),
        chips,
      ]),
    );
  }

  function appendUserBubble(text) {
    chatLog.appendChild(
      el("article", { className: "chat-msg chat-msg-user" }, [
        el("div", { className: "muted", text: "Opositor" }),
        el("div", { className: "chat-answer-text", text }),
      ]),
    );
  }

  function appendAssistantRun(run) {
    const headerBadges = [
      run.abstained
        ? badge("⚠ Abstención obligatoria", "warn")
        : badge(`✓ Verificado (${run.citations.length} citas)`, "ok"),
      badge(`${Math.round(run.total_latency_ms)} ms`, ""),
    ];
    if (run.retry_count > 0) {
      headerBadges.push(badge(`Autocorrección: ${run.retry_count}`, "brand"));
    }

    const bodyNodes = [
      el("div", { className: "row-between" }, [
        el("strong", { text: "Tutor Legal" }),
        el("div", { className: "row" }, headerBadges),
      ]),
    ];

    if (run.standalone_query && run.standalone_query !== run.user_query) {
      bodyNodes.push(
        el("p", {
          className: "muted",
          text: `Consulta en contexto: «${run.standalone_query}»`,
        }),
      );
    }

    bodyNodes.push(el("div", { className: "chat-answer-text", text: run.answer }));

    if (run.study_tip) {
      bodyNodes.push(banner(`Consejo AGE C1: ${run.study_tip}`, "warn"));
    }

    if (run.citations && run.citations.length > 0) {
      const citItems = run.citations.map((cit) =>
        el("details", { className: "disclosure" }, [
          el("summary", {}, [
            el("span", { text: `${cit.citation_label} · pp. ${cit.page_start}-${cit.page_end}` }),
            el("span", { className: "row" }, [
              sourceTypeBadge(cit.source_type),
              badge(`RRF ${cit.rrf_score.toFixed(4)}`, ""),
            ]),
          ]),
          el("div", {
            className: "muted",
            text: `${cit.law_code} — ${cit.hierarchy_path} (vec=${cit.vector_score.toFixed(3)}, lex=${cit.lexical_score.toFixed(3)})`,
          }),
          el("div", { className: "citation-excerpt", text: cit.excerpt }),
        ]),
      );
      bodyNodes.push(el("div", { className: "citation-list" }, citItems));
    }

    if (run.trace && run.trace.length > 0) {
      const traceList = el(
        "ol",
        { className: "trace-list" },
        run.trace.map((step) =>
          el("li", {
            text: `${step.node} (${step.latency_ms} ms · ${step.status}) — ${step.summary}`,
          }),
        ),
      );
      bodyNodes.push(
        el("details", { className: "disclosure" }, [
          el("summary", {
            text: `Inspector de traza LangGraph (${run.trace.length} nodos · ${run.model_name})`,
          }),
          traceList,
        ]),
      );
    }

    chatLog.appendChild(el("article", { className: "chat-msg chat-msg-assistant stack" }, bodyNodes));
  }

  async function handleSubmit(evt) {
    evt.preventDefault();
    const message = textarea.value.trim();
    if (!message || sending) return;

    if (chatLog.querySelector(".section-title")) {
      clear(chatLog);
    }

    sending = true;
    sendBtn.disabled = true;
    sendBtn.textContent = "Consultando BOE y verificando citas…";
    clear(statusArea);
    appendUserBubble(message);
    textarea.value = "";

    try {
      const run = await api.tutorChat({
        message,
        thread_id: threadId,
        block: blockSelect.value || null,
        law_code: lawInput.value.trim() || null,
      });
      threadId = run.thread_id;
      threadBadge.textContent = `Hilo: ${threadId.slice(0, 12)}`;
      appendAssistantRun(run);
    } catch (err) {
      statusArea.appendChild(banner(`Error al consultar al Tutor: ${err.message}`, "err"));
    } finally {
      sending = false;
      sendBtn.disabled = false;
      sendBtn.textContent = "Consultar al Tutor";
    }
  }

  const form = el("form", { className: "card stack", onSubmit: handleSubmit }, [
    el("div", { className: "field" }, [
      el("label", { for: "tutor-input", text: "Tu consulta jurídica (multi-turno con memoria en Postgres)" }),
      textarea,
    ]),
    el("div", { className: "row-between" }, [
      el("span", {
        className: "muted",
        text: "Atajo: Ctrl + Intro para enviar · Las citas se validan contra los fragmentos recuperados.",
      }),
      sendBtn,
    ]),
  ]);

  textarea.addEventListener("keydown", (evt) => {
    if ((evt.ctrlKey || evt.metaKey) && evt.key === "Enter") {
      form.requestSubmit();
    }
  });

  const controlsCard = el("div", { className: "card stack" }, [
    el("div", { className: "row-between" }, [
      el("div", { className: "row" }, [
        el("div", { className: "field" }, [
          el("label", { for: "tutor-block-select", text: "Filtro de bloque AGE C1" }),
          blockSelect,
        ]),
        el("div", { className: "field" }, [
          el("label", { for: "tutor-law-input", text: "Código de ley (opcional)" }),
          lawInput,
        ]),
      ]),
      el("div", { className: "row" }, [threadBadge, resetBtn]),
    ]),
    mermaidDetails,
  ]);

  clear(container);
  container.appendChild(el("div", { className: "stack" }, [controlsCard, statusArea, chatLog, form]));
  renderEmptyWelcome();

  return {
    refresh() {},
  };
}
