/**
 * Progreso y Repaso view: KPI summary, INAP weighted readiness, block bars, weak-spots table,
 * and one-click launch of a targeted Weak-Spot Review session.
 */

import { api } from "../api.js";
import { badge, banner, clear, el, formatPct } from "../dom.js";

export function createProgressView(container, { onLaunchReviewSession }) {
  const statusArea = el("div");
  const kpiHost = el("div");
  const blocksHost = el("div");
  const weakHost = el("div");
  const reviewBlockSelect = el("select", { id: "review-block-select" }, [
    el("option", { value: "", text: "Todos los bloques" }),
    el("option", { value: "B1", text: "B1" }),
    el("option", { value: "B2", text: "B2" }),
    el("option", { value: "B3", text: "B3" }),
    el("option", { value: "B4", text: "B4" }),
    el("option", { value: "B5", text: "B5" }),
    el("option", { value: "B6", text: "B6" }),
  ]);
  const reviewNumInput = el("input", {
    id: "review-num-input",
    type: "number",
    min: "1",
    max: "15",
    value: "4",
  });
  const reviewBtn = el("button", {
    type: "button",
    className: "btn btn-primary",
    text: "Repasar puntos débiles",
    onClick: handleLaunchReview,
  });

  function barVariant(pct) {
    if (pct >= 75) return "bar-fill is-ok";
    if (pct >= 50) return "bar-fill is-warn";
    return "bar-fill is-err";
  }

  async function handleLaunchReview() {
    reviewBtn.disabled = true;
    reviewBtn.textContent = "Analizando puntos débiles y generando repaso…";
    clear(statusArea);
    try {
      const resp = await api.createReviewSession({
        num_questions: Number(reviewNumInput.value) || 4,
        block: reviewBlockSelect.value || null,
        difficulty: "medio",
      });
      if (!resp.has_weak_spots || !resp.session) {
        statusArea.appendChild(banner(resp.diagnosis, "warn"));
      } else {
        onLaunchReviewSession(resp.session);
      }
    } catch (err) {
      statusArea.appendChild(banner(`Error al generar sesión de repaso: ${err.message}`, "err"));
    } finally {
      reviewBtn.disabled = false;
      reviewBtn.textContent = "Repasar puntos débiles";
    }
  }

  async function refresh() {
    clear(statusArea);
    try {
      const summary = await api.getProgressSummary();
      renderSummary(summary);
    } catch (err) {
      statusArea.appendChild(banner(`Error cargando progreso: ${err.message}`, "err"));
    }
  }

  function renderSummary(s) {
    clear(kpiHost);
    kpiHost.appendChild(
      el("div", { className: "grid-kpi" }, [
        el("div", { className: "kpi-card" }, [
          el("div", { className: "kpi-label", text: "Preparación ponderada AGE C1" }),
          el("div", { className: "kpi-value", text: formatPct(s.weighted_readiness_pct) }),
          el("div", { className: "kpi-sub", text: "Ponderado según pesos INAP 1.ª Parte" }),
        ]),
        el("div", { className: "kpi-card" }, [
          el("div", { className: "kpi-label", text: "Precisión global" }),
          el("div", { className: "kpi-value", text: formatPct(s.overall_accuracy_pct) }),
          el("div", {
            className: "kpi-sub",
            text: `${s.total_correct} ✓ · ${s.total_wrong} ✗ · ${s.total_blank} —`,
          }),
        ]),
        el("div", { className: "kpi-card" }, [
          el("div", { className: "kpi-label", text: "Nota media INAP" }),
          el("div", { className: "kpi-value", text: `${s.average_score_over_50.toFixed(1)} / 50` }),
          el("div", { className: "kpi-sub", text: `Sobre 10: ${s.average_score_over_10.toFixed(2)}` }),
        ]),
        el("div", { className: "kpi-card" }, [
          el("div", { className: "kpi-label", text: "Sesiones completadas" }),
          el("div", { className: "kpi-value", text: `${s.completed_sessions} / ${s.total_sessions}` }),
          el("div", { className: "kpi-sub", text: `Total contestadas: ${s.total_answered}` }),
        ]),
      ]),
    );

    clear(blocksHost);
    if (!s.by_block || s.by_block.length === 0) {
      blocksHost.appendChild(
        banner(
          "Aún no hay respuestas registradas por bloque. Realiza una Práctica o un Simulacro para " +
            "ver tu mapa de dominio por bloque y artículo.",
        ),
      );
    } else {
      const bars = s.by_block.map((b) => {
        const fill = el("div", { className: barVariant(b.accuracy_pct) });
        fill.style.inlineSize = `${Math.max(4, Math.min(100, b.accuracy_pct))}%`;
        return el("div", { className: "stack", style: "gap: 0.3rem;" }, [
          el("div", { className: "row-between" }, [
            el("strong", {
              text: `${b.block} (peso oficial INAP: ${(b.official_weight * 100).toFixed(1)}%)`,
            }),
            el("span", {
              className: "muted",
              text: `${b.correct_count}/${b.attempts} aciertos (${formatPct(b.accuracy_pct)})`,
            }),
          ]),
          el("div", { className: "bar-track" }, [fill]),
        ]);
      });
      blocksHost.appendChild(
        el("div", { className: "card stack" }, [
          el("h3", { className: "section-title", text: "Dominio por bloque AGE C1" }),
          ...bars,
        ]),
      );
    }

    clear(weakHost);
    if (!s.weak_spots || s.weak_spots.length === 0) {
      weakHost.appendChild(
        el("div", { className: "card" }, [
          el("h3", { className: "section-title", text: "Artículos prioritarios a repasar" }),
          el("p", {
            className: "muted",
            text: "No hay artículos con precisión ≤ 85% todavía. ¡Sigue practicando!",
          }),
        ]),
      );
      return;
    }

    const rows = s.weak_spots.map((w) =>
      el("tr", {}, [
        el("td", { "data-label": "Artículo", text: w.citation_label }),
        el("td", { "data-label": "Ley", text: w.law_code }),
        el("td", { "data-label": "Aciertos / Intentos", text: `${w.correct_count} / ${w.attempts}` }),
        el("td", { "data-label": "Fallos", text: String(w.wrong_count) }),
        el("td", { "data-label": "Precisión" }, [
          badge(
            formatPct(w.accuracy_pct),
            w.accuracy_pct < 50 ? "err" : w.accuracy_pct < 75 ? "warn" : "ok",
          ),
        ]),
        el("td", { "data-label": "Dominio", text: `${w.mastery_score.toFixed(1)}` }),
      ]),
    );

    const table = el("table", { className: "data-table" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { text: "Artículo" }),
          el("th", { text: "Ley" }),
          el("th", { text: "Aciertos" }),
          el("th", { text: "Fallos" }),
          el("th", { text: "Precisión" }),
          el("th", { text: "Dominio" }),
        ]),
      ]),
      el("tbody", {}, rows),
    ]);

    weakHost.appendChild(
      el("div", { className: "card stack" }, [
        el("h3", { className: "section-title", text: "Puntos débiles prioritarios (menor dominio)" }),
        el(
          "div",
          {
            className: "table-wrapper",
            tabindex: "0",
            role: "region",
            "aria-label": "Tabla de artículos con menor dominio",
          },
          [table],
        ),
      ]),
    );
  }

  const reviewBar = el("div", { className: "card row-between" }, [
    el("div", {}, [
      el("h2", { className: "section-title", text: "Sesión dirigida de repaso" }),
      el("p", {
        className: "muted",
        text: "El grafo LangGraph analiza tus artículos más flojos vigentes y genera un test enfocado.",
      }),
    ]),
    el("div", { className: "row" }, [
      el("div", { className: "field", style: "min-inline-size: 110px;" }, [
        el("label", { for: "review-block-select", text: "Bloque" }),
        reviewBlockSelect,
      ]),
      el("div", { className: "field", style: "min-inline-size: 90px;" }, [
        el("label", { for: "review-num-input", text: "Preguntas" }),
        reviewNumInput,
      ]),
      reviewBtn,
    ]),
  ]);

  clear(container);
  container.appendChild(
    el("div", { className: "stack" }, [reviewBar, statusArea, kpiHost, blocksHost, weakHost]),
  );

  return { refresh };
}
