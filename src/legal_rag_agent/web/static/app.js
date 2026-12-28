/**
 * Main SPA entry point wiring theme toggle, health polling, 4-view navigation,
 * and cross-view handoffs (e.g., Weak-Spot Review -> Exam Runner).
 */

import { api } from "./api.js";
import { initThemeToggle } from "./theme.js";
import { createCorpusView } from "./views/corpus.js";
import { createExamView } from "./views/exam.js";
import { createProgressView } from "./views/progress.js";
import { createTutorView } from "./views/tutor.js";

const healthPill = document.getElementById("health-pill");
const footerModelInfo = document.getElementById("footer-model-info");
const themeToggle = document.getElementById("theme-toggle");
const navButtons = Array.from(document.querySelectorAll(".nav-btn"));
const panels = {
  tutor: document.getElementById("view-tutor"),
  exam: document.getElementById("view-exam"),
  progress: document.getElementById("view-progress"),
  corpus: document.getElementById("view-corpus"),
};

initThemeToggle(themeToggle);

async function refreshHealth() {
  try {
    const h = await api.getHealth();
    healthPill.textContent = `${h.active_documents} docs · ${h.active_chunks} chunks · ${h.llm_model}`;
    healthPill.className = h.database_ok ? "status-pill is-ok" : "status-pill is-err";
    footerModelInfo.textContent =
      `LLM: ${h.llm_provider}/${h.llm_model} · Emb: ${h.embedding_model} · Checkpointer: ${h.checkpointer}`;
  } catch (_err) {
    healthPill.textContent = "Backend no disponible";
    healthPill.className = "status-pill is-err";
  }
}

let views = {};

function switchView(viewName) {
  for (const btn of navButtons) {
    const isActive = btn.dataset.view === viewName;
    if (isActive) {
      btn.setAttribute("aria-current", "page");
    } else {
      btn.removeAttribute("aria-current");
    }
  }
  for (const [key, panel] of Object.entries(panels)) {
    panel.hidden = key !== viewName;
  }
  if (views[viewName] && typeof views[viewName].refresh === "function") {
    views[viewName].refresh();
  }
}

views = {
  tutor: createTutorView(panels.tutor),
  exam: createExamView(panels.exam, {
    onProgressChanged: () => {
      refreshHealth();
    },
  }),
  progress: createProgressView(panels.progress, {
    onLaunchReviewSession: (sessionDetail) => {
      views.exam.loadExternalSession(sessionDetail);
      switchView("exam");
    },
  }),
  corpus: createCorpusView(panels.corpus, {
    onCorpusChanged: () => {
      refreshHealth();
    },
  }),
};

for (const btn of navButtons) {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
}

refreshHealth();
switchView("tutor");
