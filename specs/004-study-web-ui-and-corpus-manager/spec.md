# Feature Specification: Zero-Build Study Web UI and Corpus Manager

**Feature Branch**: `004-study-web-ui-and-corpus-manager`

**Created**: 2026-12-16

**Status**: Approved

**Input**: User description: "Modern, clean Spanish study Web UI served directly by FastAPI with zero Node build step, zero innerHTML DOM injection, light/dark color-scheme support, and 4 integrated study views: Legal Tutor (multi-turn chat with clickable verified BOE citations and collapsible LangGraph trace inspector), AGE C1 Exam Simulator (Practice with immediate distractor feedback, Weighted Simulacro with INAP Part 1/2 profiles & optional timer, and Supuesto Práctico ministerial case view), Progress & Weak-Spot Review dashboard (weighted AGE C1 readiness, per-block & per-law breakdown, one-click weak-spot review), and Corpus & PDF Manager (file upload + local folder ingestion with live job progress bar, regulatory validity status, and clear BOE vs private_notes separation)."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Comfortable Multi-Turn Legal Tutor with Clickable Citations & Trace Inspector (Priority: P1)

An AGE C1 candidate opens `http://localhost:8000/` in their browser for a long study session. In
the **Tutor Legal** view, they select an optional study block filter (`B1`–`B6`), ask legal
questions in Spanish across multiple turns on the same thread (or start a fresh conversation),
read grounded answers with optional exam tips, expand clickable **verified BOE citation cards**
showing the exact law, article, hierarchy breadcrumb, page range, and legal excerpt, and toggle a
collapsible **LangGraph Trace Inspector** displaying every visited node, per-node millisecond
timings, retrieval scores (`vector`, `lexical`, `rrf`), and the live graph topology.

**Why this priority**: Daily legal doubt resolution with verifiable source inspection is the
highest-frequency study flow and visually demonstrates grounded LangGraph orchestration.

**Independent Test**: Can be fully tested by serving `/` and `/static/*` via FastAPI `TestClient`
(verifying HTML/CSS/JS delivery, zero `innerHTML` occurrences, and no API-key input fields), plus
interactive browser verification against the live FastAPI server on `localhost:8000`.

**Acceptance Scenarios**:

1. **Given** the candidate opens `/` in a browser, **When** the page loads, **Then** the interface
   renders in Spanish with clean study typography, respects the OS light/dark preference via
   `<meta name="color-scheme" content="light dark">` (with a two-state theme override control),
   shows live backend status from `/api/v1/health` (active model, checkpointer, indexed document &
   chunk counts), and exposes zero third-party API key inputs.
2. **Given** the candidate submits a question in **Tutor Legal**, **When** `/api/v1/tutor/chat`
   returns a grounded answer, **Then** the message appends cleanly via safe DOM nodes (`textContent`
   only), displays a grounded badge (or clear abstention banner when `abstained = true`), renders
   expandable BOE citation cards with excerpts, and renders a collapsible LangGraph execution trace
   with node timings.
3. **Given** the candidate asks a follow-up question in the same thread, **When** the response
   arrives, **Then** the UI keeps the same `thread_id` automatically, displays the rewritten
   standalone query if rewritten, and offers a "Nueva conversación" button to reset `thread_id`.

---

### User Story 2 - Interactive AGE C1 Exam Simulator (Práctica, Simulacro Ponderado & Supuesto Práctico) (Priority: P1)

In the **Tests y Simulacros** view, the candidate configures and runs all three AGE C1 exam modes:
- **Práctica**: chooses block/law/topic, difficulty (`facil` | `medio` | `dificil`), and question
  count; answers one question at a time (`A`/`B`/`C`/`D` or "Dejar en blanco") and immediately sees
  correctness, exact BOE citation, and option-by-option explanations for all 4 choices.
- **Simulacro Ponderado**: selects INAP weighting profile (`age_c1_parte1` 40+30 split,
  `age_c1_parte2` B2–B5, or `uniform`), penalty (`-1/3` default), and optional countdown timer;
  selects answers across the full sheet, submits once at the end, and reviews official INAP
  **0–50 score** (`>= 25` cutoff badge), **0–10 score**, per-law breakdown, and full distractor
  explanations.
- **Supuesto Práctico**: displays the generated ministerial case narrative in a prominent sticky /
  collapsible reference card alongside the chained applied questions so the candidate can consult
  dates, characters, and amounts effortlessly while answering.

**Why this priority**: Interactive test taking under real INAP `-1/3` penalty and case-study
reading UX is essential for actual exam preparation.

**Independent Test**: Verified via FastAPI UI delivery tests and end-to-end browser interaction
creating Practice and Simulacro/Supuesto Práctico sessions, answering/submitting, and confirming
zero spoiler leakage before submission.

**Acceptance Scenarios**:

1. **Given** a candidate starts a **Práctica** session, **When** they click option `B` (or "Dejar en
   blanco") on Question 1, **Then** the UI calls `POST /api/v1/exam/sessions/{id}/answer`, locks
   that question's controls, highlights the correct/wrong choice visually (using icon + border, not
   color alone), shows the exact BOE citation and per-option explanations `A`–`D`, and updates the
   live running score bar.
2. **Given** a candidate starts a **Simulacro** or **Supuesto Práctico**, **When** the session is
   active, **Then** the ministerial `case_scenario` (for Supuesto Práctico) is displayed clearly
   above the questions, an optional timer tracks elapsed/remaining time, unanswered questions remain
   spoiler-free, and clicking "Entregar examen" calls `/submit` and displays the official INAP score
   card (`/50` with cutoff status + `/10` + per-law breakdown + full review).

---

### User Story 3 - Progress Dashboard & One-Click Weak-Spot Review (Priority: P1)

In the **Progreso y Repaso** view, the candidate inspects their persistent study metrics from
`/api/v1/progress/summary` and `/api/v1/progress/weak-spots`: KPI cards (weighted AGE C1 readiness,
overall accuracy, completed sessions, average `/50` & `/10` scores), per-block mastery bars paired
with official INAP Part 1 weights, per-law breakdown, a responsive weak-spots table, and a prominent
**"Generar sesión de repaso de puntos débiles"** action that invokes `POST /api/v1/review/session`
and drops the candidate directly into the targeted reinforcement quiz inside the Exam view.

**Why this priority**: Closes the adaptive study loop so recorded exam mistakes turn immediately
into targeted revision with one click.

**Independent Test**: Verified by checking `/api/v1/progress/summary` rendering, empty-state
handling when no exams have been taken yet, and one-click transition from weak-spot review into the
interactive exam view.

**Acceptance Scenarios**:

1. **Given** the candidate has completed prior practice/simulacro answers, **When** they open
   **Progreso y Repaso**, **Then** the view renders KPI cards, per-block progress bars with official
   INAP percentages, and the responsive weak-spots table sorted from lowest mastery upward.
2. **Given** weak spots exist, **When** the candidate clicks "Repasar puntos débiles", **Then** the
   UI invokes `POST /api/v1/review/session`, shows the Spanish diagnosis banner, and opens the
   generated reinforcement quiz ready to answer immediately.

---

### User Story 4 - Corpus & PDF Manager with Live Ingestion Progress (Priority: P2)

In the **Temario y PDFs** view, the candidate inspects every indexed law/guide (filtering by active
`vigente = true` vs historical superseded revisions, block, and `source_type` badge distinguishing
`BOE Oficial`, `Alcance de Bloque`, and `Apuntes Privados`), uploads a local `.pdf`/`.txt`/`.md`
file, or triggers one-click ingestion of their local `data/boe_pdfs/` or `user_docs/` folders while
watching a live progress bar polled from `GET /api/v1/corpus/jobs/{job_id}` (current file, files
processed/skipped/failed, pages parsed, chunks indexed, and embedding batches completed).

**Why this priority**: Enables managing multi-hundred-page BOE reforms and private local academy
notes directly from the browser without dropping to the terminal.

**Independent Test**: Verified via FastAPI static/API tests and live polling of a background
ingestion job in the browser.

**Acceptance Scenarios**:

1. **Given** the candidate clicks "Ingestar carpeta `data/boe_pdfs/`" or uploads a PDF, **When** the
   `202 Accepted` response returns a `job_id`, **Then** the UI polls `/api/v1/corpus/jobs/{job_id}`
   every 1.5 seconds, updates the live progress bar and counters (`archivos`, `páginas`, `chunks`,
   `lotes`), stops polling cleanly upon terminal status (`completed` / `completed_with_errors` /
   `failed`), and refreshes the indexed documents table and header corpus counter.
2. **Given** documents of mixed types exist, **When** listed in **Temario y PDFs**, **Then** each
   row clearly displays its `law_code`, title, `source_type` badge (`BOE Oficial` vs `Alcance` vs
   `Apuntes Privados`), block pills, page count, and validity badge (`Vigente` vs `Sustituida`).

---

### Edge Cases

- **Long-running local LLM generation (15–60s on 7B CPU/GPU)**: All submit/generate buttons disable
  during in-flight requests and display clear Spanish progress states (e.g., "Consultando BOE y
  verificando citas...", "Generando supuesto práctico y preguntas verificadas...") to prevent
  duplicate submissions.
- **Empty corpus on first launch**: Tutor, Exam, Progress, and Corpus views show friendly Spanish
  onboarding guidance pointing to **Temario y PDFs** instead of broken tables or uncaught JS errors.
- **XSS / untrusted PDF text**: Every string from BOE PDFs, LLM outputs, filenames, or error
  messages is rendered exclusively via `textContent` / `document.createElement` (zero `innerHTML`
  or `insertAdjacentHTML` anywhere in JS).
- **Small screens / narrow panes**: Navigation remains usable on mobile/tablet widths, and data
  tables use responsive `@container` stacked card layouts with accessible sticky headers.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: FastAPI MUST serve the complete Web UI at `GET /` and static assets at `/static/*`
  from `src/boe_study_agent/web/` with zero Node/npm build pipeline.
- **FR-002**: The Web UI MUST support automatic OS light/dark themes via `<meta name="color-scheme"
  content="light dark">`, CSS `light-dark()` tokens, an inline FOUC-prevention script, and a manual
  theme toggle persisted in `localStorage` (syncing across tabs via `storage` event).
- **FR-003**: Client-side JavaScript MUST NEVER use `innerHTML`, `outerHTML`, `document.write`, or
  `insertAdjacentHTML` anywhere; all dynamic DOM rendering MUST use safe DOM APIs (`createElement`,
  `textContent`, `replaceChildren`).
- **FR-004**: The Web UI MUST NEVER include any input field, setting, or storage for third-party
  LLM/embedding API keys.
- **FR-005**: The **Tutor Legal** view MUST support multi-turn chat (`thread_id`), block/law
  filters, "Nueva conversación" reset, grounded/abstained badges, expandable verified BOE citation
  cards, and a collapsible LangGraph execution trace inspector (+ live Mermaid source viewer).
- **FR-006**: The **Tests y Simulacros** view MUST support **Práctica** (immediate per-question
  grading & 4-option distractor explanations), **Simulacro Ponderado** (`age_c1_parte1`,
  `age_c1_parte2`, `uniform`, configurable penalty, optional timer, batch submit with `/50` & `/10`
  INAP scorecard), and **Supuesto Práctico** (prominent ministerial case narrative paired with
  chained applied questions).
- **FR-007**: The **Progreso y Repaso** view MUST display KPI cards (including weighted AGE C1
  readiness), per-block accuracy bars with official INAP weights, per-law accuracy, responsive
  weak-spots table, and one-click launch of a targeted Weak-Spot Review session.
- **FR-008**: The **Temario y PDFs** view MUST display active/historical indexed documents with
  clear `BOE Oficial` / `Alcance` / `Apuntes Privados` badges, support single-file upload and
  whitelisted local folder ingestion (`boe_pdfs`, `user_docs`, `sample_docs`), and show live polled
  ingestion progress until job completion.
- **FR-009**: Static contract tests MUST verify `GET /` and `/static/*` return HTTP 200, zero
  `innerHTML` sinks exist in `src/boe_study_agent/web/`, and zero API-key inputs exist in HTML.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `GET /` and all `/static/*` assets load with HTTP 200 and zero console errors in a
  real browser, with zero Node build tools required.
- **SC-002**: Automated static security tests confirm `0` occurrences of `innerHTML` /
  `outerHTML` / `insertAdjacentHTML` / `eval(` across all files in `src/boe_study_agent/web/` and
  `0` API-key input fields in `index.html`.
- **SC-003**: All 4 views (Tutor Legal, Tests y Simulacros, Progreso y Repaso, Temario y PDFs)
  complete end-to-end interactions cleanly against the live FastAPI server on `localhost:8000`
  backed by PostgreSQL 16 (`5435`) and Ollama.
- **SC-004**: `ruff check .` and all offline + integration `pytest` tests pass with zero failures.

## Assumptions

- Clean modular vanilla ES modules (`app.js`, `api.js`, `dom.js`, `theme.js`, `views/tutor.js`,
  `views/exam.js`, `views/progress.js`, `views/corpus.js`) keep the frontend easy to maintain and
  audit without any bundler.
