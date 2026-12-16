---

description: "Actionable task list for Spec 004 — Zero-Build Study Web UI and Corpus Manager"
---

# Tasks: Zero-Build Study Web UI and Corpus Manager

**Input**: Design documents from `/specs/004-study-web-ui-and-corpus-manager/`
**Prerequisites**: `spec.md`, `plan.md`, `research.md`, `contracts/web-ui-contract.md`

---

## Phase 1: FastAPI Static Wiring & Design System Foundation

- [x] T001 Mount `/static` (`StaticFiles`) and `GET /` (`FileResponse`) in `src/boe_study_agent/api/app.py` and add `src/boe_study_agent/web/__init__.py`
- [x] T002 [P] Create semantic Spanish SPA shell with FOUC-free `<meta name="color-scheme" content="light dark">` and 4-view navigation in `src/boe_study_agent/web/index.html`
- [x] T003 [P] Author modern light/dark CSS design system (`light-dark()`, calm study palette, `@container` responsive tables, accessible focus & active underlines) in `src/boe_study_agent/web/static/styles.css`
- [x] T004 [P] Implement safe zero-`innerHTML` DOM builders (`dom.js`), color-scheme toggle (`theme.js`), and typed `/api/v1/*` client (`api.js`) in `src/boe_study_agent/web/static/`

---

## Phase 2: The 4 Integrated Study Views

- [x] T005 [P] [US1] Implement **Tutor Legal** view (multi-turn chat, block/law filters, clickable BOE citation cards, collapsible LangGraph node trace inspector & Mermaid viewer) in `src/boe_study_agent/web/static/views/tutor.js`
- [x] T006 [P] [US2] Implement **Tests y Simulacros** view (Práctica immediate feedback, Simulacro ponderado with INAP profiles & optional timer, Supuesto Práctico ministerial case card, official `/50` & `/10` scorecard, 4-option distractor review) in `src/boe_study_agent/web/static/views/exam.js`
- [x] T007 [P] [US3] Implement **Progreso y Repaso** view (KPI cards, weighted AGE C1 readiness, INAP block bars, per-law table, responsive weak-spots table, one-click review launch) in `src/boe_study_agent/web/static/views/progress.js`
- [x] T008 [P] [US4] Implement **Temario y PDFs** view (upload form, whitelisted folder ingest buttons, live polled job progress bar, filterable active/historical documents table with BOE/Alcance/Privados badges) in `src/boe_study_agent/web/static/views/corpus.js`
- [x] T009 Wire view routing, shared health/corpus refresh, and cross-view transitions (e.g., Weak-Spot Review -> Exam view) in `src/boe_study_agent/web/static/app.js` (depends on T004–T008)

---

## Phase 3: Verification & Live Browser Polish

- [x] T010 Add automated UI route and static security contract tests (HTTP 200 on `/` and `/static/*`, zero `innerHTML`/`outerHTML`/`insertAdjacentHTML`/`eval(`, zero API-key inputs) in `tests/unit/test_web_ui_security_and_routes.py`
- [x] T011 Run `uv run ruff check .`, full `uv run pytest -v`, and verify the live Web UI visually on `http://localhost:8000/` across all 4 views in light & dark themes
