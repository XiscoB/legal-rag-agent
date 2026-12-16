# Research & UI Design Decisions: Spec 004

**Feature**: `004-study-web-ui-and-corpus-manager`
**Date**: 2026-12-16

## 1. Zero-Build Modular Vanilla ES Modules + FastAPI Static Serving

- **Decision**: Serve `src/boe_study_agent/web/index.html` at `GET /` and mount
  `src/boe_study_agent/web/static/` at `/static` using FastAPI `StaticFiles` and `FileResponse`.
  Organize client-side JS into clean native ES modules (`dom.js`, `api.js`, `theme.js`, `app.js`,
  plus view modules `tutor.js`, `exam.js`, `progress.js`, `corpus.js`).
- **Rationale**: Zero Node/npm/Vite overhead, instant startup via `boe-agent serve`, and cleanly
  separated modules easy to inspect in a portfolio repo.

## 2. Modern Light/Dark Color Scheme (`color-scheme` + `light-dark()`)

- **Decision**: Follow Modern Web Guidance for dark mode toggles:
  - `<meta name="color-scheme" content="light dark">` in `<head>` with a 3-line synchronous FOUC
    prevention `<script>` right after it reading `localStorage.getItem("color-scheme")`.
  - Reflect override in CSS via `:root:has(> head > meta[name="color-scheme"][content="dark"])` and
    `[content="light"]`, defining design tokens cleanly with CSS `light-dark(lightVal, darkVal)`
    (high-contrast calm slate/navy palette comfortable for multi-hour legal reading).
  - Two-state header toggle that clears `localStorage` when matching the system preference and
    listens to `window` `storage` events for cross-tab sync.

## 3. Zero-`innerHTML` Safe DOM Construction

- **Decision**: Provide a tiny `dom.js` helper (`el(tag, attrs, children)`, `clear(node)`,
  `badge(text, variant)`) built exclusively on `document.createElement` and `textContent`. Enforce
  with an automated pytest security scan across `src/boe_study_agent/web/` failing if any
  `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, or `eval(` appears.

## 4. Accessible Navigation, Tables & Feedback

- **Decision**:
  - Top-level 4 views use `<nav aria-label="Áreas de estudio">` with `<button aria-current="page">`
    (never misusing ARIA `tablist` for app-level view navigation) and underline border indicator
    (not color alone, WCAG 1.4.1).
  - Weak-spots and indexed-documents tables use `.table-wrapper` (`tabindex="0"`, `role="region"`,
    `container-type: inline-size`) with sticky headers and `@container (width < 640px)` stacked
    cards.
  - Exam feedback communicates correctness with both iconography (`✓` / `✗` / `—`), text badge, and
    border color so colorblind users and Forced Colors Mode work cleanly.
