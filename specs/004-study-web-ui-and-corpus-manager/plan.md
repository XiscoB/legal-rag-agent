# Implementation Plan: Zero-Build Study Web UI and Corpus Manager

**Branch**: `004-study-web-ui-and-corpus-manager` | **Date**: 2026-12-16 | **Spec**: [spec.md](spec.md)

## Summary

Build a calm, high-contrast Spanish study workspace served directly by FastAPI at `GET /` and
`/static/*` using zero-build vanilla HTML, modern CSS (`color-scheme: light dark`, `light-dark()`,
`@container` responsive tables), and modular ES JavaScript with zero `innerHTML` sinks. Integrate
all 4 study workflows (**Tutor Legal**, **Tests y Simulacros**, **Progreso y Repaso**, and
**Temario y PDFs**) directly against the existing `/api/v1/*` endpoints.

## Technical Context

**Language/Version**: HTML5, Modern CSS, Vanilla ES Modules (browser-native), Python 3.12 FastAPI

**Primary Dependencies**: FastAPI `StaticFiles` / `FileResponse` (zero new Python or Node dependencies)

**Testing**: `pytest` (FastAPI `TestClient` route + static XSS/security contract tests) + live browser visual verification

## Constitution Check

- [x] **I & II. Grounding & Exact Citations**: Tutor view highlights `GROUNDED` vs `ABSTAINED` states and exposes expandable verified BOE citations with page ranges and excerpts.
- [x] **III. LangGraph Traceability**: Collapsible per-turn LangGraph node trace inspector + live Mermaid graph viewer.
- [x] **VI & VII. Local-First & Copyright Hygiene**: Zero API key inputs; clear visual separation between `BOE Oficial`, `Alcance`, and `Apuntes Privados` (`user_docs/`).
- [x] **VIII. Zero-Build UI Security**: Zero Node build step, zero `innerHTML`, light/dark mode, and automated static security tests.

## Complexity Tracking

No constitution violations and zero new dependencies.
