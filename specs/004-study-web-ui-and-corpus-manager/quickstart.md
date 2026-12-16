# Quickstart Validation Guide: Spec 004

**Feature**: `004-study-web-ui-and-corpus-manager`

## 1. Automated Verification

```powershell
uv run ruff check .
uv run pytest -v
```

Expected: Static UI delivery tests, zero-`innerHTML` security test, zero-API-key-input test, and
all Spec 001–003 tests pass cleanly.

## 2. Live Browser Session

```powershell
docker compose up -d
uv run boe-agent serve --port 8000
```

Open `http://localhost:8000/` in a browser and verify:
1. Header displays active model (`qwen2.5:7b-instruct`), `bge-m3`, `postgres` checkpointer, and
   indexed document/chunk counts.
2. **Tutor Legal**: ask a multi-turn question on Block `B3`, expand verified citation excerpt and
   LangGraph execution trace, and inspect the Mermaid topology.
3. **Tests y Simulacros**: run a Practice quiz (immediate feedback + 4-option explanations) and a
   Supuesto Práctico (case narrative + submit with INAP `/50` & `/10` score).
4. **Progreso y Repaso**: verify weighted AGE C1 readiness, block bars, weak-spots table, and
   one-click "Repasar puntos débiles".
5. **Temario y PDFs**: inspect active documents and test live polled ingestion progress.
