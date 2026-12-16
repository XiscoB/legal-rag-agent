# Quickstart Validation Guide: Spec 002

**Feature**: `002-langgraph-tutor-and-grounding`

## 1. Offline Verification (No Docker, No Ollama)

```powershell
uv run ruff check .
uv run pytest -m "not integration" -v
```

Expected: All Spec 001 + Spec 002 unit/graph/citation-verifier/API contract tests pass using `MemorySaver`, `MockEmbeddingClient`, and `MockChatClient`.

## 2. Live PostgreSQL 16 (`5435`) + Checkpointer Integration

```powershell
docker compose up -d
uv run pytest -m integration -v
```

Expected: Verifies `PostgresSaver` multi-turn checkpoint persistence across graph restarts, `agent_runs` trace storage, and FastAPI `/api/v1/tutor/chat` end-to-end.

## 3. Live Local Study Session (Ollama `bge-m3` + `qwen2.5:7b-instruct`)

```powershell
uv run boe-agent ask "¿Cuál es el plazo para interponer el recurso de alzada contra un acto expreso?" --block B3 --thread demo-1
uv run boe-agent ask "¿Y cuál es el plazo máximo para resolverlo?" --block B3 --thread demo-1
uv run boe-agent serve --port 8000
```

Inspect OpenAPI docs at `http://localhost:8000/docs` and Mermaid topology at `GET /api/v1/graph/mermaid`.
