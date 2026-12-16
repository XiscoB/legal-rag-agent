# Quickstart Validation Guide: Spec 001

**Feature**: `001-legal-pdf-ingestion-and-hybrid-rag`

## 1. Prerequisites

- Python 3.12 managed with `uv` (`uv sync --python 3.12`)
- Docker running locally for PostgreSQL 16 + `pgvector` on port **`5435`**
- Optional for live local embeddings: Ollama running with `bge-m3` (`ollama pull bge-m3`)

## 2. Offline Verification (No Docker, No Ollama, No API Keys)

```powershell
uv run ruff check .
uv run pytest -m "not integration"
```

Expected: All unit and contract tests (PDF cleaner, TOC stripping, Spanish legal chunker, RRF fusion, adaptive HTTP 400 fallback, parser adapter, mock ingestion) pass with 0 errors.

## 3. PostgreSQL Integration Verification (Port 5435)

```powershell
docker compose up -d
uv run boe-agent init-db
uv run pytest -m integration
```

Expected: Schema initializes cleanly on `localhost:5435/boe_study`, idempotent ingestion skips duplicate SHA-256 files, multi-block deduplication merges `blocks[]`, version superseding flips `vigente = false -> true`, and accent-insensitive hybrid RRF search passes all assertions.

## 4. Dry-Run Inspection & Real Corpus Ingestion

Inspect chunking quality on a real consolidated BOE PDF without calling Ollama:

```powershell
uv run boe-agent inspect-pdf "data/boe_pdfs/5. B3 - Procedimiento (39 + 40)/BOE-A-2015-10565-consolidado.pdf" --max-chunks 8
```

Ingest the committed lightweight public BOE sample corpus (with Ollama or `--mock-embeddings`):

```powershell
uv run boe-agent ingest sample_docs
uv run boe-agent stats
uv run boe-agent search "plazo recurso de alzada acto expreso Ley 39/2015" --top-k 5
```

Ingest your full local block-organized BOE directory (`data/boe_pdfs/`):

```powershell
uv run boe-agent ingest data/boe_pdfs
```
