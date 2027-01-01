# job-agent (Omnichannel Job Hunting Agent)

An omnichannel AI job discovery and human-in-the-loop (HITL) application agent built with **LangGraph**, **PostgreSQL + pgvector**, **Redis**, **Playwright**, and **LiteLLM** (local Ollama by default, with optional Gemini or cloud LLM overrides).

## Architecture

1. **Multi-source ingestion (`src/job_agent/connectors/`)** — collects job postings from Greenhouse, Lever, Ashby, Hacker News, Reddit, Gmail alerts, and Telegram channels.
2. **Normalization, filtering & deduplication (`src/job_agent/pipeline/`, `src/job_agent/db/`)** — filters against constraints in `config/master_profile.yaml`, computes content hashes, and detects semantic duplicates using 768-dim `pgvector` embeddings.
3. **LangGraph HITL workflow (`src/job_agent/graphs/apply_graph.py`)** — prepares tailored applications and persists state with `PostgresSaver`, pausing at a human-in-the-loop `interrupt` gate before any external submission or email dispatch.
4. **Safe executors (`src/job_agent/executor/`)** — Playwright-based ATS form filler (`--dry-run` enforced from CLI), Q&A memory backed by `pgvector`, optional vision verification of screenshots, and Gmail draft creation.
5. **Health API (`src/job_agent/api/main.py`)** — FastAPI service exposing `GET /health` to verify PostgreSQL and Redis connectivity.

## Supported Connectors

- `greenhouse` — Greenhouse job boards
- `lever` — Lever job boards
- `ashby` — Ashby job boards (alias `lever_ashby` selects both `lever` and `ashby`)
- `hn` — Hacker News "Who is hiring?" threads
- `reddit` — Configured subreddits via `asyncpraw`
- `gmail` — Gmail job-alert search queries (requires one-time OAuth)
- `telegram` — Public/subscribed Telegram channels via Telethon

## Quick Start

### 1. Start backing services

```bash
docker compose up -d
```

Starts `pgvector/pgvector:pg16` (port `5432`) and `redis:7-alpine` (port `6379`).

### 2. Install dependencies & configure

```bash
cp .env.example .env
uv sync --dev
```

Edit `config/master_profile.yaml` (replace placeholder identity, projects, and standard answers) and `config/sources.yaml`.

### 3. Apply database schema

```bash
psql "postgresql://jobagent:jobagent@localhost:5432/jobagent" -f migrations/001_init.sql
```

### 4. Run an offline mock ingestion pass

```bash
uv run python -m job_agent ingest --once --mock
```

### 5. Run the FastAPI health server

```bash
uv run uvicorn job_agent.api.main:app --reload
```

## CLI Commands

```bash
# Ingest from specific connectors (or omit --sources for all)
uv run python -m job_agent ingest --once --sources greenhouse,hn --since-days 14 --limit 50

# Fill an ATS form in dry-run mode (never clicks final Submit)
uv run python -m job_agent fill-form --url "<ats-url>" --ats greenhouse --resume ./resume.pdf --dry-run

# Run Graph A up to the HITL approval gate (dry-run by default)
uv run python -m job_agent run-graph-a --limit 5 --dry-run

# Resume a paused Graph A thread after review
uv run python -m job_agent resume-graph-a --job-id "<job-id>" --action approve --note "Optional cover note"

# One-time Gmail OAuth setup (requires a browser)
uv run python -m job_agent auth-gmail
```

## Configuration

Local Ollama is the default LLM/embedding provider via `litellm` (zero API cost):

- `OLLAMA_API_BASE` — default `http://localhost:11434`
- `LLM_FAST_MODEL` — default `ollama_chat/qwen2.5:7b`
- `LLM_SMART_MODEL` — default `ollama_chat/qwen2.5:7b`
- `LLM_VISION_MODEL` — default `ollama_chat/qwen2.5vl:7b`
- `EMBEDDING_MODEL` — default `ollama/nomic-embed-text` (768-dim)
- Optional cloud override: set `LLM_FAST_MODEL` / `LLM_API_KEY` (e.g., `gemini/gemini-2.5-flash`; install `uv sync --extra gemini` for the native SDK).

See `.env.example` for optional Telegram, Reddit, and Gmail credential paths.

## Running Tests

The test suite uses PostgreSQL (`pgvector`), Redis, and Playwright Chromium:

```bash
docker compose up -d
uv run playwright install chromium
uv run pytest -v
```

To run the offline schema validation tests without backing services:

```bash
uv run pytest tests/test_schemas.py -v
```

## License

MIT — see [LICENSE](LICENSE).
