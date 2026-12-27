# AGENTS.md — Omnichannel Job Hunting Agent

## Hard Architecture Rules
- **100% Python 3.12+** managed with `uv` (`pyproject.toml`, `uv.lock`). No Node.js or Go services.
- **LLM access:** use `litellm` only (`acompletion` / `aembedding`), 100% local by default via Ollama:
  - text/JSON: `ollama_chat/qwen2.5:7b` · embeddings (768-dim): `ollama/nomic-embed-text` · vision: `ollama_chat/qwen2.5vl:7b`
  - Always use the `ollama_chat/` prefix (never `ollama/`) for chat/structured outputs; `ollama/` is for embeddings only.
  - Models are swappable via `.env` (`LLM_FAST_MODEL`, `LLM_SMART_MODEL`, `LLM_VISION_MODEL`, `EMBEDDING_MODEL`, `LLM_API_KEY`) to use cloud models; the code must stay provider-agnostic.
  - Always enforce Pydantic `response_format` schemas and validate output; retry (max 2) on malformed JSON.
- **Orchestration:** LangGraph with `langgraph-checkpoint-postgres` (`PostgresSaver`). Never build free-roaming infinite ReAct loops.
- **Database:** PostgreSQL 16 + `pgvector` (`SQLAlchemy 2.0` async + `asyncpg`) and Redis 7 (`arq`) for background queues.
- **Anti-Ban & Safety:**
  - NEVER scrape LinkedIn with Playwright. Ingest LinkedIn only via Gmail job-alert email parsing.
  - Wrap all web/Playwright connectors with `aiolimiter` rate limits and a persistent Chromium profile.
  - Every external application submission and outgoing email MUST pass a LangGraph `interrupt()` Telegram HITL gate.
  - Enforce a 90-day unique cooldown on `(company_norm, role_norm)`.
- **Zero-Hallucination Tailoring:** Never let the LLM invent projects, dates, or metrics. It may only select/rank verified IDs from `config/master_profile.yaml`.
- **Verification:** Every milestone must include `pytest` unit/integration tests and a runnable CLI or `--dry-run` smoke test before marking complete.
