# MarginPilot

LangGraph agent for pricing, margin and demand analytics on tyre sales data ("Talk to Data").
It answers questions with SQL, margin decomposition, forecasting, anomaly and data-quality tools,
checks every number against tool outputs, and asks a human before publishing reports.

All data in this project is synthetic.

> Status: in development.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), Docker Desktop.

```bash
uv sync                      # installs Python 3.12 and dependencies into .venv
cp .env.example .env         # then fill in your OpenRouter key and model ids
docker compose up -d db      # Postgres 16 + pgvector
uv run pytest
```

Check the LLM connection (traced in LangSmith if `LANGSMITH_TRACING=true`):

```bash
uv run --env-file .env python -c "from marginpilot.llm import router_model; print(router_model().invoke('Reply with OK').content)"
```
