# MarginPilot

A "Talk to Data" agent for pricing, margin and demand analytics on tyre sales. Ask a question in plain
language; MarginPilot answers with numbers computed by tested Python tools, checks every number in the answer
against those tools, and waits for a person to approve before a report goes out.

All data is synthetic, with known scenarios planted so every answer can be checked.

## What it does

- **Explains margin changes**: splits a change into volume, mix, price, FX and cost effects that add up exactly.
- **Measures price sensitivity**: fixed-effects price elasticity per brand tier, with price what-ifs.
- **Forecasts demand**: weekly units per region and segment, with an 80% range; the best model per series is
  chosen by backtest and must beat "same week last year". A monitoring job flags when the model needs
  retraining.
- **Finds problems in the data**: mis-keyed prices, impossible discounts and data-quality defects.
- **Answers policy questions** from a small knowledge base, with cited passages, or says "not covered".
- **Runs safe SQL** as a read-only database role, behind a query guard and a time limit.

## How it works

```mermaid
flowchart LR
    Q([question]) --> R{router}
    R -->|missing details| C[/ask the user/] --> R
    R --> A[analyst model]
    A <-->|tool calls| T[tested Python tools<br/>over Postgres]
    A --> V{every number<br/>traced to a tool?}
    V -->|no, up to 2 retries| A
    V -->|yes| ANS([answer with sources])
    V -->|report| P[/approver signs off/] --> PUB([published report])
```

The language model routes the question, picks tools and writes the answer; it never computes numbers itself.
Roles come from API keys and are enforced in code, not by the model. Details: [docs/architecture.md](docs/architecture.md).

## Results on the synthetic data

| Area | Result |
|---|---|
| Demand forecast | WAPE 3.1% (Ensemble of LightGBM and MSTL) vs 4.9% for the seasonal-naive baseline; 4 rolling windows of 12 weeks |
| Forecast ranges | 80% ranges held 79% of actual weeks in checks at four past dates |
| Price elasticity | Planted values recovered within 0.05 (premium −0.85, mid −1.29, budget −2.01) |
| Price anomalies | 15 of 15 planted errors found, no false alarms |
| Agent evaluation | 8 of 49 cases run so far on the current model, all passed; [docs/eval_report.md](docs/eval_report.md) |

Synthetic data is cleaner than real sales; see [docs/limitations.md](docs/limitations.md).

## Tech stack

LangGraph, FastAPI (server-sent events), React + TypeScript, PostgreSQL 16 with pgvector, StatsForecast,
MLForecast + LightGBM, statsmodels, MLflow, Sentence Transformers, Docker Compose. Models are reached through
OpenRouter and can be swapped in `.env`.

## Quick start

Requirements: Docker Desktop.

```bash
cp .env.example .env    # fill in OPENROUTER_API_KEY, the LLM_*_MODEL ids and API_KEYS
docker compose up -d --build
docker compose run --rm api python -m marginpilot.datagen.load   # synthetic data, first run only
docker compose run --rm api python -m marginpilot.rag.store      # policy embeddings, first run only
```

Open http://localhost:8080 and sign in with a key from `API_KEYS`. Local development, the CLI, the HTTP API,
evaluation runs and forecast training: [docs/usage.md](docs/usage.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/marginpilot/agent` | LangGraph graph: router, analyst loop, forecast subgraph, validator, approvals |
| `src/marginpilot/tools`, `analytics` | Agent tools and the tested analytics behind them |
| `src/marginpilot/guards`, `warehouse.py` | SQL guard, grounding checks, read-only data access |
| `src/marginpilot/api`, `frontend/` | FastAPI service and React app |
| `src/marginpilot/rag`, `knowledge/` | Policy knowledge base and hybrid search |
| `src/marginpilot/datagen` | Synthetic data generator with planted scenarios |
| `src/marginpilot/evaluation`, `eval/` | Evaluation suite (49 cases with known answers) |
| `src/marginpilot/pipelines` | Forecast training and monitoring with MLflow |
| `tests/` | Unit and integration tests |

## Documentation

- [Architecture](docs/architecture.md): components, agent graph, tools, analytics, data, design decisions
- [Usage](docs/usage.md): running, developing, API, evaluation, forecast training
- [Limitations, risks and usage guidelines](docs/limitations.md)
- [Evaluation report](docs/eval_report.md)
