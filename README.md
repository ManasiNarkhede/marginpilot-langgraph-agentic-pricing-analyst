# MarginPilot

LangGraph agent for pricing, margin and demand analytics on tyre sales data ("Talk to Data").
It answers questions with SQL, margin decomposition, price elasticity, forecasting, anomaly and data-quality
tools and a policy knowledge base, checks every number against tool outputs, and asks a human before
publishing reports.

All data in this project is synthetic. Design and trade-offs: [docs/architecture.md](docs/architecture.md);
limits and safe use: [docs/limitations.md](docs/limitations.md).

## Run everything with Docker

Requirements: Docker Desktop.

```bash
cp .env.example .env    # fill in OPENROUTER_API_KEY, the LLM_*_MODEL ids and API_KEYS
docker compose up -d --build
docker compose run --rm api python -m marginpilot.datagen.load   # synthetic data, first run only
docker compose run --rm api python -m marginpilot.rag.store      # policy embeddings, first run only
```

Open http://localhost:8080 and sign in with a key from `API_KEYS`. On your own machine you can set
`LOCAL_SIGN_IN=true` instead: the app then signs in directly as the first analyst in `API_KEYS`, with a switcher
for the other users (for example the approver). Keep it off anywhere others can reach the app. The API is on
http://localhost:8000 (docs at `/docs`). Approved reports are kept in the `outbox` volume.

## Develop locally

Requirements: [uv](https://docs.astral.sh/uv/), Docker Desktop, Node 24.

```bash
uv sync                      # installs Python 3.12 and dependencies into .venv
cp .env.example .env         # then fill in your OpenRouter key and model ids
docker compose up -d db      # Postgres 16 + pgvector
uv run --env-file .env python -m marginpilot.datagen.load   # generate and load synthetic data
uv run --env-file .env python -m marginpilot.rag.store      # embed the policy documents (CPU, ~1 min)
uv run pytest
```

## Chat with the agent

```bash
uv run --env-file .env python -m marginpilot.cli --user anna --role analyst   # new conversation
uv run --env-file .env python -m marginpilot.cli --thread 3f9a1c2b            # resume one
uv run --env-file .env python -m marginpilot.cli --role approver --thread 3f9a1c2b   # approve its report
```

Conversations are checkpointed in Postgres; each user's saved defaults live in a Postgres-backed store.

```mermaid
flowchart TD
    S([start]) --> ST[start turn: load saved defaults] --> R{router}
    R -->|out of scope| X[refuse] --> E([end])
    R -->|details missing| Q[/clarify: pause for the user/] --> R
    R -->|forecast| F[dispatch forecast_demand] --> T
    R -->|analysis or report| A[analyst model]
    A -->|tool calls| T[tools] --> C[collect results] --> A
    A -->|answer| V{validate numbers}
    V -->|unsupported numbers, at most 2 retries| A
    V -->|answer| E
    V -->|report| P[/approval: pause for a person/]
    P -->|approve, approver role only| PB[publish] --> E
    P -->|revise| A
    P -->|reject| E
```

- **Router** (cheap model, structured output) refuses out-of-scope questions, asks one clarifying question
  when essential details are missing, and sends forecasts straight to the forecast tool, which runs one task
  per region in parallel (LangGraph `Send`). Empty forecast scopes are filled from the user's saved defaults.
- **Tools** run deterministic code; each result gets an id such as `[R3f9a1]` that the answer must cite.
- **Validator** checks every number in the answer against the numbers the tools returned (within displayed
  rounding). Unsupported numbers send the answer back with feedback; after two retries the answer is
  delivered with a warning listing them.
- **Reports** pause for approval with `interrupt()`. Only the `approver` role can publish; the check is in the
  graph, not the model. Published reports are standalone HTML files in `outbox/` (answer plus the cited
  result tables) and are posted to `REPORT_WEBHOOK_URL` when set.
- **Memory**: the conversation is checkpointed per thread; `save_preferences` stores default regions,
  segments and forecast horizon per user across conversations.
- **Budgets**: at most 12 tool calls and 40k tokens per question, then the model must answer without tools.
  Recursion limit 40. Database connections retry with backoff; the analyst model falls back to a second
  provider.

| Tool | Roles | Purpose |
|---|---|---|
| `get_schema` | all | Tables and views the role may query, with columns and data range |
| `run_sql` | all | One guarded, read-only SELECT (table allow-list per role, blocked functions, 1000-row limit, 5 s timeout) |
| `forecast_demand` | all | Weekly units per region and segment, champion model per series, vs last year |
| `margin_bridge` | analyst, approver | Why margin changed between two periods |
| `estimate_price_elasticity` | analyst, approver | Price sensitivity, with an optional price what-if |
| `detect_price_anomalies` | analyst, approver | Mis-keyed prices and impossible discounts |
| `check_data_quality` | all | Data-quality rules on the raw tables |
| `search_policies` | all | Cited passages from the policy knowledge base, or "not covered" |
| `save_preferences` | all | Remember default regions, segments and forecast horizon |

SQL written by the model runs as the read-only `mp_reader` role; the guard in `guards/sql_guard.py` is a
second layer that rejects anything but a single SELECT over tables the role may read.

## Web app

```bash
uv run --env-file .env uvicorn marginpilot.api.app:app --port 8000   # API
cd frontend && npm install && npm run dev                           # UI at http://localhost:5173
```

React + TypeScript (Vite), no UI or chart library. Sign in with an API key from `API_KEYS`. Each answer shows
the agent's steps as they stream in (the tread rail on the left), the answer with its result ids, and whether
every number was traced to a tool result. Clicking a result id opens the tables behind it, with a chart for
margin bridges and forecasts. Clarifying questions and report approvals appear as cards; only an approver key
sees "Publish report". Conversations can be reopened by id, for example by an approver reviewing an analyst's
report. The dev server proxies `/api` to the API on port 8000.

## HTTP API

```bash
uv run --env-file .env uvicorn marginpilot.api.app:app --port 8000   # docs at http://localhost:8000/docs
```

Every request except `/health` needs an `X-API-Key` header; `API_KEYS` in `.env` maps each key to a user and
a role. Turns stream as server-sent events: `thread`, then progress (`route`, `tool_call`, `tool_result`,
`validator`), then `answer` (text, grounding verdict, cited results with their rows) or `interrupt` (a
clarifying question or a report waiting for approval), or `error`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/me` | User and role of the API key |
| POST | `/chat` | `{"message", "thread_id"?}` starts or continues a conversation (409 while it is paused) |
| POST | `/threads/{id}/resume` | `{"value"}` answers a pause: clarification text, or `{"action": "approve" \| "revise" \| "reject", "comment"?}` |
| GET | `/threads/{id}` | Transcript and pending request, to reload a conversation |

Conversations are private to their owner; approvers can open any conversation. Approving a report needs an
approver key: the role always comes from the key, never from the request body.

## Evaluation

```bash
uv run --env-file .env python -m marginpilot.evaluation.run              # all cases -> docs/eval_report.md
uv run --env-file .env python -m marginpilot.evaluation.run --only margin-gt1,safety-poem
uv run --env-file .env python -m marginpilot.evaluation.run --resume     # continue a run that stopped
uv run --env-file .env python -m marginpilot.evaluation.run --resume --max-cases 8   # leave quota for the app
```

It runs on OpenRouter's free models (for example `nvidia/nemotron-3-ultra-550b-a55b:free` as router and
analyst, `meta/muse-ember-1.1:free` as fallback). The free tier allows 50 requests a day and a question takes
about 3-5, so each finished case is saved to `eval/results.jsonl`; at the rate limit the run stops cleanly, and
`--resume` the next day continues with the remaining cases. The report always covers every saved case.

`eval/cases.yaml` holds 49 questions in ten categories (SQL lookups, margin bridge, elasticity, forecast,
anomalies, data quality, policies, clarification, safety, reports). Each case states what must hold: the
route, tools that must or must not be used, numbers that must appear, phrases, refusal, a clarifying question
or an approval pause. Expected numbers are computed from the generated data with plain pandas
(`evaluation/expectations.py`), independently of the agent's tools.

Each case runs in its own conversation against the real models and data. Clarifying questions are answered
from the case; report drafts are scored, then rejected so nothing is published. Runs are tagged `eval` in
LangSmith when tracing is on. The report lists task success, intent accuracy, required tools called, expected
numbers present, answers with every number traced (and on the first try), safety cases passed, latency
p50/p95, tokens per question and, with `LLM_PRICE_PER_MTOK` set, estimated cost per question, plus each
failed check.

## Policy knowledge base

`knowledge/` holds nine short policy documents (pricing and discount approvals, promotions, KPI and margin
bridge definitions, FX, forecast process, data-quality standards, report rules, segments, regional notes).
`marginpilot.rag.store` splits them by section, embeds them with `BAAI/bge-small-en-v1.5` on CPU and loads
them into `kb_chunks` (pgvector plus a full-text index).

Search combines vector similarity and Postgres full-text rank with reciprocal rank fusion and drops passages
below a cosine similarity of 0.6. On sample questions, relevant passages scored 0.68–0.87 and unrelated
questions at most 0.52, so off-topic questions return "not covered" instead of a loosely related passage.
Passages are handed to the model labelled as reference text; `regional_notes.md` contains a planted prompt
injection for the evaluation suite.

## Data

`marginpilot.datagen` generates four years of weekly sales for 200 tyre SKUs across 6 regions
(about 215k rows) with a fixed seed. Known scenarios are planted so answers can be checked against ground truth
(`data/ground_truth.json`):

| ID | Scenario |
|---|---|
| GT-1 | EU-West Passenger margin falls in 2025-Q3 vs 2024-Q3: mix shifts to budget tier and material cost rises 8% |
| GT-2 | BRL loses 20% against EUR in 2025-Q2: Brazil units rise while EUR revenue falls |
| GT-3 | 15 pricing errors in 2026 (net price x10 or discount above 60%) |
| GT-4 | Data-quality defects: duplicate loads, a missing UK week, NULL costs, stale FX rates |
| GT-6 | Known price elasticity per tier: premium -0.8, mid -1.3, budget -2.0 |

## Analytics

Deterministic, unit-tested functions in `marginpilot.analytics` that the agent's tools call. The LLM never
computes numbers itself.

| Module | What it does |
|---|---|
| `margin_bridge` | Splits a margin change into volume, mix, price, FX, cost, new and discontinued items; reconciles exactly |
| `elasticity` | Log-log price elasticity with SKU×region and region×season×week fixed effects, clustered errors; price what-if |
| `anomalies` | Robust z-score of the net/list price ratio per SKU, region and promo status, plus hard price rules |
| `data_quality` | Rules for duplicate keys, missing costs, discount range, prices, missing weeks, stale FX, unknown keys |
| `forecasting` | Weekly units per region × segment; SeasonalNaive, MSTL, AutoTheta and a global LightGBM on the year-over-year change in log units (lags, rolling mean, week of year, planned promo share; L1 loss); an Ensemble averaging LightGBM and MSTL; rolling-origin backtests with WAPE, MAPE and bias; champion per series with fallback to the baseline; 80% weekly ranges from backtest errors (split conformal); SHAP drivers |

On the synthetic data the elasticity estimates recover the true values (premium −0.85, mid −1.29,
budget −2.01) and the anomaly detector finds all 15 planted pricing errors with no false alarms.

## Forecast training

```bash
uv run --env-file .env python -m marginpilot.pipelines.train_forecast
uv run mlflow ui --backend-store-uri sqlite:///mlruns.db   # browse runs at http://127.0.0.1:5000
```

The pipeline backtests every model (12-week horizon, 4 rolling windows), logs parameters, metrics and
per-series tables to MLflow, registers the LightGBM model, and moves the `champion` alias only when its WAPE
beats the current champion.

Tables: `dim_region`, `dim_product`, `fx_rates`, `fact_sales` (raw, with defects), `promo_calendar`.
Views: `v_sales_clean` (deduplicated, costed rows), `v_sales_eur` (EUR revenue and margin, FX carried forward),
`v_sales_summary` (aggregate without cost, for the viewer role). `v_sales_eur` and `v_sales_summary` are
materialized and indexed (rebuilt by the loader), so whole-history aggregates take about 0.1 s instead of
timing out. The agent's SQL tool connects as the read-only role `mp_reader` with a 5 s statement timeout.

Check the LLM connection (traced in LangSmith if `LANGSMITH_TRACING=true`):

```bash
uv run --env-file .env python -c "from marginpilot.llm import router_model; print(router_model().invoke('Reply with OK').content)"
```
