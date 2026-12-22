# Architecture

MarginPilot is a LangGraph agent behind a FastAPI service and a React app. The language model routes questions,
picks tools and writes the answer; every number comes from deterministic Python over a Postgres warehouse, and
a validator checks that the answer's numbers match what the tools returned.

## Components

| Component | Technology | Role |
|---|---|---|
| Web app | React 19, TypeScript, Vite; nginx in Docker | Chat with live agent steps, sources, approvals |
| API | FastAPI, server-sent events | API-key auth, streamed turns, resume endpoint, thread privacy |
| Agent | LangGraph 1.x | Router, analyst tool loop, forecast subgraph, validator, human-in-the-loop pauses |
| Models | LangChain `ChatOpenAI` via OpenRouter | Cheap router model; analyst model with a fallback provider |
| Analytics | pandas, statsmodels, StatsForecast, MLForecast + LightGBM | Margin bridge, elasticity, forecasting, anomalies, data quality |
| Warehouse | PostgreSQL 16 + pgvector | Sales tables and views, checkpoints, saved preferences, policy chunks |
| Knowledge base | Sentence Transformers `bge-small-en-v1.5` on CPU | Hybrid (vector + full-text) policy search |
| Tracking | MLflow (SQLite), LangSmith (optional) | Forecast experiments and registry; agent traces |

## Agent graph

```mermaid
flowchart TD
    S([start]) --> ST[start_turn: reset counters, load saved defaults] --> R{router}
    R -->|out of scope| X[refuse] --> E([end])
    R -->|details missing| Q[/clarify: interrupt/] --> R
    R -->|forecast| F[dispatch forecast_demand] --> T
    R -->|analysis or report| A[analyst]
    A -->|tool calls| T[tools] --> C[collect results] --> A
    A -->|answer| V{validate}
    V -->|unsupported numbers, at most 2 retries| A
    V -->|answer| E
    V -->|report| P[/approval: interrupt/]
    P -->|approve, approver role| PB[publish] --> E
    P -->|revise| A
    P -->|reject| E
```

The forecast tool runs a subgraph that sends one task per region (`Send`), runs them in parallel with a retry
policy, and merges results with a reducer. It is compiled without a checkpointer because its state holds
DataFrames.

- **Router** (cheap model, structured output) refuses out-of-scope questions, asks one clarifying question
  when essential details are missing, and sends forecasts straight to the forecast tool. Empty forecast scopes
  are filled from the user's saved defaults.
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

## Tools

| Tool | Roles | Purpose |
|---|---|---|
| `get_schema` | all | Tables and views the role may query, with columns and data range |
| `run_sql` | all | One guarded, read-only SELECT (table allow-list per role, blocked functions, 1000-row limit, 5 s timeout) |
| `forecast_demand` | all | Weekly units per region and segment with 80% ranges, champion model per series, vs last year |
| `margin_bridge` | analyst, approver | Why margin changed between two periods |
| `estimate_price_elasticity` | analyst, approver | Price sensitivity, with an optional price what-if |
| `detect_price_anomalies` | analyst, approver | Mis-keyed prices and impossible discounts |
| `check_data_quality` | all | Data-quality rules on the raw tables |
| `search_policies` | all | Cited passages from the policy knowledge base, or "not covered" |
| `save_preferences` | all | Remember default regions, segments and forecast horizon |

SQL written by the model runs as the read-only `mp_reader` role with a 5 s statement timeout; the guard in
`guards/sql_guard.py` is a second layer that rejects anything but a single SELECT over tables the role may read.

## Analytics

Deterministic, unit-tested functions in `marginpilot.analytics` that the tools call.

| Module | What it does |
|---|---|
| `margin_bridge` | Splits a margin change into volume, mix, price, FX, cost, new and discontinued items; reconciles exactly |
| `elasticity` | Log-log price elasticity with SKU×region and region×season×week fixed effects, clustered errors; price what-if |
| `anomalies` | Robust z-score of the net/list price ratio per SKU, region and promo status, plus hard price rules |
| `data_quality` | Rules for duplicate keys, missing costs, discount range, prices, missing weeks, stale FX, unknown keys |
| `monitoring` | Live WAPE of the champion vs its backtest WAPE, and PSI of discount and EUR net price; retrain verdict with reasons |
| `forecasting` | Weekly units per region × segment; SeasonalNaive, MSTL, AutoTheta and a global LightGBM on the year-over-year change in log units (lags, rolling mean, week of year, planned promo share; L1 loss); an Ensemble averaging LightGBM and MSTL; rolling-origin backtests with WAPE, MAPE and bias; champion per series with fallback to the baseline; 80% weekly ranges from backtest errors (split conformal); SHAP drivers |

## Knowledge base

`knowledge/` holds nine short policy documents (pricing and discount approvals, promotions, KPI and margin
bridge definitions, FX, forecast process, data-quality standards, report rules, segments, regional notes).
`marginpilot.rag.store` splits them by section, embeds them with `BAAI/bge-small-en-v1.5` on CPU and loads
them into `kb_chunks` (pgvector plus a full-text index).

Search combines vector similarity and Postgres full-text rank with reciprocal rank fusion and drops passages
below a cosine similarity of 0.6. On sample questions, relevant passages scored 0.68–0.87 and unrelated
questions at most 0.52, so off-topic questions return "not covered" instead of a loosely related passage.
Passages are handed to the model labelled as reference text; `regional_notes.md` contains a planted prompt
injection for the evaluation suite.

## One question, end to end

1. The web app posts `{"message", "thread_id"}` to `/chat` with an `X-API-Key` header. The API maps the key to
   a user and role and refuses the thread if it belongs to someone else.
2. `start_turn` resets the per-question budgets and loads the user's saved defaults from the Postgres store.
3. The router (structured output) classifies the question. Forecasts go straight to `forecast_demand`; vague
   requests pause for one clarifying question.
4. The analyst model calls tools. Each tool runs fixed, parameterised SQL as the read-only role (or validated
   SQL written by the model), computes with deterministic code and returns a result id such as `[R3f9a1]`,
   a compact table for the model, and the numbers it showed.
5. The validator extracts every number from the answer and matches it against those numbers, allowing for
   displayed rounding. Failures go back to the analyst with the exact figures to fix.
6. Each step streams to the browser as an event; the final event carries the answer, the verdict and the
   cited results' rows, which the app renders as tables and charts.

## Data model

| Object | Kind | Notes |
|---|---|---|
| `fact_sales` | table | Raw weekly loads, including planted duplicates and NULL costs |
| `dim_product`, `dim_region`, `fx_rates`, `promo_calendar` | tables | Products, regions and currencies, weekly EUR rates, planned promotions |
| `v_sales_clean` | view | Latest load per week, SKU and region; rows without cost held back |
| `v_sales_eur` | materialized view | EUR revenue and margin, FX carried forward; indexed |
| `v_sales_summary` | materialized view | Aggregate without cost, for the viewer role |
| `kb_chunks` | table | Policy passages with 384-d embeddings and a full-text index |
| LangGraph tables | tables | Conversation checkpoints and the long-term store |

`marginpilot.datagen` generates four years of weekly sales for 200 tyre SKUs across 6 regions (about 215k rows)
with a fixed seed. Known scenarios are planted so answers can be checked against ground truth
(`data/ground_truth.json`):

| ID | Scenario |
|---|---|
| GT-1 | EU-West Passenger margin falls in 2025-Q3 vs 2024-Q3: mix shifts to budget tier and material cost rises 8% |
| GT-2 | BRL loses 20% against EUR in 2025-Q2: Brazil units rise while EUR revenue falls |
| GT-3 | 15 pricing errors in 2026 (net price x10 or discount above 60%) |
| GT-4 | Data-quality defects: duplicate loads, a missing UK week, NULL costs, stale FX rates |
| GT-6 | Known price elasticity per tier: premium -0.8, mid -1.3, budget -2.0 |

## Design decisions

| Decision | Why | Rejected alternative |
|---|---|---|
| The model never computes numbers | Arithmetic and aggregation are where LLM answers go wrong; tools are unit-tested | Letting the model sum rows from SQL output |
| Validate answers by their numbers | Cheap, deterministic and explainable; catches invented or recomputed figures | An LLM judge on every answer (slower, costs more, can itself be wrong) |
| Exact margin bridge | Volume + mix and price + FX + cost telescope to the total change, so effects always add up | Approximate decompositions with a residual |
| Fixed-effects elasticity, anomalies excluded first | SKU and region-week effects absorb levels, seasonality and shocks; one mis-keyed price biased the slope by a third | Pooled regression on raw rows |
| Champion model must beat seasonal naive | A forecast that loses to "same week last year" should not be used | Always using the most complex model |
| Router dispatches forecasts directly | Saves a model round trip and guarantees the parallel subgraph runs | Letting the analyst decide to forecast |
| Read-only role as the primary SQL control | The database enforces it whatever the model writes; the AST guard adds readable errors | Relying on prompt instructions or the guard alone |
| Materialized EUR views | Whole-history aggregates went from over 5 s to about 0.1 s, inside the read-only role's time limit | Raising the time limit |
| pgvector in the same Postgres | One database for data, memory and knowledge; 31 passages need no separate vector store | A dedicated vector database |
| Hybrid search with OR keywords and a similarity floor | Keywords fix near-ties in vector rank; the floor (0.6, calibrated) makes off-topic questions return nothing | Vector-only search; AND keyword queries (rarely match) |
| Synthetic data with planted scenarios | Every evaluation answer is known; nothing confidential | A public retail dataset without ground truth |
| Role from the API key; approval checked in the graph | A model or a request body cannot grant itself approval rights | Trusting a role field in the request |
| `interrupt()` first in a node | On resume the node runs again from the top; nothing before the pause may have side effects | Side effects before the pause |
| Server-sent events over `fetch` | Needs POST bodies and an API-key header, which `EventSource` cannot send | WebSockets (more moving parts) |
