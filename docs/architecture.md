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
