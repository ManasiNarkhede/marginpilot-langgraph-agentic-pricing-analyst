# Usage

Commands for running, developing and evaluating MarginPilot. For the Docker quick start see the
[README](../README.md); for how it works see [architecture.md](architecture.md).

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

Check the LLM connection (traced in LangSmith if `LANGSMITH_TRACING=true`):

```bash
uv run --env-file .env python -c "from marginpilot.llm import router_model; print(router_model().invoke('Reply with OK').content)"
```

## Chat in the terminal

```bash
uv run --env-file .env python -m marginpilot.cli --user anna --role analyst   # new conversation
uv run --env-file .env python -m marginpilot.cli --thread 3f9a1c2b            # resume one
uv run --env-file .env python -m marginpilot.cli --role approver --thread 3f9a1c2b   # approve its report
```

Conversations are checkpointed in Postgres; each user's saved defaults live in a Postgres-backed store.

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
analyst, `recursive/flint-v1.1:free` as fallback; free models come and go, so check they are still listed). The free tier allows 50 requests a day and a question takes
about 3-5, so each finished case is saved to `eval/results.jsonl`. At the rate limit, or when the provider no
longer serves the model (404), the run stops without saving that case, and `--resume` later continues with the
remaining cases. The run exits before the first case if the database is not reachable. The report always covers
every saved case.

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

## Forecast training

```bash
uv run --env-file .env python -m marginpilot.pipelines.train_forecast
uv run mlflow ui --backend-store-uri sqlite:///mlruns.db   # browse runs at http://127.0.0.1:5000
```

The pipeline backtests every model (12-week horizon, 4 rolling windows), logs parameters, metrics and
per-series tables to MLflow, registers the LightGBM model, and moves the `champion` alias only when its WAPE
beats the current champion. `--train-end 2026-09-07` trains on history up to that week only.

## Forecast monitoring

```bash
uv run --env-file .env python -m marginpilot.pipelines.monitor_forecast
```

Forecasts the weeks that arrived after the `champion` model's training data with that model and recommends a
retrain when its live WAPE is more than 1.25 times its backtest WAPE, or when the discount or EUR net price
distribution has shifted against the 52 weeks before (PSI above 0.2). It needs at least 4 new weeks. The
synthetic data does not grow, so to try it, train with `--train-end 2026-09-07` and monitor the version that
run registered with `--version N` (it is usually not promoted, since the full-history champion scores better). Each check is logged to the `marginpilot-monitoring`
MLflow experiment.
