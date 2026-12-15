# API image: FastAPI + LangGraph agent. Dependencies are installed from uv.lock (CPU-only PyTorch).
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    HF_HOME=/app/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# Dependencies first, from the lockfile only, so code and README changes do not reinstall them.
# The cache mount keeps downloaded packages between builds: a changed lockfile reinstalls from the cache
# instead of downloading everything again.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY knowledge ./knowledge
# Only the folders the app writes to change owner: chown on the whole /app would copy the environment.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev \
    && mkdir -p outbox data .cache/huggingface \
    && chown -R app:app outbox data .cache

USER app
EXPOSE 8000
CMD ["uvicorn", "marginpilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
