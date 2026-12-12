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

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY knowledge ./knowledge
RUN uv sync --frozen --no-dev \
    && mkdir -p outbox data .cache/huggingface \
    && chown -R app:app /app

USER app
EXPOSE 8000
CMD ["uvicorn", "marginpilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
