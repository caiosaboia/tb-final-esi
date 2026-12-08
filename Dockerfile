FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY scripts/ ./scripts/
COPY src/ ./src/
COPY contracts/ ./contracts/
COPY params.yaml dvc.yaml README.md ./
COPY data/manifests/ ./data/manifests/
COPY artifacts/ ./artifacts/

RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/data/raw /app/data/processed /app/data/manifests \
        /app/artifacts /app/contracts /app/mlruns /app/mlflow_store \
    && chown -R appuser:appuser /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    HOME="/home/appuser" \
    MPLCONFIGDIR="/tmp/matplotlib"

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "src.serving_api.app:app", "--host", "0.0.0.0", "--port", "8000"]
