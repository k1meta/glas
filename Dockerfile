# Stage 1: resolve and install dependencies with uv into /app/.venv.
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

# Stage 2: slim runtime with only the venv and app code; no uv, no build cache.
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 glas
WORKDIR /app
# The SQLite file lives here; the non-root user must be able to write it.
RUN mkdir /app/data && chown glas:glas /app/data
COPY --from=builder /app/.venv /app/.venv
COPY app ./app
COPY demo ./demo
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER glas
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
