# Decisions

A running log. Each entry: the decision, the alternatives, and why.

## 2026-12-01 — Phase 0

### uv for dependencies and Python version
- **Alternatives:** pip + venv + requirements.txt, Poetry.
- **Why:** one tool for the Python install, venv, lockfile, and running commands. `uv.lock` makes CI and Docker builds reproducible (`uv sync --locked` fails if the lock is stale).

### Flat `app/` at the repo root, not an installable package
- **Alternatives:** `src/glas/` layout (uv 0.13's default for `uv init --app`).
- **Why:** this is a service, not a library, so nothing needs to `pip install` it. `[tool.uv] package = false` skips the build step. Side effect: no package metadata at runtime, so the version lives in `app/__init__.py` and must be kept in sync with `pyproject.toml`.

### Docker: copy the uv binary into `python:3.12-slim`, two stages
- **Alternatives:** single stage; `ghcr.io/astral-sh/uv:python3.12-*` images.
- **Why:** this is the pattern uv's own docs show. The builder stage installs deps; the runtime stage gets only the venv and `app/`, runs as a non-root user (`glas`, uid 1000), and has no uv or build cache. Both stages share the same base, so the venv's interpreter path is valid in the runtime image. uv pinned to minor `0.13` to match local.

### CI: GitHub Actions with a container smoke test
- **Alternatives:** lint + test only; Jenkins only.
- **Why:** building the image isn't enough; the `docker` job starts it and polls `/health`, which catches import errors and bad `CMD`s. A `Jenkinsfile` mirroring these steps comes in Phase 7 (the job posting names Jenkins).

### Logging: stdlib `logging` with key=value format
- **Alternatives:** structlog, JSON logs.
- **Why:** no dependency, still grep- and parse-friendly. A request/session ID in every line arrives in Phase 1 together with sessions.

### Deferred to Phase 1
- API-key header auth and request-ID middleware: there are no endpoints to protect or correlate yet.
