import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import __version__, infobip
from app import log as logctx
from app.api.v1 import sessions, stream
from app.config import Settings, get_settings
from app.db import Database
from app.providers.registry import build_llm, build_noise, build_stt, build_tts

log = logging.getLogger("glas")

# Only echo back request ids that are safe to put in a log line.
REQUEST_ID_RE = re.compile(r"[A-Za-z0-9\-]{1,64}")
DEMO_DIR = Path(__file__).resolve().parent.parent / "demo"


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    version: str = Field(examples=["0.1.0"])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    logctx.setup_logging(settings.log_level)
    app.state.db = Database(settings.db_path)
    await app.state.db.init()
    app.state.llm = build_llm(settings)
    app.state.stt = build_stt(settings)
    app.state.tts = build_tts(settings)
    app.state.noise = build_noise(settings)
    infobip.configure(settings)
    # Local models load before the app serves traffic, not on the first caller.
    if hasattr(app.state.stt, "warm_up"):
        t0 = time.perf_counter()
        await app.state.stt.warm_up()
        log.info(
            "stt_warm_up provider=%s ms=%d", app.state.stt.name, (time.perf_counter() - t0) * 1000
        )
    log.info(
        "startup env=%s version=%s llm=%s stt=%s tts=%s noise=%s auth=%s infobip=%s",
        settings.app_env,
        app.version,
        settings.llm_provider,
        settings.stt_provider,
        settings.tts_provider,
        settings.noise_provider,
        "on" if settings.api_key else "off",
        "live" if settings.infobip_api_key else "dry_run",
    )
    yield
    # Providers holding an HTTP connection pool close it here.
    await infobip.close()
    for provider in (app.state.stt, app.state.tts):
        if hasattr(provider, "aclose"):
            await provider.aclose()
    log.info("shutdown")


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        title="Glas",
        summary="Bosnian-language voice AI receptionist for a dental clinic.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings or get_settings()
    # single-process only; move to Redis if scaled horizontally
    app.state.sessions = {}  # session_id -> app.agent.loop.Session

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex[:12]
        token = logctx.request_id.set(rid)
        try:
            response = await call_next(request)
        finally:
            logctx.request_id.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

    @app.get("/health", tags=["meta"], summary="Liveness check")
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=app.version)

    app.include_router(sessions.router)
    app.include_router(stream.router)
    # Same origin as the API: no CORS, and the mic works on http://localhost.
    app.mount("/demo", StaticFiles(directory=DEMO_DIR, html=True), name="demo")
    return app


app = create_app()
