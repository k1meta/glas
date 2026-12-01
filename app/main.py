import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app import __version__
from app.config import get_settings

log = logging.getLogger("glas")


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    version: str = Field(examples=["0.1.0"])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    # key=value lines are easy to grep and parse without a JSON logging dependency.
    logging.basicConfig(
        level=settings.log_level,
        format="ts=%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s",
    )
    log.info("startup env=%s version=%s", settings.app_env, app.version)
    yield
    log.info("shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Glas",
        summary="Bosnian-language voice AI receptionist for a dental clinic.",
        version=__version__,
        lifespan=lifespan,
    )

    @app.get("/health", tags=["meta"], summary="Liveness check")
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=app.version)

    return app


app = create_app()
