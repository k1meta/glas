import logging
import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app import log as logctx
from app.agent.loop import Session, new_session, run_turn
from app.api.v1.schemas import MessageIn, MessageOut, SessionCreated, SessionDetail, TranscriptLine
from app.db import Database
from app.providers.base import LLM, ProviderError, ProviderTimeout
from app.seed import CLINIC_NAME

log = logging.getLogger(__name__)

GREETING = f"Dobar dan, {CLINIC_NAME}. Kako Vam mogu pomoći?"

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(request: Request, key: Annotated[str | None, Security(api_key_header)]) -> None:
    expected = request.app.state.settings.api_key
    if expected is None:
        return  # auth disabled (local dev)
    # compare_digest: constant-time, so the key can't be guessed byte by byte from timings.
    if key is None or not secrets.compare_digest(key, expected.get_secret_value()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing X-API-Key")


router = APIRouter(prefix="/v1", tags=["sessions"], dependencies=[Depends(require_api_key)])


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_llm(request: Request) -> LLM:
    llm = request.app.state.llm
    if llm is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "LLM provider not configured")
    return llm


def get_session(session_id: str, request: Request) -> Session:
    session = request.app.state.sessions.get(session_id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
    logctx.session_id.set(session_id)
    return session


@router.post(
    "/sessions",
    status_code=status.HTTP_201_CREATED,
    summary="Start a call session",
    response_model=SessionCreated,
)
async def create_session(
    request: Request, db: Annotated[Database, Depends(get_db)]
) -> SessionCreated:
    session = await new_session(db)
    request.app.state.sessions[session.id] = session
    logctx.session_id.set(session.id)
    log.info("session_created")
    return SessionCreated(session_id=session.id, greeting=GREETING)


@router.post(
    "/sessions/{session_id}/messages",
    summary="Send one caller turn as text",
    response_model=MessageOut,
    responses={
        409: {"description": "Session ended (handed to a human)"},
        502: {"description": "LLM provider error"},
        503: {"description": "LLM provider not configured"},
        504: {"description": "LLM provider timeout"},
    },
)
async def post_message(
    body: MessageIn,
    session: Annotated[Session, Depends(get_session)],
    llm: Annotated[LLM, Depends(get_llm)],
    db: Annotated[Database, Depends(get_db)],
) -> MessageOut:
    # One turn at a time per session: concurrent turns would interleave the history.
    async with session.lock:
        if session.ended:
            raise HTTPException(status.HTTP_409_CONFLICT, "session ended")
        try:
            result = await run_turn(session, body.text, llm, db)
        except ProviderTimeout as e:
            log.warning("llm_timeout error=%s", e)
            raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, "LLM provider timed out") from e
        except ProviderError as e:
            log.warning("llm_error error=%s", e)
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "LLM provider error") from e
    return MessageOut(**result.model_dump())


@router.get(
    "/sessions/{session_id}",
    summary="Transcript, tool calls and facts of a session",
    response_model=SessionDetail,
)
async def get_session_detail(session: Annotated[Session, Depends(get_session)]) -> SessionDetail:
    return SessionDetail(
        session_id=session.id,
        created_at=session.created_at,
        ended=session.ended,
        handoff=session.handoff,
        facts=session.facts,
        transcript=[TranscriptLine(role=m.role, text=m.text) for m in session.messages if m.text],
        tool_calls=session.tool_log,
    )
