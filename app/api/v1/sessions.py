import asyncio
import base64
import logging
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Security,
    UploadFile,
    status,
)
from fastapi.security import APIKeyHeader

from app import log as logctx
from app.agent.loop import Session, new_session, run_turn
from app.agent.voice import run_voice_turn
from app.api.v1.schemas import (
    MessageIn,
    MessageOut,
    SessionCreated,
    SessionDetail,
    TranscriptLine,
    TurnOut,
)
from app.audio import MAX_AUDIO_S, SAMPLE_RATE, AudioError, pcm_to_wav, resample, wav_to_pcm
from app.config import NoiseName
from app.db import Database
from app.providers.base import LLM, ProviderError, ProviderTimeout, SpeechToText, TextToSpeech
from app.providers.registry import NOISE
from app.seed import CLINIC_NAME

log = logging.getLogger(__name__)

GREETING = f"Dobar dan, {CLINIC_NAME}. Kako Vam mogu pomoći?"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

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


def _configured(request: Request, attr: str, label: str) -> Any:
    provider = getattr(request.app.state, attr)
    if provider is None:  # missing key or package; see registry.py
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"{label} provider not configured")
    return provider


def get_llm(request: Request) -> LLM:
    return _configured(request, "llm", "LLM")


def get_stt(request: Request) -> SpeechToText:
    return _configured(request, "stt", "STT")


def get_tts(request: Request) -> TextToSpeech:
    return _configured(request, "tts", "TTS")


def get_session(session_id: str, request: Request) -> Session:
    session = request.app.state.sessions.get(session_id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
    logctx.session_id.set(session_id)
    return session


@contextmanager
def provider_errors() -> Iterator[None]:
    """Upstream failures become 504 (timeout) or 502 (anything else), never a 500."""
    try:
        yield
    except ProviderTimeout as e:
        log.warning("provider_timeout error=%s", e)
        raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, "upstream provider timed out") from e
    except ProviderError as e:
        log.warning("provider_error error=%s", e)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "upstream provider error") from e


PROVIDER_RESPONSES: dict[int | str, dict[str, Any]] = {
    409: {"description": "Session ended (handed to a human)"},
    502: {"description": "Upstream provider error"},
    503: {"description": "Provider not configured"},
    504: {"description": "Upstream provider timeout"},
}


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
    responses=PROVIDER_RESPONSES,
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
        with provider_errors():
            result = await run_turn(session, body.text, llm, db)
    return MessageOut(**result.model_dump())


@router.post(
    "/sessions/{session_id}/turns",
    summary="Send one caller turn as audio",
    description="Upload a WAV of what the caller said. Returns the transcript, the reply "
    "as text and as audio, and how long each pipeline stage took.",
    response_model=TurnOut,
    responses={
        413: {"description": "Upload larger than 10 MB"},
        422: {"description": "Not a 16-bit PCM WAV, empty, or longer than 60 s"},
        **PROVIDER_RESPONSES,
    },
)
async def post_turn(
    request: Request,
    audio: Annotated[
        UploadFile, File(description="16-bit PCM WAV, any sample rate, mono or stereo, max 60 s.")
    ],
    session: Annotated[Session, Depends(get_session)],
    llm: Annotated[LLM, Depends(get_llm)],
    stt: Annotated[SpeechToText, Depends(get_stt)],
    tts: Annotated[TextToSpeech, Depends(get_tts)],
    db: Annotated[Database, Depends(get_db)],
    noise: Annotated[
        NoiseName | None,
        Form(description="Noise suppression for this turn. Default: the server's NOISE_PROVIDER."),
    ] = None,
) -> TurnOut:
    data = await audio.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "audio larger than 10 MB")
    try:
        pcm, sr = wav_to_pcm(data)
    except AudioError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    if pcm.size == 0 or pcm.size / sr > MAX_AUDIO_S:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"audio must be 0-{MAX_AUDIO_S} s long"
        )
    # Resampling is CPU work; keep it off the event loop.
    pcm = await asyncio.to_thread(resample, pcm, sr, SAMPLE_RATE)

    async with session.lock:
        if session.ended:
            raise HTTPException(status.HTTP_409_CONFLICT, "session ended")
        with provider_errors():
            result = await run_voice_turn(
                session,
                pcm,
                language=request.app.state.settings.stt_language,
                noise=NOISE[noise]() if noise else request.app.state.noise,
                stt=stt,
                llm=llm,
                tts=tts,
                db=db,
            )
    wav = pcm_to_wav(result.audio_pcm16, tts.sample_rate)
    return TurnOut(
        **result.turn.model_dump(),
        transcript=result.transcript,
        timings=result.timings,
        audio_wav_base64=base64.b64encode(wav).decode(),
    )


@router.get(
    "/sessions/{session_id}",
    summary="Transcript, tool calls, timings and facts of a session",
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
        timings=session.timings,
    )
