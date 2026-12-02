"""WS /v1/sessions/{id}/stream: a live call.

Protocol:
  client -> server  first a text frame {"type": "start", "api_key": "..." | null,
                    "noise": "rnnoise" | ... (optional, default NOISE_PROVIDER)}, then
                    binary frames of 16 kHz mono PCM16 little-endian mic audio, sent
                    continuously (also while the reply plays: that's how barge-in works).
  server -> client  JSON text frames:
                      ready{sample_rate,noise}     reply audio format, noise method
                      speech_start                 caller started talking: stop playback
                      transcript{text}             what STT heard
                      tool_call{name,args,result}  one per tool the agent ran
                      reply_text{text}             what the receptionist says
                      audio_end                    no more audio for this reply
                      timings{...}                 per-stage ms of the turn, plus interrupted
                      error{code,message}          HTTP-style code; the call goes on
                      end{handoff}                 call handed to a human; socket closes
                    binary frames: reply audio, PCM16 mono at ready.sample_rate.

The API key travels in the first message, not the URL: browsers can't set headers on a
WebSocket, and uvicorn's access log would record a query string.
"""

import asyncio
import json
import logging
import secrets
from contextlib import aclosing
from typing import Any

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from app import log as logctx
from app.agent.normalize import speak
from app.agent.voice import run_voice_turn
from app.api.v1.sessions import GREETING
from app.audio import Endpointer
from app.providers.base import ProviderError, ProviderTimeout
from app.providers.registry import NOISE

log = logging.getLogger(__name__)

START_TIMEOUT_S = 10

router = APIRouter(prefix="/v1", tags=["sessions"])

# An utterance and the event that cuts its reply short if the caller talks over it.
Job = tuple[np.ndarray, asyncio.Event]


async def _reject(ws: WebSocket, code: int, message: str) -> None:
    log.info("stream_rejected code=%d reason=%s", code, message)
    await ws.send_json({"type": "error", "code": code, "message": message})
    await ws.close(status.WS_1008_POLICY_VIOLATION, message)


def _key_ok(given: object, expected: str) -> bool:
    # compare_digest on bytes: constant time, and no TypeError on non-ASCII input.
    return isinstance(given, str) and secrets.compare_digest(given.encode(), expected.encode())


@router.websocket("/sessions/{session_id}/stream")
async def stream(ws: WebSocket, session_id: str) -> None:
    await ws.accept()
    state = ws.app.state

    try:
        start = await asyncio.wait_for(ws.receive_json(), START_TIMEOUT_S)
    except (TimeoutError, KeyError, json.JSONDecodeError):  # KeyError: a binary frame
        return await _reject(ws, 400, 'first message must be {"type": "start"}')
    except WebSocketDisconnect:
        return
    if not isinstance(start, dict) or start.get("type") != "start":
        return await _reject(ws, 400, 'first message must be {"type": "start"}')
    expected = state.settings.api_key
    if expected is not None and not _key_ok(start.get("api_key"), expected.get_secret_value()):
        return await _reject(ws, 401, "invalid or missing api_key")
    # single-process only; move to Redis if scaled horizontally
    session = state.sessions.get(session_id)
    if session is None:
        return await _reject(ws, 404, "session not found")
    noise_name = start.get("noise")
    # isinstance first: a JSON list or object isn't hashable, so `in NOISE` would raise.
    if noise_name is not None and (not isinstance(noise_name, str) or noise_name not in NOISE):
        return await _reject(
            ws, 422, f"unknown noise {noise_name!r}; use one of: {', '.join(NOISE)}"
        )
    noise = NOISE[noise_name]() if noise_name else state.noise
    logctx.session_id.set(session_id)  # copied into the tasks below
    stt, llm, tts = state.stt, state.llm, state.tts
    if stt is None or llm is None or tts is None:  # missing key or package; see registry.py
        return await _reject(ws, 503, "STT, LLM or TTS provider not configured")
    if session.ended:
        await ws.send_json({"type": "end", "handoff": session.handoff})
        return await ws.close()

    # Receiver and worker both send; one lock keeps frames from interleaving.
    send_lock = asyncio.Lock()
    gone = False  # the caller hung up; later sends are dropped

    async def emit(item: dict[str, Any] | bytes) -> None:
        nonlocal gone
        if gone:
            return
        async with send_lock:
            try:
                if isinstance(item, bytes):
                    await ws.send_bytes(item)
                else:
                    await ws.send_json(item)
            except (WebSocketDisconnect, RuntimeError):  # RuntimeError: already closed
                gone = True

    queue: asyncio.Queue[Job | None] = asyncio.Queue()
    greeting_interrupt = asyncio.Event()

    async def receive_audio() -> None:
        """Feed mic audio to the VAD; queue finished utterances; flag barge-ins."""
        endpointer = Endpointer(state.settings.vad_silence_ms, state.settings.vad_start_ms)
        # The reply that the next speech_start cuts short: the latest one queued or playing.
        # Older replies were already cut by the speech_start that preceded their successor.
        latest = greeting_interrupt
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            data = msg.get("bytes")
            if data is None or len(data) % 2:
                await emit({"type": "error", "code": 422, "message": "expected PCM16 audio"})
                continue
            for kind, pcm in endpointer.feed(data):
                if kind == "speech_start":
                    latest.set()
                    await emit({"type": "speech_start"})
                elif pcm is not None:
                    latest = asyncio.Event()
                    queue.put_nowait((pcm, latest))

    async def say(text: str, interrupt: asyncio.Event) -> None:
        await emit({"type": "reply_text", "text": text})
        async with aclosing(tts.synthesize(speak(text))) as audio:
            async for chunk in audio:
                await emit(chunk)
                if interrupt.is_set():
                    break
        await emit({"type": "audio_end"})

    async def run_turns() -> None:
        """Answer utterances one at a time. Returns when the call ends or the queue closes."""
        if not session.messages:  # first connect: pick up the phone
            try:
                await say(GREETING, greeting_interrupt)
            except ProviderError as e:
                await provider_error(e)
        # `gone`: after a hang-up, finish the turn in progress but answer nothing else.
        while not gone and (job := await queue.get()) is not None:
            pcm, interrupt = job
            async with session.lock:  # the HTTP endpoints may use the same session
                if session.ended:  # ended over HTTP meanwhile
                    break
                try:
                    result = await run_voice_turn(
                        session,
                        pcm,
                        language=state.settings.stt_language,
                        noise=noise,
                        stt=stt,
                        llm=llm,
                        tts=tts,
                        db=state.db,
                        emit=emit,
                        interrupt=interrupt,
                    )
                except ProviderError as e:
                    await provider_error(e)
                    continue
            await emit({"type": "audio_end"})
            await emit(
                {
                    "type": "timings",
                    **result.timings.model_dump(),
                    "interrupted": result.interrupted,
                }
            )
            if result.turn.ended:
                break
        else:
            return  # the caller hung up
        await emit({"type": "end", "handoff": session.handoff})

    async def provider_error(e: ProviderError) -> None:
        # Same mapping as the HTTP API. The call stays up: the caller can just repeat.
        code = 504 if isinstance(e, ProviderTimeout) else 502
        log.warning("provider_error code=%d error=%s", code, e)
        await emit({"type": "error", "code": code, "message": "upstream provider error"})
        await emit({"type": "audio_end"})

    log.info("stream_open noise=%s", noise.name)
    await emit({"type": "ready", "sample_rate": tts.sample_rate, "noise": noise.name})
    receiver = asyncio.create_task(receive_audio())
    worker = asyncio.create_task(run_turns())
    await asyncio.wait({receiver, worker}, return_when=asyncio.FIRST_COMPLETED)
    first = receiver if receiver.done() else worker
    error = first.exception()

    if first is receiver and error is None:
        # The caller hung up. Let the current turn finish instead of cancelling it: a turn
        # cut between a tool call and its result would corrupt the history (and the DB write).
        gone = True
        queue.put_nowait(None)
        await asyncio.wait({worker})
        if worker.exception() is not None:
            log.error("stream_crashed", exc_info=worker.exception())
        log.info("stream_closed reason=caller_hung_up")
        return

    receiver.cancel()
    worker.cancel()  # already finished, unless the receiver crashed
    if error is None:
        log.info("stream_closed reason=ended")
        await ws.close()
        return
    # A bug, not a provider failure: tell the client, then close instead of hanging.
    log.error("stream_crashed", exc_info=error)
    await emit({"type": "error", "code": 500, "message": "internal error"})
    if not gone:
        await ws.close(status.WS_1011_INTERNAL_ERROR)
