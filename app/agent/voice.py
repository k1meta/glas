"""One voice turn: noise suppression -> STT -> agent -> TTS, timing every stage.

Kept apart from the HTTP endpoint so the WebSocket stream and the latency benchmark can
run the exact same pipeline.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from time import perf_counter
from typing import Any

import numpy as np
from pydantic import BaseModel

from app.agent.loop import Session, Timings, TurnResult, run_turn
from app.agent.normalize import speak
from app.audio import SAMPLE_RATE
from app.db import Database
from app.providers.base import LLM, NoiseSuppressor, SpeechToText, TextToSpeech

log = logging.getLogger(__name__)

# Said when STT hears nothing usable. The LLM isn't called and history isn't touched.
NOT_HEARD_TEXT = "Izvinite, nije se dobro čulo. Možete li ponoviti?"


# Live-stream hook: a dict is a JSON event for the client, bytes are reply audio.
Emit = Callable[[dict[str, Any] | bytes], Awaitable[None]]


class VoiceTurnResult(BaseModel):
    transcript: str
    turn: TurnResult
    audio_pcm16: bytes  # mono, at the TTS provider's sample rate
    timings: Timings
    interrupted: bool = False  # caller barged in; the reply audio was cut short


def _ms(since: float) -> float:
    return round((perf_counter() - since) * 1000, 1)


async def run_voice_turn(
    session: Session,
    pcm: np.ndarray,  # float32 mono at SAMPLE_RATE
    *,
    language: str,
    noise: NoiseSuppressor,
    stt: SpeechToText,
    llm: LLM,
    tts: TextToSpeech,
    db: Database,
    emit: Emit | None = None,
    interrupt: asyncio.Event | None = None,
) -> VoiceTurnResult:
    """Run one turn. `emit` streams events as each stage finishes (the WebSocket path).

    `interrupt` (barge-in) only stops the speech. The agent always runs to the end:
    cancelling it between a tool call and its result would leave a history the LLM
    rejects, and could cut a booking in half.
    """

    async def send(item: dict[str, Any] | bytes) -> None:
        if emit is not None:
            await emit(item)

    def interrupted() -> bool:
        return interrupt is not None and interrupt.is_set()

    start = perf_counter()

    t = perf_counter()
    clean = await noise.process(pcm, SAMPLE_RATE)
    noise_ms = _ms(t)

    t = perf_counter()
    transcript = (await stt.transcribe(clean, SAMPLE_RATE, language)).text.strip()
    stt_ms = _ms(t)
    await send({"type": "transcript", "text": transcript})

    t = perf_counter()
    if transcript:
        turn = await run_turn(session, transcript, llm, db)
    else:
        turn = TurnResult(reply=NOT_HEARD_TEXT, tool_calls=[], ended=session.ended)
    agent_ms = _ms(t)
    for record in turn.tool_calls:
        await send({"type": "tool_call", **record.model_dump()})
    await send({"type": "reply_text", "text": turn.reply})

    t = perf_counter()
    chunks: list[bytes] = []
    first_byte_ms = first_audio_ms = 0.0
    spoken = speak(turn.reply)
    if spoken and not interrupted():  # a provider may reject empty text
        # aclosing: leaving the loop early closes the provider's HTTP stream right away.
        async with aclosing(tts.synthesize(spoken)) as stream:
            async for chunk in stream:
                if not chunks:
                    first_byte_ms, first_audio_ms = _ms(t), _ms(start)
                chunks.append(chunk)
                await send(chunk)
                if interrupted():
                    break
    tts_ms = _ms(t)

    timings = Timings(
        noise_ms=noise_ms,
        stt_ms=stt_ms,
        agent_ms=agent_ms,
        tts_first_byte_ms=first_byte_ms,
        tts_ms=tts_ms,
        first_audio_ms=first_audio_ms,
        total_ms=_ms(start),
    )
    session.timings.append(timings)
    fields = " ".join(f"{k}={v}" for k, v in timings.model_dump().items())
    # Real-time factor: processing time / audio length. Below 1 keeps up with a live call;
    # it lets the noise methods be compared regardless of how long the caller spoke.
    audio_ms = pcm.size / SAMPLE_RATE * 1000
    noise_rtf = noise_ms / audio_ms if audio_ms else 0.0
    log.info(
        "turn_timings noise=%s noise_rtf=%.3f %s interrupted=%s",
        noise.name,
        noise_rtf,
        fields,
        interrupted(),
    )
    return VoiceTurnResult(
        transcript=transcript,
        turn=turn,
        audio_pcm16=b"".join(chunks),
        timings=timings,
        interrupted=interrupted(),
    )
