"""One voice turn: noise suppression -> STT -> agent -> TTS, timing every stage.

Kept apart from the HTTP endpoint so the WebSocket stream and the latency benchmark can
run the exact same pipeline.
"""

import logging
from time import perf_counter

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


class VoiceTurnResult(BaseModel):
    transcript: str
    turn: TurnResult
    audio_pcm16: bytes  # mono, at the TTS provider's sample rate
    timings: Timings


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
) -> VoiceTurnResult:
    start = perf_counter()

    t = perf_counter()
    clean = await noise.process(pcm, SAMPLE_RATE)
    noise_ms = _ms(t)

    t = perf_counter()
    transcript = (await stt.transcribe(clean, SAMPLE_RATE, language)).text.strip()
    stt_ms = _ms(t)

    t = perf_counter()
    if transcript:
        turn = await run_turn(session, transcript, llm, db)
    else:
        turn = TurnResult(reply=NOT_HEARD_TEXT, tool_calls=[], ended=session.ended)
    agent_ms = _ms(t)

    t = perf_counter()
    chunks: list[bytes] = []
    first_byte_ms = first_audio_ms = 0.0
    spoken = speak(turn.reply)
    if spoken:  # a provider may reject empty text
        async for chunk in tts.synthesize(spoken):
            if not chunks:
                first_byte_ms, first_audio_ms = _ms(t), _ms(start)
            chunks.append(chunk)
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
    log.info("turn_timings %s", " ".join(f"{k}={v}" for k, v in timings.model_dump().items()))
    return VoiceTurnResult(
        transcript=transcript, turn=turn, audio_pcm16=b"".join(chunks), timings=timings
    )
