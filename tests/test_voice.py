import asyncio
import logging
import re
from typing import Any

import numpy as np
import pytest

from app.agent.loop import new_session
from app.agent.voice import run_voice_turn
from app.db import Database
from app.providers.base import LLMResponse, ToolCall
from app.providers.fake_audio import FakeSTT, FakeTTS
from app.providers.llm.fake import FakeLLM
from app.providers.noise.passthrough import Passthrough

PCM = np.zeros(16_000, dtype=np.float32)


async def turn(db: Database, emit: Any, interrupt: asyncio.Event | None = None) -> Any:
    llm = FakeLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="list_services", args={})]),
            LLMResponse(text="Imamo pregled i čišćenje kamenca."),
        ]
    )
    session = await new_session(db)
    result = await run_voice_turn(
        session,
        PCM,
        language="bs",
        noise=Passthrough(),
        stt=FakeSTT(["Koje usluge imate?"]),
        llm=llm,
        tts=FakeTTS(),
        db=db,
        emit=emit,
        interrupt=interrupt,
    )
    return session, result


async def test_emit_streams_events_in_order(db: Database) -> None:
    sent: list[Any] = []

    async def emit(item: Any) -> None:
        sent.append(item)

    _, result = await turn(db, emit)

    kinds = [x["type"] if isinstance(x, dict) else "audio" for x in sent]
    assert kinds[:3] == ["transcript", "tool_call", "reply_text"]
    assert set(kinds[3:]) == {"audio"} and len(kinds) == 3 + 5  # FakeTTS: one chunk per word
    assert sent[0]["text"] == "Koje usluge imate?"
    assert sent[1]["name"] == "list_services"
    assert b"".join(x for x in sent if isinstance(x, bytes)) == result.audio_pcm16
    assert not result.interrupted


async def test_barge_in_cuts_audio_but_keeps_agent_result(db: Database) -> None:
    interrupt = asyncio.Event()
    audio: list[bytes] = []

    async def emit(item: Any) -> None:
        if isinstance(item, bytes):
            audio.append(item)
            interrupt.set()  # caller starts talking during the first chunk

    session, result = await turn(db, emit, interrupt)

    assert len(audio) == 1 and result.interrupted
    assert result.turn.reply == "Imamo pregled i čišćenje kamenca."
    assert session.messages[-1].text == result.turn.reply  # history complete


async def test_interrupt_before_tts_skips_speech(db: Database) -> None:
    interrupt = asyncio.Event()
    interrupt.set()
    _, result = await turn(db, None, interrupt)
    assert result.audio_pcm16 == b"" and result.interrupted


async def test_logs_noise_real_time_factor(db: Database, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="app.agent.voice"):
        await turn(db, emit=None)
    assert re.search(r"turn_timings noise=passthrough noise_rtf=\d+\.\d{3} noise_ms=", caplog.text)
