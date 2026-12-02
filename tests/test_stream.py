import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession

from app.api.v1 import stream
from app.audio import FRAME_BYTES, Endpointer
from app.config import Settings
from app.main import create_app
from app.providers.base import LLMResponse, ProviderError, ToolCall, Transcript
from app.providers.fake_audio import FakeSTT
from app.providers.llm.fake import FakeLLM
from app.providers.noise.passthrough import Passthrough
from app.providers.registry import NOISE

# Fake VAD: any nonzero frame is speech (see test_audio.py).
SPEECH = b"\x01\x00" * (FRAME_BYTES // 2)
SILENCE = bytes(FRAME_BYTES)
UTTERANCE = SPEECH * 10 + SILENCE * 12  # 300 ms silence window ends it


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(stream, "Endpointer", partial(Endpointer, is_speech=lambda f: any(f)))
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        db_path=str(tmp_path / "ws.db"),
        llm_provider="fake",
        stt_provider="fake",
        tts_provider="fake",
        vad_silence_ms=300,
        vad_start_ms=90,
    )
    with TestClient(create_app(settings)) as c:  # runs lifespan
        yield c


def connect(c: TestClient) -> tuple[str, WebSocketTestSession]:
    sid = c.post("/v1/sessions").json()["session_id"]
    ws = c.websocket_connect(f"/v1/sessions/{sid}/stream")
    return sid, ws


def read_until(ws: WebSocketTestSession, last: str) -> list[tuple[str, Any]]:
    """Messages up to and including type `last`; runs of audio frames collapse to one."""
    out: list[tuple[str, Any]] = []
    while True:
        msg = ws.receive()
        if msg["type"] == "websocket.close":
            out.append(("close", msg["code"]))
            return out
        if msg.get("bytes") is not None:
            if out and out[-1][0] == "audio":
                out[-1] = ("audio", out[-1][1] + 1)
            else:
                out.append(("audio", 1))
            continue
        event = json.loads(msg["text"])
        out.append((event["type"], event))
        if event["type"] == last:
            return out


def kinds(events: list[tuple[str, Any]]) -> list[str]:
    return [k for k, _ in events]


def start_call(ws: WebSocketTestSession) -> None:
    ws.send_json({"type": "start", "api_key": None})
    assert ws.receive_json() == {"type": "ready", "sample_rate": 16_000, "noise": "passthrough"}
    assert kinds(read_until(ws, "audio_end")) == ["reply_text", "audio", "audio_end"]  # greeting


def test_voice_turn_over_websocket(client: TestClient) -> None:
    client.app.state.stt = FakeSTT(["Koje usluge imate?"])  # type: ignore[attr-defined]
    _, ws = connect(client)
    with ws:
        start_call(ws)
        ws.send_bytes(UTTERANCE)
        events = read_until(ws, "timings")

    assert kinds(events) == [
        "speech_start",
        "transcript",
        "reply_text",
        "audio",
        "audio_end",
        "timings",
    ]
    assert events[1][1]["text"] == "Koje usluge imate?"
    assert events[2][1]["text"] == "(fake) Koje usluge imate?"
    assert events[-1][1]["first_audio_ms"] > 0 and not events[-1][1]["interrupted"]


def test_rejects_bad_key_and_unknown_session(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, db_path=str(tmp_path / "k.db"), api_key="s3cret")  # type: ignore[call-arg]
    with TestClient(create_app(settings)) as c:
        sid = c.post("/v1/sessions", headers={"X-API-Key": "s3cret"}).json()["session_id"]
        for path, key, code in [(sid, "nope", 401), ("missing", "s3cret", 404)]:
            with c.websocket_connect(f"/v1/sessions/{path}/stream") as ws:
                ws.send_json({"type": "start", "api_key": key})
                events = read_until(ws, "never")
            assert kinds(events) == ["error", "close"]
            assert events[0][1]["code"] == code and events[1][1] == 1008


def test_provider_error_keeps_call_alive(client: TestClient) -> None:
    class FlakySTT(FakeSTT):
        async def transcribe(self, *args: Any, **kw: Any) -> Transcript:
            if not hasattr(self, "failed"):
                self.failed = True
                raise ProviderError("boom")
            return await super().transcribe(*args, **kw)

    client.app.state.stt = FlakySTT(["Ponovo."])  # type: ignore[attr-defined]
    _, ws = connect(client)
    with ws:
        start_call(ws)
        ws.send_bytes(UTTERANCE)
        first = read_until(ws, "audio_end")
        ws.send_bytes(UTTERANCE)
        second = read_until(ws, "timings")

    assert kinds(first) == ["speech_start", "error", "audio_end"]
    assert first[1][1]["code"] == 502
    assert ("transcript", {"type": "transcript", "text": "Ponovo."}) in second


def test_transfer_ends_call(client: TestClient) -> None:
    client.app.state.llm = FakeLLM(  # type: ignore[attr-defined]
        [
            LLMResponse(
                tool_calls=[ToolCall(id="t1", name="transfer_to_human", args={"reason": "hitno"})]
            ),
            LLMResponse(text="Spajam Vas s osobljem."),
        ]
    )
    _, ws = connect(client)
    with ws:
        start_call(ws)
        ws.send_bytes(UTTERANCE)
        events = read_until(ws, "never")

    assert kinds(events)[-4:] == ["audio_end", "timings", "end", "close"]
    assert events[-1][1] == 1000
    assert "hitno" in events[-2][1]["handoff"]


def test_barge_in_cuts_the_reply(client: TestClient) -> None:
    class SlowTTS:
        name = "slow"
        sample_rate = 16_000

        async def synthesize(self, text: str) -> AsyncIterator[bytes]:
            for _ in range(100):  # 5 s of audio, 50 ms apart
                await asyncio.sleep(0.05)
                yield bytes(1600)

    client.app.state.tts = SlowTTS()  # type: ignore[attr-defined]
    _, ws = connect(client)
    with ws:
        ws.send_json({"type": "start", "api_key": None})
        ws.receive_json()  # ready
        assert ws.receive_json()["type"] == "reply_text"  # greeting starts...
        ws.receive_bytes()
        ws.send_bytes(SPEECH * 5)  # ...and the caller talks over it
        events = read_until(ws, "audio_end")

    assert "speech_start" in kinds(events)
    audio = sum(n for k, n in events if k == "audio")
    assert audio < 99  # cut well before the end


def test_noise_override(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    class Spy(Passthrough):
        name = "spy"

        async def process(self, pcm: Any, sample_rate: int) -> Any:
            calls.append(sample_rate)
            return pcm

    monkeypatch.setitem(NOISE, "deepfilternet", Spy)
    client.app.state.stt = FakeSTT(["Halo."])  # type: ignore[attr-defined]
    _, ws = connect(client)
    with ws:
        ws.send_json({"type": "start", "api_key": None, "noise": "deepfilternet"})
        assert ws.receive_json() == {"type": "ready", "sample_rate": 16_000, "noise": "spy"}
        read_until(ws, "audio_end")  # greeting
        ws.send_bytes(UTTERANCE)
        read_until(ws, "timings")
    assert calls == [16_000]

    for bad in ("rnnose", ["rnnoise"]):
        _, ws = connect(client)
        with ws:
            ws.send_json({"type": "start", "api_key": None, "noise": bad})
            events = read_until(ws, "never")
        assert kinds(events) == ["error", "close"]
        assert events[0][1]["code"] == 422 and events[1][1] == 1008
