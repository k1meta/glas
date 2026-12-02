import base64
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from app.agent.voice import NOT_HEARD_TEXT
from app.audio import float_to_pcm16, pcm_to_wav, wav_to_pcm
from app.config import Settings
from app.main import create_app
from app.providers.base import LLMResponse, ProviderError, ProviderTimeout, ToolCall, Transcript
from app.providers.fake_audio import FakeSTT, FakeTTS
from app.providers.llm.fake import FakeLLM
from app.providers.noise.passthrough import Passthrough
from app.providers.registry import NOISE

BOOK_ARGS = {
    "service_id": 1,
    "slot_start": "2030-01-07T10:00",
    "patient_name": "Amra Hodžić",
    "phone": "061 123 456",
}


async def make_client(tmp_path: Path, **overrides: object) -> AsyncIterator[AsyncClient]:
    settings = Settings(
        db_path=str(tmp_path / "api.db"), llm_provider="fake", _env_file=None, **overrides
    )
    app = create_app(settings)
    # ASGITransport doesn't run lifespan; enter it by hand so the DB and LLM exist.
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            c.app = app  # type: ignore[attr-defined]
            yield c


@pytest.fixture
async def client(tmp_path: Path) -> AsyncIterator[AsyncClient]:
    async for c in make_client(tmp_path):
        yield c


def app_of(c: AsyncClient) -> FastAPI:
    return c.app  # type: ignore[attr-defined]


async def start(c: AsyncClient) -> str:
    resp = await c.post("/v1/sessions")
    assert resp.status_code == 201
    assert "Osmijeh" in resp.json()["greeting"]
    return resp.json()["session_id"]


async def test_booking_conversation_lands_in_db(client: AsyncClient) -> None:
    app_of(client).state.llm = FakeLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="book_appointment", args=BOOK_ARGS)]),
            LLMResponse(text="Termin je rezervisan."),
        ]
    )
    sid = await start(client)

    resp = await client.post(f"/v1/sessions/{sid}/messages", json={"text": "Da, potvrđujem."})

    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "Termin je rezervisan." and not body["ended"]
    ref = body["tool_calls"][0]["result"]["booking_ref"]
    assert (await app_of(client).state.db.get_by_ref(ref))["status"] == "booked"
    assert resp.headers["x-request-id"]

    detail = (await client.get(f"/v1/sessions/{sid}")).json()
    assert detail["facts"]["booking_ref"] == ref
    assert [line["role"] for line in detail["transcript"]] == ["user", "assistant"]


async def test_errors(client: AsyncClient) -> None:
    assert (await client.post("/v1/sessions/nope/messages", json={"text": "x"})).status_code == 404
    assert (await client.get("/v1/sessions/nope")).status_code == 404
    sid = await start(client)
    assert (await client.post(f"/v1/sessions/{sid}/messages", json={"text": ""})).status_code == 422


async def test_ended_session_returns_409(client: AsyncClient) -> None:
    app_of(client).state.llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="transfer_to_human", args={"reason": "x"})]
            ),
            LLMResponse(text="Spajam Vas."),
        ]
    )
    sid = await start(client)
    first = await client.post(f"/v1/sessions/{sid}/messages", json={"text": "Osobu molim"})
    assert first.json()["ended"]
    again = await client.post(f"/v1/sessions/{sid}/messages", json={"text": "Halo?"})
    assert again.status_code == 409


async def test_unconfigured_llm_returns_503(client: AsyncClient) -> None:
    app_of(client).state.llm = None
    sid = await start(client)
    assert (
        await client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"})
    ).status_code == 503


@pytest.mark.parametrize(("exc", "code"), [(ProviderError("x"), 502), (ProviderTimeout("x"), 504)])
async def test_provider_errors_map_to_status(
    client: AsyncClient, exc: Exception, code: int
) -> None:
    class Broken:
        name = "broken"

        async def complete(self, *args: object) -> LLMResponse:
            raise exc

    app_of(client).state.llm = Broken()
    sid = await start(client)
    assert (
        await client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"})
    ).status_code == code


def wav(seconds: float = 0.5, sr: int = 44_100) -> bytes:
    return pcm_to_wav(float_to_pcm16(np.zeros(int(sr * seconds), np.float32)), sr)


async def post_audio(c: AsyncClient, sid: str, data: bytes, **form: str) -> Response:
    return await c.post(
        f"/v1/sessions/{sid}/turns", files={"audio": ("a.wav", data, "audio/wav")}, data=form
    )


class SpyNoise(Passthrough):
    """Stands in for a real suppressor and records that it ran."""

    calls = 0

    async def process(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
        SpyNoise.calls += 1
        return pcm


async def test_voice_booking_lands_in_db(client: AsyncClient) -> None:
    app = app_of(client)
    app.state.stt = FakeSTT(["Da, potvrđujem."])
    app.state.tts = tts = FakeTTS()
    app.state.llm = FakeLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="book_appointment", args=BOOK_ARGS)]),
            LLMResponse(text="Rezervisano u 10:00, broj je OSM-7K3P."),
        ]
    )
    sid = await start(client)

    resp = await post_audio(client, sid, wav())

    assert resp.status_code == 200
    body = resp.json()
    assert body["transcript"] == "Da, potvrđujem."
    assert body["reply"] == "Rezervisano u 10:00, broj je OSM-7K3P."  # original text
    assert tts.spoken == ["Rezervisano u deset, broj je o es em, sedam ka tri pe."]  # normalized
    ref = body["tool_calls"][0]["result"]["booking_ref"]
    assert (await app.state.db.get_by_ref(ref))["status"] == "booked"
    audio, sr = wav_to_pcm(base64.b64decode(body["audio_wav_base64"]))
    assert sr == 16_000 and audio.size > 0
    assert body["timings"]["total_ms"] >= body["timings"]["first_audio_ms"] > 0

    detail = (await client.get(f"/v1/sessions/{sid}")).json()
    assert len(detail["timings"]) == 1


async def test_empty_transcript_skips_llm(client: AsyncClient) -> None:
    app = app_of(client)
    app.state.stt = FakeSTT([""])
    app.state.tts = FakeTTS()
    app.state.llm = llm = FakeLLM()
    sid = await start(client)

    body = (await post_audio(client, sid, wav())).json()

    assert body["reply"] == NOT_HEARD_TEXT and body["transcript"] == ""
    assert llm.calls == []


@pytest.mark.parametrize(
    ("data", "code"),
    [(b"not a wav", 422), (wav(0), 422), (wav(61, 8000), 422), (b"\0" * (10 * 2**20 + 1), 413)],
)
async def test_bad_upload(client: AsyncClient, data: bytes, code: int) -> None:
    app_of(client).state.stt = FakeSTT()
    app_of(client).state.tts = FakeTTS()
    sid = await start(client)
    assert (await post_audio(client, sid, data)).status_code == code


async def test_voice_provider_errors(client: AsyncClient) -> None:
    class BrokenSTT:
        name = "broken"

        async def transcribe(self, *args: object) -> Transcript:
            raise ProviderTimeout("x")

    app = app_of(client)
    app.state.tts = FakeTTS()
    sid = await start(client)
    assert (await post_audio(client, sid, wav())).status_code == 503  # STT not configured
    app.state.stt = BrokenSTT()
    assert (await post_audio(client, sid, wav())).status_code == 504


async def test_api_key_enforced_when_set(tmp_path: Path) -> None:
    async for c in make_client(tmp_path, api_key="s3cret"):
        assert (await c.post("/v1/sessions")).status_code == 401
        bad = await c.post("/v1/sessions", headers={"X-API-Key": "nope"})
        assert bad.status_code == 401
        ok = await c.post("/v1/sessions", headers={"X-API-Key": "s3cret"})
        assert ok.status_code == 201
        assert (await c.get("/health")).status_code == 200  # health stays open


async def test_turn_noise_override(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(NOISE, "rnnoise", SpyNoise)
    monkeypatch.setattr(SpyNoise, "calls", 0)
    app = app_of(client)
    app.state.stt = FakeSTT(["Halo.", "Halo."])
    app.state.tts = FakeTTS()
    sid = await start(client)

    assert (await post_audio(client, sid, wav())).status_code == 200
    assert SpyNoise.calls == 0  # no override: the server default (passthrough)
    assert (await post_audio(client, sid, wav(), noise="rnnoise")).status_code == 200
    assert SpyNoise.calls == 1
    assert (await post_audio(client, sid, wav(), noise="rnnose")).status_code == 422
