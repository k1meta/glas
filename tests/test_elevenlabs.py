import json
from collections.abc import AsyncIterator

import httpx
import numpy as np
import pytest

from app.providers import elevenlabs
from app.providers.base import ProviderError, ProviderTimeout
from app.providers.elevenlabs import ElevenLabsSTT, ElevenLabsTTS

PCM = np.zeros(1600, dtype=np.float32)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(elevenlabs, "BACKOFF_S", 0)


def stt(handler: httpx.MockTransport) -> ElevenLabsSTT:
    return ElevenLabsSTT(api_key="k", model="scribe_v3", timeout_s=5, transport=handler)


def tts(handler: httpx.MockTransport, model: str = "eleven_flash_v2_5") -> ElevenLabsTTS:
    return ElevenLabsTTS(
        api_key="k", model=model, voice_id="v1", language="hr", timeout_s=5, transport=handler
    )


async def test_stt_sends_wav_and_parses_text() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"text": " Dobar dan. ", "language_code": "bos"})

    result = await stt(httpx.MockTransport(handler)).transcribe(PCM, 16_000)

    assert result.text == "Dobar dan." and result.language == "bos"
    req = seen[0]
    assert req.url.path == "/v1/speech-to-text" and req.headers["xi-api-key"] == "k"
    body = req.content
    assert b"scribe_v3" in body and b'name="language_code"' in body and b"RIFF" in body


async def test_stt_auto_language_omits_language_code() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"text": "x", "language_code": "hrv"})

    await stt(httpx.MockTransport(handler)).transcribe(PCM, 16_000, language="auto")

    assert b'name="language_code"' not in seen[0].content


async def test_stt_retries_once_on_5xx() -> None:
    codes = iter([503, 200])

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(next(codes), json={"text": "ok"})

    assert (await stt(httpx.MockTransport(handler)).transcribe(PCM, 16_000)).text == "ok"


async def test_stt_does_not_retry_4xx() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, text="bad key")

    with pytest.raises(ProviderError, match="401"):
        await stt(httpx.MockTransport(handler)).transcribe(PCM, 16_000)
    assert calls == 1


async def test_stt_timeout_after_retry_is_provider_timeout() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    with pytest.raises(ProviderTimeout):
        await stt(httpx.MockTransport(handler)).transcribe(PCM, 16_000)


async def test_tts_streams_whole_samples() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)

        async def body() -> AsyncIterator[bytes]:
            # Odd-sized network chunks: 3 + 3 bytes must come out as 2 + 4.
            yield b"\x01\x02\x03"
            yield b"\x04\x05\x06"

        return httpx.Response(200, content=body())

    chunks = [c async for c in tts(httpx.MockTransport(handler)).synthesize("Dobar dan")]

    assert chunks == [b"\x01\x02", b"\x03\x04\x05\x06"]
    req = seen[0]
    assert req.url.path == "/v1/text-to-speech/v1/stream"
    assert req.url.params["output_format"] == "pcm_16000"
    assert json.loads(req.content) == {
        "text": "Dobar dan",
        "model_id": "eleven_flash_v2_5",
        "language_code": "hr",
    }


async def test_tts_multilingual_v2_omits_language_code() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, content=b"\x00\x00")

    provider = tts(httpx.MockTransport(handler), model="eleven_multilingual_v2")
    assert [c async for c in provider.synthesize("x")] == [b"\x00\x00"]
    assert "language_code" not in json.loads(seen[0].content)


async def test_tts_error_status_is_provider_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": "voice not found"})

    with pytest.raises(ProviderError, match="voice not found"):
        [c async for c in tts(httpx.MockTransport(handler)).synthesize("x")]
