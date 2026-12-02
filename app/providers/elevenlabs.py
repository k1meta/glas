"""ElevenLabs speech-to-text (Scribe) and text-to-speech, over plain httpx.

Both use the same REST API, key and error handling, so they share one module.
Plain httpx instead of the ElevenLabs SDK: two endpoints don't justify a dependency, and
every request, retry and timeout stays visible here.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import numpy as np

from app.audio import float_to_pcm16, pcm_to_wav
from app.providers.base import AUTO_LANGUAGE, ProviderError, ProviderTimeout, Transcript

log = logging.getLogger(__name__)

BASE_URL = "https://api.elevenlabs.io"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
BACKOFF_S = 0.5


class _ElevenLabs:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float,
        transport: httpx.AsyncBaseTransport | None = None,  # tests inject a mock
    ) -> None:
        # One client per provider: keeps the TLS connection alive between turns,
        # which saves a handshake (~100 ms) on every request.
        self.client = httpx.AsyncClient(
            base_url=BASE_URL,
            headers={"xi-api-key": api_key},
            timeout=timeout_s,
            transport=transport,
        )
        self.model = model

    async def aclose(self) -> None:
        await self.client.aclose()

    async def _send(self, method: str, url: str, stream: bool = False, **kw: Any) -> httpx.Response:
        """Send with one retry after a short backoff on 429/5xx and connection errors.

        Both endpoints are safe to repeat: a failed attempt changes nothing on their side.
        The request is rebuilt per attempt so a multipart body is never reused half-read.
        """
        for attempt in (1, 2):
            try:
                resp = await self.client.send(
                    self.client.build_request(method, url, **kw), stream=stream
                )
            except httpx.TimeoutException as e:
                if attempt == 2:
                    raise ProviderTimeout(f"elevenlabs timeout: {e!r}") from e
            except httpx.TransportError as e:
                if attempt == 2:
                    raise ProviderError(f"elevenlabs connection error: {e!r}") from e
            else:
                if resp.is_success:
                    return resp
                await resp.aread()  # a streamed body must be read before .text works
                await resp.aclose()
                if attempt == 2 or resp.status_code not in RETRYABLE_STATUS:
                    raise ProviderError(f"elevenlabs {resp.status_code}: {resp.text[:200]}")
            log.warning("elevenlabs_retry url=%s", url)
            await asyncio.sleep(BACKOFF_S)
        raise AssertionError("unreachable")


class ElevenLabsSTT(_ElevenLabs):
    name = "elevenlabs"

    async def transcribe(
        self, pcm: np.ndarray, sample_rate: int, language: str = "bs"
    ) -> Transcript:
        wav = pcm_to_wav(float_to_pcm16(pcm), sample_rate)
        data = {"model_id": self.model}
        if language != AUTO_LANGUAGE:  # no language_code = Scribe detects it
            data["language_code"] = language
        resp = await self._send(
            "POST",
            "/v1/speech-to-text",
            data=data,
            files={"file": ("audio.wav", wav, "audio/wav")},
        )
        body = resp.json()
        return Transcript(text=body["text"].strip(), language=body.get("language_code"))


class ElevenLabsTTS(_ElevenLabs):
    name = "elevenlabs"
    sample_rate = 16_000

    def __init__(
        self,
        api_key: str,
        model: str,
        voice_id: str,
        language: str,
        timeout_s: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(api_key, model, timeout_s, transport)
        self.voice_id = voice_id
        self.language = language

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        body: dict[str, Any] = {"text": text, "model_id": self.model}
        # Enforces the language for pronunciation and text normalization.
        # eleven_multilingual_v2 doesn't accept it.
        if self.model != "eleven_multilingual_v2":
            body["language_code"] = self.language
        resp = await self._send(
            "POST",
            f"/v1/text-to-speech/{self.voice_id}/stream",
            stream=True,
            params={"output_format": f"pcm_{self.sample_rate}"},
            json=body,
        )
        # Network chunks can split a 2-byte sample; carry the odd byte to the next chunk.
        leftover = b""
        try:
            async for chunk in resp.aiter_bytes():
                chunk = leftover + chunk
                cut = len(chunk) - len(chunk) % 2
                leftover = chunk[cut:]
                if cut:
                    yield chunk[:cut]
        except httpx.TimeoutException as e:
            raise ProviderTimeout(f"elevenlabs timeout mid-stream: {e!r}") from e
        except httpx.TransportError as e:
            raise ProviderError(f"elevenlabs stream broke: {e!r}") from e
        finally:
            await resp.aclose()
