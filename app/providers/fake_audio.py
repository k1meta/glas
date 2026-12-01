"""Offline STT and TTS for tests and the no-key demo mode."""

from collections.abc import AsyncIterator

import numpy as np

from app.providers.base import Transcript


class FakeSTT:
    """Returns the scripted transcripts in order, then `default` forever."""

    name = "fake"

    def __init__(self, script: list[str] | None = None, default: str = "Trebam termin.") -> None:
        self.script = list(script or [])
        self.default = default

    async def transcribe(
        self, pcm: np.ndarray, sample_rate: int, language: str = "bs"
    ) -> Transcript:
        text = self.script.pop(0) if self.script else self.default
        return Transcript(text=text, language=language)


class FakeTTS:
    """Yields silence, 50 ms per word, and records what it was asked to say."""

    name = "fake"
    sample_rate = 16_000

    def __init__(self) -> None:
        self.spoken: list[str] = []

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        self.spoken.append(text)
        for _ in text.split():
            yield bytes(2 * self.sample_rate // 20)
