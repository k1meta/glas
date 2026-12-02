"""Provider interfaces. Protocols (not base classes) so the eval can swap implementations
without inheritance."""

from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel


class ProviderError(Exception):
    """An upstream provider failed. The API maps this to 502."""


class ProviderTimeout(ProviderError):
    """An upstream provider timed out. The API maps this to 504."""


class ToolCall(BaseModel):
    id: str
    name: str
    args: dict[str, Any]


class ToolResult(BaseModel):
    call_id: str
    content: str  # JSON text
    is_error: bool = False


class Message(BaseModel):
    role: Literal["user", "assistant"]
    text: str = ""
    tool_calls: list[ToolCall] = []
    tool_results: list[ToolResult] = []
    # The provider's raw content blocks, replayed verbatim on the next request.
    # Anthropic needs this: thinking blocks must come back unchanged.
    provider_blocks: list[dict[str, Any]] | None = None


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


class LLMResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = []
    provider_blocks: list[dict[str, Any]] | None = None


class LLM(Protocol):
    name: str

    async def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse: ...


# Audio inside the app is float32 mono in [-1, 1] at 16 kHz (see app/audio.py).


# Pass as `language` to let the STT provider detect the language (the eval's language sweep).
AUTO_LANGUAGE = "auto"


class Transcript(BaseModel):
    text: str
    language: str | None = None  # what the provider detected or was told


class NoiseSuppressor(Protocol):
    name: str

    async def process(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray: ...


class SpeechToText(Protocol):
    name: str

    async def transcribe(
        self, pcm: np.ndarray, sample_rate: int, language: str = "bs"
    ) -> Transcript: ...


class TextToSpeech(Protocol):
    name: str
    sample_rate: int  # of the PCM it yields

    # Yields raw PCM16 little-endian mono chunks as they arrive. Raw PCM, not MP3: the
    # browser demo plays it with Web Audio and the eval feeds it back into STT.
    def synthesize(self, text: str) -> AsyncIterator[bytes]: ...
