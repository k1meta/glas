"""Provider interfaces. Protocols (not base classes) so the eval can swap implementations
without inheritance. STT/TTS/noise interfaces arrive with the phases that use them."""

from typing import Any, Literal, Protocol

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
