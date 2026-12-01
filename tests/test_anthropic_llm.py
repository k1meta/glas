"""AnthropicLLM against a mocked HTTP transport: request shape, parsing, error mapping."""

import json
from typing import Any

import anthropic
import httpx2
import pytest

from app.providers.base import Message, ProviderError, ProviderTimeout, ToolSpec
from app.providers.llm.anthropic import REFUSAL_TEXT, AnthropicLLM

TOOLS = [ToolSpec(name="list_services", description="d", parameters={"type": "object"})]


def make_llm(handler: Any) -> AnthropicLLM:
    llm = AnthropicLLM(api_key="test", model="claude-opus-5-5", effort="low", timeout_s=5)
    llm.client = anthropic.AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return llm


def reply(content: list[dict[str, Any]], stop: str = "end_turn") -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    )


async def test_request_shape_and_tool_call_parsing() -> None:
    sent: dict[str, Any] = {}
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "text", "text": "Provjeravam."},
        {"type": "tool_use", "id": "tu_1", "name": "list_services", "input": {}},
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.update(json.loads(request.content))
        return reply(blocks, stop="tool_use")

    history = [
        Message(role="user", text="Dobar dan"),
        Message(role="assistant", provider_blocks=[{"type": "text", "text": "Izvolite."}]),
        Message(role="user", text="Koje usluge imate?"),
    ]
    resp = await make_llm(handler).complete("SYS", history, TOOLS)

    assert sent["system"] == "SYS"
    assert sent["output_config"] == {"effort": "low"}
    assert sent["fallbacks"] == "default"
    assert "thinking" not in sent
    assert sent["tools"][0]["input_schema"] == {"type": "object"}
    assert sent["messages"][1]["content"] == [{"type": "text", "text": "Izvolite."}]
    assert resp.text == "Provjeravam."
    assert resp.tool_calls[0].name == "list_services"
    assert resp.provider_blocks is not None
    assert resp.provider_blocks[0]["signature"] == "sig"  # thinking kept for verbatim replay


async def test_refusal_returns_canned_text() -> None:
    llm = make_llm(lambda r: reply([], stop="refusal"))
    resp = await llm.complete("SYS", [Message(role="user", text="x")], TOOLS)
    assert resp.text == REFUSAL_TEXT
    assert resp.provider_blocks is None


async def test_errors_map_to_provider_errors() -> None:
    llm = make_llm(lambda r: httpx2.Response(500, json={"type": "error", "error": {}}))
    with pytest.raises(ProviderError):
        await llm.complete("SYS", [Message(role="user", text="x")], TOOLS)

    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderTimeout):
        await make_llm(timeout).complete("SYS", [Message(role="user", text="x")], TOOLS)
