import logging
from typing import Any

import anthropic

from app.providers.base import (
    LLMResponse,
    Message,
    ProviderError,
    ProviderTimeout,
    ToolCall,
    ToolSpec,
)

log = logging.getLogger(__name__)

REFUSAL_TEXT = "Izvinite, s tim vam ne mogu pomoći. Mogu li pomoći oko termina u ordinaciji?"


def to_api_message(m: Message) -> dict[str, Any]:
    if m.provider_blocks is not None:
        return {"role": m.role, "content": m.provider_blocks}
    content: list[dict[str, Any]] = [
        # The API requires tool_result blocks first in a user message.
        {
            "type": "tool_result",
            "tool_use_id": r.call_id,
            "content": r.content,
            "is_error": r.is_error,
        }
        for r in m.tool_results
    ]
    if m.text:
        content.append({"type": "text", "text": m.text})
    content += [
        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in m.tool_calls
    ]
    return {"role": m.role, "content": content}


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, api_key: str, model: str, effort: str, timeout_s: float) -> None:
        # One SDK retry (with backoff) on 408/409/429/5xx and connection errors.
        self.client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=1)
        self.model = model
        self.effort = effort

    async def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        try:
            # No `thinking` param: current models default to adaptive thinking; effort controls depth.
            # No forced tool_choice: current models reject it, and the prompt steers tool use.
            resp = await self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[to_api_message(m) for m in messages],
                tools=[
                    {"name": t.name, "description": t.description, "input_schema": t.parameters}
                    for t in tools
                ],
                output_config={"effort": self.effort},
                # If a safety classifier declines, the API retries on a fallback model in-call.
                # Models without fallback support (e.g. Haiku 5.5) just run alone.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APITimeoutError as e:  # subclass of APIConnectionError: catch first
            raise ProviderTimeout(f"anthropic timeout: {e}") from e
        except anthropic.APIStatusError as e:
            raise ProviderError(f"anthropic {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise ProviderError(f"anthropic connection error: {e}") from e

        usage = resp.usage
        log.info(
            "llm_call model=%s stop=%s in_tokens=%s out_tokens=%s cache_read=%s",
            resp.model,
            resp.stop_reason,
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read_input_tokens,
        )
        if resp.stop_reason == "refusal":
            return LLMResponse(text=REFUSAL_TEXT)

        return LLMResponse(
            text=" ".join(b.text for b in resp.content if b.type == "text").strip(),
            tool_calls=[
                ToolCall(id=b.id, name=b.name, args=dict(b.input))
                for b in resp.content
                if b.type == "tool_use"
            ],
            provider_blocks=[b.to_dict() for b in resp.content],
        )
