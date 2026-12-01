from app.providers.base import LLMResponse, Message, ToolSpec


class FakeLLM:
    """Scripted LLM for offline tests: returns the scripted responses in order.

    Once the script runs out it echoes the last user text, so LLM_PROVIDER=fake
    also works as a no-key demo mode.
    """

    name = "fake"

    def __init__(self, script: list[LLMResponse] | None = None) -> None:
        self.script = list(script or [])
        self.calls: list[list[Message]] = []  # what the agent sent, for assertions

    async def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        self.calls.append([m.model_copy(deep=True) for m in messages])
        if self.script:
            return self.script.pop(0)
        last = next((m.text for m in reversed(messages) if m.role == "user" and m.text), "")
        return LLMResponse(text=f"(fake) {last}")
