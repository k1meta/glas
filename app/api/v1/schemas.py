from typing import Literal

from pydantic import BaseModel, Field

from app.agent.loop import Timings, ToolCallRecord


class SessionCreated(BaseModel):
    session_id: str = Field(examples=["3f2b9c0e8d1a4f6b9e7c5a2d1b0f4e3c"])
    greeting: str = Field(description="What the receptionist says when the call is picked up.")


class MessageIn(BaseModel):
    text: str = Field(
        min_length=1, max_length=2000, examples=["Trebam termin za pregled u utorak."]
    )


class MessageOut(BaseModel):
    reply: str = Field(examples=["Imam slobodno u utorak u devet ili u deset i trideset."])
    tool_calls: list[ToolCallRecord] = Field(description="Tools the agent ran for this turn.")
    ended: bool = Field(description="True once the call was handed to a human.")


class TurnOut(MessageOut):
    transcript: str = Field(
        description="What speech-to-text heard.", examples=["Trebam termin za pregled u utorak."]
    )
    timings: Timings
    audio_wav_base64: str = Field(
        description="The spoken reply as a base64-encoded 16-bit mono WAV."
    )


class TranscriptLine(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class SessionDetail(BaseModel):
    session_id: str
    created_at: str
    ended: bool
    handoff: str | None
    facts: dict[str, str] = Field(description="Confirmed facts collected from tool results.")
    transcript: list[TranscriptLine]
    tool_calls: list[ToolCallRecord]
    timings: list[Timings] = Field(description="Per-stage timings of each voice turn.")
