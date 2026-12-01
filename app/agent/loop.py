"""The agent loop: call the LLM, run the tools it asks for, feed results back, repeat.

Hand-written on purpose (no framework): the whole control flow fits on one screen.
"""

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.agent.prompts import build_system_prompt
from app.agent.tools import TOOL_SPECS, execute_tool
from app.db import Database, fmt, now_local
from app.providers.base import LLM, Message, ToolResult

log = logging.getLogger(__name__)

MAX_TOOL_STEPS = 5  # LLM calls per caller turn; stops a model stuck in a tool loop
MAX_HISTORY_TURNS = 12  # caller turns kept before trimming
KEEP_TURNS = 6  # caller turns kept after trimming

STEP_LIMIT_TEXT = "Izvinite, imam poteškoća s obradom zahtjeva. Možete li to ponoviti?"
# Keys copied from successful tool results into the running facts summary.
FACT_KEYS = ("patient_name", "phone", "service", "booking_ref", "start", "status")


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


class TurnResult(BaseModel):
    reply: str
    tool_calls: list[ToolCallRecord]
    ended: bool


class Timings(BaseModel):
    """Per-stage wall time of one voice turn, in milliseconds."""

    noise_ms: float
    stt_ms: float
    agent_ms: float  # LLM calls plus tool runs
    tts_first_byte_ms: float
    tts_ms: float
    # End of caller audio to first reply audio: what the caller actually waits.
    first_audio_ms: float
    total_ms: float


@dataclass
class Session:
    id: str
    created_at: str
    system_prompt: str  # frozen at creation, see prompts.py
    messages: list[Message] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)
    tool_log: list[ToolCallRecord] = field(default_factory=list)
    timings: list[Timings] = field(default_factory=list)  # one per voice turn
    ended: bool = False
    handoff: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)


async def new_session(db: Database, now: datetime | None = None) -> Session:
    now = now or now_local()
    return Session(
        id=uuid.uuid4().hex,
        created_at=fmt(now),
        system_prompt=build_system_prompt(now, await db.list_services()),
    )


def _strip_thinking(m: Message) -> Message:
    if not m.provider_blocks:
        return m
    blocks = [
        b for b in m.provider_blocks if b.get("type") not in ("thinking", "redacted_thinking")
    ]
    return m.model_copy(update={"provider_blocks": blocks or None})


def trim_history(session: Session) -> None:
    """Keep the last KEEP_TURNS caller turns plus a summary of confirmed facts.

    Cuts only at caller-turn starts, so a tool call is never separated from its result.
    Thinking blocks are stripped from the kept turns: Claude binds each one to the full
    history it was produced with, so replaying it after a cut is rejected. Phone calls
    rarely get this long; this bounds cost and latency when one does.
    """
    turn_starts = [i for i, m in enumerate(session.messages) if m.role == "user" and m.text]
    if len(turn_starts) <= MAX_HISTORY_TURNS:
        return
    kept = [_strip_thinking(m) for m in session.messages[turn_starts[-KEEP_TURNS] :]]
    facts = "; ".join(f"{k}: {v}" for k, v in session.facts.items()) or "nema"
    summary = Message(
        role="user",
        text=f"[Sažetak ranijeg dijela razgovora. Potvrđeni podaci: {facts}]",
    )
    session.messages = [summary, *kept]
    log.info("history_trimmed kept_turns=%d", KEEP_TURNS)


async def run_turn(session: Session, text: str, llm: LLM, db: Database) -> TurnResult:
    trim_history(session)
    session.messages.append(Message(role="user", text=text))
    records: list[ToolCallRecord] = []

    for _ in range(MAX_TOOL_STEPS):
        resp = await llm.complete(session.system_prompt, session.messages, TOOL_SPECS)
        session.messages.append(
            Message(
                role="assistant",
                text=resp.text,
                tool_calls=resp.tool_calls,
                provider_blocks=resp.provider_blocks,
            )
        )
        if not resp.tool_calls:
            return TurnResult(reply=resp.text, tool_calls=records, ended=session.ended)

        # Sequential, not gathered: tools write to SQLite and order should be deterministic.
        results: list[ToolResult] = []
        for call in resp.tool_calls:
            result = await execute_tool(db, call.name, call.args)
            is_error = "error" in result
            log.info("tool_call tool=%s error=%s", call.name, is_error)
            record = ToolCallRecord(name=call.name, args=call.args, result=result)
            records.append(record)
            session.tool_log.append(record)
            if not is_error:
                session.facts.update({k: str(result[k]) for k in FACT_KEYS if k in result})
            if result.get("status") == "transferred":
                session.ended = True
                session.handoff = f"{result['reason']} | facts: {session.facts}"
            results.append(
                ToolResult(
                    call_id=call.id,
                    content=json.dumps(result, ensure_ascii=False),
                    is_error=is_error,
                )
            )
        # All results go back in one message: splitting them discourages parallel tool calls.
        session.messages.append(Message(role="user", tool_results=results))

    log.warning("tool_step_limit steps=%d", MAX_TOOL_STEPS)
    session.messages.append(Message(role="assistant", text=STEP_LIMIT_TEXT))
    return TurnResult(reply=STEP_LIMIT_TEXT, tool_calls=records, ended=session.ended)
