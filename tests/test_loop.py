import json
from datetime import datetime

from app.agent import loop
from app.agent.loop import Session, new_session, run_turn, trim_history
from app.db import Database
from app.providers.base import LLMResponse, Message, ToolCall
from app.providers.llm.fake import FakeLLM

BOOK_ARGS = {
    "service_id": 1,
    "slot_start": "2030-01-07T10:00",
    "patient_name": "Amra Hodžić",
    "phone": "061 123 456",
}


def call(name: str, args: dict, id: str = "c1") -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(id=id, name=name, args=args)])


async def test_new_session_freezes_bosnian_prompt(db: Database) -> None:
    s = await new_session(db, now=datetime(2026, 12, 15, 9, 30))
    assert "Danas je utorak, 15. decembar 2026." in s.system_prompt
    assert "Čišćenje kamenca" in s.system_prompt
    assert "- nedjelja: zatvoreno" in s.system_prompt


async def test_tool_call_then_text_books_in_db(db: Database) -> None:
    s = await new_session(db)
    llm = FakeLLM([call("book_appointment", BOOK_ARGS), LLMResponse(text="Rezervisano.")])

    result = await run_turn(s, "Da, potvrđujem.", llm, db)

    assert result.reply == "Rezervisano."
    ref = result.tool_calls[0].result["booking_ref"]
    assert (await db.get_by_ref(ref)) is not None
    assert s.facts["booking_ref"] == ref and s.facts["phone"] == "+38761123456"
    # Second LLM call saw the tool result, paired with the tool call's id.
    tool_msg = llm.calls[1][-1]
    assert tool_msg.tool_results[0].call_id == "c1"
    assert json.loads(tool_msg.tool_results[0].content)["booking_ref"] == ref


async def test_tool_error_is_fed_back_not_raised(db: Database) -> None:
    s = await new_session(db)
    llm = FakeLLM([call("cancel_appointment", {"booking_ref": "OSM-ZZZZ"}), LLMResponse(text="x")])
    await run_turn(s, "Otkažite", llm, db)
    result = llm.calls[1][-1].tool_results[0]
    assert result.is_error and "no booking" in result.content
    assert "booking_ref" not in s.facts


async def test_unknown_tool_is_an_error_result(db: Database) -> None:
    s = await new_session(db)
    llm = FakeLLM([call("hack", {}), LLMResponse(text="x")])
    result = await run_turn(s, "?", llm, db)
    assert "unknown tool" in result.tool_calls[0].result["error"]


async def test_max_tool_steps_cap(db: Database) -> None:
    s = await new_session(db)
    llm = FakeLLM([call("list_services", {}, id=f"c{i}") for i in range(10)])
    result = await run_turn(s, "?", llm, db)
    assert result.reply == loop.STEP_LIMIT_TEXT
    assert len(llm.calls) == loop.MAX_TOOL_STEPS
    assert s.messages[-1].text == loop.STEP_LIMIT_TEXT


async def test_transfer_ends_session(db: Database) -> None:
    s = await new_session(db)
    llm = FakeLLM([call("transfer_to_human", {"reason": "hitno"}), LLMResponse(text="Spajam.")])
    result = await run_turn(s, "Hitno mi je", llm, db)
    assert result.ended and s.ended
    assert s.handoff is not None and "hitno" in s.handoff


def test_trim_history_keeps_recent_turns_and_facts() -> None:
    s = Session(id="s", created_at="", system_prompt="")
    s.facts = {"patient_name": "Amra Hodžić"}
    for i in range(loop.MAX_HISTORY_TURNS + 1):
        s.messages.append(Message(role="user", text=f"u{i}"))
        thinking = {"type": "thinking", "thinking": "", "signature": "x"}
        s.messages.append(
            Message(
                role="assistant",
                text=f"a{i}",
                provider_blocks=[thinking, {"type": "text", "text": f"a{i}"}],
            )
        )

    trim_history(s)

    assert "Amra Hodžić" in s.messages[0].text
    user_texts = [m.text for m in s.messages[1:] if m.role == "user"]
    assert len(user_texts) == loop.KEEP_TURNS and user_texts[-1] == f"u{loop.MAX_HISTORY_TURNS}"
    for m in s.messages:
        assert all(b["type"] != "thinking" for b in m.provider_blocks or [])


def test_trim_history_noop_when_short() -> None:
    s = Session(id="s", created_at="", system_prompt="")
    s.messages = [Message(role="user", text="Dobar dan")]
    trim_history(s)
    assert len(s.messages) == 1
