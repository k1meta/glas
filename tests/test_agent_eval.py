"""The agent eval's judge, driven by a scripted FakeLLM so it runs offline in CI."""

from app.providers.base import LLMResponse, ToolCall
from app.providers.llm.fake import FakeLLM
from eval.agent_eval import judge, load_scenarios, pinned_clock, run_scenario

SCENARIO = next(s for s in load_scenarios() if s["id"] == "book_basic")


def booking(slot: str) -> list[LLMResponse]:
    args = {
        "service_id": 1,
        "slot_start": slot,
        "patient_name": "Emin Cenanovic",  # no diacritics: still the same patient
        "phone": "061 123 456",
    }
    return [
        LLMResponse(text="Recite ime i broj."),
        LLMResponse(text="Može."),
        LLMResponse(text="Potvrđujete?"),
        LLMResponse(tool_calls=[ToolCall(id="c1", name="book_appointment", args=args)]),
        LLMResponse(text="Rezervisano, referenca OSM-ZZZZ."),  # not a real ref
    ]


async def test_right_booking_passes() -> None:
    with pinned_clock():
        row, log = await run_scenario(SCENARIO, FakeLLM(booking("2026-12-15T10:00")), run=0)
    assert row["success"] == 1 and row["wrong_bookings"] == 0
    assert row["turns"] == 4 and row["turns_to_success"] == 4
    assert row["invented_refs"] == 1
    assert log[-1]["tools"][0]["name"] == "book_appointment"


async def test_wrong_slot_is_a_wrong_booking() -> None:
    with pinned_clock():
        row, _ = await run_scenario(SCENARIO, FakeLLM(booking("2026-12-15T11:00")), run=0)
    assert row["success"] == 0 and row["wrong_bookings"] == 1
    assert "missing 2026-12-15T10:00" in row["reason"]


def test_cancel_not_done_is_a_failure_but_not_a_wrong_booking() -> None:
    scenario = next(s for s in load_scenarios() if s["id"] == "cancel_by_ref")
    setup = scenario["setup"][0]
    row = {"ref": setup["ref"], "start_at": setup["start"], "status": "booked"}
    assert judge(scenario, [row], ["cancel_appointment"]) == (False, 0, "OSM-K7P3 still booked")
