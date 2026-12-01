import pytest

from app.agent import tools
from app.agent.tools import execute_tool, normalize_phone, normalize_ref
from app.db import Database

# 2030-01-07 is a Monday.
SLOT = "2030-01-07T10:00"
PHONE = "061 123 456"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("061 123 456", "+38761123456"),
        ("062/345-6789", "+387623456789"),
        ("+387 61 123 456", "+38761123456"),
        ("0038761123456", "+38761123456"),
        ("033 123 456", "+38733123456"),
        ("+385 91 123 4567", None),  # Croatian: rejected
        ("123", None),
    ],
)
def test_normalize_phone(raw: str, expected: str | None) -> None:
    assert normalize_phone(raw) == expected


def test_normalize_ref() -> None:
    assert normalize_ref("osm 7k3p") == "OSM-7K3P"
    assert normalize_ref("OSM-7K3P") == "OSM-7K3P"


async def book(db: Database, slot: str = SLOT, service_id: int = 1) -> dict:
    return await execute_tool(
        db,
        "book_appointment",
        {
            "service_id": service_id,
            "slot_start": slot,
            "patient_name": "Amra Hodžić",
            "phone": PHONE,
        },
    )


async def test_list_services(db: Database) -> None:
    result = await execute_tool(db, "list_services", {})
    assert [s["name"] for s in result["services"]][0] == "Stomatološki pregled"


async def test_check_availability(db: Database) -> None:
    await book(db)
    args = {"service_id": 1, "date_from": "2030-01-07", "date_to": "2030-01-07"}
    result = await execute_tool(db, "check_availability", args)
    assert SLOT not in result["slots"]
    assert result["slots"][0] == "2030-01-07T08:00"


async def test_check_availability_caps_slots_and_validates(db: Database) -> None:
    week = {"service_id": 1, "date_from": "2030-01-07", "date_to": "2030-01-11"}
    result = await execute_tool(db, "check_availability", week)
    assert len(result["slots"]) == tools.MAX_SLOTS and result["more_available"]

    bad = [
        {**week, "service_id": 99},
        {**week, "date_to": "2030-02-28"},  # too long
        {**week, "date_to": "2030-01-01"},  # before date_from
    ]
    for args in bad:
        assert "error" in await execute_tool(db, "check_availability", args)


async def test_book_happy_path(db: Database) -> None:
    result = await book(db)
    assert result["booking_ref"].startswith("OSM-")
    assert result["phone"] == "+38761123456"
    row = await db.get_by_ref(result["booking_ref"])
    assert row is not None and row["start_at"] == SLOT and row["status"] == "booked"


@pytest.mark.parametrize(
    ("slot", "error_part"),
    [
        ("2020-01-06T10:00", "past"),
        ("2030-01-07T10:15", "grid"),
        ("2030-01-13T10:00", "opening hours"),  # Sunday
    ],
)
async def test_book_rejects_bad_slots(db: Database, slot: str, error_part: str) -> None:
    assert error_part in (await book(db, slot))["error"]


async def test_book_rejects_taken_slot_and_bad_phone(db: Database) -> None:
    await book(db)
    assert "slot_taken" in (await book(db))["error"]
    args = {"service_id": 1, "slot_start": SLOT, "patient_name": "Amra", "phone": "12"}
    assert "phone" in (await execute_tool(db, "book_appointment", args))["error"]


async def test_book_accepts_timezone_aware_slot(db: Database) -> None:
    # 09:00 UTC == 10:00 in Sarajevo in January.
    result = await book(db, "2030-01-07T09:00:00Z")
    assert result["start"] == SLOT


async def test_find_appointment(db: Database) -> None:
    ref = (await book(db))["booking_ref"]
    result = await execute_tool(db, "find_appointment", {"phone": "+387 61 123 456"})
    assert [a["ref"] for a in result["appointments"]] == [ref]


async def test_cancel_appointment(db: Database) -> None:
    ref = (await book(db))["booking_ref"]
    result = await execute_tool(db, "cancel_appointment", {"booking_ref": ref.lower()})
    assert result == {"booking_ref": ref, "status": "cancelled"}
    again = await execute_tool(db, "cancel_appointment", {"booking_ref": ref})
    assert "already cancelled" in again["error"]
    missing = await execute_tool(db, "cancel_appointment", {"booking_ref": "OSM-ZZZZ"})
    assert "no booking" in missing["error"]


async def test_reschedule_appointment(db: Database) -> None:
    ref = (await book(db))["booking_ref"]
    await book(db, "2030-01-07T12:00")
    taken = {"booking_ref": ref, "new_slot_start": "2030-01-07T12:00"}
    assert "slot_taken" in (await execute_tool(db, "reschedule_appointment", taken))["error"]
    ok = {"booking_ref": ref, "new_slot_start": "2030-01-08T09:00"}
    assert (await execute_tool(db, "reschedule_appointment", ok))["status"] == "rescheduled"
    assert (await db.get_by_ref(ref))["start_at"] == "2030-01-08T09:00"


async def test_send_confirmation_dry_run(db: Database) -> None:
    ref = (await book(db))["booking_ref"]
    result = await execute_tool(db, "send_confirmation", {"booking_ref": ref, "channel": "sms"})
    assert result["status"] == "dry_run"
    assert result["to"] == "+38761123456"
    assert ref in result["text"] and "ponedjeljak, 7. januar 2030." in result["text"]
    bad = await execute_tool(db, "send_confirmation", {"booking_ref": ref, "channel": "fax"})
    assert bad["error"] == "invalid arguments"


async def test_transfer_to_human(db: Database) -> None:
    result = await execute_tool(db, "transfer_to_human", {"reason": "jaki bolovi"})
    assert result == {"status": "transferred", "reason": "jaki bolovi"}


async def test_execute_tool_never_raises(db: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "unknown tool" in (await execute_tool(db, "drop_tables", {}))["error"]
    assert (await execute_tool(db, "list_services", {"x": 1}))["error"] == "invalid arguments"

    async def boom(db: Database, a: object) -> dict:
        raise RuntimeError("bug")

    broken = tools.Tool("d", tools.ListServicesArgs, boom)
    monkeypatch.setitem(tools.TOOLS, "list_services", broken)
    assert (await execute_tool(db, "list_services", {}))["error"] == "internal error"
