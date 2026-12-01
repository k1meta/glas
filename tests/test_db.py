from datetime import date, datetime

import pytest

from app.db import Database, SlotTaken, free_slots, is_bookable

# 2030-01-07 is a Monday; far enough ahead that "now" never makes it past.
MON = date(2030, 1, 7)
NOW = datetime(2030, 1, 1, 9, 0)


def test_free_slots_follow_opening_hours() -> None:
    slots = free_slots(MON, MON, 30, [], NOW)
    assert slots[0] == "2030-01-07T08:00"
    assert slots[-1] == "2030-01-07T15:30"  # 30-min service must end by 16:00
    assert len(slots) == 16


def test_free_slots_long_service_fits_before_close() -> None:
    assert free_slots(MON, MON, 60, [], NOW)[-1] == "2030-01-07T15:00"


def test_saturday_short_and_sunday_closed() -> None:
    sat, sun = date(2030, 1, 12), date(2030, 1, 13)
    assert free_slots(sat, sat, 30, [], NOW)[-1] == "2030-01-12T12:30"
    assert free_slots(sun, sun, 30, [], NOW) == []


def test_free_slots_skip_past_and_booked() -> None:
    now = datetime(2030, 1, 7, 9, 0)
    booked = [("2030-01-07T10:00", "2030-01-07T11:00")]
    slots = free_slots(MON, MON, 60, booked, now)
    assert slots[0] == "2030-01-07T11:00"  # 09:00 is "now"; 09:30 and 10:xx overlap the booking
    assert "2030-01-07T09:30" not in slots


def test_is_bookable_rejects_off_grid_and_closed() -> None:
    assert is_bookable(datetime(2030, 1, 7, 8, 0), 30)
    assert not is_bookable(datetime(2030, 1, 7, 8, 15), 30)
    assert not is_bookable(datetime(2030, 1, 7, 15, 30), 60)
    assert not is_bookable(datetime(2030, 1, 13, 10, 0), 30)


async def test_seed_is_idempotent(db: Database) -> None:
    await db.init()
    assert len(await db.list_services()) == 6


async def test_book_rejects_overlap_and_reschedule_ignores_self(db: Database) -> None:
    ref = await db.book(3, "Amra Hodžić", "+38761111222", "2030-01-07T10:00", "2030-01-07T11:00")
    assert ref.startswith("OSM-")
    with pytest.raises(SlotTaken):
        await db.book(1, "Edin Đulić", "+38762333444", "2030-01-07T10:30", "2030-01-07T11:00")
    # Moving a booking 30 minutes overlaps only itself, so it's allowed.
    await db.reschedule(ref, "2030-01-07T10:30", "2030-01-07T11:30")
    assert (await db.get_by_ref(ref))["start_at"] == "2030-01-07T10:30"


async def test_cancel_frees_slot(db: Database) -> None:
    ref = await db.book(1, "Amra Hodžić", "+38761111222", "2030-01-07T10:00", "2030-01-07T10:30")
    assert await db.cancel(ref)
    assert not await db.cancel(ref)  # already cancelled
    assert await db.booked_between("2030-01-07T00:00", "2030-01-08T00:00") == []
