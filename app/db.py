"""SQLite storage. Stdlib sqlite3, run in a worker thread so the event loop never blocks.

Each call opens its own connection: connecting to a local file is cheap, and it avoids
sharing one connection across threads.
"""

import asyncio
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from app.seed import OPENING_HOURS, SERVICES

TZ = ZoneInfo("Europe/Sarajevo")
SLOT_MINUTES = 30
# Bosnian has no Q, W, X, Y; I/O and 0/1 dropped because they get confused when read aloud.
REF_ALPHABET = "ABCDEFGHJKLMNPRSTUVZ23456789"

SCHEMA = """
CREATE TABLE IF NOT EXISTS services (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    duration_min INTEGER NOT NULL,
    price_km INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY,
    ref TEXT NOT NULL UNIQUE,
    service_id INTEGER NOT NULL REFERENCES services(id),
    patient_name TEXT NOT NULL,
    phone TEXT NOT NULL,
    start_at TEXT NOT NULL,  -- local Europe/Sarajevo time, 'YYYY-MM-DDTHH:MM'
    end_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('booked', 'cancelled')),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS appointments_phone ON appointments(phone);
"""


class SlotTaken(Exception):
    """The requested time overlaps an existing booking."""


def fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M")


def now_local() -> datetime:
    # Naive local time: everything in the DB is clinic-local, so comparisons stay simple.
    return datetime.now(TZ).replace(tzinfo=None, second=0, microsecond=0)


def is_bookable(start: datetime, duration_min: int) -> bool:
    """On the 30-minute grid, inside opening hours, and finished before closing."""
    hours = OPENING_HOURS.get(start.weekday())
    if hours is None or start.minute % SLOT_MINUTES or start.second:
        return False
    end = start + timedelta(minutes=duration_min)
    day_open = datetime.combine(start.date(), time(hours[0]))
    day_close = datetime.combine(start.date(), time(hours[1]))
    return day_open <= start and end <= day_close


def free_slots(
    day_from: date,
    day_to: date,
    duration_min: int,
    booked: list[tuple[str, str]],
    now: datetime,
) -> list[str]:
    """Slot starts in [day_from, day_to] that fit `duration_min` and overlap no booking."""
    busy = [(datetime.fromisoformat(s), datetime.fromisoformat(e)) for s, e in booked]
    out: list[str] = []
    day = day_from
    while day <= day_to:
        hours = OPENING_HOURS.get(day.weekday())
        if hours:
            start = datetime.combine(day, time(hours[0]))
            while is_bookable(start, duration_min):
                end = start + timedelta(minutes=duration_min)
                if start > now and not any(s < end and start < e for s, e in busy):
                    out.append(fmt(start))
                start += timedelta(minutes=SLOT_MINUTES)
        day += timedelta(days=1)
    return out


class Database:
    def __init__(self, path: str) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None: autocommit, transactions only where we BEGIN explicitly.
        conn = sqlite3.connect(self.path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        # BEGIN IMMEDIATE takes the write lock up front, so "check overlap, then insert"
        # can't interleave with another booking. This is what prevents double-booking.
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def _query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            return [dict(r) for r in conn.execute(sql, params)]

    def init_sync(self) -> None:
        """Create tables and seed services if empty. Idempotent."""
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)
            conn.executemany("INSERT OR IGNORE INTO services VALUES (?, ?, ?, ?)", SERVICES)

    async def init(self) -> None:
        await asyncio.to_thread(self.init_sync)

    async def list_services(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._query, "SELECT * FROM services ORDER BY id")

    async def get_service(self, service_id: int) -> dict[str, Any] | None:
        rows = await asyncio.to_thread(
            self._query, "SELECT * FROM services WHERE id = ?", (service_id,)
        )
        return rows[0] if rows else None

    async def booked_between(self, start: str, end: str) -> list[tuple[str, str]]:
        rows = await asyncio.to_thread(
            self._query,
            "SELECT start_at, end_at FROM appointments "
            "WHERE status = 'booked' AND start_at < ? AND end_at > ?",
            (end, start),
        )
        return [(r["start_at"], r["end_at"]) for r in rows]

    async def get_by_ref(self, ref: str) -> dict[str, Any] | None:
        rows = await asyncio.to_thread(
            self._query,
            "SELECT a.*, s.name AS service_name FROM appointments a "
            "JOIN services s ON s.id = a.service_id WHERE a.ref = ?",
            (ref,),
        )
        return rows[0] if rows else None

    async def find_upcoming(self, phone: str, after: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(
            self._query,
            "SELECT a.ref, a.start_at, a.patient_name, s.name AS service_name "
            "FROM appointments a JOIN services s ON s.id = a.service_id "
            "WHERE a.phone = ? AND a.status = 'booked' AND a.start_at > ? ORDER BY a.start_at",
            (phone, after),
        )

    @staticmethod
    def _overlaps(conn: sqlite3.Connection, start: str, end: str, ignore_ref: str = "") -> bool:
        row = conn.execute(
            "SELECT 1 FROM appointments WHERE status = 'booked' "
            "AND start_at < ? AND end_at > ? AND ref != ? LIMIT 1",
            (end, start, ignore_ref),
        ).fetchone()
        return row is not None

    def _book(self, service_id: int, name: str, phone: str, start: str, end: str) -> str:
        with self._write_tx() as conn:
            if self._overlaps(conn, start, end):
                raise SlotTaken(start)
            # We hold the write lock, so check-then-insert on the ref is race-free too.
            while True:
                ref = "OSM-" + "".join(secrets.choice(REF_ALPHABET) for _ in range(4))
                if not conn.execute("SELECT 1 FROM appointments WHERE ref = ?", (ref,)).fetchone():
                    break
            conn.execute(
                "INSERT INTO appointments "
                "(ref, service_id, patient_name, phone, start_at, end_at, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'booked', ?)",
                (ref, service_id, name, phone, start, end, fmt(now_local())),
            )
            return ref

    async def book(self, service_id: int, name: str, phone: str, start: str, end: str) -> str:
        """Insert a booking and return its reference. Raises SlotTaken on overlap."""
        return await asyncio.to_thread(self._book, service_id, name, phone, start, end)

    def _reschedule(self, ref: str, start: str, end: str) -> None:
        with self._write_tx() as conn:
            if self._overlaps(conn, start, end, ignore_ref=ref):
                raise SlotTaken(start)
            conn.execute(
                "UPDATE appointments SET start_at = ?, end_at = ? WHERE ref = ?", (start, end, ref)
            )

    async def reschedule(self, ref: str, start: str, end: str) -> None:
        await asyncio.to_thread(self._reschedule, ref, start, end)

    def _cancel(self, ref: str) -> bool:
        with self._write_tx() as conn:
            cur = conn.execute(
                "UPDATE appointments SET status = 'cancelled' WHERE ref = ? AND status = 'booked'",
                (ref,),
            )
            return cur.rowcount == 1

    async def cancel(self, ref: str) -> bool:
        """True if a booked appointment was cancelled."""
        return await asyncio.to_thread(self._cancel, ref)
