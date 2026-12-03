"""Agent tools: a pydantic args model + an async function each.

The args model does double duty: `model_json_schema()` is the JSON schema the LLM sees,
and `model_validate()` checks what the LLM sends back. Tools never raise: every failure
becomes {"error": ...} so the model can explain it to the caller and recover.
"""

import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from app.agent.prompts import format_date_bs
from app.db import TZ, Database, SlotTaken, fmt, free_slots, is_bookable, now_local
from app.providers.base import ToolSpec
from app.seed import CLINIC_ADDRESS, CLINIC_NAME

log = logging.getLogger(__name__)

MAX_RANGE_DAYS = 14
MAX_SLOTS = 20  # keeps the tool result (and the context) small

Result = dict[str, Any]


def normalize_phone(raw: str) -> str | None:
    """Bosnian number in any common spoken/written form -> '+387...', else None.

    Accepts '061 123 456', '0038761123456', '+387 61 123 456'. Foreign numbers are
    rejected on purpose: the clinic and the SMS sender are local.
    """
    digits = re.sub(r"\D", "", raw)
    if digits.startswith("00"):
        digits = digits[2:]
    elif digits.startswith("0"):
        digits = "387" + digits[1:]
    if not digits.startswith("387") or not 11 <= len(digits) <= 12:
        return None
    return "+" + digits


def normalize_ref(raw: str) -> str:
    """'osm 7k3p' / 'OSM7K3P' -> 'OSM-7K3P' (STT and the LLM both mangle separators)."""
    s = re.sub(r"[\s\-.]", "", raw.upper())
    return f"OSM-{s[3:]}" if s.startswith("OSM") else s


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _to_local(v: datetime) -> datetime:
    # The model may send a timezone; the DB stores clinic-local naive times.
    return v.astimezone(TZ).replace(tzinfo=None) if v.tzinfo else v


LocalDateTime = Annotated[datetime, AfterValidator(_to_local)]

# No example ref here on purpose: with "e.g. OSM-7K3P" in the schema, Haiku rewrote the
# spelled-out ref OSM-K7P3 as OSM-7K3P (the same characters in the example's order).
BookingRef = Annotated[
    str,
    Field(
        description="Booking reference: OSM- and 4 letters/digits, copied in exactly "
        "the order the caller said them."
    ),
]


class ListServicesArgs(Args):
    pass


class CheckAvailabilityArgs(Args):
    service_id: int
    date_from: date = Field(description="First day to search, YYYY-MM-DD.")
    date_to: date = Field(description=f"Last day to search, at most {MAX_RANGE_DAYS} days later.")


class BookAppointmentArgs(Args):
    service_id: int
    slot_start: LocalDateTime = Field(
        description="Slot start from check_availability, YYYY-MM-DDTHH:MM."
    )
    patient_name: str = Field(min_length=2, max_length=100, description="First and last name.")
    phone: str = Field(description="Caller's phone number, e.g. 061 123 456.")


class FindAppointmentArgs(Args):
    phone: str


class CancelAppointmentArgs(Args):
    booking_ref: BookingRef


class RescheduleAppointmentArgs(Args):
    booking_ref: BookingRef
    new_slot_start: LocalDateTime = Field(description="New slot start, YYYY-MM-DDTHH:MM.")


class SendConfirmationArgs(Args):
    booking_ref: BookingRef
    channel: Literal["sms", "whatsapp"]


class TransferToHumanArgs(Args):
    reason: str = Field(min_length=1, max_length=500, description="Short handoff summary.")


async def list_services(db: Database, a: ListServicesArgs) -> Result:
    return {"services": await db.list_services()}


async def check_availability(db: Database, a: CheckAvailabilityArgs) -> Result:
    service = await db.get_service(a.service_id)
    if service is None:
        return {"error": f"unknown service_id {a.service_id}"}
    now = now_local()
    date_from = max(a.date_from, now.date())
    if a.date_to < date_from:
        return {"error": "date_to is before date_from or in the past"}
    if (a.date_to - date_from).days > MAX_RANGE_DAYS:
        return {"error": f"range too long; search at most {MAX_RANGE_DAYS} days at a time"}
    booked = await db.booked_between(
        fmt(datetime.combine(date_from, datetime.min.time())),
        fmt(datetime.combine(a.date_to + timedelta(days=1), datetime.min.time())),
    )
    slots = free_slots(date_from, a.date_to, service["duration_min"], booked, now)
    return {
        "service": service["name"],
        "duration_min": service["duration_min"],
        "slots": slots[:MAX_SLOTS],
        "more_available": len(slots) > MAX_SLOTS,
    }


async def _check_slot(db: Database, service_id: int, start: datetime) -> Result | datetime:
    """Shared validation for book/reschedule: the end time, or an error result."""
    service = await db.get_service(service_id)
    if service is None:
        return {"error": f"unknown service_id {service_id}"}
    if start <= now_local():
        return {"error": "slot is in the past"}
    if not is_bookable(start, service["duration_min"]):
        return {"error": "slot is outside opening hours or not on the 30-minute grid"}
    return start + timedelta(minutes=service["duration_min"])


async def book_appointment(db: Database, a: BookAppointmentArgs) -> Result:
    phone = normalize_phone(a.phone)
    if phone is None:
        return {"error": "invalid phone number; expected a Bosnian number like 061 123 456"}
    end = await _check_slot(db, a.service_id, a.slot_start)
    if isinstance(end, dict):
        return end
    try:
        ref = await db.book(a.service_id, a.patient_name, phone, fmt(a.slot_start), fmt(end))
    except SlotTaken:
        return {"error": "slot_taken; call check_availability again"}
    service = await db.get_service(a.service_id)
    return {
        "booking_ref": ref,
        "service": service["name"] if service else "",
        "start": fmt(a.slot_start),
        "patient_name": a.patient_name,
        "phone": phone,
    }


async def find_appointment(db: Database, a: FindAppointmentArgs) -> Result:
    phone = normalize_phone(a.phone)
    if phone is None:
        return {"error": "invalid phone number; expected a Bosnian number like 061 123 456"}
    return {"phone": phone, "appointments": await db.find_upcoming(phone, fmt(now_local()))}


async def _get_booked(db: Database, raw_ref: str) -> dict[str, Any] | Result:
    appt = await db.get_by_ref(normalize_ref(raw_ref))
    if appt is None:
        return {"error": f"no booking with reference {raw_ref}"}
    if appt["status"] != "booked":
        return {"error": f"booking {appt['ref']} is already cancelled"}
    return appt


async def cancel_appointment(db: Database, a: CancelAppointmentArgs) -> Result:
    appt = await _get_booked(db, a.booking_ref)
    if "error" in appt:
        return appt
    await db.cancel(appt["ref"])
    return {"booking_ref": appt["ref"], "status": "cancelled"}


async def reschedule_appointment(db: Database, a: RescheduleAppointmentArgs) -> Result:
    appt = await _get_booked(db, a.booking_ref)
    if "error" in appt:
        return appt
    end = await _check_slot(db, appt["service_id"], a.new_slot_start)
    if isinstance(end, dict):
        return end
    try:
        await db.reschedule(appt["ref"], fmt(a.new_slot_start), fmt(end))
    except SlotTaken:
        return {"error": "slot_taken; call check_availability again"}
    return {"booking_ref": appt["ref"], "start": fmt(a.new_slot_start), "status": "rescheduled"}


def confirmation_text(appt: dict[str, Any]) -> str:
    start = datetime.fromisoformat(appt["start_at"])
    return (
        f"{CLINIC_NAME}: termin {appt['ref']} ({appt['service_name']}) je {format_date_bs(start)} "
        f"u {start:%H:%M}. Adresa: {CLINIC_ADDRESS}."
    )


async def send_confirmation(db: Database, a: SendConfirmationArgs) -> Result:
    appt = await _get_booked(db, a.booking_ref)
    if "error" in appt:
        return appt
    text = confirmation_text(appt)
    # ponytail: dry-run only until Phase 6 wires the real Infobip client.
    log.info("confirmation_dry_run channel=%s to=%s text=%r", a.channel, appt["phone"], text)
    return {"status": "dry_run", "channel": a.channel, "to": appt["phone"], "text": text}


async def transfer_to_human(db: Database, a: TransferToHumanArgs) -> Result:
    # The loop sees status=transferred and ends the session; a human picks up from `reason`.
    return {"status": "transferred", "reason": a.reason}


@dataclass(frozen=True)
class Tool:
    description: str
    args: type[Args]
    fn: Callable[[Database, Any], Awaitable[Result]]


TOOLS: dict[str, Tool] = {
    "list_services": Tool(
        "List clinic services with duration and price in KM.", ListServicesArgs, list_services
    ),
    "check_availability": Tool(
        "Free appointment slots for a service between two dates (inclusive).",
        CheckAvailabilityArgs,
        check_availability,
    ),
    "book_appointment": Tool(
        "Book a slot. Only after the caller confirmed service, date, time, name and phone.",
        BookAppointmentArgs,
        book_appointment,
    ),
    "find_appointment": Tool(
        "Upcoming bookings for a phone number.", FindAppointmentArgs, find_appointment
    ),
    "cancel_appointment": Tool(
        "Cancel a booking. Only after the caller confirmed.",
        CancelAppointmentArgs,
        cancel_appointment,
    ),
    "reschedule_appointment": Tool(
        "Move a booking to a new free slot.", RescheduleAppointmentArgs, reschedule_appointment
    ),
    "send_confirmation": Tool(
        "Send the booking details to the caller's phone by SMS or WhatsApp.",
        SendConfirmationArgs,
        send_confirmation,
    ),
    "transfer_to_human": Tool(
        "Hand the call to clinic staff (caller asks for a person, emergency, out of scope).",
        TransferToHumanArgs,
        transfer_to_human,
    ),
}

TOOL_SPECS = [
    ToolSpec(name=name, description=t.description, parameters=t.args.model_json_schema())
    for name, t in TOOLS.items()
]


async def execute_tool(db: Database, name: str, args: dict[str, Any]) -> Result:
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool {name}"}
    try:
        parsed = tool.args.model_validate(args)
    except ValidationError as e:
        details = e.errors(include_url=False, include_context=False, include_input=False)
        return {"error": "invalid arguments", "details": details}
    try:
        return await tool.fn(db, parsed)
    except Exception:
        # A bug in our tool shouldn't kill the call; the model apologises and moves on.
        log.exception("tool_failed tool=%s", name)
        return {"error": "internal error"}
