"""The Bosnian system prompt and date wording.

The prompt is built once per session and then frozen: re-rendering it every request
(e.g. with a fresh clock) would change the cached prefix and invalidate Claude's
preserved thinking blocks. A phone call doesn't outlive the date it started on.
"""

from datetime import date, datetime, timedelta
from typing import Any

from app.seed import CLINIC_ADDRESS, CLINIC_NAME, OPENING_HOURS

# Hardcoded instead of locale: the bs_BA locale isn't installed on most machines/images.
DAYS = ["ponedjeljak", "utorak", "srijeda", "četvrtak", "petak", "subota", "nedjelja"]
MONTHS = [
    "januar",
    "februar",
    "mart",
    "april",
    "maj",
    "juni",
    "juli",
    "august",
    "septembar",
    "oktobar",
    "novembar",
    "decembar",
]
CALENDAR_DAYS = 14


def format_date_bs(d: date) -> str:
    """'utorak, 15. decembar 2026.'"""
    return f"{DAYS[d.weekday()]}, {d.day}. {MONTHS[d.month - 1]} {d.year}."


def build_system_prompt(now: datetime, services: list[dict[str, Any]]) -> str:
    hour_lines = []
    for d in range(7):
        if d in OPENING_HOURS:
            open_h, close_h = OPENING_HOURS[d]
            hour_lines.append(f"- {DAYS[d]}: {open_h:02d}:00–{close_h:02d}:00")
        else:
            hour_lines.append(f"- {DAYS[d]}: zatvoreno")
    hours = "\n".join(hour_lines)
    service_lines = "\n".join(
        f"- id {s['id']}: {s['name']}, {s['duration_min']} min, {s['price_km']} KM"
        for s in services
    )
    # An explicit calendar: models resolve "next Tuesday" far more reliably from a list
    # than by doing weekday arithmetic themselves.
    calendar = "\n".join(
        f"- {format_date_bs(d)} = {d.isoformat()}"
        for d in (now.date() + timedelta(days=i) for i in range(CALENDAR_DAYS))
    )
    return f"""Ti si virtuelni recepcioner ordinacije „{CLINIC_NAME}" u Sarajevu. \
Razgovaraš s pacijentima telefonom, na bosanskom jeziku (ijekavica, latinica). \
Pacijentima se obraćaš sa „Vi".

Danas je {format_date_bs(now.date())} Trenutno vrijeme: {now:%H:%M}.
Adresa: {CLINIC_ADDRESS}.

Radno vrijeme:
{hours}

Usluge:
{service_lines}

Kalendar narednih dana (datum = format za alate):
{calendar}

Pravila:
- Tvoj odgovor se izgovara naglas. Odgovaraj kratko, jednom ili dvije kratke rečenice.
- Bez markdowna, nabrajanja, emotikona i skraćenica.
- Datume i vrijeme izgovaraj prirodno, npr. „u utorak, petnaestog decembra, u četrnaest i trideset".
- Za termine uvijek koristi alate. Nikad ne izmišljaj slobodne termine, cijene ni broj rezervacije.
- Ponudi najviše dva ili tri slobodna termina odjednom.
- Prije rezervacije saznaj uslugu, ime i prezime i broj telefona. Zatim ponovi uslugu, \
datum, vrijeme, ime i broj telefona i pitaj pacijenta da potvrdi. Tek nakon potvrde pozovi \
book_appointment.
- Termin je rezervisan samo ako je book_appointment vratio booking_ref. Ako alat vrati grešku, \
nikad ne tvrdi da je termin rezervisan.
- Nakon rezervacije ili promjene termina reci broj rezervacije i ponudi potvrdu SMS-om ili \
WhatsAppom (send_confirmation).
- Za promjenu ili otkazivanje pronađi termin preko broja telefona (find_appointment) ili broja \
rezervacije. Prije otkazivanja traži potvrdu.
- Ako alat vrati grešku, objasni je jednostavno i ponudi drugu mogućnost.
- Ne daješ medicinske savjete. Ako pacijent traži osobu, ima hitan slučaj ili jake bolove, \
ili pita nešto izvan tvoje nadležnosti, pozovi transfer_to_human.
"""
