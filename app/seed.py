"""The fictional clinic: constants shared by the DB, the tools and the system prompt.

Run `python -m app.seed` to create and seed the database at DB_PATH.
"""

CLINIC_NAME = "Stomatološka ordinacija Osmijeh"
CLINIC_ADDRESS = "Ulica Zmaja od Bosne 12, Sarajevo"

# weekday (Mon=0) -> (open hour, close hour). Missing day = closed.
OPENING_HOURS: dict[int, tuple[int, int]] = {
    0: (8, 16),
    1: (8, 16),
    2: (8, 16),
    3: (8, 16),
    4: (8, 16),
    5: (8, 13),
}

# (id, name, duration in minutes, price in KM). Durations are multiples of the 30-minute grid.
SERVICES: list[tuple[int, str, int, int]] = [
    (1, "Stomatološki pregled", 30, 30),
    (2, "Čišćenje kamenca", 30, 60),
    (3, "Plomba", 60, 80),
    (4, "Vađenje zuba", 30, 60),
    (5, "Izbjeljivanje zuba", 60, 250),
    (6, "Dječiji pregled", 30, 20),
]


if __name__ == "__main__":
    from app.config import get_settings
    from app.db import Database

    path = get_settings().db_path
    Database(path).init_sync()
    print(f"seeded {path}")
