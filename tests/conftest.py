from pathlib import Path

import pytest

from app.db import Database


@pytest.fixture
async def db(tmp_path: Path) -> Database:
    database = Database(str(tmp_path / "test.db"))
    await database.init()
    return database
