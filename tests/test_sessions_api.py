from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from app.providers.base import LLMResponse, ProviderError, ProviderTimeout, ToolCall
from app.providers.llm.fake import FakeLLM

BOOK_ARGS = {
    "service_id": 1,
    "slot_start": "2030-01-07T10:00",
    "patient_name": "Amra Hodžić",
    "phone": "061 123 456",
}


async def make_client(tmp_path: Path, **overrides: object) -> AsyncIterator[AsyncClient]:
    settings = Settings(
        db_path=str(tmp_path / "api.db"), llm_provider="fake", _env_file=None, **overrides
    )
    app = create_app(settings)
    # ASGITransport doesn't run lifespan; enter it by hand so the DB and LLM exist.
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            c.app = app  # type: ignore[attr-defined]
            yield c


@pytest.fixture
async def client(tmp_path: Path) -> AsyncIterator[AsyncClient]:
    async for c in make_client(tmp_path):
        yield c


def app_of(c: AsyncClient) -> FastAPI:
    return c.app  # type: ignore[attr-defined]


async def start(c: AsyncClient) -> str:
    resp = await c.post("/v1/sessions")
    assert resp.status_code == 201
    assert "Osmijeh" in resp.json()["greeting"]
    return resp.json()["session_id"]


async def test_booking_conversation_lands_in_db(client: AsyncClient) -> None:
    app_of(client).state.llm = FakeLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="book_appointment", args=BOOK_ARGS)]),
            LLMResponse(text="Termin je rezervisan."),
        ]
    )
    sid = await start(client)

    resp = await client.post(f"/v1/sessions/{sid}/messages", json={"text": "Da, potvrđujem."})

    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "Termin je rezervisan." and not body["ended"]
    ref = body["tool_calls"][0]["result"]["booking_ref"]
    assert (await app_of(client).state.db.get_by_ref(ref))["status"] == "booked"
    assert resp.headers["x-request-id"]

    detail = (await client.get(f"/v1/sessions/{sid}")).json()
    assert detail["facts"]["booking_ref"] == ref
    assert [line["role"] for line in detail["transcript"]] == ["user", "assistant"]


async def test_errors(client: AsyncClient) -> None:
    assert (await client.post("/v1/sessions/nope/messages", json={"text": "x"})).status_code == 404
    assert (await client.get("/v1/sessions/nope")).status_code == 404
    sid = await start(client)
    assert (await client.post(f"/v1/sessions/{sid}/messages", json={"text": ""})).status_code == 422


async def test_ended_session_returns_409(client: AsyncClient) -> None:
    app_of(client).state.llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="transfer_to_human", args={"reason": "x"})]
            ),
            LLMResponse(text="Spajam Vas."),
        ]
    )
    sid = await start(client)
    first = await client.post(f"/v1/sessions/{sid}/messages", json={"text": "Osobu molim"})
    assert first.json()["ended"]
    again = await client.post(f"/v1/sessions/{sid}/messages", json={"text": "Halo?"})
    assert again.status_code == 409


async def test_unconfigured_llm_returns_503(client: AsyncClient) -> None:
    app_of(client).state.llm = None
    sid = await start(client)
    assert (
        await client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"})
    ).status_code == 503


@pytest.mark.parametrize(("exc", "code"), [(ProviderError("x"), 502), (ProviderTimeout("x"), 504)])
async def test_provider_errors_map_to_status(
    client: AsyncClient, exc: Exception, code: int
) -> None:
    class Broken:
        name = "broken"

        async def complete(self, *args: object) -> LLMResponse:
            raise exc

    app_of(client).state.llm = Broken()
    sid = await start(client)
    assert (
        await client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"})
    ).status_code == code


async def test_api_key_enforced_when_set(tmp_path: Path) -> None:
    async for c in make_client(tmp_path, api_key="s3cret"):
        assert (await c.post("/v1/sessions")).status_code == 401
        bad = await c.post("/v1/sessions", headers={"X-API-Key": "nope"})
        assert bad.status_code == 401
        ok = await c.post("/v1/sessions", headers={"X-API-Key": "s3cret"})
        assert ok.status_code == 201
        assert (await c.get("/health")).status_code == 200  # health stays open
