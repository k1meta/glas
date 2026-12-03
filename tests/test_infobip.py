import json
from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from app import infobip
from app.agent.tools import execute_tool
from app.config import Settings
from app.db import Database
from tests.test_tools import book

TEST_PHONE = "+38761123456"  # the phone tests.test_tools.book() uses


def accepted(group: str = "PENDING", name: str = "PENDING_ACCEPTED") -> httpx.Response:
    status = {"groupName": group, "name": name}
    return httpx.Response(200, json={"messages": [{"messageId": "m1", "status": status}]})


def configure(handler: Callable[[httpx.Request], httpx.Response]) -> None:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        infobip_base_url="abc.api.infobip.com",
        infobip_api_key="k3y",
        infobip_test_phone="+387 61 123 456",
    )
    infobip.configure(settings, httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
async def reset() -> AsyncIterator[None]:
    yield
    await infobip.close()  # back to dry run for every other test


@pytest.fixture
def sent() -> list[httpx.Request]:
    """Infobip that accepts everything; the list collects what was sent."""
    requests: list[httpx.Request] = []
    configure(lambda r: requests.append(r) or accepted())
    return requests


async def test_sends_sms_to_the_test_phone(sent: list[httpx.Request]) -> None:
    result = await infobip.send("sms", TEST_PHONE, "Termin OSM-K7P3")
    assert result == {"status": "sent", "message_id": "m1"}
    (req,) = sent
    assert str(req.url) == "https://abc.api.infobip.com/sms/3/messages"
    assert req.headers["Authorization"] == "App k3y"
    message = json.loads(req.content)["messages"][0]
    # No sender configured: the field is left out so the account default is used.
    assert message == {
        "destinations": [{"to": "38761123456"}],
        "content": {"text": "Termin OSM-K7P3"},
    }


async def test_other_numbers_get_a_dry_run(sent: list[httpx.Request]) -> None:
    assert (await infobip.send("sms", "+38762444555", "x"))["status"] == "dry_run"
    assert sent == []


async def test_whatsapp_is_refused_so_the_agent_offers_sms(sent: list[httpx.Request]) -> None:
    assert "offer SMS" in (await infobip.send("whatsapp", TEST_PHONE, "x"))["error"]
    assert sent == []


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(401, json={"requestError": {}}), "SMS service error 401"),
        (accepted("REJECTED", "REJECTED_DESTINATION"), "SMS rejected (REJECTED_DESTINATION)"),
    ],
)
async def test_failures_become_tool_errors(response: httpx.Response, error: str) -> None:
    configure(lambda r: response)
    assert (await infobip.send("sms", TEST_PHONE, "x"))["error"].startswith(error)


async def test_timeout_is_not_retried() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ReadTimeout("slow", request=request)

    configure(handler)
    result = await infobip.send("sms", TEST_PHONE, "x")
    assert "may not have been sent" in result["error"] and len(calls) == 1


async def test_tool_sends_the_booking(sent: list[httpx.Request], db: Database) -> None:
    ref = (await book(db))["booking_ref"]
    result = await execute_tool(db, "send_confirmation", {"booking_ref": ref, "channel": "sms"})
    assert result["status"] == "sent" and result["to"] == TEST_PHONE
    assert ref in json.loads(sent[0].content)["messages"][0]["content"]["text"]
