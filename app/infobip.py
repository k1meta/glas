"""Booking confirmations by SMS through Infobip's REST API, over plain httpx.

Plain httpx instead of `infobip-api-python-sdk`: one endpoint, and the request stays
visible here (same reasoning as the ElevenLabs provider).

Dry run is the default. Only the running app calls `configure()`, so tests and the eval
never send a real message, even with a key in `.env`.
"""

import logging
from typing import Any

import httpx

from app.config import Settings

log = logging.getLogger(__name__)

TIMEOUT_S = 10.0
# Accepted by Infobip; DELIVERED arrives later in a delivery report.
OK_GROUPS = {"PENDING", "DELIVERED"}

Result = dict[str, Any]


class Infobip:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        sender: str | None,
        only_to: str | None,
        transport: httpx.AsyncBaseTransport | None = None,  # tests inject a mock
    ) -> None:
        if not base_url.startswith("http"):
            base_url = "https://" + base_url  # the portal shows it without a scheme
        self.client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"App {api_key}"},
            timeout=TIMEOUT_S,
            transport=transport,
        )
        self.sender = sender
        self.only_to = _digits(only_to) if only_to else None

    async def aclose(self) -> None:
        await self.client.aclose()

    async def send_sms(self, to: str, text: str) -> Result:
        to = _digits(to)
        if self.only_to and to != self.only_to:
            # Trial accounts can only reach verified numbers, and eval/demo phone numbers
            # may belong to real people: anyone else gets a dry run.
            return _dry_run(to, text, "recipient not in INFOBIP_TEST_PHONE")
        message: dict[str, Any] = {"destinations": [{"to": to}], "content": {"text": text}}
        if self.sender:  # unset = the account's default (on a trial, the shared test sender)
            message["sender"] = self.sender
        # No retry: sending isn't idempotent, and a retried timeout could text twice.
        try:
            resp = await self.client.post("/sms/3/messages", json={"messages": [message]})
        except httpx.TimeoutException:
            log.warning("infobip_timeout")
            return {"error": "SMS service timed out; the message may not have been sent"}
        except httpx.TransportError as e:
            log.warning("infobip_connection_error error=%r", e)
            return {"error": "SMS service unreachable; message not sent"}
        if not resp.is_success:
            log.warning("infobip_error status=%d body=%s", resp.status_code, resp.text[:300])
            return {"error": f"SMS service error {resp.status_code}; message not sent"}
        sent = resp.json()["messages"][0]
        group = sent["status"]["groupName"]
        log.info("infobip_sms id=%s status=%s", sent.get("messageId"), sent["status"]["name"])
        if group not in OK_GROUPS:
            return {"error": f"SMS rejected ({sent['status']['name']}); message not sent"}
        return {"status": "sent", "message_id": sent.get("messageId")}


def _digits(phone: str) -> str:
    return "".join(c for c in phone if c.isdigit())


def _dry_run(to: str, text: str, reason: str) -> Result:
    log.info("confirmation_dry_run to=%s reason=%s text=%r", to, reason, text)
    return {"status": "dry_run", "reason": reason, "text": text}


# ponytail: one module-level client set at startup; pass it through run_turn if tools
# ever need per-request config.
_client: Infobip | None = None


def configure(settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
    global _client
    if settings.infobip_api_key and settings.infobip_base_url:
        _client = Infobip(
            settings.infobip_base_url,
            settings.infobip_api_key.get_secret_value(),
            settings.infobip_sender,
            settings.infobip_test_phone,
            transport,
        )
    else:
        _client = None


async def close() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def send(channel: str, to: str, text: str) -> Result:
    if _client is None:
        return _dry_run(to, text, "Infobip not configured")
    if channel == "whatsapp":
        # The account has no WhatsApp sender; the error lets the agent offer SMS instead.
        return {"error": "WhatsApp confirmations are not available; offer SMS"}
    return await _client.send_sms(to, text)
