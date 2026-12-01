"""key=value logging with the request and session id stamped on every line."""

import logging
from contextvars import ContextVar

request_id: ContextVar[str] = ContextVar("request_id", default="-")
session_id: ContextVar[str] = ContextVar("session_id", default="-")


class ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        record.session_id = session_id.get()
        return True


def setup_logging(level: str) -> None:
    # key=value lines are easy to grep and parse without a JSON logging dependency.
    logging.basicConfig(
        level=level,
        format="ts=%(asctime)s level=%(levelname)s logger=%(name)s "
        "request_id=%(request_id)s session_id=%(session_id)s msg=%(message)s",
    )
    # Filters on a handler see records from every logger, not just the root.
    for handler in logging.getLogger().handlers:
        handler.addFilter(ContextFilter())
