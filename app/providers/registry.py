import logging

from app.config import Settings
from app.providers.base import LLM
from app.providers.llm.anthropic import AnthropicLLM
from app.providers.llm.fake import FakeLLM

log = logging.getLogger(__name__)


def build_llm(settings: Settings) -> LLM | None:
    """The configured LLM, or None if its key is missing.

    None keeps the app (and CI's docker smoke test) starting without secrets; chat returns 503.
    """
    match settings.llm_provider:
        case "fake":
            return FakeLLM()
        case "anthropic":
            if settings.anthropic_api_key is None:
                log.warning("llm_unconfigured provider=anthropic reason=missing_api_key")
                return None
            return AnthropicLLM(
                api_key=settings.anthropic_api_key.get_secret_value(),
                model=settings.llm_model,
                effort=settings.llm_effort,
                timeout_s=settings.llm_timeout_s,
            )
    raise ValueError(f"unknown LLM_PROVIDER={settings.llm_provider!r}")
