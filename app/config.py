from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App config, read from environment variables (and `.env` if present)."""

    # env_ignore_empty: `API_KEY=` copied from .env.example means "unset", not "empty key".
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    app_env: str = "dev"
    log_level: str = "INFO"

    # Single shared key for the /v1 API. Unset = open (local dev only).
    api_key: SecretStr | None = None

    db_path: str = "data/glas.db"

    llm_provider: str = "anthropic"
    # pydantic-settings reads .env but doesn't export it to os.environ,
    # so the key is passed to the SDK explicitly instead of relying on its env lookup.
    anthropic_api_key: SecretStr | None = None
    # Cheapest and fastest Claude; the Phase 5 eval decides if Sonnet is worth the extra cost.
    llm_model: str = "claude-haiku-5-5"
    # Spoken replies: latency matters more than deep reasoning. Raise if the eval shows errors.
    llm_effort: str = "low"
    llm_timeout_s: float = 30.0


@lru_cache
def get_settings() -> Settings:
    # Cached so every caller shares one instance; tests can call get_settings.cache_clear().
    return Settings()
