from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Noise suppression methods (app/providers/noise/). A Literal, so a typo in NOISE_PROVIDER
# fails at startup and the API can offer the same names as an enum.
NoiseName = Literal["passthrough", "spectral", "rnnoise", "deepfilternet"]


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

    elevenlabs_api_key: SecretStr | None = None
    audio_timeout_s: float = 30.0

    # elevenlabs (Scribe, cloud) | faster_whisper (local, `uv sync --group local`) | fake
    stt_provider: str = "elevenlabs"
    stt_model: str = "scribe_v3"
    stt_language: str = "bs"
    whisper_model_size: str = "small"

    # elevenlabs | fake
    tts_provider: str = "elevenlabs"
    # v4 Turbo: lists Bosnian and is the fastest to first byte. Flash v2.5 has no Bosnian;
    # with "hr" it sounded Croatian to a native listener (see DECISIONS.md).
    tts_model: str = "eleven_v4_turbo"
    tts_language: str = "bs"
    tts_voice_id: str | None = None

    # VAD endpointing for the live stream. Calibration knobs: tune by ear with the demo.
    # Silence that ends a caller turn; it adds straight onto the caller's wait.
    vad_silence_ms: int = 700
    # Speech needed to start a turn (and to barge in); higher ignores coughs and echo.
    vad_start_ms: int = 400

    # Runs before STT. Passthrough is the baseline until the Phase 5 eval shows a method
    # that actually lowers WER.
    noise_provider: NoiseName = "passthrough"

    # Booking confirmations. No key = dry run (logged, not sent).
    infobip_base_url: str | None = None  # xxxxx.api.infobip.com, from the portal homepage
    infobip_api_key: SecretStr | None = None
    infobip_sender: str | None = None  # unset = account default (trial: shared test sender)
    # If set, only this number gets real messages; everyone else gets a dry run.
    # A trial can only reach verified numbers anyway, and demo numbers may be real people's.
    infobip_test_phone: str | None = None


@lru_cache
def get_settings() -> Settings:
    # Cached so every caller shares one instance; tests can call get_settings.cache_clear().
    return Settings()
