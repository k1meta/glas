"""Config name -> provider instance. A provider that can't run (missing key or package)
becomes None, so the app still starts without secrets and the endpoint returns 503."""

import logging
from importlib.util import find_spec

from app.config import NoiseName, Settings
from app.providers.base import LLM, NoiseSuppressor, SpeechToText, TextToSpeech
from app.providers.elevenlabs import ElevenLabsSTT, ElevenLabsTTS
from app.providers.fake_audio import FakeSTT, FakeTTS
from app.providers.llm.anthropic import AnthropicLLM
from app.providers.llm.fake import FakeLLM
from app.providers.noise.deepfilternet import DeepFilterNet
from app.providers.noise.passthrough import Passthrough
from app.providers.noise.rnnoise import RNNoise
from app.providers.noise.spectral import Spectral
from app.providers.stt.faster_whisper import FasterWhisperSTT

log = logging.getLogger(__name__)


def build_llm(settings: Settings) -> LLM | None:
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


def build_stt(settings: Settings) -> SpeechToText | None:
    match settings.stt_provider:
        case "fake":
            return FakeSTT()
        case "elevenlabs":
            if settings.elevenlabs_api_key is None:
                log.warning("stt_unconfigured provider=elevenlabs reason=missing_api_key")
                return None
            return ElevenLabsSTT(
                api_key=settings.elevenlabs_api_key.get_secret_value(),
                model=settings.stt_model,
                timeout_s=settings.audio_timeout_s,
            )
        case "faster_whisper":
            if find_spec("faster_whisper") is None:
                log.warning("stt_unconfigured provider=faster_whisper reason=not_installed")
                return None
            return FasterWhisperSTT(settings.whisper_model_size)
    raise ValueError(f"unknown STT_PROVIDER={settings.stt_provider!r}")


def build_tts(settings: Settings) -> TextToSpeech | None:
    match settings.tts_provider:
        case "fake":
            return FakeTTS()
        case "elevenlabs":
            if settings.elevenlabs_api_key is None or settings.tts_voice_id is None:
                log.warning("tts_unconfigured provider=elevenlabs reason=missing_key_or_voice")
                return None
            return ElevenLabsTTS(
                api_key=settings.elevenlabs_api_key.get_secret_value(),
                model=settings.tts_model,
                voice_id=settings.tts_voice_id,
                language=settings.tts_language,
                timeout_s=settings.audio_timeout_s,
            )
    raise ValueError(f"unknown TTS_PROVIDER={settings.tts_provider!r}")


# Name -> class. Suppressors need no key and build their models per call, so creating one
# is free: the per-request override can build any of them on demand.
NOISE: dict[NoiseName, type[NoiseSuppressor]] = {
    "passthrough": Passthrough,
    "spectral": Spectral,
    "rnnoise": RNNoise,
    "deepfilternet": DeepFilterNet,
}


def build_noise(settings: Settings) -> NoiseSuppressor:
    # Settings already rejected unknown names (NoiseName is a Literal).
    return NOISE[settings.noise_provider]()
