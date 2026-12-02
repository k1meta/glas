from typing import get_args

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.signal import lfilter

from app.audio import SAMPLE_RATE
from app.config import NoiseName, Settings
from app.providers.base import NoiseSuppressor
from app.providers.noise.deepfilternet import DeepFilterNet
from app.providers.noise.rnnoise import RNNoise
from app.providers.noise.spectral import Spectral
from app.providers.registry import NOISE, build_noise


def test_registry_covers_every_config_name() -> None:
    assert set(NOISE) == set(get_args(NoiseName))
    for name in NOISE:
        settings = Settings(_env_file=None, noise_provider=name)  # type: ignore[call-arg]
        assert build_noise(settings).name == name


def test_unknown_noise_provider_fails_at_startup() -> None:
    with pytest.raises(ValidationError, match="noise_provider"):
        Settings(_env_file=None, noise_provider="rnnose")  # type: ignore[call-arg]


def vowel(seconds: float) -> np.ndarray:
    """A crude voiced sound: a 120 Hz pulse train (the vocal folds) through three formant
    resonators (the vocal tract of an "a"), switched on and off three times a second like
    syllables. RNNoise and DeepFilterNet are trained on speech; a plain sine looks like
    noise to them and gets removed."""
    n = int(SAMPLE_RATE * seconds)
    x = np.zeros(n)
    x[:: SAMPLE_RATE // 120] = 1.0
    for freq, bandwidth in ((700, 130), (1220, 70), (2600, 160)):
        r = np.exp(-np.pi * bandwidth / SAMPLE_RATE)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * freq / SAMPLE_RATE), r * r], x)
    x *= np.sin(2 * np.pi * 3 * np.arange(n) / SAMPLE_RATE) > 0
    return (0.3 * x / np.abs(x).max()).astype(np.float32)


def snr_db(clean: np.ndarray, x: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(clean**2) / np.sum((x - clean) ** 2)))


@pytest.mark.parametrize(
    "suppressor", [Spectral(), RNNoise(), DeepFilterNet()], ids=lambda s: s.name
)
async def test_suppressor_cleans_noisy_speech(suppressor: NoiseSuppressor) -> None:
    # An odd length, so the frame padding and trimming get exercised.
    clean = vowel(2.5)[:-7]
    noise = np.random.default_rng(0).standard_normal(clean.size).astype(np.float32)
    noise *= np.sqrt(np.mean(clean**2) / np.mean(noise**2))  # 0 dB SNR
    noisy = clean + noise

    out = await suppressor.process(noisy, SAMPLE_RATE)

    assert out.shape == noisy.shape
    assert out.dtype == np.float32
    # Same length *and* in time with the input: a misaligned output would score far
    # below 0 dB, so this also checks the delay compensation.
    assert snr_db(clean, out) > snr_db(clean, noisy) + 1
