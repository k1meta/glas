"""Make clean recordings sound like real calls: background noise at a chosen SNR, and a
phone line (8 kHz, 300-3400 Hz, G.711 mu-law).

Everything is float32 mono at 16 kHz, like the rest of the app (see app/audio.py).
"""

import numpy as np
from scipy.signal import butter, sosfilt

from app.audio import SAMPLE_RATE, resample

MU = 255  # G.711 mu-law (North America/Japan); Europe uses A-law, the effect is similar
PHONE_RATE = 8_000
PHONE_BAND_HZ = (300, 3400)  # classic narrowband telephone channel


def power(x: np.ndarray) -> float:
    return float(np.mean(x.astype(np.float64) ** 2))


def mix_at_snr(
    speech: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    """Add a random stretch of `noise` to `speech` so that speech/noise power = snr_db.

    Power is measured over the whole clip, pauses included: the simple, common definition.
    # ponytail: no speech-active-level weighting (ITU P.56); add it if clips have long silences.
    """
    if noise.size < speech.size:
        noise = np.tile(noise, speech.size // noise.size + 1)
    start = rng.integers(0, noise.size - speech.size + 1)
    seg = noise[start : start + speech.size]
    gain = np.sqrt(power(speech) / (power(seg) * 10 ** (snr_db / 10)))
    mixed = speech + gain * seg
    # Scaling the whole mix keeps the SNR; clipping would distort the speech.
    peak = np.abs(mixed).max()
    if peak > 1:
        mixed = mixed / peak
    return mixed.astype(np.float32)


def mulaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """Encode to 8-bit mu-law and decode back: the quantization noise a phone codec adds.

    # ponytail: the continuous mu-law curve, not G.711's 8-segment approximation; both
    # give 8-bit log quantization, the difference is well under the codec's own noise.
    """
    x = np.clip(x, -1, 1)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    code = np.round((y + 1) / 2 * 255)  # the 8-bit value sent down the line
    y = code / 255 * 2 - 1
    return (np.sign(y) * np.expm1(np.abs(y) * np.log1p(MU)) / MU).astype(np.float32)


def telephony(pcm: np.ndarray) -> np.ndarray:
    """16 kHz -> phone line -> 16 kHz. Same length out as in."""
    narrow = resample(pcm, SAMPLE_RATE, PHONE_RATE)
    sos = butter(4, PHONE_BAND_HZ, btype="bandpass", fs=PHONE_RATE, output="sos")
    narrow = mulaw_roundtrip(sosfilt(sos, narrow))
    out = resample(narrow, PHONE_RATE, SAMPLE_RATE)
    return np.pad(out, (0, max(0, pcm.size - out.size)))[: pcm.size].astype(np.float32)
