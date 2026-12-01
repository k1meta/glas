"""Audio helpers. Inside the app, audio is a float32 numpy array in [-1, 1], mono.

PCM16 bytes and WAV files exist only at the edges (uploads, providers, responses).
"""

import io
import wave
from math import gcd

import numpy as np
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000  # what every STT provider and noise suppressor gets


class AudioError(ValueError):
    """Audio the app can't use. The API maps this to 422."""


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(pcm: np.ndarray) -> bytes:
    # Clip first: noise suppression or resampling can overshoot [-1, 1] and int16 would wrap.
    return (np.clip(pcm, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def wav_to_pcm(data: bytes) -> tuple[np.ndarray, int]:
    """Decode a 16-bit PCM WAV into (float32 mono, sample_rate). Stereo is averaged."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getsampwidth() != 2:
                raise AudioError("only 16-bit PCM WAV is supported")
            channels, sr = w.getnchannels(), w.getframerate()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise AudioError(f"not a valid WAV file: {e}") from e
    pcm = pcm16_to_float(frames)
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, sr


def pcm_to_wav(pcm16: bytes, sample_rate: int) -> bytes:
    """Wrap raw PCM16 mono bytes in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16)
    return buf.getvalue()


def resample(pcm: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Polyphase resampling (with its anti-aliasing filter), e.g. 44.1 kHz -> 16 kHz."""
    if src == dst:
        return pcm
    g = gcd(src, dst)
    return resample_poly(pcm, dst // g, src // g).astype(np.float32)
