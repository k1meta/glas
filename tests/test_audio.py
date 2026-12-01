import io
import wave

import numpy as np
import pytest

from app.audio import AudioError, float_to_pcm16, pcm_to_wav, resample, wav_to_pcm


def tone(sr: int, seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_wav_round_trip() -> None:
    pcm = tone(16_000)
    out, sr = wav_to_pcm(pcm_to_wav(float_to_pcm16(pcm), 16_000))
    assert sr == 16_000
    assert np.allclose(out, pcm, atol=1e-4)


def test_stereo_is_averaged_to_mono() -> None:
    left = np.full(100, 0.5, dtype=np.float32)
    right = np.zeros(100, dtype=np.float32)
    interleaved = np.stack([left, right], axis=1).ravel()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(float_to_pcm16(interleaved))
    out, sr = wav_to_pcm(buf.getvalue())
    assert sr == 8000 and out.shape == (100,)
    assert np.allclose(out, 0.25, atol=1e-3)


def test_clipping_does_not_wrap() -> None:
    out, _ = wav_to_pcm(pcm_to_wav(float_to_pcm16(np.array([1.5, -1.5])), 16_000))
    assert out[0] > 0.99 and out[1] < -0.99


def test_resample_length() -> None:
    assert resample(tone(44_100, 1.0), 44_100, 16_000).shape == (16_000,)


@pytest.mark.parametrize("data", [b"", b"not a wav at all"])
def test_garbage_raises_audio_error(data: bytes) -> None:
    with pytest.raises(AudioError):
        wav_to_pcm(data)


def test_8bit_wav_rejected() -> None:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b"\x80" * 10)
    with pytest.raises(AudioError, match="16-bit"):
        wav_to_pcm(buf.getvalue())
