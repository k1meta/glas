import numpy as np

from app.audio import SAMPLE_RATE
from eval.degrade import mix_at_snr, mulaw_roundtrip, power, telephony


def tone(hz: float, seconds: float = 1.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def test_mix_hits_target_snr() -> None:
    rng = np.random.default_rng(0)
    speech = tone(440, amp=0.1)  # quiet enough that the mix needs no peak scaling
    noise = rng.normal(0, 0.1, SAMPLE_RATE * 3).astype(np.float32)
    for snr in (20, 10, 0):
        mixed = mix_at_snr(speech, noise, snr, np.random.default_rng(1))
        measured = 10 * np.log10(power(speech) / power(mixed - speech))
        assert abs(measured - snr) < 0.1
        assert mixed.shape == speech.shape and mixed.dtype == np.float32


def test_mulaw_roundtrip_is_close() -> None:
    x = tone(440, amp=0.5)
    err = mulaw_roundtrip(x) - x
    # 8-bit log quantization of a loud tone: roughly 35-40 dB SNR.
    assert 10 * np.log10(power(x) / power(err)) > 30


def test_telephony_keeps_the_voice_band_only() -> None:
    def gain(hz: float) -> float:
        x = tone(hz)
        y = telephony(x)
        assert y.shape == x.shape
        mid = slice(SAMPLE_RATE // 4, -SAMPLE_RATE // 4)  # skip filter warm-up
        return 10 * np.log10(power(y[mid]) / power(x[mid]))

    assert gain(1000) > -1
    assert gain(100) < -10  # below the 300 Hz edge
    assert gain(5000) < -40  # above 4 kHz is gone after the 8 kHz round trip
