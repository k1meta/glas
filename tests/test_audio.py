import io
import wave

import numpy as np
import pytest

from app.audio import (
    FRAME_BYTES,
    FRAME_MS,
    MAX_AUDIO_S,
    PREROLL_MS,
    SAMPLE_RATE,
    AudioError,
    Endpointer,
    float_to_pcm16,
    pcm_to_wav,
    resample,
    wav_to_pcm,
)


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


# Endpointer: a fake classifier where any nonzero frame counts as speech.
SPEECH = b"\x01\x00" * (FRAME_BYTES // 2)
SILENCE = bytes(FRAME_BYTES)


def endpointer() -> Endpointer:
    return Endpointer(silence_ms=300, start_ms=90, is_speech=lambda f: any(f))


def test_endpointer_finds_one_utterance_with_preroll() -> None:
    ep = endpointer()
    events = ep.feed(SILENCE * 20 + SPEECH * 10 + SILENCE * 10)
    assert [kind for kind, _ in events] == ["speech_start", "utterance"]
    pcm = events[1][1]
    assert pcm is not None
    # Pre-roll: 10 silent frames, then the 3-frame start window that triggered, 7 more
    # speech, then 9 silent: 90% of the 10-frame silence window ends the utterance.
    assert len(pcm) == (PREROLL_MS // FRAME_MS + 3 + 7 + 9) * FRAME_BYTES // 2
    assert pcm[0] == 0 and pcm[-1] == 0


def test_endpointer_keeps_onset_with_long_start_window() -> None:
    # The trigger fires ~400 ms into speech; none of that speech may be lost.
    ep = Endpointer(silence_ms=300, start_ms=400, is_speech=lambda f: any(f))
    events = ep.feed(SILENCE * 20 + SPEECH * 30 + SILENCE * 10)
    pcm = events[-1][1]
    assert pcm is not None
    assert np.count_nonzero(pcm) == 30 * FRAME_BYTES // 2


def test_endpointer_ignores_short_blip_and_splits_bytes() -> None:
    ep = endpointer()
    assert ep.feed(SPEECH * 2 + SILENCE * 5) == []  # 60 ms < start_ms
    stream = SPEECH * 5 + SILENCE * 10
    events = [e for i in range(0, len(stream), 7) for e in ep.feed(stream[i : i + 7])]
    assert [kind for kind, _ in events] == ["speech_start", "utterance"]


def test_endpointer_cuts_at_max_length() -> None:
    ep = endpointer()
    events = ep.feed(SPEECH * (ep.max_frames + 5))
    # Still talking after the cut: a new utterance starts.
    assert [kind for kind, _ in events] == ["speech_start", "utterance", "speech_start"]
    pcm = events[1][1]
    assert pcm is not None and len(pcm) == MAX_AUDIO_S * SAMPLE_RATE


def test_real_vad_rejects_silence() -> None:
    assert Endpointer(silence_ms=300, start_ms=90).feed(SILENCE * 20) == []
