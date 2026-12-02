"""Audio helpers. Inside the app, audio is a float32 numpy array in [-1, 1], mono.

PCM16 bytes and WAV files exist only at the edges (uploads, providers, responses).
"""

import io
import wave
from collections import deque
from collections.abc import Callable
from functools import partial
from math import gcd
from typing import Literal

import numpy as np
import webrtcvad
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000  # what every STT provider and noise suppressor gets
MAX_AUDIO_S = 60  # one caller turn, not a whole call

# VAD endpointing (see Endpointer).
FRAME_MS = 30  # webrtcvad accepts 10, 20 or 30 ms frames
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2  # PCM16: 2 bytes per sample
# Audio kept from before the start window, so the first syllable isn't clipped. The window
# itself is kept too: it ends only after start_ms of speech, which is already speech.
PREROLL_MS = 300
TRIGGER_RATIO = 0.9  # share of voiced (start) or unvoiced (end) frames in the window
# 0 (lenient) .. 3 (strict about what counts as speech). 3 since the Phase 4 demo test:
# at 2, background noise counted as speech and cut the receptionist off.
VAD_AGGRESSIVENESS = 3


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


VadEvent = tuple[Literal["speech_start", "utterance"], np.ndarray | None]


class Endpointer:
    """Cuts a continuous PCM16 stream into caller utterances.

    The trigger is the ring buffer from webrtcvad's own example: speech starts when
    TRIGGER_RATIO of the last `start_ms` of frames are voiced, and ends when TRIGGER_RATIO
    of the last `silence_ms` are unvoiced (or the utterance reaches MAX_AUDIO_S). A ratio
    instead of "one silent frame" rides over short pauses between words.
    """

    def __init__(
        self,
        silence_ms: int,
        start_ms: int,
        is_speech: Callable[[bytes], bool] | None = None,  # tests inject a fake
    ) -> None:
        if is_speech is None:
            # One Vad per stream: it keeps state between frames, so it can't be shared.
            is_speech = partial(
                webrtcvad.Vad(VAD_AGGRESSIVENESS).is_speech, sample_rate=SAMPLE_RATE
            )
        self.is_speech = is_speech
        self.start_frames = max(1, start_ms // FRAME_MS)
        self.silence_frames = max(1, silence_ms // FRAME_MS)
        self.max_frames = MAX_AUDIO_S * 1000 // FRAME_MS
        self.reset()

    def reset(self) -> None:
        self.buf = b""  # bytes not yet forming a whole frame
        self._listen()

    def _listen(self) -> None:
        self.pre: deque[bytes] = deque(maxlen=self.start_frames + PREROLL_MS // FRAME_MS)
        self.window: deque[bool] = deque(maxlen=self.start_frames)
        self.speech: list[bytes] | None = None  # frames of the utterance in progress

    def feed(self, pcm16: bytes) -> list[VadEvent]:
        self.buf += pcm16
        events: list[VadEvent] = []
        while len(self.buf) >= FRAME_BYTES:
            frame, self.buf = self.buf[:FRAME_BYTES], self.buf[FRAME_BYTES:]
            self.window.append(self.is_speech(frame))
            full = len(self.window) == self.window.maxlen
            if self.speech is None:
                self.pre.append(frame)
                if full and sum(self.window) >= TRIGGER_RATIO * self.start_frames:
                    self.speech = list(self.pre)
                    self.window = deque(maxlen=self.silence_frames)
                    events.append(("speech_start", None))
            else:
                self.speech.append(frame)
                unvoiced = len(self.window) - sum(self.window)
                silent = full and unvoiced >= TRIGGER_RATIO * self.silence_frames
                if silent or len(self.speech) >= self.max_frames:
                    events.append(("utterance", pcm16_to_float(b"".join(self.speech))))
                    self._listen()
        return events
