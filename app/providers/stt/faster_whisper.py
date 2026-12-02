"""Local speech-to-text with faster-whisper (CTranslate2), CPU int8.

Optional: install with `uv sync --group local`. The model (~500 MB for `small`) is
downloaded from Hugging Face on first use and cached.
"""

import asyncio
import threading
from typing import Any

import numpy as np

from app.audio import SAMPLE_RATE, resample
from app.providers.base import AUTO_LANGUAGE, Transcript


class FasterWhisperSTT:
    name = "faster_whisper"

    def __init__(self, model_size: str) -> None:
        self.model_size = model_size
        self._model: Any = None
        self._load_lock = threading.Lock()

    def _get_model(self) -> Any:
        # Loaded lazily so the app starts fast; the lock stops two first requests from
        # loading it twice.
        with self._load_lock:
            if self._model is None:
                from faster_whisper import WhisperModel  # optional dependency group

                self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            return self._model

    async def warm_up(self) -> None:
        # Called at startup: the first load downloads the model (~100 s for `small`), and
        # a caller shouldn't wait for that.
        await asyncio.to_thread(self._get_model)

    def _transcribe_sync(self, pcm: np.ndarray, language: str) -> Transcript:
        # language=None makes Whisper detect it from the first 30 s.
        lang = None if language == AUTO_LANGUAGE else language
        segments, info = self._get_model().transcribe(pcm, language=lang)
        # `segments` is a lazy generator: the actual decoding happens in this join.
        text = " ".join(s.text.strip() for s in segments)
        return Transcript(text=text, language=info.language)

    async def transcribe(
        self, pcm: np.ndarray, sample_rate: int, language: str = "bs"
    ) -> Transcript:
        if sample_rate != SAMPLE_RATE:
            pcm = resample(pcm, sample_rate, SAMPLE_RATE)
        # CPU-bound for seconds: run in a thread so the event loop keeps serving others.
        return await asyncio.to_thread(self._transcribe_sync, pcm, language)
