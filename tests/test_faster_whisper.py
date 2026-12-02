"""Runs only where the optional `local` group is installed (not in CI): downloads `tiny`."""

import numpy as np
import pytest

pytest.importorskip("faster_whisper")

from app.providers.stt.faster_whisper import FasterWhisperSTT  # noqa: E402


async def test_warm_up_loads_model() -> None:
    stt = FasterWhisperSTT("tiny")
    await stt.warm_up()
    assert stt._model is not None


async def test_transcribes_silence_without_crashing() -> None:
    result = await FasterWhisperSTT("tiny").transcribe(np.zeros(16_000, np.float32), 16_000)
    assert isinstance(result.text, str) and result.language == "bs"
