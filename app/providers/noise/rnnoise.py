"""RNNoise (Xiph): a small recurrent network that predicts a gain for each frequency
band in 10 ms frames. It was built for real-time calls and runs fine on a CPU.
"""

import asyncio

import numpy as np
import pyrnnoise

from app.audio import resample

RNNOISE_RATE = 48_000  # the only rate the model was trained on
# The output trails the input by two frames (20 ms). Measured: cross-correlation of the
# output against the input peaks at 960 samples.
DELAY = 960


class RNNoise:
    name = "rnnoise"

    async def process(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
        return await asyncio.to_thread(self._process_sync, pcm, sample_rate)

    def _process_sync(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
        x = resample(pcm, sample_rate, RNNOISE_RATE)
        # pyrnnoise works in int16 scale: float input in [-1, 1] comes out nearly silent.
        # DELAY zeros at the end flush the last real samples out of the model.
        x16 = (np.clip(np.pad(x, (0, DELAY)), -1.0, 1.0) * 32767).astype(np.int16)
        # A new model per call: it keeps state between frames, and calls from
        # different sessions run in parallel threads.
        model = pyrnnoise.RNNoise(RNNOISE_RATE)
        frames = [f.reshape(-1) for _, f in model.denoise_chunk(x16, partial=True)]
        y = np.concatenate(frames).astype(np.float32) / 32768
        y = resample(y[DELAY : DELAY + x.size], RNNOISE_RATE, sample_rate)
        return np.pad(y, (0, max(0, pcm.size - y.size)))[: pcm.size]
