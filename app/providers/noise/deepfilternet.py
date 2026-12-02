"""DeepFilterNet 3: a neural network that enhances the spectrum in two parts. Coarse gains
cover the whole band, and a short "deep filter" restores the harmonics of voiced speech.

Runs through `deepfilternet-rs`, a binding to the official Rust runtime that bundles the
DFN3 model. The official `deepfilternet` package needs numpy<2 and has no Python 3.12
wheels (see DECISIONS.md).
"""

import asyncio

import numpy as np
from deepfilternet_rs import DeepFilterNetRealtime

from app.audio import resample


class DeepFilterNet:
    name = "deepfilternet"

    async def process(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
        return await asyncio.to_thread(self._process_sync, pcm, sample_rate)

    def _process_sync(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
        # A new model per call: it is stateful, has no reset, and finalize() closes it.
        # ponytail: loading costs ~140 ms per call; keep a pool of warm models if
        # Phase 5 shows that matters.
        model = DeepFilterNetRealtime(log_level="error")
        x = resample(pcm, sample_rate, model.sample_rate)  # 48 kHz
        # The runtime removes its own delay; finalize() flushes what is still buffered.
        y = np.concatenate([model.process_chunk(x), model.finalize()])
        y = resample(y, model.sample_rate, sample_rate)
        # The output comes back a few ms short (the last partial frame); pad with silence.
        return np.pad(y, (0, max(0, pcm.size - y.size)))[: pcm.size]
