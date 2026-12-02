"""Spectral gating (noisereduce): classic DSP, no model.

It estimates the noise level of each frequency bin over time from the STFT, then turns
down bins that stay below that level. Non-stationary mode (the default) keeps
re-estimating, so it can follow noise that changes (traffic, a café).
"""

import asyncio

import numpy as np


class Spectral:
    name = "spectral"

    async def process(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
        return await asyncio.to_thread(self._process_sync, pcm, sample_rate)

    def _process_sync(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
        # Imported here: it pulls in matplotlib (~1.5 s), and this runs off the event loop.
        import noisereduce

        # ponytail: library defaults (full-strength gating); tune prop_decrease if the
        # Phase 5 eval shows it eats speech.
        return noisereduce.reduce_noise(y=pcm, sr=sample_rate).astype(np.float32)
