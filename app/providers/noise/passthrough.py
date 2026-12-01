import numpy as np


class Passthrough:
    """No noise suppression. The baseline every other method is measured against."""

    name = "passthrough"

    async def process(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
        return pcm
