"""Features computed from CSI amplitude (Module 3)."""
from __future__ import annotations

import numpy as np


def motion_index(amp: np.ndarray) -> float:
    """How much the channel is changing, in percent.

    Mean over subcarriers of each subcarrier's standard deviation divided by its
    mean level, over the frames given (typically the last second). Each
    subcarrier is judged against its own level, so movement that raises some
    subcarriers and lowers others is not averaged away. An empty room sits at a
    steady floor set by noise and quantisation; movement near the link raises it.
    """
    amp = np.asarray(amp, dtype=np.float32)
    if len(amp) < 2:
        return 0.0
    level = np.maximum(amp.mean(axis=0), 1e-3)
    return float(100.0 * np.mean(amp.std(axis=0) / level))
