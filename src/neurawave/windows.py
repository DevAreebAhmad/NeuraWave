"""Fixed-length windows over the CSI stream (SRS 1.6.2: 200 packets every 25)."""
from __future__ import annotations

from collections import deque

import numpy as np

WINDOW = 200  # 2 s at 100 Hz
HOP = 25      # 0.25 s


def sliding_windows(x: np.ndarray, size: int = WINDOW, hop: int = HOP) -> np.ndarray:
    """(n_frames, n_sub) -> (n_windows, size, n_sub), as a read-only view."""
    x = np.asarray(x)
    if len(x) < size:
        return np.empty((0, size) + x.shape[1:], dtype=x.dtype)
    v = np.lib.stride_tricks.sliding_window_view(x, size, axis=0)
    return np.moveaxis(v, -1, 1)[::hop]


class StreamWindower:
    """Emits a window every `hop` rows once `size` rows have arrived."""

    def __init__(self, size: int = WINDOW, hop: int = HOP) -> None:
        self.size = size
        self.hop = hop
        self._rows: deque[np.ndarray] = deque(maxlen=size)
        self._since_last = 0

    def push(self, rows: np.ndarray) -> list[np.ndarray]:
        out = []
        for row in np.atleast_2d(rows):
            self._rows.append(row)
            self._since_last += 1
            if len(self._rows) == self.size and self._since_last >= self.hop:
                out.append(np.stack(self._rows))
                self._since_last = 0
        return out
