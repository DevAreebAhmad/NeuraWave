"""CSI amplitude cleaning chain (Module 2).

clean() is the single entry point used both for training data and on the live
gateway, so the model always sees identically processed input.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter, uniform_filter1d


def hampel(x: np.ndarray, half_window: int = 5, n_sigma: float = 3.0,
           min_mad: float = 1.0) -> np.ndarray:
    """Replace outliers along time (axis 0) with the rolling median (FE-1).

    min_mad stops quantised int8 amplitudes, whose MAD is often zero, from
    flagging every one-step change as an outlier.
    """
    x = np.asarray(x, dtype=np.float32)
    size = (2 * half_window + 1,) + (1,) * (x.ndim - 1)
    med = median_filter(x, size=size, mode="nearest")
    dev = np.abs(x - med)
    mad = np.maximum(1.4826 * median_filter(dev, size=size, mode="nearest"), min_mad)
    out = x.copy()
    mask = dev > n_sigma * mad
    out[mask] = med[mask]
    return out


class Baseline:
    """Empty-room reference amplitude per subcarrier (FE-2).

    Dividing by it compensates for gain drift between sessions and makes each
    room's signal comparable to its own empty state.
    """

    def __init__(self, reference: np.ndarray) -> None:
        self.reference = np.maximum(np.asarray(reference, dtype=np.float32), 1e-3)

    @classmethod
    def fit(cls, empty_amp: np.ndarray) -> Baseline:
        return cls(np.median(empty_amp, axis=0))

    def apply(self, amp: np.ndarray) -> np.ndarray:
        return amp / self.reference

    def save(self, path: str | Path) -> None:
        np.savez(path, reference=self.reference)

    @classmethod
    def load(cls, path: str | Path) -> Baseline:
        with np.load(path, allow_pickle=False) as data:
            return cls(data["reference"])


def moving_average(x: np.ndarray, n: int = 5) -> np.ndarray:
    """Smooth along time (FE-3)."""
    return uniform_filter1d(np.asarray(x, dtype=np.float32), size=n, axis=0, mode="nearest")


def clean(amp: np.ndarray, baseline: Baseline | None = None, *,
          hampel_half_window: int = 5, smooth: int = 5) -> np.ndarray:
    x = hampel(amp, hampel_half_window)
    if baseline is not None:
        x = baseline.apply(x)
    return moving_average(x, smooth)


def unwrap_timestamps(ts_us: np.ndarray) -> np.ndarray:
    """Undo the 32-bit wrap of the radio's microsecond clock."""
    ts = np.asarray(ts_us, dtype=np.int64)
    if len(ts) == 0:
        return ts
    d = np.diff(ts)
    d[d < 0] += 1 << 32
    return np.concatenate([[ts[0]], ts[0] + np.cumsum(d)])


def resample_uniform(ts_us: np.ndarray, x: np.ndarray,
                     rate_hz: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """Linearly resample rows of x onto an even time grid.

    Router-mode capture and public datasets do not arrive at exactly 100 Hz;
    windows are defined in packets, so they need an even rate first.
    Returns (times in seconds from the first frame, resampled x).
    """
    t = (unwrap_timestamps(ts_us) - int(np.asarray(ts_us)[0])) / 1e6
    t, idx = np.unique(t, return_index=True)
    x = np.asarray(x)[idx]
    grid = np.arange(0.0, t[-1], 1.0 / rate_hz)
    return grid, interp1d(t, x, axis=0, assume_sorted=True)(grid).astype(np.float32)
