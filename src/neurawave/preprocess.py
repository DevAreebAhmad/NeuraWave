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


class ShapeSplitter:
    """Separate router-mode packets by the channel shape they arrive with.

    In router mode the router's replies come in two distinct shapes across the
    subcarriers, about half each and in no fixed order (most likely the router
    alternating transmit antennas). Mixed together they look like constant
    movement. The splitter learns the shapes from the first `warmup` packets
    with k-means on level-normalised amplitude, then labels each packet and
    slowly tracks drift. Label 0 is the shape seen most during warmup.

    Not needed with our own single-antenna transmitter. Which shape gets label 0
    can differ between sessions, so router-mode recordings are for pipeline
    development, not the training dataset.
    """

    def __init__(self, n_shapes: int = 2, warmup: int = 200, drift: float = 0.01) -> None:
        self.n_shapes = n_shapes
        self.warmup = warmup
        self.drift = drift
        self.centroids: np.ndarray | None = None
        self._pending: list[np.ndarray] = []

    @staticmethod
    def _normalise(amp: np.ndarray) -> np.ndarray:
        return amp / np.maximum(amp.mean(axis=-1, keepdims=True), 1e-3)

    def fit(self, amp: np.ndarray, iterations: int = 25, seed: int = 0) -> np.ndarray:
        """Learn the shapes from (n_frames, n_sub) amplitude; returns their labels."""
        x = self._normalise(np.asarray(amp, dtype=np.float32))
        rng = np.random.default_rng(seed)
        centroids = x[rng.choice(len(x), self.n_shapes, replace=False)]
        for _ in range(iterations):
            labels = ((x[:, None, :] - centroids[None]) ** 2).sum(-1).argmin(1)
            centroids = np.stack([x[labels == k].mean(0) if np.any(labels == k) else centroids[k]
                                  for k in range(self.n_shapes)])
        order = np.argsort(-np.bincount(labels, minlength=self.n_shapes))
        self.centroids = centroids[order]
        return np.argsort(order)[labels]

    def label(self, amp_row: np.ndarray) -> int | None:
        """Label one packet; None until the warmup packets have been seen."""
        if self.centroids is None:
            self._pending.append(np.asarray(amp_row, dtype=np.float32))
            if len(self._pending) >= self.warmup:
                self.fit(np.stack(self._pending))
                self._pending.clear()
            return None
        x = self._normalise(np.asarray(amp_row, dtype=np.float32))
        k = int(((self.centroids - x) ** 2).sum(-1).argmin())
        self.centroids[k] += self.drift * (x - self.centroids[k])
        return k
