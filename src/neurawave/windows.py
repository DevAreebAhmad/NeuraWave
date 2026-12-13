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


class CleanWindower:
    """Raw amplitude frames -> 100 Hz grid -> ``preprocess.clean()`` -> 200/25 windows.

    The one pipeline both training (``ml.dataset``) and the live gateway use, so
    a model sees the same windows live as it was trained on (no train/serve
    skew). Push frames in time order, offline or live; output is identical to
    ``resample_uniform`` + ``clean`` on the whole recording + ``sliding_windows``
    for every window it emits.

    * Resampling: linear interpolation onto ``t0 + k / rate_hz`` (``t0`` = the
      first frame's time), exactly like ``resample_uniform``; frames whose time
      does not advance are skipped, as ``np.unique`` keeps the first.
    * Cleaning: Hampel, baseline division and the moving average are local
      filters, so a row is final once ``context`` rows after it have arrived.
      Rows are cleaned in blocks with that much margin, which costs ``context``
      rows (0.12 s at the defaults) of delay live. The very last ``context``
      rows of a recording therefore never complete a window, offline or live.
    """

    def __init__(self, baseline=None, *, clean: bool = True, rate_hz: float = 100.0,
                 size: int = WINDOW, hop: int = HOP, hampel_half_window: int = 5,
                 smooth: int = 5) -> None:
        self.baseline, self.do_clean = baseline, clean
        self.rate_hz, self.size, self.hop = rate_hz, size, hop
        self.hampel_half_window, self.smooth = hampel_half_window, smooth
        # Hampel's MAD is a median of deviations from a median: 2 x half window,
        # then the moving average adds smooth // 2; +smooth keeps a safe margin.
        self.context = 2 * hampel_half_window + smooth if clean else 0
        self.reset()

    def reset(self) -> None:
        """Start a new stream (after a reconnect: never join windows across a gap)."""
        self.t0: float | None = None
        self._prev: tuple[float, np.ndarray] | None = None
        self._k = 0                      # next grid index to produce
        self._raw: list[np.ndarray] = []  # resampled rows from index _raw_start
        self._raw_start = 0
        self._clean: list[np.ndarray] = []  # cleaned rows from index _clean_start
        self._clean_start = 0
        self._n_clean = 0                # cleaned rows produced so far
        self._next_window = 0            # index of the next window

    def _grid(self, k: int) -> float:
        return k * (1.0 / self.rate_hz)  # same float steps as np.arange(0, T, 1/rate)

    def push(self, t_s: float, amp_row: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Add one frame (time in seconds, ``(52,)`` amplitude). Returns finished
        ``(window (200, 52) float32, start time in s)`` pairs, start on the
        frame clock (``t0 + i * hop / rate_hz``)."""
        x = np.asarray(amp_row, dtype=np.float32)
        t = float(t_s)
        if self._prev is None:
            self.t0, self._prev = t, (t, x)
            return []
        tp, xp = self._prev
        if t <= tp:
            return []
        rel_p, rel = tp - self.t0, t - self.t0
        while self._grid(self._k) < rel:
            g = self._grid(self._k)
            w = (g - rel_p) / (rel - rel_p)
            self._raw.append((xp + (x.astype(np.float64) - xp) * w).astype(np.float32))
            self._k += 1
        self._prev = (t, x)
        return self._advance()

    def _advance(self) -> list[tuple[np.ndarray, float]]:
        from neurawave.preprocess import clean

        n_raw = self._raw_start + len(self._raw)
        ready = n_raw - self.context  # rows below this index can be cleaned exactly
        if ready < self._next_window * self.hop + self.size:  # next window not complete yet
            return []
        lo = max(self._raw_start, self._n_clean - self.context)
        block = np.stack(self._raw[lo - self._raw_start:])
        if self.do_clean:
            cleaned = clean(block, self.baseline, hampel_half_window=self.hampel_half_window,
                            smooth=self.smooth)
        else:
            cleaned = block
        self._clean.extend(cleaned[self._n_clean - lo: ready - lo])
        self._n_clean = ready
        out = []
        while self._next_window * self.hop + self.size <= self._n_clean:
            a = self._next_window * self.hop - self._clean_start
            out.append((np.stack(self._clean[a:a + self.size]),
                        self.t0 + self._next_window * self.hop / self.rate_hz))
            self._next_window += 1
        self._trim()
        return out

    def _trim(self) -> None:
        """Keep only rows that a future window or cleaning block can still need."""
        keep_clean = self._next_window * self.hop - self._clean_start
        if keep_clean > 0:
            del self._clean[:keep_clean]
            self._clean_start += keep_clean
        keep_raw = self._n_clean - self.context - self._raw_start
        if keep_raw > 0:
            del self._raw[:keep_raw]
            self._raw_start += keep_raw

    def run(self, t_s: np.ndarray, amp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Offline: all frames of a recording -> ``(windows (n, 200, 52), starts (n,))``."""
        wins, starts = [], []
        for t, row in zip(t_s, amp):
            for w, s in self.push(t, row):
                wins.append(w)
                starts.append(s)
        if not wins:
            return np.empty((0, self.size, np.asarray(amp).shape[1]), np.float32), np.empty(0)
        return np.stack(wins), np.asarray(starts)
