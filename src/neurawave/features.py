"""Features computed from CSI amplitude (Module 3).

``motion_index`` drives the live tools. ``extract_features`` is the hand-crafted
feature set for the classical baselines (M3 FE-1, FE-2); ``cached_features``
stores it on disk (FE-4). Raw windows for the CNN-LSTM (FE-3) come from
``windows.sliding_windows``.

If the feature definition changes, bump ``FEATURE_SET`` (``stat_fft_v2``):
model ``meta.json`` files record the set they were trained on, and cache files
carry it in their name.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

FEATURE_SET = "stat_fft_v1"
# FFT bands in Hz, [low, high). The window mean is removed first, so 0-1 Hz
# holds slow drift, not the DC level.
BANDS_HZ = ((0.0, 1.0), (1.0, 3.0), (3.0, 6.0), (6.0, 12.0), (12.0, 25.0))
PER_SUBCARRIER = ("mean", "var", "mad", "skew", "kurt",
                  *(f"band{lo:g}-{hi:g}hz" for lo, hi in BANDS_HZ), "spec_entropy")
_EPS = 1e-12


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


def feature_names(n_subcarriers: int = 52) -> list[str]:
    """Column names of ``extract_features``, in order, e.g. ``'sc-26_mean'``.

    With 52 subcarriers the names use the real subcarrier numbers (-26..26
    without 0, see ``subcarriers.data_subcarriers``); otherwise 0-based indices.
    """
    from neurawave.subcarriers import data_subcarriers

    ids = list(data_subcarriers()) if n_subcarriers == 52 else list(range(n_subcarriers))
    names = [f"sc{i}_{f}" for f in PER_SUBCARRIER for i in ids]
    return names + ["motion_index"]


def extract_features(windows: np.ndarray, rate_hz: float = 100.0) -> np.ndarray:
    """(n, 200, 52) windows -> (n, F) float32 features, F = 11 * 52 + 1 = 573.

    Columns are grouped by feature, then subcarrier (all 52 means, then all 52
    variances, ...), then the window's ``motion_index``.

    FE-1 statistics per subcarrier: mean, variance, median absolute deviation,
    skewness, excess kurtosis (0 for a constant subcarrier).
    FE-2 spectral per subcarrier: energy of the mean-removed amplitude in each
    band of ``BANDS_HZ`` (sum of |FFT|^2 / window length), and spectral entropy
    of the non-DC power spectrum normalised to [0, 1] (0 when there is no power).
    """
    w = np.asarray(windows, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError(f"windows must be (n, time, subcarriers), got {w.shape}")
    n, t, _ = w.shape

    mean = w.mean(axis=1)
    centred = w - mean[:, None, :]
    var = (centred ** 2).mean(axis=1)
    med = np.median(w, axis=1)
    mad = np.median(np.abs(w - med[:, None, :]), axis=1)
    flat = var <= _EPS * np.maximum(1.0, mean ** 2)
    sd = np.sqrt(np.where(flat, 1.0, var))
    skew = np.where(flat, 0.0, (centred ** 3).mean(axis=1) / sd ** 3)
    kurt = np.where(flat, 0.0, (centred ** 4).mean(axis=1) / sd ** 4 - 3.0)

    power = np.abs(np.fft.rfft(centred, axis=1)) ** 2 / t   # (n, t//2+1, s)
    freqs = np.fft.rfftfreq(t, d=1.0 / rate_hz)
    bands = [power[:, (freqs >= lo) & (freqs < hi), :].sum(axis=1) for lo, hi in BANDS_HZ]
    p = power[:, 1:, :]
    total = p.sum(axis=1, keepdims=True)
    prob = p / np.where(total > _EPS, total, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(prob > 0, prob * np.log(prob), 0.0).sum(axis=1) / np.log(p.shape[1])
    ent = np.where(total[:, 0, :] > _EPS, ent, 0.0)

    motion = np.array([motion_index(x) for x in np.asarray(windows)], dtype=np.float64)
    out = np.concatenate([mean, var, mad, skew, kurt, *bands, ent, motion[:, None]], axis=1)
    return out.astype(np.float32)


def _array_hash(windows: np.ndarray, rate_hz: float) -> str:
    a = np.ascontiguousarray(windows)
    h = hashlib.sha256()
    h.update(f"{FEATURE_SET}|{a.dtype.str}|{a.shape}|{rate_hz!r}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def cached_features(key: str, windows: np.ndarray, rate_hz: float = 100.0,
                    cache_dir: str | Path = "data/cache") -> np.ndarray:
    """``extract_features`` with an on-disk cache (M3 FE-4).

    Saved as ``<cache_dir>/<key>-stat_fft_v1.npz`` together with a SHA-256 of
    the input bytes, shape, dtype and rate. A file whose hash does not match
    the inputs is recomputed and overwritten, so a stale cache is never used.
    """
    path = Path(cache_dir) / f"{key}-{FEATURE_SET}.npz"
    digest = _array_hash(windows, rate_hz)
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            if str(d["input_hash"]) == digest:
                return d["features"]
    feats = extract_features(windows, rate_hz)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, features=feats, input_hash=np.array(digest))
    tmp.replace(path)
    return feats
