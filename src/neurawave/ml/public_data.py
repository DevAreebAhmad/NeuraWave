"""Loader for the public PG-DQSNet fall dataset (AGENTS.md section 7).

Download it first with ``uv run python scripts/fetch_public_data.py``.

Cite: X. Li et al., "Physics-Guided Domain-Quality Selective Learning for
Cross-Domain Wi-Fi CSI Fall Recognition," Electronics 15(22), 5415, 2026,
doi:10.3390/electronics15225415 (CC BY 4.0). Results on this data are labelled
as public-dataset results, never as ours.

The authors already normalised the amplitude, so do not run
``preprocess.clean()`` on ``X``. Its windows are 200 x 52 at about 100 Hz, the
same shape as ours, so models built on it accept our input directly.

Because of that normalisation, amplitudes are centred near 0 (many negative),
so ``features.motion_index`` (std / mean level) is meaningless here: it reads
thousands of percent on every window. Drop the ``motion_index`` column when
training on this dataset; it is meaningful only on our ``preprocess.clean()``
output, whose empty-room level is about 1.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_ROOT = "data/external/lixb123/extracted"
WINDOW = 200
N_SUBCARRIERS = 52
# Non-fall actions that look most like a fall; used for the false-alarm rate.
FALL_LIKE_ACTIONS = ("bend", "sit down", "lie_down")


@dataclass(frozen=True)
class PublicData:
    """One row per window. Group columns are for grouped (never random) splits."""

    X: np.ndarray            # (n, 200, 52) float32, normalised amplitude
    y: np.ndarray            # (n,) int64, 1 = fall, 0 = non-fall
    action: np.ndarray       # (n,) str, fine action, e.g. "fall_forward"
    participant: np.ndarray  # (n,) str
    room: np.ndarray         # (n,) str
    session: np.ndarray      # (n,) str
    capture_group: np.ndarray  # (n,) str

    def __len__(self) -> int:
        return len(self.y)


def load_lixb123(root: str | Path = DEFAULT_ROOT) -> PublicData:
    """Load ``dataset.npz`` and ``records.csv`` and align them by ``array_index``.

    The row order is checked, not assumed: every ``array_index`` must appear
    exactly once, and the CSV's ``binary_label`` must agree with ``y``.
    """
    root = Path(root)
    npz_path, csv_path = root / "dataset.npz", root / "records.csv"
    for p in (npz_path, csv_path):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run: uv run python scripts/fetch_public_data.py")

    with np.load(npz_path, allow_pickle=False) as d:
        X = np.asarray(d["X"], dtype=np.float32)
        y = np.asarray(d["y"], dtype=np.int64)
    n = len(y)
    if X.shape != (n, WINDOW, N_SUBCARRIERS):
        raise ValueError(f"unexpected X shape {X.shape}, want ({n}, {WINDOW}, {N_SUBCARRIERS})")

    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n:
        raise ValueError(f"records.csv has {len(rows)} rows but dataset.npz has {n}")

    # array_index is written as "0.0", "1.0", ...: parse via float, then check it is whole.
    raw_idx = np.array([float(r["array_index"]) for r in rows])
    idx = raw_idx.astype(np.int64)
    if not np.array_equal(idx, raw_idx) or not np.array_equal(np.sort(idx), np.arange(n)):
        raise ValueError("records.csv array_index is not a permutation of 0..n-1")
    order = np.empty(n, dtype=np.int64)
    order[idx] = np.arange(n)  # order[i] = CSV row that describes X[i]
    rows = [rows[i] for i in order]

    def col(name: str) -> np.ndarray:
        return np.array([r[name] for r in rows], dtype=str)

    label = col("binary_label")
    if not np.array_equal(label == "fall", y == 1) or not np.all(np.isin(label, ["fall", "non_fall"])):
        raise ValueError("records.csv binary_label disagrees with dataset.npz y")

    return PublicData(
        X=X, y=y, action=col("action"), participant=col("participant_id"),
        room=col("room_id"), session=col("session_id"), capture_group=col("capture_group"),
    )
