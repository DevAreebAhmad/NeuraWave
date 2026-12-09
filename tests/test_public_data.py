import csv
from pathlib import Path

import numpy as np
import pytest

from neurawave.ml.public_data import DEFAULT_ROOT, load_lixb123

ROOT = Path(__file__).resolve().parents[1] / DEFAULT_ROOT


@pytest.mark.skipif(not (ROOT / "dataset.npz").exists(),
                    reason="public dataset not downloaded (scripts/fetch_public_data.py)")
def test_load_real_public_data():
    d = load_lixb123(ROOT)
    assert d.X.shape == (2011, 200, 52) and d.X.dtype == np.float32
    assert d.y.shape == (2011,) and d.y.dtype == np.int64
    assert int(d.y.sum()) == 429
    for a in (d.action, d.participant, d.room, d.session, d.capture_group):
        assert a.shape == (2011,)
    assert set(np.unique(d.action[d.y == 1])) == {"fall_forward", "fall_backward"}
    assert len(np.unique(d.participant)) == 3 and len(np.unique(d.room)) == 3


def _write_fixture(root: Path, csv_order: list[int]) -> np.ndarray:
    """Tiny dataset whose CSV rows are shuffled relative to the arrays."""
    n = 4
    X = np.zeros((n, 200, 52), dtype=np.float32)
    X[:, 0, 0] = np.arange(n)  # mark each window with its index
    y = np.array([0, 1, 0, 1], dtype=np.int64)
    np.savez(root / "dataset.npz", X=X, y=y)
    with (root / "records.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant_id", "room_id", "session_id", "action",
                    "binary_label", "array_index", "capture_group"])
        for i in csv_order:
            w.writerow([f"p{i}", f"r{i}", f"s{i}", "fall_forward" if y[i] else "walk_slow",
                        "fall" if y[i] else "non_fall", f"{i}.0", f"g{i}"])
    return y


def test_rows_aligned_by_array_index(tmp_path):
    y = _write_fixture(tmp_path, [2, 0, 3, 1])
    d = load_lixb123(tmp_path)
    assert np.array_equal(d.y, y)
    assert list(d.participant) == ["p0", "p1", "p2", "p3"]
    assert list(d.X[:, 0, 0]) == [0, 1, 2, 3]


def test_label_mismatch_is_rejected(tmp_path):
    _write_fixture(tmp_path, [0, 1, 2, 3])
    text = (tmp_path / "records.csv").read_text().replace(",fall,", ",non_fall,", 1)
    (tmp_path / "records.csv").write_text(text)
    with pytest.raises(ValueError, match="binary_label"):
        load_lixb123(tmp_path)


def test_missing_files_give_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_public_data"):
        load_lixb123(tmp_path)
