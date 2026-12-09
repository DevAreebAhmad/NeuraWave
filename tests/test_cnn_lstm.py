import importlib.util
import json
from datetime import datetime

import numpy as np
import pytest

from neurawave.ml.cnn_lstm import (CnnLstmClassifier, augment, grouped_validation, time_warp,
                                   write_comparison)

HAS_TF = importlib.util.find_spec("tensorflow") is not None


def test_time_warp_keeps_shape_and_stretches():
    t = np.arange(200, dtype=np.float32)
    w = np.stack([t, -t], axis=1)
    for f in (0.9, 1.0, 1.1):
        assert time_warp(w, f).shape == (200, 2)
    assert np.allclose(time_warp(w, 1.0), w)
    longer = time_warp(w, 1.1)  # stretched: slope about 1/1.1, centre kept
    assert np.diff(longer[:, 0]).mean() == pytest.approx(199 / 219, rel=1e-3)
    shorter = time_warp(w, 0.9)  # squeezed then edge-padded
    assert shorter[0, 0] == 0 and shorter[-1, 0] == 199


def test_augment_shape_and_randomness():
    rng = np.random.default_rng(0)
    x = np.zeros((4, 200, 52), dtype=np.float32)
    a = augment(x, rng)
    assert a.shape == x.shape and a.dtype == np.float32
    assert 0.03 < a.std() < 0.07  # noise sigma 0.05


def test_grouped_validation_takes_whole_groups():
    groups = np.repeat(list("abcdefghij"), 10)
    y = np.tile([0, 0, 0, 1, 0], 20)
    val = grouped_validation(groups, y, 0.2, seed=0)
    assert 0 < val.sum() < len(y)
    for g in np.unique(groups):
        assert len(set(val[groups == g])) == 1  # no group split across train and val
    assert set(y[val]) == {0, 1}


def test_fit_refuses_without_groups():
    with pytest.raises(ValueError, match="groups"):
        CnnLstmClassifier().fit(np.zeros((4, 200, 52)), np.array([0, 1, 0, 1]))


def test_comparison_uses_latest_run_per_model(tmp_path):
    for run_id, model, acc in [("20261209-1000-rf-toy", "rf", 0.5), ("20261209-1100-rf-toy", "rf", 0.8),
                               ("20261209-1100-knn-toy", "knn", 0.6)]:
        (tmp_path / run_id).mkdir()
        m = {"run_id": run_id, "splits": {"s": {"accuracy": acc, "macro_f1": acc}}}
        (tmp_path / run_id / "metrics.json").write_text(json.dumps(m))
    d = write_comparison(tmp_path, "toy", datetime(2026, 12, 9, 12, 0))
    runs = json.loads((d / "runs.json").read_text())
    assert runs == {"rf": "20261209-1100-rf-toy", "knn": "20261209-1100-knn-toy"}
    assert "80.0%" in (d / "summary.md").read_text()


@pytest.mark.skipif(not HAS_TF, reason="TensorFlow not installed (uv sync --extra dl)")
def test_smoke_one_epoch_on_random_data(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (48, 200, 52)).astype(np.float32)
    y = np.tile([0, 1, 0], 16)
    groups = np.repeat([f"g{i}" for i in range(6)], 8)
    clf = CnnLstmClassifier(2, {"max_epochs": 1, "batch": 16}, checkpoint=tmp_path / "c.keras").fit(
        X, y, groups=groups)
    assert clf.epochs_trained == 1 and (tmp_path / "c.keras").exists()
    p = clf.predict_proba(X[:5])
    assert p.shape == (5, 2) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    clf.model.save(tmp_path / "model.keras")
    from tensorflow import keras
    again = keras.models.load_model(tmp_path / "model.keras")
    assert np.allclose(again.predict(X[:5], verbose=0), p, atol=1e-5)


@pytest.mark.skipif(not HAS_TF, reason="TensorFlow not installed (uv sync --extra dl)")
def test_training_pauses_and_resumes(tmp_path):
    from neurawave.ml.cnn_lstm import TrainingPaused

    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (36, 200, 52)).astype(np.float32)
    y = np.tile([0, 1, 0], 12)
    groups = np.repeat([f"g{i}" for i in range(6)], 6)
    cfg = {"max_epochs": 2, "batch": 12, "patience": 10}
    with pytest.raises(TrainingPaused):
        CnnLstmClassifier(2, cfg).fit(X, y, groups=groups, state_dir=tmp_path, deadline=0)
    clf = CnnLstmClassifier(2, cfg).fit(X, y, groups=groups, state_dir=tmp_path)
    assert clf.epochs_trained == 2 and clf.val_info["resumed"]
    assert len(clf.history["val_loss"]) == 2
