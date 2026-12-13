import json
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

from neurawave.ml.evaluate import evaluate, leave_one_group_out_predict, make_run_id, session_split
from neurawave.ml.train_baselines import make_model, run_baselines


def _toy(n_per_group=40, seed=0):
    """Separable 2-class features in 3 rooms and 3 participants, 25% falls."""
    rng = np.random.default_rng(seed)
    n = 3 * n_per_group
    y = (np.arange(n) % 4 == 0).astype(np.int64)
    X = rng.normal(0, 1, (n, 6)) + y[:, None] * 3.0
    room = np.repeat(["R1", "R2", "R3"], n_per_group)
    participant = np.tile(["p1", "p2", "p3"], n_per_group)
    action = np.where(y == 1, "fall_forward", np.where(np.arange(n) % 4 == 1, "bend", "walk_slow"))
    return X.astype(np.float32), y, room, participant, action


def test_evaluate_fall_metrics():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([1, 0, 1, 0, 0, 0])
    act = np.array(["fall", "fall", "bend", "bend", "walk", "walk"])
    m = evaluate(y, p, ["non_fall", "fall"], fall_class="fall", fine_label=act, fall_like=["bend"])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["fall_sensitivity"] == pytest.approx(0.5)
    assert m["false_alarm_rate"] == pytest.approx(0.5) and m["fall_like_n"] == 2
    assert m["confusion"] == [[3, 1], [1, 1]]


def test_leave_one_group_out_never_trains_on_test_group():
    X, y, room, _, _ = _toy()
    seen = []

    class Spy:
        def fit(self, X_, y_):
            seen.append(set(map(tuple, X_.round(5))))
            return self

        def predict(self, X_):
            assert not (set(map(tuple, X_.round(5))) & seen[-1])
            return np.zeros(len(X_), dtype=np.int64)

    pred, folds = leave_one_group_out_predict(Spy, X, y, room)
    assert len(folds) == 3 and (pred >= 0).all()
    assert sorted(f["held_out"] for f in folds) == ["R1", "R2", "R3"]


def test_session_split_keeps_sessions_whole():
    sessions = np.repeat([f"S{i}" for i in range(10)], 7)
    parts = session_split(sessions, seed=1)
    assert sum(m.sum() for m in parts.values()) == len(sessions)
    sets = {k: set(sessions[m]) for k, m in parts.items()}
    assert len(sets["train"]) == 6 and len(sets["val"]) == 2 and len(sets["test"]) == 2
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"])
    with pytest.raises(ValueError):
        session_split(["a", "a", "b"])


def test_pipeline_end_to_end(tmp_path):
    X, y, room, participant, action = _toy()
    when = datetime(2026, 12, 9, 20, 30)
    results = run_baselines(
        X, y, ["non_fall", "fall"], {"leave_one_room_out": room, "leave_one_participant_out": participant},
        dataset="toy", data_info={"name": "synthetic"}, fine_label=action, fall_class="fall",
        fall_like=["bend"], out_root=tmp_path / "results", models_dir=tmp_path / "models", when=when,
        meta_extra={"room": None})
    assert [r["model"] for r in results] == ["rf", "svm", "knn"]
    for r in results:
        run = tmp_path / "results" / make_run_id(r["model"], "toy", when)
        assert {p.name for p in run.iterdir()} == {"metrics.json", "confusion.png", "summary.md"}
        m = json.loads((run / "metrics.json").read_text())
        assert set(m["splits"]) == {"leave_one_room_out", "leave_one_participant_out"}
        assert m["splits"]["leave_one_room_out"]["accuracy"] > 0.9  # separable toy data
        assert "git_commit" in m and m["seed"] == 0
    meta = json.loads((tmp_path / "models" / "rf-fall-20261209-01" / "meta.json").read_text())
    assert meta["format"] == "nw-model/1" and meta["input"] == "features:stat_fft_v1"
    assert meta["metrics"]["run_id"] == results[0]["run_id"]
    assert (tmp_path / "models" / "rf-fall-20261209-01" / "model.joblib").exists()


def test_unknown_model_kind():
    with pytest.raises(ValueError):
        make_model("xgb")


def test_train_only_groups_are_never_a_test_fold():
    X, y, room, _, _ = _toy()
    seen = []

    class Spy:
        def fit(self, X_, y_):
            seen.append(len(X_))
            return self

        def predict(self, X_):
            return np.ones(len(X_), dtype=np.int64)

    pred, folds = leave_one_group_out_predict(Spy, X, y, room, train_only=["R3"])
    assert [f["held_out"] for f in folds] == ["R1", "R2"]
    assert all(n == 80 for n in seen)  # R3 (40 rows) trains in both folds
    assert (pred[room == "R3"] == -1).all() and (pred[room != "R3"] == 1).all()
