import numpy as np
import pytest

from neurawave.ml.fall_confirm import FallConfirmer, choose_threshold, stillness


def _win(moving_last_second: bool, seed=0):
    rng = np.random.default_rng(seed)
    w = 1.0 + rng.normal(0, 0.005, (200, 52))
    w[:100] += rng.normal(0, 0.2, (100, 52))  # the fall itself
    if moving_last_second:
        w[100:] += rng.normal(0, 0.2, (100, 52))
    return w.astype(np.float32)


def test_stillness_uses_last_second_only():
    s = stillness(np.stack([_win(False), _win(True)]))
    assert s[0] < 0.01 < 0.1 < s[1]


def test_threshold_keeps_share_of_training_falls():
    still = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 9.0])
    is_fall = np.array([1, 1, 1, 1, 1, 0], dtype=bool)
    t = choose_threshold(still, is_fall, keep=0.8)
    assert np.mean(still[is_fall] < t) == pytest.approx(0.8) and t < 9.0  # non-fall ignored


def feed_all(fc, probs, window, dt=0.25):
    return [d for i, p in enumerate(probs) if (d := fc.feed(p, window, i * dt))]


def test_confirmed_when_still_after():
    fc = FallConfirmer(threshold=0.05)
    out = feed_all(fc, [0.1, 0.9, 0.8, 0.95] + [0.2] * 6, _win(False))
    assert len(out) == 1 and out[0].type == "fall_detected"
    assert out[0].started == pytest.approx(0.5) and out[0].confidence == pytest.approx(0.85)


def test_possible_fall_when_moving_after():
    out = feed_all(FallConfirmer(threshold=0.05), [0.9] * 3 + [0.1] * 6, _win(True))
    assert [d.type for d in out] == ["possible_fall"]


def test_needs_majority_and_confidence():
    fc = FallConfirmer(threshold=0.05)
    assert not feed_all(fc, [0.9, 0.1, 0.1, 0.9, 0.1, 0.1] * 3, _win(False))  # never 2 of 3
    assert not feed_all(FallConfirmer(threshold=0.05), [0.69] * 12, _win(False))  # below 0.70


def test_logo_probabilities_path():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestClassifier
    from neurawave.ml.evaluate import leave_one_group_out_predict

    rng = np.random.default_rng(0)
    y = np.tile([0, 0, 1], 20)
    X = rng.normal(0, 1, (60, 3)) + y[:, None] * 4
    probs, folds = leave_one_group_out_predict(lambda: RandomForestClassifier(10, random_state=0), X, y,
                                               np.repeat(["a", "b", "c"], 20), proba=True)
    assert probs.shape == (60, 2) and np.allclose(probs.sum(axis=1), 1)
    assert np.mean(probs.argmax(axis=1) == y) > 0.9
