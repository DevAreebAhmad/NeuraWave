import numpy as np
import pytest

from neurawave.features import (BANDS_HZ, FEATURE_SET, cached_features, extract_features,
                                feature_names, motion_index)


def _windows(n=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(1.0, 0.05, (n, 200, 52)).astype(np.float32)


def test_shape_dtype_and_names_line_up():
    f = extract_features(_windows())
    names = feature_names()
    assert f.shape == (3, 11 * 52 + 1) and f.dtype == np.float32
    assert len(names) == f.shape[1] == len(set(names))
    assert names[0] == "sc-26_mean" and names[-1] == "motion_index"
    assert np.isfinite(f).all()


def test_columns_mean_what_their_names_say():
    w = _windows()
    f = extract_features(w)
    col = {n: i for i, n in enumerate(feature_names())}
    assert np.allclose(f[:, col["sc3_mean"]], w[:, :, 28].mean(axis=1), atol=1e-6)
    assert np.allclose(f[:, col["sc-26_var"]], w[:, :, 0].var(axis=1), rtol=1e-4)
    assert np.allclose(f[:, col["motion_index"]], [motion_index(x) for x in w], rtol=1e-5)


def test_2hz_sine_lands_in_1_3hz_band_of_its_subcarrier():
    t = np.arange(200) / 100.0
    w = np.ones((1, 200, 52), dtype=np.float32)
    w[0, :, 10] += 0.5 * np.sin(2 * np.pi * 2.0 * t)
    f = extract_features(w)[0]
    names = feature_names()
    sc = 10 - 26  # column 10 is subcarrier -16
    bands = [f[names.index(f"sc{sc}_band{lo:g}-{hi:g}hz")] for lo, hi in BANDS_HZ]
    assert np.argmax(bands) == 1 and bands[1] > 0.99 * sum(bands)
    other = [f[names.index(f"sc{sc + 1}_band{lo:g}-{hi:g}hz")] for lo, hi in BANDS_HZ]
    assert max(other) == 0.0
    assert f[names.index(f"sc{sc}_spec_entropy")] < 0.1


def test_constant_window_gives_zeros_not_nan():
    f = extract_features(np.full((1, 200, 52), 3.0, dtype=np.float32))
    assert np.isfinite(f).all()
    names = feature_names()
    for stat in ("skew", "kurt", "spec_entropy", "band1-3hz", "var", "mad"):
        assert f[0, names.index(f"sc1_{stat}")] == 0.0


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        extract_features(np.zeros((200, 52)))


def test_cache_reuses_and_invalidates(tmp_path, monkeypatch):
    import neurawave.features as fm

    w = _windows(2)
    calls = []
    real = fm.extract_features
    monkeypatch.setattr(fm, "extract_features", lambda *a, **k: calls.append(1) or real(*a, **k))

    first = cached_features("t", w, cache_dir=tmp_path)
    assert (tmp_path / f"t-{FEATURE_SET}.npz").exists() and len(calls) == 1
    again = cached_features("t", w, cache_dir=tmp_path)
    assert len(calls) == 1 and np.array_equal(first, again)

    changed = w.copy()
    changed[0, 0, 0] += 1
    cached_features("t", changed, cache_dir=tmp_path)
    assert len(calls) == 2
