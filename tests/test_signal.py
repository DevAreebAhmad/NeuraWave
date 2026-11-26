import numpy as np

from neurawave.preprocess import Baseline, clean, hampel, resample_uniform, unwrap_timestamps
from neurawave.sources import Simulator
from neurawave.subcarriers import amplitudes, data_subcarriers, lltf_buffer_indices
from neurawave.windows import StreamWindower, sliding_windows


def test_subcarrier_selection():
    assert len(data_subcarriers()) == 52
    assert len(data_subcarriers(drop_pilots=True)) == 48
    idx = lltf_buffer_indices()
    assert idx[0] == 64 - 26 and idx[-1] == 26 and 0 not in idx and 32 not in idx


def test_amplitude_and_first_word_fix():
    iq = np.zeros((2, 128), dtype=np.int8)
    iq[:, 1::2] = 3  # real part
    iq[:, 0::2] = 4  # imaginary part
    iq[:, 2:4] = 0   # subcarrier 1 corrupted
    amp = amplitudes(iq, first_word_invalid=[False, True])
    pos1 = list(data_subcarriers()).index(1)
    assert amp.shape == (2, 52)
    assert amp[0, pos1] == 0 and amp[1, pos1] == 5.0
    assert np.allclose(np.delete(amp, pos1, axis=1), 5.0)


def test_hampel_removes_spike_keeps_signal():
    x = np.tile(np.sin(np.linspace(0, 6, 300))[:, None] * 20 + 30, (1, 4)).astype(np.float32)
    spiked = x.copy()
    spiked[150, 2] += 60
    out = hampel(spiked)
    assert abs(out[150, 2] - x[150, 2]) < 2
    assert np.allclose(out[:, 0], x[:, 0], atol=1.5)


def test_baseline_normalises_empty_room_to_one():
    rng = np.random.default_rng(0)
    empty = rng.normal(40, 1, (500, 52)).astype(np.float32)
    base = Baseline.fit(empty)
    assert abs(np.median(clean(empty, base)) - 1.0) < 0.01


def test_timestamp_unwrap_and_resample():
    ts = (np.arange(0, 2_000_000, 12_000) + (1 << 32) - 1_000_000) % (1 << 32)
    assert np.all(np.diff(unwrap_timestamps(ts)) == 12_000)
    x = np.arange(len(ts), dtype=np.float32)[:, None]
    t, y = resample_uniform(ts, x, 100.0)
    assert np.allclose(np.diff(t), 0.01)
    assert np.allclose(y[:, 0], t / 0.012, atol=1e-3)


def test_windows_offline_and_streaming_agree():
    x = np.arange(500 * 3, dtype=np.float32).reshape(500, 3)
    offline = sliding_windows(x)
    assert offline.shape == ((500 - 200) // 25 + 1, 200, 3)
    w = StreamWindower()
    streamed = [win for i in range(0, 500, 37) for win in w.push(x[i:i + 37])]
    np.testing.assert_array_equal(np.stack(streamed), offline)


def test_simulator_motion_raises_variance():
    sim = Simulator(schedule=[("empty", 3), ("walking", 3)], loop=False, drop_prob=0)
    frames = list(sim.frames(realtime=False))
    amp = amplitudes(np.stack([f.iq for f in frames]))
    empty, walking = amp[:300], amp[300:]
    assert walking.std(axis=0).mean() > 3 * empty.std(axis=0).mean()


def test_motion_index_separates_still_and_moving():
    from neurawave.features import motion_index
    sim = Simulator(schedule=[("empty", 1), ("walking", 1)], loop=False, drop_prob=0)
    amp = amplitudes(np.stack([f.iq for f in sim.frames(realtime=False)]))
    assert motion_index(amp[100:]) > 3 * motion_index(amp[:100])
    assert motion_index(np.full((100, 52), 20.0)) == 0.0


def test_shape_splitter_separates_two_alternating_shapes():
    from neurawave.features import motion_index
    from neurawave.preprocess import ShapeSplitter
    rng = np.random.default_rng(1)
    shape_a = 20 + 8 * np.sin(np.linspace(0, 6, 52))
    shape_b = 20 + 8 * np.cos(np.linspace(0, 9, 52))
    which = rng.integers(0, 2, 600)
    amp = np.where(which[:, None] == 0, shape_a, shape_b) + rng.normal(0, 0.5, (600, 52))
    splitter = ShapeSplitter()
    labels = [splitter.label(row) for row in amp]
    assert labels[:200] == [None] * 200
    got = np.array(labels[200:])
    truth = which[200:]
    assert np.all(got == truth) or np.all(got == 1 - truth)
    assert motion_index(amp[200:][got == 0]) < 0.3 * motion_index(amp[200:])
