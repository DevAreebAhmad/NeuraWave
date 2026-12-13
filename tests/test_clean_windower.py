import numpy as np
import pytest

from neurawave.preprocess import Baseline, clean, resample_uniform
from neurawave.windows import CleanWindower, sliding_windows


def _stream(n=3000, seed=0):
    """Jittery ~100 Hz receiver clock in whole microseconds, two repeated
    timestamps and a spike, like real captures."""
    rng = np.random.default_rng(seed)
    t_us = np.cumsum(rng.integers(6000, 14000, n)).astype(np.int64)
    t_us -= t_us[0]
    for i in (n // 6, n // 2):
        t_us[i] = t_us[i - 1]
    amp = (30 + 5 * rng.normal(size=(n, 52))).astype(np.float32)
    amp[100, 3] += 80
    return t_us, amp


@pytest.mark.parametrize("do_clean", [True, False])
def test_streaming_equals_batch(do_clean):
    t_us, amp = _stream()
    base = Baseline.fit(amp[:300])
    wins, starts = CleanWindower(base, clean=do_clean).run(t_us / 1e6, amp)
    _, r = resample_uniform(t_us, amp)
    batch = sliding_windows(clean(r, base) if do_clean else r, 200, 25)
    assert len(batch) - 1 <= len(wins) <= len(batch)  # only the last context rows can't finish
    assert np.allclose(wins, batch[:len(wins)], atol=1e-5)
    assert np.allclose(starts, np.arange(len(wins)) * 0.25)


def test_frame_by_frame_equals_one_run_and_starts_follow_t0():
    t_us, amp = _stream(1200, seed=1)
    t = t_us / 1e6 + 7.0  # a stream that starts at 7 s
    a, sa = CleanWindower().run(t, amp)
    w = CleanWindower()
    pieces = [out for i in range(len(t)) for out in w.push(t[i], amp[i])]
    assert np.array_equal(a, np.stack([p[0] for p in pieces]))
    assert sa[0] == pytest.approx(7.0) and sa[1] == pytest.approx(7.25)


def test_reset_starts_a_new_stream():
    t_us, amp = _stream(600, seed=2)
    w = CleanWindower()
    w.run(t_us / 1e6, amp)
    w.reset()
    again, _ = w.run(t_us / 1e6, amp)
    fresh, _ = CleanWindower().run(t_us / 1e6, amp)
    assert np.array_equal(again, fresh)


def test_memory_stays_bounded():
    t_us, amp = _stream(6000, seed=3)
    w = CleanWindower()
    w.run(t_us / 1e6, amp)
    assert len(w._raw) < 300 and len(w._clean) < 300
