import json
import time

import numpy as np
import pytest

from neurawave.frame import CsiFrame
from neurawave.sessions import load_session, read_amplitude
from neurawave.tools import record
from neurawave.tools.record import Recorder, load_protocol, session_id_for


def frame(seq, ts_us, host, iq_len=128):
    return CsiFrame(node_id=1, seq=seq, timestamp_us=ts_us & 0xFFFFFFFF, rssi=-50, noise_floor=-95,
                    channel=6, flags=0, rate=11, iq=np.zeros(iq_len, dtype=np.int8), host_time=host)


def feed(rec, n, start_us=0, host0=1000.0, seed=0):
    """100 Hz frames; each reaches the host 1-20 ms late."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        t = i / 100
        rec.on_frame(frame(i + 1, start_us + int(t * 1e6), host0 + t + rng.uniform(0.001, 0.020)))


def test_receiver_time_maps_host_clock_to_first_frame():
    rec = Recorder()
    feed(rec, 500)
    assert rec.receiver_time(1000.0 + 3.0) == pytest.approx(3.0, abs=0.005)
    assert rec.duration_s == pytest.approx(4.99)


def test_short_frames_do_not_set_the_origin():
    rec = Recorder()
    rec.on_frame(frame(1, 0, 1000.0, iq_len=10))
    feed(rec, 300, start_us=500_000, host0=1000.5)
    assert rec.receiver_time(1000.5 + 2.0) == pytest.approx(2.0, abs=0.005)


def test_timestamp_wrap():
    rec = Recorder()
    feed(rec, 400, start_us=(1 << 32) - 1_000_000)   # wraps after 1 s
    assert rec.duration_s == pytest.approx(3.99)
    assert rec.receiver_time(1000.0 + 3.5) == pytest.approx(3.5, abs=0.005)


def test_segments_redo_and_order():
    rec = Recorder()
    feed(rec, 1000)
    rec.start("enter", 1001.0)
    assert rec.stop(1003.0)["label"] == "enter"
    rec.start("enter", 1004.0)
    rec.stop(1005.0)
    assert rec.discard_last("enter") and len(rec.segments) == 1
    rec.start("leave", 1002.0)            # before the last end: clamped, never overlapping
    seg = rec.stop(1006.0)
    assert seg["start_s"] == rec.segments[0]["end_s"]
    rec.start("walk", 1007.0)
    assert rec.discard_last("walk") and rec.open is None


def test_link_stats():
    rec = Recorder()
    for i in range(500):
        if i % 20 != 5:                   # 5% lost
            rec.on_frame(frame(i + 1, i * 10_000, 1000.0 + i / 100))
    rate, loss = rec.link_stats(1004.99)
    assert rate == pytest.approx(95, abs=1.5) and loss == pytest.approx(0.05, abs=0.01)


def test_protocols_load():
    name, steps = load_protocol("occupancy_v1")
    assert name == "occupancy_v1" and [s.label for s in steps][:3] == ["empty", "enter", "leave"]
    assert steps[0].delay == 10 and steps[1].repeats == 10
    assert load_protocol("baseline_v1")[1][0].seconds == 60


def test_session_ids(tmp_path):
    assert session_id_for(tmp_path, "A", "2026-12-15", None, True) == "A-20261215-baseline"
    assert session_id_for(tmp_path, "A", "2026-12-15", "S-01", False) == "A-20261215-S01-01"
    (tmp_path / "A-20261215-S01-01").mkdir()
    assert session_id_for(tmp_path, "A", "2026-12-15", "S-01", False) == "A-20261215-S01-02"
    assert session_id_for(tmp_path, "A", "2026-12-15", None, False) == "A-20261215-S00-01"


class ScriptedKeys:
    """Space at every prompt: starts each timed step, ignored elsewhere."""
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def get(self, timeout):
        time.sleep(min(timeout, 0.05))
        return " "


def test_end_to_end_with_simulator(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "_Keys", ScriptedKeys)
    monkeypatch.setattr(record, "CHECK_SECONDS", 0.5)
    proto = tmp_path / "quick.json"
    proto.write_text(json.dumps({"name": "quick", "steps": [
        {"label": "empty", "seconds": 1.0, "instruction": "x"},
        {"label": "walk", "seconds": 1.0, "instruction": "y"}]}))
    out = tmp_path / "sessions"
    common = ["--sim", "--room", "Z", "--out", str(out), "--protocol", str(proto)]
    assert record.main(common + ["--baseline"]) == 0
    with pytest.raises(SystemExit):        # a second baseline the same day is refused
        record.main(common + ["--baseline"])
    assert record.main(common + ["--subject", "S-01"]) == 0

    s = load_session(next(out.glob("Z-*-S01-01")))
    assert s.link_mode == "router" and s.subject == "S-01" and s.protocol == "quick"
    assert [g.label for g in s.segments] == ["empty", "walk"]
    t, amp = read_amplitude(s)
    for g in s.segments:
        assert g.end_s - g.start_s == pytest.approx(1.0, abs=0.15)
        assert g.end_s <= t[-1] + 0.05


def test_refuses_names_and_missing_baseline(tmp_path):
    with pytest.raises(SystemExit):
        record.main(["--sim", "--room", "Z", "--subject", "Areeb", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        record.main(["--sim", "--room", "Z", "--subject", "S-01", "--out", str(tmp_path)])
