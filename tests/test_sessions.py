import json

import numpy as np
import pytest

from neurawave.sessions import (Segment, SessionError, _main_shape, iter_sessions, load_session,
                                read_amplitude, write_synthetic_session)

VISIT = [("empty", 0.0, 5.0), ("enter", 5.0, 7.0), ("walk", 7.0, 12.0), ("empty", 13.0, 18.0)]


@pytest.fixture
def session(tmp_path):
    return write_synthetic_session(tmp_path / "A-20261215-S01-03", VISIT, seed=3)


def test_round_trip(session, tmp_path):
    s = load_session(tmp_path / "A-20261215-S01-03")
    assert s == session
    assert (s.session_id, s.room, s.subject, s.date) == ("A-20261215-S01-03", "A", "S-01", "2026-12-15")
    assert (s.link_mode, s.is_baseline, s.baseline_session) == ("router", False, "A-20261215-baseline")
    assert s.segments[1] == Segment("enter", 5.0, 7.0)


def test_read_amplitude(session):
    t, amp = read_amplitude(session)
    assert t.dtype == np.float64 and amp.dtype == np.float32
    assert amp.shape == (len(t), 52)
    assert t[0] == 0.0 and np.all(np.diff(t) > 0)
    # One-shape simulator data in router mode keeps every frame (about 1% dropped).
    assert 0.97 * 1800 < len(t) <= 1800
    assert t[-1] == pytest.approx(18.0, abs=0.05)


def test_baseline_and_nobody_present(tmp_path):
    b = write_synthetic_session(tmp_path / "A-20261215-baseline", [("empty", 0.0, 3.0)])
    assert (b.is_baseline, b.subject, b.baseline_session) == (True, None, None)
    e = write_synthetic_session(tmp_path / "A-20261215-S00-01", [("empty", 0.0, 3.0)])
    assert (e.is_baseline, e.subject) == (False, None)
    assert [s.session_id for s in iter_sessions(tmp_path)] == ["A-20261215-S00-01", "A-20261215-baseline"]


def test_main_shape_splits_two_shapes_only():
    rng = np.random.default_rng(0)
    level = np.linspace(20, 40, 52)
    one = level * (1 + 0.02 * rng.standard_normal((400, 52)))
    assert _main_shape(one.astype(np.float32)).all()
    other = level[::-1] * (1 + 0.02 * rng.standard_normal((300, 52)))
    two = np.concatenate([one, other]).astype(np.float32)
    keep = _main_shape(two)
    assert keep[:400].all() and not keep[400:].any()


def _edit(session, **changes):
    path = session.path / "session.json"
    m = json.loads(path.read_text())
    m.update(changes)
    path.write_text(json.dumps(m))
    return session.path


@pytest.mark.parametrize("changes, message", [
    ({"format": "nw-session/2"}, "format"),
    ({"session_id": "A-20261215-S01-04"}, "folder name"),
    ({"room": "B"}, "room"),
    ({"date": "2026-12-16"}, "date"),
    ({"link_mode": "wifi"}, "link_mode"),
    ({"is_baseline": True}, "is_baseline"),
    ({"subject": "Areeb"}, "subject"),
    ({"subject": "S-02"}, "subject"),
    ({"baseline_session": None}, "baseline_session"),
    ({"segments": [{"label": "dance", "start_s": 0, "end_s": 1}]}, "unknown recording label"),
    ({"segments": [{"label": "walk", "start_s": 2, "end_s": 1}]}, "start_s < end_s"),
    ({"segments": [{"label": "walk", "start_s": 0, "end_s": 2},
                   {"label": "empty", "start_s": 1, "end_s": 3}]}, "before segment 0 ends"),
    ({"segments": [{"label": "walk", "start_s": "0", "end_s": 2}]}, "numbers"),
])
def test_rejects_bad_manifests(session, changes, message):
    with pytest.raises(SessionError, match=message):
        load_session(_edit(session, **changes))


def test_rejects_missing_field_and_bad_json(session):
    path = session.path / "session.json"
    m = json.loads(path.read_text())
    del m["segments"]
    path.write_text(json.dumps(m))
    with pytest.raises(SessionError, match="missing fields"):
        load_session(session.path)
    path.write_text("{not json")
    with pytest.raises(SessionError, match="not valid JSON"):
        load_session(session.path)
    path.unlink()
    with pytest.raises(SessionError, match="no session.json"):
        load_session(session.path)
