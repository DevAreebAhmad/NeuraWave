import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from neurawave.ml.dataset import build_dataset, label_windows

@pytest.fixture(scope="module")
def sessions_api():
    import neurawave.sessions as api
    return api


@pytest.fixture(scope="module")
def root(sessions_api, tmp_path_factory):
    """Synthetic router-mode sessions: a baseline, 2 subjects x 2 visits, an
    empty session, and one session from another room."""
    r = tmp_path_factory.mktemp("sessions")
    w = sessions_api.write_synthetic_session
    w(r / "A-20261215-baseline", [("empty", 0.0, 20.0)], link_mode="router", seed=1)
    visit = [("empty", 0.0, 12.0), ("enter", 12.0, 15.0), ("walk", 15.0, 30.0), ("empty", 31.0, 42.0)]
    for i, sid in enumerate(["S01-01", "S01-02", "S02-01", "S02-02"]):
        w(r / f"A-20261215-{sid}", visit, link_mode="router", seed=10 + i)
    w(r / "A-20261215-S00-01", [("empty", 0.0, 20.0)], link_mode="router", seed=20)
    w(r / "B-20261215-baseline", [("empty", 0.0, 10.0)], link_mode="router", seed=30)
    w(r / "B-20261215-S01-01", visit, link_mode="router", seed=31)
    return r


class Seg:
    def __init__(self, label, start_s, end_s):
        self.label, self.start_s, self.end_s = label, start_s, end_s


def test_label_rule_needs_80_percent():
    segs = [Seg("empty", 0.0, 3.0), Seg("walk", 3.5, 10.0)]
    labels = label_windows(np.arange(30) * 0.25, segs)  # window i spans [0.25 i, 0.25 i + 2)
    assert labels[0] == labels[4] == "empty"      # [1.0, 3.0) fully inside
    assert labels[5] == "empty"                   # [1.25, 3.25): 1.75 s = 87.5%
    assert labels[6] is None                      # [1.5, 3.5): 1.5 s = 75%
    assert labels[12] is None                     # [3.0, 5.0): 1.5 s of walk
    assert labels[13] == "walk" and labels[29] == "walk"  # [3.25, 5.25): 1.75 s; [7.25, 9.25)


def test_segment_shorter_than_1_6_s_never_labels_a_window():
    # 80% of a 2 s window is 1.6 s: a 1.5 s "enter" segment yields no windows.
    starts = np.arange(60) * 0.25
    assert set(label_windows(starts, [Seg("enter", 5.0, 6.5)])) == {None}
    assert "enter" in label_windows(starts, [Seg("enter", 5.0, 6.6)])


def test_labels_follow_window_start_times():
    # The same 1.8 s segment: a window starting at 0 s covers 1.4 s of it (dropped),
    # one starting at 0.5 s (a router stream whose first kept frame is at 0.5 s)
    # covers all 1.8 s. Labelling by index instead of start time would get it wrong.
    assert label_windows([0.0, 0.5], [Seg("walk", 0.6, 2.4)]) == [None, "walk"]


def test_build_occupancy_dataset(root):
    ds = build_dataset(root, room="A", target="occupancy", link_mode="router")
    assert ds.X.shape[1:] == (200, 52) and ds.X.dtype == np.float32
    assert ds.classes == ("vacant", "occupied")
    assert set(ds.room) == {"A"} and "A-20261215-baseline" not in set(ds.session_id)
    assert set(ds.subject) == {"S-01", "S-02", "none"}
    assert set(ds.fine_label) == {"empty", "walk"}  # enter/leave dropped for occupancy
    assert np.array_equal(ds.y, (ds.fine_label != "empty").astype(int))
    walk = ds.X[ds.fine_label == "walk"].std(axis=1).mean()
    empty = ds.X[ds.fine_label == "empty"].std(axis=1).mean()
    assert walk > 2 * empty  # cleaning kept the movement
    assert abs(np.median(ds.X[ds.fine_label == "empty"]) - 1.0) < 0.1  # baseline-normalised


def test_activity_target_and_pair_default(root):
    ds = build_dataset(root, room="A", target="activity", link_mode="router")
    assert set(np.array(ds.classes)[ds.y]) == {"empty", "enter_leave", "walk_stand"}
    with pytest.raises(ValueError, match="no labelled pair-mode"):
        build_dataset(root, room="A")  # synthetic sessions are router-mode


def test_training_refuses_router_unless_allowed(root, tmp_path):
    from neurawave.ml.train_baselines import run_sessions

    with pytest.raises(ValueError, match="pair-mode"):
        run_sessions(str(root), "A", "occupancy", ["rf"], str(tmp_path / "r"), None)
    res = run_sessions(str(root), "A", "occupancy", ["rf"], str(tmp_path / "r"),
                       str(tmp_path / "m"), allow_router=True)[0]
    assert set(res["splits"]) == {"session_60_20_20", "leave_one_subject_out"}
    summary = (tmp_path / "r" / res["run_id"] / "summary.md").read_text()
    assert "ROUTER-MODE DATA" in summary and res["dataset"] == "roomA-router"
    loso = res["folds"]["leave_one_subject_out"]
    assert [f["held_out"] for f in loso] == ["S-01", "S-02"]  # empty-room sessions only train
    n_empty = int(sum(f["n_train"] for f in loso) - sum(f["n_test"] for f in loso))
    assert n_empty > 0 and res["splits"]["leave_one_subject_out"]["n"] == sum(f["n_test"] for f in loso)
    split = res["data"]["split_sessions"]
    assert not set(split["train"]) & set(split["test"])  # sessions never shared
    meta = json.loads(next((tmp_path / "m").glob("rf-occupancy-*/meta.json")).read_text())
    assert meta["preprocess"]["baseline"] is True and meta["link_mode"] == "router"
    assert meta["room"] == "A" and "A-20261215-S01-01" in meta["trained_on"]


def test_trained_model_drives_gateway_on_a_recorded_session(root, tmp_path):
    """B5 -> B6: a model trained here, the baseline loaded from its session folder,
    a recorded session replayed through the gateway."""
    from test_gateway import FakeClient

    from neurawave.gateway.model import LoadedModel
    from neurawave.gateway.runner import Gateway, Publisher, load_baseline, run_file
    from neurawave.health import HealthTracker
    from neurawave.ml.train_baselines import run_sessions

    run_sessions(str(root), "A", "occupancy", ["rf"], str(tmp_path / "r"), str(tmp_path / "m"),
                 allow_router=True)
    client = FakeClient()
    gw = Gateway("A", "gw", LoadedModel.from_dir(next((tmp_path / "m").glob("rf-occupancy-*"))),
                 load_baseline(root / "A-20261215-baseline"), Publisher(client, "lab", "A"),
                 HealthTracker("A", "gw"))
    run_file(gw, root / "A-20261215-S02-02" / "raw.nwraw", fast=True)
    types = [e["type"] for e in client.of("event")]
    assert types == ["occupancy_changed", "occupancy_changed", "visit_ended"]


def test_training_windows_equal_gateway_windows(root, tmp_path):
    """No train/serve skew: windows the gateway builds live from a recording are
    the windows training built from the same recording."""
    from test_gateway import FakeClient, P

    from neurawave.gateway.model import LoadedModel
    from neurawave.gateway.runner import Gateway, Publisher, load_baseline, run_file
    from neurawave.health import HealthTracker
    from neurawave.ml.dataset import session_baseline, session_windows
    from neurawave.ml.train_baselines import run_sessions
    from neurawave.sessions import load_session

    run_sessions(str(root), "A", "occupancy", ["rf"], str(tmp_path / "r"), str(tmp_path / "m"),
                 allow_router=True)
    mdir = next((tmp_path / "m").glob("rf-occupancy-*"))
    # Pair mode, so the live stream starts at the first frame like training (router
    # mode first spends 2 s learning the shapes, which shifts the window grid).
    meta = json.loads((mdir / "meta.json").read_text())
    (mdir / "meta.json").write_text(json.dumps({**meta, "link_mode": "pair"}))
    model = LoadedModel.from_dir(mdir)
    seen = []
    model.predict = lambda w: (seen.append(w.copy()), P(False))[1]
    gw = Gateway("A", "gw", model, load_baseline(root / "A-20261215-baseline"),
                 Publisher(FakeClient(), "lab", "A"), HealthTracker("A", "gw"))
    session = load_session(root / "A-20261215-S01-01")
    run_file(gw, session.path / "raw.nwraw", fast=True)

    train, _ = session_windows(session, session_baseline(load_session(root / "A-20261215-baseline")))
    assert len(seen) == len(train) and np.allclose(np.stack(seen), train, atol=1e-5)


def test_occupancy_can_keep_enter_when_asked(root):
    ds = build_dataset(root, room="A", target="occupancy", link_mode="router", drop_labels=())
    assert "enter" in set(ds.fine_label)


def test_few_sessions_use_leave_one_session_out():
    from types import SimpleNamespace

    from neurawave.ml.train_baselines import session_splits

    ds = SimpleNamespace(session_id=np.repeat(["A-1", "A-2"], 5), subject=np.repeat(["S-01"], 10))
    assert set(session_splits(ds)) == {"leave_one_session_out"}
    ds = SimpleNamespace(session_id=np.repeat([f"A-{i}" for i in range(5)], 2),
                         subject=np.repeat(["S-01", "S-02"], 5))
    assert set(session_splits(ds)) == {"session_60_20_20", "leave_one_subject_out"}


def test_not_vacant_sessions_lose_their_empty_windows(root):
    ds = build_dataset(root, room="A", target="occupancy", link_mode="router",
                       not_vacant=["A-20261215-S01-01"])
    one = ds.session_id == "A-20261215-S01-01"
    assert one.any() and "empty" not in set(ds.fine_label[one])
    assert "empty" in set(ds.fine_label[ds.session_id == "A-20261215-S01-02"])
