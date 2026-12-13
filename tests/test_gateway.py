import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")

from neurawave import messages
from neurawave.features import extract_features
from neurawave.frame import CsiFrame
from neurawave.gateway.model import LoadedModel, Prediction
from neurawave.gateway.occupancy import OccupancyTracker
from neurawave.gateway.runner import Gateway, Publisher, load_baseline, main, receiver_clock, run_file
from neurawave.health import HealthTracker
from neurawave.preprocess import Baseline, clean, resample_uniform
from neurawave.sources import FileSource, Simulator
from neurawave.subcarriers import amplitudes
from neurawave.windows import sliding_windows


class FakeClient:
    """Stands in for paho: records what would be published."""

    def __init__(self, fail=False):
        self.sent, self.fail = [], fail

    def publish(self, topic, payload, qos, retain):
        if self.fail:
            raise ConnectionError("broker down")
        self.sent.append((topic, json.loads(payload), qos, retain))

    def of(self, kind):
        return [m for t, m, _, _ in self.sent if t.endswith("/" + kind)]


def P(occ, act=None, conf=0.9):
    return Prediction(occ, act or ("walk_stand" if occ else "empty"), conf, "x")


# --- occupancy rules ------------------------------------------------------------

def feed(tr, seq, t0=0.0, dt=0.25):
    out = []
    for i, occ in enumerate(seq):
        out.append((t0 + i * dt, tr.feed(P(occ), t0 + i * dt)))
    return out


WARM = [False] * 16  # 4 s of vacant windows: the first state is published at 3.5 s


def test_first_state_needs_full_vote_and_hold():
    tr = OccupancyTracker()
    ups = feed(tr, WARM)
    published = [(t, u) for t, u in ups if u.state_changed]
    assert len(published) == 1 and not any(u.events for _, u in ups)
    t, _ = published[0]
    assert t == pytest.approx(3.5) and tr.occupancy == "vacant"
    assert tr.since == pytest.approx(0.5)  # when the full vote first said vacant


def test_startup_glitch_never_publishes_a_phantom_visit():
    tr = OccupancyTracker()
    ups = feed(tr, [True] * 3 + [False] * 20)
    assert not any(u.events for _, u in ups)
    assert [tr.occupancy] == ["vacant"] and sum(u.state_changed for _, u in ups) == 1


def test_majority_vote_ignores_single_window():
    tr = OccupancyTracker()
    feed(tr, WARM + [True] + [False] * 20)
    assert tr.occupancy == "vacant" and tr._disagree_since is None


def test_change_needs_3s_of_disagreement():
    tr = OccupancyTracker()
    # 2 s occupied (8 windows) is not enough; it flips back.
    ups = feed(tr, WARM + [True] * 8 + [False] * 8)
    assert tr.occupancy == "vacant" and not any(u.events for _, u in ups)
    tr = OccupancyTracker()
    ups = feed(tr, WARM + [True] * 16)
    flips = [(t, u) for t, u in ups if u.events]
    assert len(flips) == 1
    t, u = flips[0]
    assert u.events == [("occupancy_changed", {"from": "vacant", "to": "occupied"})]
    onset = 17 * 0.25  # the second True window makes the majority
    assert t == pytest.approx(onset + 3.0) and tr.since == pytest.approx(onset)


def test_visit_ended_has_start_end_duration():
    tr = OccupancyTracker()
    ups = feed(tr, WARM + [True] * 40 + [False] * 20)
    events = [e for _, u in ups for e in u.events]
    assert [e[0] for e in events] == ["occupancy_changed", "occupancy_changed", "visit_ended"]
    visit = events[2][1]
    assert visit["start"] == pytest.approx(4.25) and visit["end"] == pytest.approx(14.25)
    assert visit["duration_s"] == pytest.approx(10.0)
    messages.event("A", "visit_ended", visit, ts=20.0)  # passes the contract


def test_reset_votes_restarts_the_hold():
    tr = OccupancyTracker()
    ups = feed(tr, WARM + [True] * 10)  # 2 s into a change
    assert tr._disagree_since is not None
    tr.reset_votes()
    assert not tr.recent and tr._disagree_since is None and tr.occupancy == "vacant"
    ups = feed(tr, [True] * 10, t0=10.0)  # 3 windows to fill the vote, then 3 s again
    assert not any(u.events for _, u in ups)


def test_activity_change_publishes_state():
    tr = OccupancyTracker()
    for i in range(16):
        tr.feed(P(True, "walk_stand"), i * 0.25)
    assert tr.occupancy == "occupied"
    ups = [tr.feed(P(True, "sit_stand"), 4 + i * 0.25) for i in range(2)]
    assert tr.activity == "sit_stand" and any(u.state_changed for u in ups)


# --- health and robustness -------------------------------------------------------

def _frame(seq, t):
    return CsiFrame(node_id=1, seq=seq, timestamp_us=int(t * 1e6), rssi=-50, noise_floor=-95,
                    channel=6, flags=0, rate=11, iq=np.ones(128, dtype=np.int8), host_time=t)


def test_publisher_never_raises():
    Publisher(FakeClient(fail=True), "lab", "A").send("health", HealthTracker("A", "g").message(1.0))


# --- end to end: replay a recording ---------------------------------------------

SCHEDULE = [("empty", 12), ("walking", 15), ("empty", 12)]


@pytest.fixture(scope="module")
def replay_setup(tmp_path_factory):
    """A simulated recording, a baseline and a small occupancy RF trained on another
    simulated recording. The simulator is for development only, never for results."""
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    root = tmp_path_factory.mktemp("gw")
    raw = root / "replay.nwraw"
    with raw.open("wb") as f:
        for _ in Simulator(SCHEDULE, loop=False, seed=1).frames(raw_sink=f, realtime=False):
            pass

    train = list(Simulator([("empty", 20), ("walking", 20), ("still", 10)], loop=False, seed=2)
                 .frames(realtime=False))
    ts = np.array([fr.timestamp_us for fr in train])
    amp = amplitudes(np.stack([fr.iq for fr in train]), [fr.first_word_invalid for fr in train])
    t, amp = resample_uniform(ts, amp)
    base = Baseline.fit(amp[t < 20])
    base.save(root / "baseline.npz")
    w = sliding_windows(clean(amp, base), 200, 25)
    start = np.arange(len(w)) * 0.25
    y = np.where(start + 2 <= 20, 0, np.where(start >= 20, 1, -1))
    keep = y >= 0
    rf = RandomForestClassifier(n_estimators=25, random_state=0).fit(extract_features(w[keep]), y[keep])
    mdir = root / "rf-occupancy-20261209-01"
    mdir.mkdir()
    joblib.dump(rf, mdir / "model.joblib")
    (mdir / "meta.json").write_text(json.dumps({
        "format": "nw-model/1", "model_id": mdir.name, "kind": "rf", "target": "occupancy",
        "classes": ["vacant", "occupied"], "input": "features:stat_fft_v1", "window": 200,
        "hop": 25, "rate_hz": 100, "n_subcarriers": 52,
        "preprocess": {"hampel_half_window": 5, "smooth": 5, "baseline": True}, "room": "A"}))
    return raw, mdir, root / "baseline.npz"


def test_replay_publishes_expected_messages(replay_setup):
    raw, mdir, base = replay_setup
    client = FakeClient()
    model = LoadedModel.from_dir(mdir)
    gw = Gateway("A", "gw-test", model, load_baseline(base), Publisher(client, "lab", "A"),
                 HealthTracker("A", "gw-test"))
    run_file(gw, raw, fast=True)

    for kind in ("state", "event", "health"):
        for t, m, qos, retain in [s for s in client.sent if s[0].endswith(kind)]:
            assert t == f"nw/lab/A/{kind}" and (qos, retain) == messages.PUBLISH_OPTIONS[kind]
            messages.validate(kind, m)

    events = client.of("event")
    changes = [e["data"] for e in events if e["type"] == "occupancy_changed"]
    assert changes == [{"from": "vacant", "to": "occupied"}, {"from": "occupied", "to": "vacant"}]
    visit = next(e["data"] for e in events if e["type"] == "visit_ended")
    assert visit["duration_s"] == pytest.approx(15.0, abs=2.5)  # walked for 15 s

    states = client.of("state")
    assert states[0]["occupancy"] == "vacant" and states[-1]["occupancy"] == "vacant"
    gaps = np.diff([s["ts"] for s in states])
    assert gaps.max() <= 5.0 + 0.3  # heartbeat at least every 5 s
    health = client.of("health")
    assert len(health) >= 39 / 2.0 - 2 and all(h["receiver_online"] for h in health)
    assert gw.windows > 100 and "median" in gw.latency_summary()


def test_disconnect_keeps_health_and_resets_windows(replay_setup):
    raw, mdir, base = replay_setup
    client = FakeClient()
    gw = Gateway("A", "gw", LoadedModel.from_dir(mdir), load_baseline(base),
                 Publisher(client, "lab", "A"), HealthTracker("A", "gw"))
    frames = receiver_clock(FileSource(raw).frames(), 1000.0)
    for _ in range(300):
        fr, now = next(frames)
        gw.on_frame(fr, now)
    gw.on_disconnect()
    assert gw.windower._k == 0 and not gw.tracker.recent
    for k in range(1, 4):
        gw.tick(now + 2.0 * k)
    last = client.of("health")[-1]
    assert last["receiver_online"] is False and last["packet_rate"] == 0


def test_model_requires_baseline(replay_setup):
    _, mdir, _ = replay_setup
    with pytest.raises(ValueError, match="baseline"):
        Gateway("A", "gw", LoadedModel.from_dir(mdir), None, Publisher(FakeClient(), "lab", "A"),
                HealthTracker("A", "gw"))


def test_rejects_fall_model(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"format": "nw-model/1", "target": "fall"}))
    with pytest.raises(ValueError, match="occupancy or activity"):
        LoadedModel.from_dir(tmp_path)


def test_fast_replay_refused_without_dry_run(replay_setup):
    raw, mdir, base = replay_setup
    with pytest.raises(SystemExit):
        main(["--room", "A", "--file", str(raw), "--fast", "--model", str(mdir), "--baseline", str(base)])


def test_fast_dry_run_prints_contract_messages(replay_setup, capsys):
    raw, mdir, base = replay_setup
    assert main(["--room", "A", "--file", str(raw), "--fast", "--dry-run",
                 "--model", str(mdir), "--baseline", str(base)]) == 0
    lines = [ln.split(" ", 1) for ln in capsys.readouterr().out.splitlines()]
    kinds = [t.rsplit("/", 1)[1] for t, _ in lines]
    assert {"state", "event", "health"} <= set(kinds)
    for (t, payload), kind in zip(lines, kinds):
        messages.validate(kind, json.loads(payload))


def test_live_windows_equal_batch_cleaned_windows(replay_setup):
    """The gateway's windows are the training pipeline's windows (no train/serve skew)."""
    raw, mdir, base = replay_setup
    model = LoadedModel.from_dir(mdir)
    baseline = load_baseline(base)
    seen = []
    model.predict = lambda w: (seen.append(w.copy()), P(False))[1]
    gw = Gateway("A", "gw", model, baseline, Publisher(FakeClient(), "lab", "A"), HealthTracker("A", "gw"))
    run_file(gw, raw, fast=True)

    frames = list(FileSource(raw).frames())
    ts = np.array([f.timestamp_us for f in frames])
    amp = amplitudes(np.stack([f.iq for f in frames]), [f.first_word_invalid for f in frames])
    _, r = resample_uniform(ts, amp)
    batch = sliding_windows(clean(r, baseline), 200, 25)
    assert len(seen) >= len(batch) - 1
    assert np.allclose(np.stack(seen), batch[:len(seen)], atol=1e-5)


def test_router_model_follows_one_shape(replay_setup, tmp_path):
    import shutil

    raw, mdir, base = replay_setup
    rdir = tmp_path / "router-model"
    shutil.copytree(mdir, rdir)
    meta = json.loads((rdir / "meta.json").read_text())
    (rdir / "meta.json").write_text(json.dumps({**meta, "link_mode": "router"}))
    client = FakeClient()
    gw = Gateway("A", "gw", LoadedModel.from_dir(rdir), load_baseline(base),
                 Publisher(client, "lab", "A"), HealthTracker("A", "gw"))
    assert gw.follower is not None
    run_file(gw, raw, fast=True)
    # The simulator has one shape: after the 2 s warm-up every frame is used.
    assert gw.follower.ready and gw.windows > 100
    assert [e["type"] for e in client.of("event")][:1] == ["occupancy_changed"]
    gw.on_disconnect()
    assert not gw.follower.ready


def test_model_checks_rate(replay_setup, tmp_path):
    import shutil

    _, mdir, _ = replay_setup
    bad = tmp_path / "bad"
    shutil.copytree(mdir, bad)
    meta = json.loads((bad / "meta.json").read_text())
    (bad / "meta.json").write_text(json.dumps({**meta, "rate_hz": 50}))
    with pytest.raises(ValueError, match="100 Hz"):
        LoadedModel.from_dir(bad)
