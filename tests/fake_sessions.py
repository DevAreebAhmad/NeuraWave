"""Stand-in for ``neurawave.sessions`` (Areeb, task A2), written from
interfaces 3.3 and docs/tasks/areeb.md, used by the dataset tests only while the
real module is not merged. Delete it once ``neurawave.sessions`` exists: the
tests then use the real module automatically.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neurawave.preprocess import unwrap_timestamps
from neurawave.sources import FileSource, Simulator
from neurawave.subcarriers import LLTF_IQ_LEN, amplitudes


@dataclass(frozen=True)
class Segment:
    label: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class Session:
    path: Path
    session_id: str
    room: str
    subject: str | None
    date: str
    link_mode: str
    is_baseline: bool
    baseline_session: str | None
    segments: list


def load_session(path) -> Session:
    path = Path(path)
    m = json.loads((path / "session.json").read_text())
    assert m["format"] == "nw-session/1"
    return Session(path, m["session_id"], m["room"], m["subject"], m["date"], m["link_mode"],
                   m["is_baseline"], m["baseline_session"],
                   [Segment(s["label"], s["start_s"], s["end_s"]) for s in m["segments"]])


def iter_sessions(root):
    for p in sorted(Path(root).iterdir()):
        if (p / "session.json").exists():
            yield load_session(p)


def read_amplitude(session):
    frames = [f for f in FileSource(session.path / "raw.nwraw").frames() if len(f.iq) >= LLTF_IQ_LEN]
    ts = unwrap_timestamps(np.array([f.timestamp_us for f in frames]))
    amp = amplitudes(np.stack([f.iq for f in frames]), [f.first_word_invalid for f in frames])
    return (ts - ts[0]) / 1e6, amp


def write_synthetic_session(path, segments, link_mode="router", seed=0):
    """segments: (label, start_s, end_s); 'empty' -> Simulator 'empty', else 'walking'."""
    path = Path(path)
    path.mkdir(parents=True)
    sid = path.name
    parts = sid.split("-")
    room, date = parts[0], parts[1]
    is_baseline = parts[2] == "baseline"
    subject = None if is_baseline or parts[2] == "S00" else f"S-{parts[2][1:]}"
    schedule, t = [], 0.0
    for label, start, end in segments:
        if start > t:
            schedule.append(("empty", start - t))
        schedule.append(("empty" if label == "empty" else "walking", end - start))
        t = end
    with (path / "raw.nwraw").open("wb") as f:
        for _ in Simulator(schedule, loop=False, seed=seed).frames(raw_sink=f, realtime=False):
            pass
    (path / "session.json").write_text(json.dumps({
        "format": "nw-session/1", "session_id": sid, "room": room, "subject": subject,
        "date": f"{date[:4]}-{date[4:6]}-{date[6:]}", "link_mode": link_mode,
        "is_baseline": is_baseline, "baseline_session": None if is_baseline else f"{room}-{date}-baseline",
        "segments": [{"label": lab, "start_s": s, "end_s": e} for lab, s, e in segments]}))
    return load_session(path)
