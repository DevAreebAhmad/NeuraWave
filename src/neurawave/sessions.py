"""Recording sessions: read and validate what nw-record writes (interfaces.md 3).

    s = load_session("data/sessions/A-20261215-S01-03")   # validated Session
    t, amp = read_amplitude(s)                              # (n,), (n, 52)
    for s in iter_sessions("data/sessions"): ...

A session is a folder holding raw.nwraw (the serial stream exactly as
received) and session.json (the manifest). Segment times are seconds since
the first CSI frame, on the receiver's clock.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

from .labels import RECORDING_LABELS
from .preprocess import ShapeSplitter, unwrap_timestamps
from .sources import FileSource, Simulator
from .subcarriers import LLTF_IQ_LEN, amplitudes

FORMAT = "nw-session/1"
LINK_MODES = ("pair", "router")

_SESSION_ID = re.compile(r"^(?P<room>[A-Z])-(?P<date>\d{8})-(?:baseline|(?P<subj>S\d\d)-(?P<nn>\d\d))$")
_SUBJECT = re.compile(r"^S-\d\d$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_REQUIRED = ("format", "session_id", "room", "subject", "date", "link_mode",
             "is_baseline", "baseline_session", "segments")

# Router mode: a session counts as two-shape only if the shapes are this far
# apart relative to their spread. Measured: real router capture 114, simulator
# and single-shape data at most 2.4.
_SHAPE_SEPARATION = 10.0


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
    segments: list[Segment]
    protocol: str | None = None
    started_at: str | None = None
    duration_s: float | None = None
    frames: int | None = None
    lost: int | None = None
    receiver: dict = field(default_factory=dict)
    placement: dict = field(default_factory=dict)
    notes: str = ""

    @property
    def raw_path(self) -> Path:
        return self.path / "raw.nwraw"


class SessionError(ValueError):
    """session.json is missing, malformed or breaks interfaces.md 3.2."""


def load_session(path: str | Path) -> Session:
    """Read session.json from a session folder and check it against interfaces.md 3.2."""
    path = Path(path)
    manifest = path / "session.json"
    try:
        m = json.loads(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SessionError(f"{path}: no session.json") from None
    except json.JSONDecodeError as exc:
        raise SessionError(f"{manifest}: not valid JSON ({exc})") from None

    def fail(msg: str):
        raise SessionError(f"{manifest}: {msg}")

    if not isinstance(m, dict):
        fail("expected a JSON object")
    missing = [k for k in _REQUIRED if k not in m]
    if missing:
        fail(f"missing fields {missing}")
    if m["format"] != FORMAT:
        fail(f"format is {m['format']!r}, expected {FORMAT!r}")

    sid = m["session_id"]
    match = _SESSION_ID.match(sid) if isinstance(sid, str) else None
    if match is None:
        fail(f"session_id {sid!r} is not <room>-<YYYYMMDD>-<Snn>-<NN> or <room>-<YYYYMMDD>-baseline")
    if path.name != sid:
        fail(f"folder name {path.name!r} differs from session_id {sid!r}")
    if m["room"] != match["room"]:
        fail(f"room {m['room']!r} differs from session_id {sid!r}")
    if not (isinstance(m["date"], str) and _DATE.match(m["date"])) or m["date"].replace("-", "") != match["date"]:
        fail(f"date {m['date']!r} must be YYYY-MM-DD and match session_id {sid!r}")
    if m["link_mode"] not in LINK_MODES:
        fail(f"link_mode {m['link_mode']!r} must be one of {LINK_MODES}")

    is_baseline = m["is_baseline"]
    if not isinstance(is_baseline, bool) or is_baseline != (match["subj"] is None):
        fail(f"is_baseline must be {match['subj'] is None} for session_id {sid!r}")
    subject = m["subject"]
    if is_baseline or match["subj"] == "S00":
        if subject is not None:
            fail(f"subject must be null when nobody is present, got {subject!r}")
    elif not (isinstance(subject, str) and _SUBJECT.match(subject)) or subject.replace("-", "") != match["subj"]:
        fail(f"subject {subject!r} must be an anonymous code S-nn matching session_id {sid!r}")
    baseline = m["baseline_session"]
    if is_baseline:
        if baseline is not None:
            fail("a baseline session has baseline_session null")
    elif baseline != f"{match['room']}-{match['date']}-baseline":
        fail(f"baseline_session must be {match['room']}-{match['date']}-baseline, got {baseline!r}")

    segments = _parse_segments(m["segments"], fail)
    return Session(
        path=path, session_id=sid, room=m["room"], subject=subject, date=m["date"],
        link_mode=m["link_mode"], is_baseline=is_baseline, baseline_session=baseline,
        segments=segments, protocol=m.get("protocol"), started_at=m.get("started_at"),
        duration_s=m.get("duration_s"), frames=m.get("frames"), lost=m.get("lost"),
        receiver=m.get("receiver") or {}, placement=m.get("placement") or {},
        notes=m.get("notes") or "",
    )


def _parse_segments(raw, fail) -> list[Segment]:
    if not isinstance(raw, list):
        fail("segments must be a list")
    out: list[Segment] = []
    for i, s in enumerate(raw):
        if not isinstance(s, dict) or set(s) != {"label", "start_s", "end_s"}:
            fail(f"segment {i} must have exactly label, start_s, end_s")
        label, start, end = s["label"], s["start_s"], s["end_s"]
        if label not in RECORDING_LABELS:
            fail(f"segment {i}: unknown recording label {label!r}")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (start, end)):
            fail(f"segment {i}: start_s and end_s must be numbers")
        if not 0 <= start < end:
            fail(f"segment {i}: needs 0 <= start_s < end_s, got {start}..{end}")
        if out and start < out[-1].end_s:
            fail(f"segment {i} starts at {start} s, before segment {i - 1} ends ({out[-1].end_s} s)")
        out.append(Segment(label, float(start), float(end)))
    return out


def iter_sessions(root: str | Path) -> Iterator[Session]:
    """Every session folder directly under root, in name order. Invalid ones raise."""
    for p in sorted(Path(root).iterdir()):
        if (p / "session.json").is_file():
            yield load_session(p)


def read_amplitude(session: Session, reference: np.ndarray | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Decode raw.nwraw into (t, amp).

    t:   (n,) float64, seconds since the first CSI frame (receiver clock, unwrapped)
    amp: (n, 52) float32 raw amplitude, before cleaning, with the first-word fix

    Router mode: when the router's replies come in two distinct channel shapes
    (see preprocess.ShapeSplitter), only frames of one shape are returned, so t
    has gaps and may not start at 0; resample before windowing as usual. The
    kept shape is the one closest to `reference` (pass the day's
    Baseline.reference, so session and baseline follow the same shape), or the
    most common one without it. The live gateway makes the same choice with
    ShapeFollower. Pair-mode sessions are returned unchanged.
    """
    frames = [f for f in FileSource(session.raw_path).frames() if len(f.iq) >= LLTF_IQ_LEN]
    if not frames:
        raise SessionError(f"{session.raw_path}: no CSI frames")
    ts = unwrap_timestamps(np.array([f.timestamp_us for f in frames]))
    t = (ts - ts[0]) / 1e6
    amp = amplitudes(np.stack([f.iq for f in frames]), np.array([f.first_word_invalid for f in frames]))
    if session.link_mode == "router":
        keep = _main_shape(amp, reference)
        t, amp = t[keep], amp[keep]
    return t, amp


def _fit_shapes(amp: np.ndarray, reference: np.ndarray | None
                ) -> tuple[ShapeSplitter, np.ndarray, int | None]:
    """Fit the two shapes; return (splitter, labels, shape to keep or None if only one shape)."""
    splitter = ShapeSplitter()
    labels = splitter.fit(amp)
    x = splitter._normalise(amp)
    within = np.mean([((x[labels == k] - splitter.centroids[k]) ** 2).sum(1).mean()
                      for k in range(splitter.n_shapes) if np.any(labels == k)])
    between = ((splitter.centroids[0] - splitter.centroids[1]) ** 2).sum()
    if between < _SHAPE_SEPARATION * within:
        return splitter, labels, None
    if reference is None:
        return splitter, labels, 0
    ref = splitter._normalise(np.asarray(reference, dtype=np.float32))
    return splitter, labels, int(((splitter.centroids - ref) ** 2).sum(1).argmin())


def _main_shape(amp: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of the shape to keep, or all True if there is one shape."""
    if len(amp) < 2:
        return np.ones(len(amp), dtype=bool)
    _, labels, keep = _fit_shapes(amp, reference)
    return np.ones(len(amp), dtype=bool) if keep is None else labels == keep


class ShapeFollower:
    """Live counterpart of read_amplitude's router-mode shape choice.

        follower = ShapeFollower(baseline.reference)
        for frame in source.frames():
            amp = amplitudes(frame.iq, ...)[0]
            if follower.accept(amp): windower.push(...)

    The first `warmup` packets (2 s at 100 Hz) are buffered to learn the
    shapes and are not accepted. After that, with one shape every packet is
    accepted; with two, only packets of the shape closest to `reference` (the
    same rule as read_amplitude), tracking slow drift. Use it in router mode
    only; call reset() when the receiver reconnects.
    """

    def __init__(self, reference: np.ndarray | None = None, warmup: int = 200) -> None:
        self.reference = reference
        self.warmup = warmup
        self.reset()

    def reset(self) -> None:
        self._pending: list[np.ndarray] = []
        self._splitter: ShapeSplitter | None = None
        self.keep: int | None = None
        self.ready = False

    def accept(self, amp_row: np.ndarray) -> bool:
        if not self.ready:
            self._pending.append(np.asarray(amp_row, dtype=np.float32))
            if len(self._pending) >= self.warmup:
                splitter, _, self.keep = _fit_shapes(np.stack(self._pending), self.reference)
                self._splitter = splitter if self.keep is not None else None
                self._pending.clear()
                self.ready = True
            return False
        if self._splitter is None:
            return True
        return self._splitter.label(amp_row) == self.keep


def write_synthetic_session(path: str | Path, segments: list[tuple[str, float, float]],
                            link_mode: str = "router", seed: int = 0) -> Session:
    """Make a small valid session from the Simulator, for tests only.

    segments: (label, start_s, end_s). "empty" segments are simulated as an
    empty room and every other label as walking; gaps between segments are
    empty. The folder name is the session_id (e.g. A-20261215-S01-03 or
    A-20261215-baseline). Simulated data must never be used for results.
    """
    path = Path(path)
    match = _SESSION_ID.match(path.name)
    if match is None:
        raise ValueError(f"folder name {path.name!r} is not a valid session_id")
    path.mkdir(parents=True)
    room, date, subj = match["room"], match["date"], match["subj"]
    is_baseline = subj is None

    schedule, t = [], 0.0
    for label, start, end in segments:
        if start > t:
            schedule.append(("empty", start - t))
        schedule.append(("empty" if label == "empty" else "walking", end - start))
        t = end
    with (path / "raw.nwraw").open("wb") as f:
        n = sum(1 for _ in Simulator(schedule, loop=False, seed=seed).frames(raw_sink=f, realtime=False))
    (path / "session.json").write_text(json.dumps({
        "format": FORMAT,
        "session_id": path.name,
        "room": room,
        "subject": None if is_baseline or subj == "S00" else f"S-{subj[1:]}",
        "date": f"{date[:4]}-{date[4:6]}-{date[6:]}",
        "link_mode": link_mode,
        "is_baseline": is_baseline,
        "baseline_session": None if is_baseline else f"{room}-{date}-baseline",
        "receiver": {"node_id": 1, "chip": "simulator", "channel": 6, "firmware": "simulator"},
        "protocol": "synthetic",
        "duration_s": t,
        "frames": n,
        "lost": 0,
        "segments": [{"label": lab, "start_s": s, "end_s": e} for lab, s, e in segments],
        "notes": "synthetic: Simulator output, for tests only",
    }, indent=2), encoding="utf-8")
    return load_session(path)
