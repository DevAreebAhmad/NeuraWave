"""Training windows from our recorded sessions (interfaces 3.4; M4).

    ds = build_dataset("data/sessions", room="A", target="occupancy")

Per session, exactly as interfaces 3.4 says and as ``nw-gateway`` does live:

1. the day's baseline session -> ``session_baseline()`` (``Baseline.fit`` on its
   raw amplitude; the gateway uses the same function);
2. ``read_amplitude(session, reference=baseline.reference)``, so in router mode
   the session follows the baseline's channel shape, as ``ShapeFollower`` does
   live;
3. ``windows.CleanWindower``: 100 Hz grid, ``preprocess.clean(amp, baseline)``,
   200/25 windows. The gateway runs the same class frame by frame, so live
   windows equal training windows;
4. a window takes a segment's label if at least 80% of its 2 s lies inside that
   one segment, otherwise it is dropped;
5. every window keeps ``session_id``, ``subject``, ``room`` and its fine label,
   so splits group by session or subject, never by window.

Reads recordings only through ``neurawave.sessions`` (Areeb, interfaces 3.3).
Router-mode sessions are development data: anything that writes a report must
refuse them unless the user passes ``--allow-router`` and the report says so.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neurawave.labels import CLASSES, is_occupied, to_class
from neurawave.preprocess import Baseline
from neurawave.windows import HOP, WINDOW, CleanWindower

RATE_HZ = 100.0
LABEL_COVERAGE = 0.80
TARGETS = {"occupancy": ("vacant", "occupied"), "activity": CLASSES}
# enter/leave segments include time outside the room (occupancy_v1 protocol), so
# they are neither vacant nor occupied for training (Areeb, Dec 13).
OCCUPANCY_DROP = ("enter", "leave")
PREPROCESS = {"hampel_half_window": 5, "smooth": 5, "baseline": True}  # for meta.json


@dataclass(frozen=True)
class WindowDataset:
    X: np.ndarray            # (n, 200, 52) float32 cleaned windows
    y: np.ndarray            # (n,) int64 index into classes
    classes: tuple[str, ...]
    session_id: np.ndarray   # (n,) str
    subject: np.ndarray      # (n,) str; "none" for sessions with nobody present
    room: np.ndarray         # (n,) str
    fine_label: np.ndarray   # (n,) str, the recording label
    link_mode: str

    def __len__(self) -> int:
        return len(self.y)

    @property
    def sessions(self) -> list[str]:
        return sorted(set(self.session_id.tolist()))


def session_baseline(session) -> Baseline:
    """Baseline from an empty-room baseline session: median raw amplitude per
    subcarrier. Shared by training and ``nw-gateway --baseline``."""
    from neurawave.sessions import read_amplitude

    if not session.is_baseline:
        raise ValueError(f"{session.session_id} is not a baseline session")
    _, amp = read_amplitude(session)
    return Baseline.fit(amp)


def label_windows(starts: np.ndarray, segments, span_s: float = WINDOW / RATE_HZ,
                  coverage: float = LABEL_COVERAGE) -> list[str | None]:
    """Label of each window by the 80% rule, or ``None`` if no segment covers it.

    ``starts`` are window start times in seconds since the first frame of the
    recording, the same clock as ``segments`` (``CleanWindower`` returns them;
    in router mode the kept frames may not start at 0, so the offset matters).
    """
    need = coverage * span_s
    out: list[str | None] = []
    for start in np.asarray(starts, dtype=np.float64):
        end = start + span_s
        label = None
        for seg in segments:
            if min(end, seg.end_s) - max(start, seg.start_s) >= need - 1e-9:
                label = seg.label
                break
        out.append(label)
    return out


def session_windows(session, baseline: Baseline, keep=None) -> tuple[np.ndarray, list[str | None]]:
    """Cleaned ``(n, 200, 52)`` windows of one session and their labels.

    ``keep(label) -> bool`` keeps only some windows (all by default), so a long
    recording does not hold every unlabelled window in memory."""
    from neurawave.sessions import read_amplitude

    t, amp = read_amplitude(session, reference=baseline.reference)
    windower = CleanWindower(baseline, **{k: PREPROCESS[k] for k in ("hampel_half_window", "smooth")})
    wins, labels = [], []
    for ti, row in zip(t, amp):
        for w, start in windower.push(ti, row):
            lab = label_windows([start], session.segments)[0]
            if keep is None or keep(lab):
                wins.append(w)
                labels.append(lab)
    X = np.stack(wins) if wins else np.empty((0, WINDOW, amp.shape[1]), np.float32)
    return X, labels


def build_dataset(root: str | Path = "data/sessions", *, room: str, target: str = "occupancy",
                  link_mode: str = "pair", drop_labels=None,
                  not_vacant=()) -> WindowDataset:
    """All labelled windows of ``room``'s non-baseline sessions in ``link_mode``.

    ``target="occupancy"``: classes vacant/occupied via ``labels.is_occupied``;
    ``enter``/``leave`` windows are dropped (``OCCUPANCY_DROP``), since those
    segments include time outside the room. ``drop_labels`` overrides the
    labels to drop for either target. ``not_vacant``: session ids whose
    ``empty`` segments were not really empty (e.g. someone else asleep in the
    room); their ``empty`` windows are dropped, never used as negatives.
    ``target="activity"``: ``labels.CLASSES`` via ``labels.to_class``; windows whose
    label is not mapped yet (``sit_still``, open decision D1) are dropped.
    """
    from neurawave.sessions import iter_sessions, load_session

    if target not in TARGETS:
        raise ValueError(f"target must be one of {tuple(TARGETS)}")
    if link_mode not in ("pair", "router"):
        raise ValueError("link_mode must be 'pair' or 'router'")
    classes = TARGETS[target]
    if drop_labels is None:
        drop_labels = OCCUPANCY_DROP if target == "occupancy" else ()
    drop = set(drop_labels)
    root = Path(root)
    baselines: dict[str, Baseline] = {}
    parts: dict[str, list] = {k: [] for k in ("X", "y", "sid", "subj", "room", "fine")}

    for s in iter_sessions(root):
        if s.room != room or s.is_baseline or s.link_mode != link_mode:
            continue
        if not s.baseline_session:
            raise ValueError(f"{s.session_id}: no baseline_session in session.json")
        if s.baseline_session not in baselines:
            baselines[s.baseline_session] = session_baseline(load_session(root / s.baseline_session))
        skip = drop | ({"empty"} if s.session_id in set(not_vacant) else set())
        windows, labels = session_windows(s, baselines[s.baseline_session],
                                          keep=lambda lab, skip=skip: lab is not None and lab not in skip)
        for w, lab in zip(windows, labels):
            if target == "occupancy":
                k = int(is_occupied(lab))
            else:
                cls = to_class(lab)
                if cls is None:
                    continue
                k = classes.index(cls)
            parts["X"].append(w)
            parts["y"].append(k)
            parts["sid"].append(s.session_id)
            parts["subj"].append(s.subject or "none")
            parts["room"].append(s.room)
            parts["fine"].append(lab)

    if not parts["X"]:
        raise ValueError(f"no labelled {link_mode}-mode windows for room {room!r} in {root}")
    return WindowDataset(
        X=np.stack(parts["X"]), y=np.asarray(parts["y"], dtype=np.int64), classes=tuple(classes),
        session_id=np.asarray(parts["sid"], dtype=str), subject=np.asarray(parts["subj"], dtype=str),
        room=np.asarray(parts["room"], dtype=str), fine_label=np.asarray(parts["fine"], dtype=str),
        link_mode=link_mode)
