"""Smoothing, the occupancy hold rule and visits (M5 FE-2, M6 FE-2, FE-3).

Pure logic with the time passed in, so it is tested without hardware or clocks.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from neurawave.gateway.model import Prediction

VOTE_WINDOWS = 3   # M5 FE-2: majority over the last 3 window results
HOLD_S = 3.0       # M6 FE-2: published occupancy changes after 3 s of disagreement


@dataclass
class Update:
    state_changed: bool = False
    events: list[tuple[str, dict]] = field(default_factory=list)  # (type, data)


class OccupancyTracker:
    """Turns per-window predictions into the published room state.

    ``occupancy`` is ``None`` (nothing is published; the dashboard shows Not
    ready) until the vote is full and its result has held for ``hold_s``, the
    same rule as any later change, so a start-up glitch can never publish a
    state that flips straight back and leaves a phantom visit. Times of changes
    (``since``, visit ``start``/``end``) are when the smoothed result first
    disagreed, not when the 3 s hold ran out, so visit durations are not
    stretched by the hold.
    """

    def __init__(self, vote: int = VOTE_WINDOWS, hold_s: float = HOLD_S) -> None:
        self.hold_s = hold_s
        self.recent: deque[Prediction] = deque(maxlen=vote)
        self.occupancy: str | None = None
        self.activity: str | None = None
        self.confidence = 0.0
        self.since = 0.0
        self._disagree_since: float | None = None
        self._first: tuple[str, float] | None = None  # (candidate occupancy, since)

    def reset_votes(self) -> None:
        """Forget recent windows (after a receiver reconnect), keep the published state.

        Votes from before a gap must not combine with windows after it; any
        pending change starts its 3 s hold again."""
        self.recent.clear()
        self._disagree_since = None
        self._first = None

    def smoothed(self) -> tuple[str, str, float]:
        occ_votes = sum(p.occupied for p in self.recent)
        occupied = occ_votes * 2 > len(self.recent)
        agreeing = [p for p in self.recent if p.occupied == occupied]
        counts = Counter(p.activity for p in agreeing)
        best = max(counts.values())
        activity = next(p.activity for p in reversed(agreeing) if counts[p.activity] == best)
        confidence = sum(p.confidence for p in agreeing) / len(agreeing)
        return ("occupied" if occupied else "vacant"), activity, confidence

    def feed(self, pred: Prediction, t: float) -> Update:
        self.recent.append(pred)
        occ, act, conf = self.smoothed()
        up = Update()
        if self.occupancy is None:
            if len(self.recent) < self.recent.maxlen:
                return up
            if self._first is None or self._first[0] != occ:
                self._first = (occ, t)
            if t - self._first[1] >= self.hold_s:
                self.occupancy, self.activity, self.confidence = occ, act, conf
                self.since, self._first = self._first[1], None
                up.state_changed = True
            return up
        if occ != self.occupancy:
            if self._disagree_since is None:
                self._disagree_since = t
            if t - self._disagree_since >= self.hold_s:
                start = self._disagree_since
                up.events.append(("occupancy_changed", {"from": self.occupancy, "to": occ}))
                if self.occupancy == "occupied":
                    up.events.append(("visit_ended", {"start": round(self.since, 3), "end": round(start, 3),
                                                      "duration_s": round(start - self.since, 3)}))
                self.occupancy, self.activity, self.since = occ, act, start
                self._disagree_since = None
                up.state_changed = True
        else:
            self._disagree_since = None
            # Activity follows the smoothed result only while it agrees with the
            # published occupancy, so state never says "vacant" + "walk_stand".
            if act != self.activity:
                self.activity = act
                up.state_changed = True
        if self.occupancy == occ:
            self.confidence = conf
        return up
