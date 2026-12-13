"""Fall confirmation by stillness (M7 FE-1, FE-2), evaluated offline on the public data.

    uv run nw-fall-confirm          # writes reports/results/<run_id>/

Rule (SRS M7): a fall result with confidence >= 0.70 and a majority over 3
windows starts a check; the fall is *confirmed* (``fall_detected``) if the
following 1 s is still, otherwise it is only a ``possible_fall``.

``FallConfirmer`` implements the rule on a live window stream for the gateway.
The offline evaluation has to adapt it, because the public dataset holds
separate 2 s clips recorded at least 4 s apart, not a continuous stream:

- the majority over 3 windows cannot be tested (one window per clip);
- "the following 1 s" is the last 1 s of the same clip (frames 100-199).

Stillness is the mean over subcarriers of the amplitude's standard deviation
over that second. (``features.motion_index`` divides by the mean level, which
is near 0 in this pre-normalised data, so it is unusable here; on our cleaned
data, whose level is about 1, the two agree up to a factor of 100.) The
threshold is chosen from the *training* folds only: the stillness below which
``KEEP_TRUE_FALLS`` of the training falls lie, so the test group never
influences it.
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

CONFIDENCE = 0.70
VOTE_WINDOWS = 3
STILL_S = 1.0
KEEP_TRUE_FALLS = 0.90  # threshold keeps this share of training falls


def stillness(windows: np.ndarray, frames: int = 100) -> np.ndarray:
    """(n, T, S) -> (n,): mean per-subcarrier std over the last ``frames`` rows."""
    w = np.asarray(windows, dtype=np.float64)[:, -frames:, :]
    return w.std(axis=1).mean(axis=1)


def choose_threshold(still: np.ndarray, is_fall: np.ndarray, keep: float = KEEP_TRUE_FALLS) -> float:
    """Stillness threshold that keeps ``keep`` of the given (training) falls."""
    return float(np.quantile(still[is_fall], keep))


@dataclass
class FallDecision:
    type: str          # "fall_detected" or "possible_fall" (messages.EVENT_TYPES)
    confidence: float
    started: float     # when the check started


class FallConfirmer:
    """Streaming rule for the gateway: feed every window's fall probability.

    ``feed(p_fall, window, t)`` returns a ``FallDecision`` once a started check
    has 1 s of signal after it, else ``None``. ``window`` is the cleaned
    ``(200, 52)`` window ending at time ``t``; its last ``rate_hz * 1 s`` rows
    are the second after a check that started 1 s earlier.
    """

    def __init__(self, threshold: float, rate_hz: float = 100.0, confidence: float = CONFIDENCE,
                 vote: int = VOTE_WINDOWS, still_s: float = STILL_S) -> None:
        self.threshold, self.confidence, self.still_s = threshold, confidence, still_s
        self.frames = int(round(rate_hz * still_s))
        self.recent: deque[float] = deque(maxlen=vote)
        self.pending: tuple[float, float] | None = None  # (start time, confidence)

    def feed(self, p_fall: float, window: np.ndarray, t: float) -> FallDecision | None:
        self.recent.append(p_fall)
        if self.pending is not None:
            start, conf = self.pending
            if t - start >= self.still_s:
                self.pending, self.recent = None, deque(maxlen=self.recent.maxlen)
                still = float(stillness(np.asarray(window)[None], self.frames)[0])
                kind = "fall_detected" if still < self.threshold else "possible_fall"
                return FallDecision(kind, conf, start)
            return None
        high = [p for p in self.recent if p >= self.confidence]
        if len(self.recent) == self.recent.maxlen and len(high) * 2 > len(self.recent):
            self.pending = (t, float(np.mean(high)))
        return None


def _rates(alarm: np.ndarray, y: np.ndarray, fall_like: np.ndarray) -> dict:
    return {"fall_sensitivity": float(alarm[y == 1].mean()),
            "false_alarm_rate_fall_like": float(alarm[fall_like].mean()),
            "false_alarm_rate_all_non_falls": float(alarm[y == 0].mean()),
            "alarms": int(alarm.sum())}


def evaluate_public(root: str = "data/external/lixb123/extracted") -> dict:
    """Out-of-fold RF fall probabilities, then alarm rules compared on the same
    windows: fall probability >= 0.50 and >= 0.70 (the M7 rule), each alone and
    confirmed by stillness, so the effect of the stillness check is visible."""
    from neurawave.features import cached_features, feature_names
    from neurawave.ml.evaluate import leave_one_group_out_predict
    from neurawave.ml.public_data import FALL_LIKE_ACTIONS, load_lixb123
    from neurawave.ml.train_baselines import make_model

    d = load_lixb123(root)
    keep = [i for i, n in enumerate(feature_names()) if n != "motion_index"]
    X = cached_features("lixb123", d.X)[:, keep]
    still = stillness(d.X)
    fall_like = np.isin(d.action, FALL_LIKE_ACTIONS)
    out = {}
    for split, groups in {"leave_one_room_out": d.room,
                          "leave_one_participant_out": d.participant}.items():
        probs, folds = leave_one_group_out_predict(lambda: make_model("rf"), X, d.y, groups, proba=True)
        p = probs[:, 1]
        thr = np.zeros(len(d.y))
        for g in np.unique(groups):
            test = groups == g
            t = choose_threshold(still[~test], d.y[~test] == 1)
            thr[test] = t
            next(f for f in folds if f["held_out"] == str(g))["still_threshold"] = t
        rules = {
            "p_0.50": p >= 0.5,
            "p_0.50_and_still": (p >= 0.5) & (still < thr),
            "confidence_0.70": p >= CONFIDENCE,
            "confidence_0.70_and_still": (p >= CONFIDENCE) & (still < thr),
        }
        out[split] = {"rules": {k: _rates(v, d.y, fall_like) for k, v in rules.items()},
                      "possible_fall_only": int(((p >= CONFIDENCE) & (still >= thr)).sum()),
                      "folds": folds}
    by_action = {a: float(np.median(still[d.action == a])) for a in np.unique(d.action)}
    return {"splits": out, "median_stillness_by_action": by_action, "n_windows": len(d),
            "n_falls": int(d.y.sum()), "fall_like_actions": list(FALL_LIKE_ACTIONS)}


def _plot(path: Path, still: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted(still, key=still.get)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    colors = ["#c0392b" if n.startswith("fall") else "#7f8c8d" for n in names]
    ax.barh(names, [still[n] for n in names], color=colors)
    ax.set_xlabel("median stillness, last 1 s of the clip (lower = stiller)")
    ax.set_title("Falls (red) vs other actions, public dataset", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    from neurawave.ml.evaluate import PUBLIC_CITATION, git_commit, make_run_id

    ap = argparse.ArgumentParser(description="Evaluate fall confirmation on the public dataset")
    ap.add_argument("--out", default="reports/results")
    a = ap.parse_args(argv)
    when = datetime.now()
    res = evaluate_public()
    run_id = make_run_id("fall_confirm", "lixb123", when)
    run = Path(a.out) / run_id
    run.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "model": "rf (stat_fft_v1 without motion_index)", "dataset": "lixb123",
            "citation": PUBLIC_CITATION, "rule": {"confidence": CONFIDENCE, "vote_windows": VOTE_WINDOWS,
            "still_s": STILL_S, "threshold": f"per fold, keeps {KEEP_TRUE_FALLS:.0%} of training falls"},
            "adaptations": ["majority over 3 windows not testable: one window per clip",
                            "following 1 s = last 1 s of the same clip"],
            "seed": 0, "git_commit": git_commit(),
            "created_at": when.astimezone().isoformat(timespec="seconds"), **res}
    (run / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
    _plot(run / "stillness.png", res["median_stillness_by_action"])

    def pct(v):
        return f"{100 * v:.1f}%"
    lines = [f"# {run_id}", "", "| Split | Rule | Fall sensitivity | False alarms (fall-like) | "
             "False alarms (all non-falls) |", "|---|---|---|---|---|"]
    for split, r in res["splits"].items():
        for rule, m in r["rules"].items():
            lines.append(f"| {split} | {rule} | {pct(m['fall_sensitivity'])} | "
                         f"{pct(m['false_alarm_rate_fall_like'])} | {pct(m['false_alarm_rate_all_non_falls'])} |")
    lines += ["", "Adaptations: " + "; ".join(meta["adaptations"]) + ".",
              f"Public dataset result, not ours. Source: {PUBLIC_CITATION}.", ""]
    (run / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
