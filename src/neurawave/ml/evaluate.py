"""Metrics, grouped splits and run reports (M4 FE-4).

Splits are always grouped (by room, participant, session or subject), never by
window: neighbouring windows overlap by 175 of 200 frames, so a random window
split puts near-copies of test windows in training and inflates accuracy.

Every run writes ``reports/results/<run_id>/`` with ``metrics.json``,
``confusion.png`` and ``summary.md``. Those files are the evidence behind any
number in a report or slide (AGENTS.md section 6, honesty rules).
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

# Values written into metrics.json and summary.md for the public dataset.
PUBLIC_CITATION = ("X. Li et al., Electronics 15(22), 5415, 2026, "
                   "doi:10.3390/electronics15225415 (CC BY 4.0)")


def evaluate(y_true: Sequence, y_pred: Sequence, classes: Sequence[str], *,
             fall_class: str | None = None, fine_label: Sequence[str] | None = None,
             fall_like: Sequence[str] = ()) -> dict:
    """Accuracy, macro F1, per-class precision/recall, confusion matrix.

    ``y_true`` and ``y_pred`` hold class indices into ``classes``. For fall
    tasks pass ``fall_class``: adds ``fall_sensitivity`` (recall of that class)
    and, with ``fine_label`` and ``fall_like``, ``false_alarm_rate``: the share
    of fall-like windows (bending, sitting down, ...) predicted as a fall.
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out: dict = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i])} for i, c in enumerate(classes)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if fall_class is not None:
        k = list(classes).index(fall_class)
        out["fall_sensitivity"] = out["per_class"][fall_class]["recall"]
        if fine_label is not None and fall_like:
            mask = np.isin(np.asarray(fine_label), list(fall_like))
            out["fall_like_n"] = int(mask.sum())
            out["false_alarm_rate"] = float(np.mean(y_pred[mask] == k)) if mask.any() else None
    return out


def leave_one_group_out_predict(make_model: Callable[[], object], X: np.ndarray, y: np.ndarray,
                                groups: Sequence[str], fit_groups: Sequence[str] | None = None,
                                proba: bool = False, train_only: Sequence[str] = (),
                                ) -> tuple[np.ndarray, list[dict]]:
    """Out-of-fold predictions: each group is predicted by a model that never saw it.

    ``make_model()`` must return a fresh, unfitted estimator. No tuning happens
    inside: hyperparameters are fixed before the run, so the held-out group is a
    true test set. With ``fit_groups``, the training rows' groups are passed as
    ``model.fit(X, y, groups=...)`` so a model can carve a grouped validation set
    out of its training data (early stopping), never out of the test group.
    With ``proba=True`` the first value is ``(n, n_classes)`` class probabilities.
    Groups in ``train_only`` (e.g. empty-room sessions, which belong to no
    subject) are always in training and never a test fold; their rows keep
    prediction -1 (probabilities 0), so score only rows with ``pred >= 0``.
    """
    groups = np.asarray(groups)
    pred = np.full(len(y), -1, dtype=np.int64)
    probs = np.zeros((len(y), int(np.max(y)) + 1)) if proba else None
    folds = []
    for g in np.unique(groups):
        if g in set(train_only):
            continue
        test = np.flatnonzero(groups == g)
        train = np.flatnonzero(groups != g)
        model = make_model()
        if fit_groups is None:
            model.fit(X[train], y[train])
        else:
            model.fit(X[train], y[train], groups=np.asarray(fit_groups)[train])
        if proba:
            p = model.predict_proba(X[test])
            probs[np.ix_(test, np.asarray(model.classes_, dtype=int))] = p
            pred[test] = np.argmax(probs[test], axis=1)
        else:
            pred[test] = model.predict(X[test])
        folds.append({"held_out": str(groups[test][0]), "n_train": int(len(train)),
                      "n_test": int(len(test)), "accuracy": float(np.mean(pred[test] == y[test]))})
    return (probs if proba else pred), folds


def session_split(sessions: Sequence[str], fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
                  seed: int = 0) -> dict[str, np.ndarray]:
    """Boolean masks ``train``/``val``/``test`` that keep each session whole.

    Sessions (not windows) are shuffled with ``seed`` and divided 60/20/20
    (interfaces 3.4). With few sessions every part still gets at least one.
    """
    sessions = np.asarray(sessions)
    uniq = np.unique(sessions)
    if len(uniq) < 3:
        raise ValueError(f"need at least 3 sessions for a 3-way split, got {len(uniq)}")
    order = np.random.default_rng(seed).permutation(uniq)
    n_test = max(1, round(fractions[2] * len(uniq)))
    n_val = max(1, round(fractions[1] * len(uniq)))
    n_train = len(uniq) - n_val - n_test
    if n_train < 1:
        n_train, n_val = 1, len(uniq) - 1 - n_test
    parts = {"train": order[:n_train], "val": order[n_train:n_train + n_val],
             "test": order[n_train + n_val:]}
    return {k: np.isin(sessions, v) for k, v in parts.items()}


def git_commit() -> str:
    """Current commit, with ``-dirty`` if there are uncommitted changes."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_run_id(model: str, dataset: str, when: datetime | None = None) -> str:
    """``<YYYYMMDD-HHMM>-<model>-<dataset>``."""
    return f"{(when or datetime.now()).strftime('%Y%m%d-%H%M')}-{model}-{dataset}"


def plot_confusions(path: Path, results: dict[str, dict], classes: Sequence[str], title: str) -> None:
    """One confusion-matrix panel per split, counts and row-normalised shading."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.8), squeeze=False)
    for ax, (split, m) in zip(axes[0], results.items()):
        cm = np.asarray(m["confusion"], dtype=float)
        rows = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if rows[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{split}\nacc {m['accuracy']:.3f}  macro F1 {m['macro_f1']:.3f}", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summary_table(rows: list[tuple[str, str, dict]]) -> str:
    """Markdown table: one row per (model, split)."""
    def pct(v):
        return "n/a" if v is None else f"{100 * v:.1f}%"
    lines = ["| Model | Split | Accuracy | Macro F1 | Fall sensitivity | False-alarm rate (fall-like) |",
             "|---|---|---|---|---|---|"]
    for model, split, m in rows:
        lines.append(f"| {model} | {split} | {pct(m['accuracy'])} | {m['macro_f1']:.3f} | "
                     f"{pct(m.get('fall_sensitivity'))} | {pct(m.get('false_alarm_rate'))} |")
    return "\n".join(lines) + "\n"


def write_run(out_root: str | Path, run_id: str, metrics: dict, classes: Sequence[str],
              notes: str = "") -> Path:
    """Write ``metrics.json``, ``confusion.png`` and ``summary.md`` for one run.

    ``metrics["splits"]`` maps split name to an ``evaluate()`` result.
    """
    run_dir = Path(out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_confusions(run_dir / "confusion.png", metrics["splits"], classes,
                    f"{metrics['model']} on {metrics['dataset']}")
    rows = [(metrics["model"], s, m) for s, m in metrics["splits"].items()]
    text = f"# {run_id}\n\n{summary_table(rows)}"
    if notes:
        text += f"\n{notes}\n"
    (run_dir / "summary.md").write_text(text)
    return run_dir
