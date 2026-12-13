"""CNN-LSTM on raw amplitude windows (M4 FE-2, FE-3). TensorFlow is imported only here.

    uv sync --extra ml --extra dl
    uv run nw-train-cnn-lstm                      # public dataset, both grouped splits
    uv run nw-train-cnn-lstm --epochs 1 --no-save-model

Input ``(200, 52)``: two Conv1D blocks learn short patterns across subcarriers
and time, the LSTM learns how they evolve over the 2 s window. Training uses a
class-weighted loss (falls are rare), early stopping and checkpointing on a
validation set split off the *training* groups by ``capture_group`` (never the
test group), and augmentation: Gaussian noise and random time warping (+-10%,
cropped or padded back to 200).

Training is resumable: with a ``state_dir`` it saves the model, optimiser,
early-stopping state and augmentation RNG after every epoch, and
``--time-budget`` pauses cleanly so the same command continues later. A resumed
run is not bit-identical to an uninterrupted one (TensorFlow's dropout RNG
restarts), which ``metrics.json`` records per fold.

Evaluated with the same leave-one-room-out and leave-one-participant-out splits
and the same ``evaluate.py`` as the RF/SVM/KNN baselines (BO-4), so the
comparison is fair. Writes ``reports/results/<run_id>/``, a comparison of the
latest run of every model, and ``models/<model_id>/model.keras`` + ``meta.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from neurawave.ml.evaluate import (PUBLIC_CITATION, evaluate, git_commit, leave_one_group_out_predict,
                                   make_run_id, summary_table, write_run)

SEED = 0
CONFIG = {"filters": 64, "kernel": 5, "lstm": 64, "dropout": 0.3, "batch": 32,
          "learning_rate": 1e-3, "max_epochs": 40, "patience": 6, "val_fraction": 0.2,
          "noise_sigma": 0.05, "warp": 0.10}


# --- augmentation (NumPy only, so it is testable without TensorFlow) ---------

def add_noise(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Gaussian noise with standard deviation ``sigma`` (in normalised amplitude units)."""
    return (x + rng.normal(0.0, sigma, x.shape)).astype(np.float32)


def time_warp(window: np.ndarray, factor: float) -> np.ndarray:
    """Stretch ``(T, S)`` in time by ``factor`` (linear interpolation), then crop or
    pad (edge values) back to ``T`` around the centre."""
    t, s = window.shape
    new_t = max(2, int(round(t * factor)))
    src = np.linspace(0, t - 1, new_t)
    warped = np.stack([np.interp(src, np.arange(t), window[:, j]) for j in range(s)], axis=1)
    if new_t >= t:
        start = (new_t - t) // 2
        return warped[start:start + t].astype(np.float32)
    before = (t - new_t) // 2
    return np.pad(warped, ((before, t - new_t - before), (0, 0)), mode="edge").astype(np.float32)


def augment(batch: np.ndarray, rng: np.random.Generator, sigma: float = CONFIG["noise_sigma"],
            warp: float = CONFIG["warp"]) -> np.ndarray:
    """Random time warp (factor in [1-warp, 1+warp]) then noise, per window."""
    out = np.stack([time_warp(w, rng.uniform(1 - warp, 1 + warp)) for w in batch])
    return add_noise(out, sigma, rng)


def grouped_validation(groups: np.ndarray, y: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Boolean mask of validation rows: whole groups, about ``fraction`` of rows,
    containing every class when possible (tries a few shuffles)."""
    uniq = np.unique(groups)
    if len(uniq) < 2:
        raise ValueError("need at least 2 groups to split off a validation set")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(50):
        chosen, n = [], 0
        for g in rng.permutation(uniq):
            if n >= fraction * len(y) or len(chosen) == len(uniq) - 1:
                break
            chosen.append(g)
            n += int(np.sum(groups == g))
        mask = np.isin(groups, chosen)
        if len(np.unique(y[mask])) == len(np.unique(y)) and len(np.unique(y[~mask])) == len(np.unique(y)):
            return mask
        best = mask if best is None else best
    return best


# --- model ------------------------------------------------------------------

def build_model(n_classes: int, window: int = 200, n_sub: int = 52, cfg: dict = CONFIG):
    from tensorflow import keras
    from tensorflow.keras import layers

    m = keras.Sequential([
        keras.Input((window, n_sub)),
        layers.Conv1D(cfg["filters"], cfg["kernel"], padding="same"),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling1D(2),
        layers.Conv1D(cfg["filters"], cfg["kernel"], padding="same"),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling1D(2),
        layers.LSTM(cfg["lstm"]),
        layers.Dropout(cfg["dropout"]),
        layers.Dense(n_classes, activation="softmax"),
    ], name="cnn_lstm")
    m.compile(optimizer=keras.optimizers.Adam(cfg["learning_rate"]),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


class TrainingPaused(Exception):
    """Raised when the time budget runs out; state is saved, run again to continue."""


def set_seeds(seed: int) -> None:
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)  # Python, NumPy and TensorFlow
    tf.config.experimental.enable_op_determinism()


class CnnLstmClassifier:
    """sklearn-style ``fit``/``predict`` so the shared evaluation code can drive it."""

    def __init__(self, n_classes: int = 2, cfg: dict | None = None, seed: int = SEED,
                 checkpoint: str | Path | None = None, verbose: int = 0) -> None:
        self.n_classes, self.cfg, self.seed = n_classes, {**CONFIG, **(cfg or {})}, seed
        self.checkpoint, self.verbose = checkpoint, verbose
        self.model, self.history, self.epochs_trained = None, None, 0

    def fit(self, X: np.ndarray, y: np.ndarray, groups: Sequence[str] | None = None,
            state_dir: str | Path | None = None, deadline: float | None = None,
            val_mask: np.ndarray | None = None):
        """Train with early stopping on a grouped validation set.

        ``state_dir``: save progress after every epoch and resume from it.
        ``deadline`` (``time.time()`` value): raise ``TrainingPaused`` after the
        epoch that crosses it (needs ``state_dir``). ``val_mask``: use these rows
        (e.g. the validation sessions of a 60/20/20 split) instead of carving
        groups out of ``groups``.
        """
        if groups is None and val_mask is None:
            raise ValueError("groups are required: validation must be split by group, not by window")
        from tensorflow import keras

        set_seeds(self.seed)
        X, y = np.asarray(X, np.float32), np.asarray(y, np.int64)
        if val_mask is not None:
            val = np.asarray(val_mask, dtype=bool)
            groups = np.where(val, "val", "train") if groups is None else groups
        else:
            val = grouped_validation(np.asarray(groups), y, self.cfg["val_fraction"], self.seed)
        Xtr, ytr, Xva, yva = X[~val], y[~val], X[val], y[val]
        counts = np.bincount(ytr, minlength=self.n_classes)
        weights = {k: float(len(ytr) / (self.n_classes * c)) for k, c in enumerate(counts) if c > 0}
        cfg = self.cfg
        rng = np.random.default_rng(self.seed)

        class Augmented(keras.utils.PyDataset):
            def __init__(self):
                super().__init__()
                self.order = rng.permutation(len(ytr))

            def __len__(self):
                return int(np.ceil(len(ytr) / cfg["batch"]))

            def __getitem__(self, i):
                idx = self.order[i * cfg["batch"]:(i + 1) * cfg["batch"]]
                return augment(Xtr[idx], rng, cfg["noise_sigma"], cfg["warp"]), ytr[idx]

        tmp = None
        if state_dir is None:
            tmp = tempfile.TemporaryDirectory()
            work = Path(tmp.name)
        else:
            work = Path(state_dir)
            work.mkdir(parents=True, exist_ok=True)
        best_path, last_path, state_path = work / "best.keras", work / "last.keras", work / "state.json"

        st = {"epoch": 0, "best": None, "wait": 0, "history": {}, "resumed": False, "done": False}
        if state_dir is not None and state_path.exists():
            st = json.loads(state_path.read_text())
            st["resumed"] = True
            rng.bit_generator.state = st["rng"]
            self.model = keras.models.load_model(last_path)
        else:
            self.model = build_model(self.n_classes, X.shape[1], X.shape[2], cfg)

        try:
            while not st["done"] and st["epoch"] < cfg["max_epochs"]:
                data = Augmented()
                h = self.model.fit(data, validation_data=(Xva, yva), epochs=1,
                                   class_weight=weights, verbose=self.verbose)
                for k, v in h.history.items():
                    st["history"].setdefault(k, []).append(float(v[-1]))
                st["epoch"] += 1
                vl = st["history"]["val_loss"][-1]
                if st["best"] is None or vl < st["best"]:
                    st["best"], st["wait"] = vl, 0
                    self.model.save(best_path)  # checkpoint: best validation loss so far
                else:
                    st["wait"] += 1
                st["done"] = st["wait"] >= cfg["patience"]
                if state_dir is not None:
                    self.model.save(last_path)
                    st["rng"] = rng.bit_generator.state
                    state_path.write_text(json.dumps(st))
                if deadline is not None and time.time() > deadline and not st["done"] \
                        and st["epoch"] < cfg["max_epochs"]:
                    raise TrainingPaused(f"paused after epoch {st['epoch']}")
            self.model = keras.models.load_model(best_path)  # restore best weights
            if self.checkpoint is not None:
                shutil.copyfile(best_path, self.checkpoint)
        finally:
            if tmp is not None:
                tmp.cleanup()
        self.history = st["history"]
        self.epochs_trained = st["epoch"]
        self.val_info = {"n_val": int(val.sum()), "resumed": bool(st["resumed"]),
                         "val_groups": sorted(map(str, np.unique(np.asarray(groups)[val])))}
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(X, np.float32), batch_size=256, verbose=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


# --- runs -------------------------------------------------------------------

def write_comparison(out_root: str | Path, dataset: str, when: datetime,
                     models: Sequence[str] = ("rf", "svm", "knn", "cnn_lstm")) -> Path | None:
    """``<stamp>-comparison-<dataset>/summary.md`` + ``runs.json`` from the latest
    run of each model on ``dataset``. Skips models with no run."""
    out_root = Path(out_root)
    rows, runs = [], {}
    for m in models:
        found = sorted(out_root.glob(f"*-{m}-{dataset}/metrics.json"))
        if not found:
            continue
        metrics = json.loads(found[-1].read_text())
        runs[m] = metrics["run_id"]
        rows += [(m, s, v) for s, v in metrics["splits"].items()]
    if not rows:
        return None
    run_dir = out_root / make_run_id("comparison", dataset, when)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    text = (f"# Model comparison on {dataset}\n\nSame grouped splits and the same "
            f"`evaluate.py` for every model. Source runs: {', '.join(runs.values())}.\n\n"
            + summary_table(rows))
    if dataset == "lixb123":
        text += f"\nPublic dataset result, not ours. Source: {PUBLIC_CITATION}.\n"
    (run_dir / "summary.md").write_text(text)
    return run_dir


def _fold_predict(X, y, groups, fit_groups, classes, cfg, cache: Path, deadline, verbose):
    """Leave-one-group-out with per-fold caching so a paused run resumes."""
    groups = np.asarray(groups)
    pred = np.full(len(y), -1, dtype=np.int64)
    folds = []
    for g in np.unique(groups):
        test = groups == g
        fold_dir = cache / str(g)
        done = fold_dir / "pred.npz"
        if not done.exists():
            clf = CnnLstmClassifier(len(classes), cfg, SEED, verbose=verbose)
            clf.fit(X[~test], y[~test], groups=np.asarray(fit_groups)[~test],
                    state_dir=fold_dir / "state", deadline=deadline)
            np.savez(done, pred=clf.predict(X[test]),
                     info=np.array(json.dumps({"epochs": clf.epochs_trained, **clf.val_info})))
            shutil.rmtree(fold_dir / "state", ignore_errors=True)
            print(f"  fold {g}: done", flush=True)
        with np.load(done, allow_pickle=False) as f:
            pred[test] = f["pred"]
            info = json.loads(str(f["info"]))
        folds.append({"held_out": str(g), "n_train": int((~test).sum()), "n_test": int(test.sum()),
                      "accuracy": float(np.mean(pred[test] == y[test])), **info})
        if deadline is not None and time.time() > deadline:
            raise TrainingPaused(f"paused after fold {g}")
    return pred, folds


def run_public(out_root: str, models_dir: str | None, cfg: dict | None = None,
               root: str = "data/external/lixb123/extracted", verbose: int = 0,
               time_budget: float | None = None, cache_root: str | Path = "data/cache") -> dict | None:
    """Evaluate on both grouped splits, write the run, then train and save the final model.

    Returns ``None`` if the time budget ran out (progress is kept in
    ``data/cache/cnn_lstm-<hash>/``; run the same command again).
    """
    from neurawave.ml.public_data import FALL_LIKE_ACTIONS, load_lixb123

    cfg = {**CONFIG, **(cfg or {})}
    deadline = None if time_budget is None else time.time() + time_budget
    d = load_lixb123(root)
    classes = ["non_fall", "fall"]
    key = hashlib.sha256(json.dumps({"cfg": cfg, "seed": SEED, "n": len(d)}, sort_keys=True)
                         .encode()).hexdigest()[:12]
    cache = Path(cache_root) / f"cnn_lstm-{key}"
    cache.mkdir(parents=True, exist_ok=True)
    started = cache / "started_at.txt"
    if not started.exists():
        started.write_text(datetime.now().astimezone().isoformat(timespec="seconds"))
    when = datetime.fromisoformat(started.read_text())

    try:
        per_split, folds = {}, {}
        for split, groups in {"leave_one_room_out": d.room,
                              "leave_one_participant_out": d.participant}.items():
            pred, folds[split] = _fold_predict(d.X, d.y, groups, d.capture_group, classes, cfg,
                                               cache / split, deadline, verbose)
            per_split[split] = evaluate(d.y, pred, classes, fall_class="fall", fine_label=d.action,
                                        fall_like=FALL_LIKE_ACTIONS)

        run_id = make_run_id("cnn_lstm", "lixb123", when)
        metrics = {
            "run_id": run_id, "model": "cnn_lstm", "dataset": "lixb123",
            "data": {"name": "PG-DQSNet public fall dataset (lixb123)", "citation": PUBLIC_CITATION,
                     "n_windows": len(d), "n_falls": int(d.y.sum()),
                     "fall_like_actions": list(FALL_LIKE_ACTIONS),
                     "validation": "grouped by capture_group inside the training groups"},
            "target": "fall", "classes": classes, "input": "raw", "config": cfg,
            "seeds": {"python_numpy_tf": SEED, "augmentation_rng": SEED, "validation_split": SEED},
            "git_commit": git_commit(), "created_at": when.isoformat(timespec="seconds"),
            "splits": per_split, "folds": folds,
        }
        if not (Path(out_root) / run_id).exists():
            write_run(out_root, run_id, metrics, classes,
                      f"Public dataset result, not ours. Source: {PUBLIC_CITATION}.")
            write_comparison(out_root, "lixb123", when)

        if models_dir is not None:
            final = cache / "final"
            clf = CnnLstmClassifier(len(classes), cfg, SEED, checkpoint=final / "checkpoint.keras",
                                    verbose=verbose)
            final.mkdir(exist_ok=True)
            clf.fit(d.X, d.y, groups=d.capture_group, state_dir=final / "state", deadline=deadline)
            model_id = _next_model_id(models_dir, "cnn_lstm", "fall", when)
            out = Path(models_dir) / model_id
            out.mkdir(parents=True)
            clf.model.save(out / "model.keras")
            meta = {"format": "nw-model/1", "model_id": model_id, "kind": "cnn_lstm", "target": "fall",
                    "classes": classes, "input": "raw", "window": 200, "hop": 25, "rate_hz": 100,
                    "n_subcarriers": 52, "preprocess": None, "room": None,
                    "trained_on": ["public:lixb123"], "epochs": clf.epochs_trained,
                    "metrics": {"run_id": run_id, **{s: {k: m.get(k) for k in (
                        "accuracy", "macro_f1", "fall_sensitivity", "false_alarm_rate")}
                        for s, m in per_split.items()}},
                    "created_at": metrics["created_at"]}
            (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"saved {out}", flush=True)
    except TrainingPaused as e:
        print(f"PAUSED ({e}). Run the same command again to continue.", flush=True)
        return None
    shutil.rmtree(cache, ignore_errors=True)
    return metrics


def run_sessions(root: str, room: str, target: str, out_root: str, models_dir: str | None,
                 allow_router: bool = False, cfg: dict | None = None, verbose: int = 0) -> dict:
    """CNN-LSTM on our recordings of one room (task B5): session-wise 60/20/20
    (early stopping on the validation sessions, report the test sessions) and,
    with 2+ subjects, leave-one-subject-out (validation sessions carved from
    the training subjects). Same splits as ``nw-train-baselines``."""
    from neurawave.labels import FALL_LIKE
    from neurawave.ml.dataset import PREPROCESS, build_dataset
    from neurawave.ml.train_baselines import session_splits

    cfg = {**CONFIG, **(cfg or {})}
    when = datetime.now()
    link_mode = "router" if allow_router else "pair"
    ds = build_dataset(root, room=room, target=target, link_mode=link_mode)
    classes = list(ds.classes)
    activity = target == "activity"
    kw = dict(fall_class="fall" if activity else None, fall_like=FALL_LIKE if activity else ())
    per_split, folds = {}, {}
    for split, groups in session_splits(ds).items():
        if isinstance(groups, dict):
            fit = groups["train"] | groups["val"]
            clf = CnnLstmClassifier(len(classes), cfg, SEED, verbose=verbose).fit(
                ds.X[fit], ds.y[fit], groups=ds.session_id[fit], val_mask=groups["val"][fit])
            te = groups["test"]
            per_split[split] = evaluate(ds.y[te], clf.predict(ds.X[te]), classes,
                                        fine_label=ds.fine_label[te], **kw)
            folds[split] = [{"epochs": clf.epochs_trained, **clf.val_info}]
        else:
            fitted = []

            def factory():
                fitted.append(CnnLstmClassifier(len(classes), cfg, SEED, verbose=verbose))
                return fitted[-1]

            labels, train_only = groups if isinstance(groups, tuple) else (groups, ())
            pred, folds[split] = leave_one_group_out_predict(factory, ds.X, ds.y, labels,
                                                             fit_groups=ds.session_id,
                                                             train_only=train_only)
            for f, m in zip(folds[split], fitted):
                f.update(epochs=m.epochs_trained, **m.val_info)
            k = pred >= 0
            per_split[split] = evaluate(ds.y[k], pred[k], classes, fine_label=ds.fine_label[k], **kw)

    dataset = f"room{room}" + ("-router" if allow_router else "")
    run_id = make_run_id("cnn_lstm", dataset, when)
    metrics = {"run_id": run_id, "model": "cnn_lstm", "dataset": dataset,
               "data": {"name": f"NeuraWave sessions, room {room}", "link_mode": link_mode,
                        "n_windows": len(ds), "sessions": ds.sessions},
               "target": target, "classes": classes, "input": "raw", "config": cfg,
               "seeds": {"python_numpy_tf": SEED}, "git_commit": git_commit(),
               "created_at": when.astimezone().isoformat(timespec="seconds"),
               "splits": per_split, "folds": folds}
    notes = ("ROUTER-MODE DATA (--allow-router): development only. Never report these numbers."
             if allow_router else "")
    write_run(out_root, run_id, metrics, classes, notes)
    write_comparison(out_root, dataset, when)
    if models_dir is not None:
        clf = CnnLstmClassifier(len(classes), cfg, SEED, verbose=verbose).fit(
            ds.X, ds.y, groups=ds.session_id)
        model_id = _next_model_id(models_dir, "cnn_lstm", target, when)
        out = Path(models_dir) / model_id
        out.mkdir(parents=True)
        clf.model.save(out / "model.keras")
        meta = {"format": "nw-model/1", "model_id": model_id, "kind": "cnn_lstm", "target": target,
                "classes": classes, "input": "raw", "window": 200, "hop": 25, "rate_hz": 100,
                "n_subcarriers": 52, "preprocess": PREPROCESS, "room": room,
                "trained_on": ds.sessions, "link_mode": link_mode, "epochs": clf.epochs_trained,
                "metrics": {"run_id": run_id, **{s: {k: m.get(k) for k in ("accuracy", "macro_f1")}
                                                 for s, m in per_split.items()}},
                "created_at": metrics["created_at"]}
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return metrics


def _next_model_id(models_dir: str | Path, kind: str, target: str, when: datetime) -> str:
    stem = f"{kind}-{target}-{when.strftime('%Y%m%d')}"
    nn = 1
    while (Path(models_dir) / f"{stem}-{nn:02d}").exists():
        nn += 1
    return f"{stem}-{nn:02d}"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="reports/results")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--no-save-model", action="store_true")
    ap.add_argument("--epochs", type=int, default=CONFIG["max_epochs"])
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--time-budget", type=float, default=None,
                    help="seconds; pause cleanly after this and resume on the next run (public data)")
    ap.add_argument("--dataset", choices=["public", "sessions"], default="public")
    ap.add_argument("--sessions-root", default="data/sessions")
    ap.add_argument("--room")
    ap.add_argument("--target", choices=["occupancy", "activity"], default="occupancy")
    ap.add_argument("--allow-router", action="store_true",
                    help="use router-mode sessions (development only; reports are marked)")
    a = ap.parse_args(argv)
    if a.dataset == "sessions":
        if not a.room:
            ap.error("--dataset sessions needs --room")
        m = run_sessions(a.sessions_root, a.room, a.target, a.out,
                         None if a.no_save_model else a.models_dir, a.allow_router,
                         {"max_epochs": a.epochs}, a.verbose)
        print(summary_table([("cnn_lstm", s, v) for s, v in m["splits"].items()]))
        print(f"wrote {Path(a.out) / m['run_id']}")
        return 0
    m = run_public(a.out, None if a.no_save_model else a.models_dir, {"max_epochs": a.epochs},
                   verbose=a.verbose, time_budget=a.time_budget)
    if m is None:
        return 3
    print(summary_table([("cnn_lstm", s, v) for s, v in m["splits"].items()]))
    print(f"wrote {Path(a.out) / m['run_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
