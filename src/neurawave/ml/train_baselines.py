"""Train and evaluate the classical baselines: Random Forest, SVM, KNN (M4 FE-1, FE-4).

    uv run nw-train-baselines                      # public dataset, all models, both splits
    uv run nw-train-baselines --models rf --no-save-model

Public dataset: fall vs non-fall, evaluated with leave-one-room-out and
leave-one-participant-out. Hyperparameters are fixed below and not tuned, so
every held-out group is a true test set. Features are ``stat_fft_v1`` without
``motion_index``, which is meaningless on this pre-normalised data (see
``public_data``). Our own recordings (session-wise and leave-one-subject-out
splits) are added in task B5.

Each model writes ``reports/results/<run_id>/`` and, unless ``--no-save-model``,
a final model trained on all the data to ``models/<model_id>/`` with
``model.joblib`` and ``meta.json`` (interfaces section 4) whose ``metrics`` are
copied from the run.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from neurawave.features import FEATURE_SET, cached_features, feature_names
from neurawave.ml.evaluate import (PUBLIC_CITATION, evaluate, git_commit, leave_one_group_out_predict,
                                   make_run_id, summary_table, write_run)

SEED = 0
MODELS = ("rf", "svm", "knn")


def make_model(kind: str, seed: int = SEED) -> object:
    """Fresh estimator. SVM and KNN get standardised features; RF and SVM balanced class weights."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                      n_jobs=-1, random_state=seed)
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale",
                                                   class_weight="balanced", random_state=seed))
    if kind == "knn":  # KNeighborsClassifier has no class weights
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    raise ValueError(f"unknown model kind {kind!r}")


def run_baselines(X: np.ndarray, y: np.ndarray, classes: Sequence[str], splits: dict[str, Sequence[str]],
                  *, dataset: str, data_info: dict, fine_label: Sequence[str] | None = None,
                  fall_class: str | None = None, fall_like: Sequence[str] = (),
                  models: Sequence[str] = MODELS, target: str = "fall",
                  out_root: str | Path = "reports/results", models_dir: str | Path | None = "models",
                  model_factory: Callable[[str], object] = make_model,
                  meta_extra: dict | None = None, when: datetime | None = None) -> list[dict]:
    """Evaluate each model on every grouped split, write reports, save final models.

    ``X`` is ``(n, F)`` features, ``y`` class indices, ``splits`` maps a split
    name to the group label of every row. Returns one ``metrics`` dict per model.
    """
    when = when or datetime.now()
    commit = git_commit()
    results = []
    for kind in models:
        per_split, folds = {}, {}
        for split, groups in splits.items():
            pred, folds[split] = leave_one_group_out_predict(lambda: model_factory(kind), X, y, groups)
            per_split[split] = evaluate(y, pred, classes, fall_class=fall_class,
                                        fine_label=fine_label, fall_like=fall_like)
        run_id = make_run_id(kind, dataset, when)
        metrics = {
            "run_id": run_id, "model": kind, "dataset": dataset, "data": data_info,
            "target": target, "classes": list(classes), "input": f"features:{FEATURE_SET}",
            "n_features": int(X.shape[1]), "seed": SEED, "git_commit": commit,
            "created_at": when.astimezone().isoformat(timespec="seconds"),
            "estimator": repr(model_factory(kind)),
            "splits": per_split, "folds": folds,
        }
        notes = ""
        if dataset == "lixb123":
            notes = f"Public dataset result, not ours. Source: {PUBLIC_CITATION}."
        write_run(out_root, run_id, metrics, classes, notes)
        if models_dir is not None:
            save_model(model_factory(kind).fit(X, y), kind, target, classes, metrics,
                       models_dir, when, meta_extra or {})
        results.append(metrics)
    return results


def save_model(model: object, kind: str, target: str, classes: Sequence[str], metrics: dict,
               models_dir: str | Path, when: datetime, meta_extra: dict) -> Path:
    """``models/<kind>-<target>-<YYYYMMDD>-<NN>/`` with ``model.joblib`` + ``meta.json``."""
    import joblib

    stem = f"{kind}-{target}-{when.strftime('%Y%m%d')}"
    nn = 1
    while (Path(models_dir) / f"{stem}-{nn:02d}").exists():
        nn += 1
    model_id = f"{stem}-{nn:02d}"
    d = Path(models_dir) / model_id
    d.mkdir(parents=True)
    joblib.dump(model, d / "model.joblib")
    meta = {
        "format": "nw-model/1", "model_id": model_id, "kind": kind, "target": target,
        "classes": list(classes), "input": f"features:{FEATURE_SET}",
        "window": 200, "hop": 25, "rate_hz": 100, "n_subcarriers": 52,
        **meta_extra,
        "metrics": {"run_id": metrics["run_id"],
                    **{s: {k: m.get(k) for k in ("accuracy", "macro_f1", "fall_sensitivity",
                                                  "false_alarm_rate")}
                       for s, m in metrics["splits"].items()}},
        "created_at": metrics["created_at"],
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return d


def run_public(models: Sequence[str], out_root: str, models_dir: str | None,
               root: str = "data/external/lixb123/extracted") -> list[dict]:
    from neurawave.ml.public_data import FALL_LIKE_ACTIONS, load_lixb123

    d = load_lixb123(root)
    names = feature_names()
    keep = [i for i, n in enumerate(names) if n != "motion_index"]
    X = cached_features("lixb123", d.X)[:, keep]
    data_info = {"name": "PG-DQSNet public fall dataset (lixb123)", "citation": PUBLIC_CITATION,
                 "n_windows": len(d), "n_falls": int(d.y.sum()),
                 "features_dropped": ["motion_index"],
                 "fall_like_actions": list(FALL_LIKE_ACTIONS)}
    return run_baselines(
        X, d.y, ["non_fall", "fall"],
        {"leave_one_room_out": d.room, "leave_one_participant_out": d.participant},
        dataset="lixb123", data_info=data_info, fine_label=d.action, fall_class="fall",
        fall_like=FALL_LIKE_ACTIONS, models=models, target="fall", out_root=out_root,
        models_dir=models_dir,
        meta_extra={"preprocess": None, "room": None, "trained_on": ["public:lixb123"],
                    "feature_columns_dropped": ["motion_index"]})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", choices=["public"], default="public",
                    help="'public' = lixb123 fall dataset (our sessions come in B5)")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--out", default="reports/results")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--no-save-model", action="store_true")
    a = ap.parse_args(argv)
    results = run_public(a.models, a.out, None if a.no_save_model else a.models_dir)
    rows = [(m["model"], s, v) for m in results for s, v in m["splits"].items()]
    print(summary_table(rows))
    for m in results:
        print(f"wrote {Path(a.out) / m['run_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
