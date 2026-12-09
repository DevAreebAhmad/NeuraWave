"""Load a trained model from ``models/<model_id>/`` and classify one window (M5 FE-1).

Follows ``meta.json`` (interfaces section 4) so the gateway prepares each window
exactly as training did: same cleaning, same feature set, same dropped columns.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neurawave.features import FEATURE_SET, extract_features, feature_names
from neurawave.preprocess import Baseline, clean


@dataclass(frozen=True)
class Prediction:
    occupied: bool
    activity: str      # one of labels.CLASSES
    confidence: float  # probability of the predicted class (1.0 if the model has none)
    label: str         # the model's own class name


class LoadedModel:
    """A classifier plus the recipe for its input, from ``meta.json``."""

    def __init__(self, meta: dict, estimator: object, keras: bool) -> None:
        self.meta, self.estimator, self.keras = meta, estimator, keras
        self.model_id: str = meta["model_id"]
        self.classes: list[str] = list(meta["classes"])
        self.target: str = meta["target"]
        self.input: str = meta["input"]
        self.preprocess: dict | None = meta.get("preprocess")
        dropped = set(meta.get("feature_columns_dropped", []))
        self._keep = [i for i, n in enumerate(feature_names(meta["n_subcarriers"])) if n not in dropped]

    @classmethod
    def from_dir(cls, path: str | Path) -> LoadedModel:
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        if meta.get("format") != "nw-model/1":
            raise ValueError(f"{path}: not an nw-model/1 artifact")
        if meta["target"] not in ("occupancy", "activity"):
            raise ValueError(f"{path}: target {meta['target']!r}; the gateway needs an "
                             "occupancy or activity model")
        if (meta["window"], meta["hop"], meta["n_subcarriers"]) != (200, 25, 52):
            raise ValueError(f"{path}: window/hop/subcarriers do not match the gateway (200/25/52)")
        if meta["input"].startswith("features:") and meta["input"] != f"features:{FEATURE_SET}":
            raise ValueError(f"{path}: trained on {meta['input']}, this code computes {FEATURE_SET}")
        if meta["input"] != "raw" and not meta["input"].startswith("features:"):
            raise ValueError(f"{path}: unknown input {meta['input']!r}")
        if (path / "model.keras").exists():
            from tensorflow import keras
            return cls(meta, keras.models.load_model(path / "model.keras"), keras=True)
        import joblib
        return cls(meta, joblib.load(path / "model.joblib"), keras=False)

    @property
    def needs_baseline(self) -> bool:
        return bool(self.preprocess and self.preprocess.get("baseline"))

    def clean_window(self, window: np.ndarray, baseline: Baseline | None) -> np.ndarray:
        """``preprocess.clean()`` with the training settings; unchanged if the model
        was trained without cleaning (``preprocess: null``)."""
        if not self.preprocess:
            return np.asarray(window, dtype=np.float32)
        if self.needs_baseline and baseline is None:
            raise ValueError("this model was trained with a baseline; pass --baseline")
        return clean(window, baseline if self.needs_baseline else None,
                     hampel_half_window=self.preprocess.get("hampel_half_window", 5),
                     smooth=self.preprocess.get("smooth", 5))

    def predict(self, window: np.ndarray) -> Prediction:
        """One cleaned ``(200, 52)`` window -> prediction."""
        x = np.asarray(window, dtype=np.float32)[None]
        if self.input != "raw":
            x = extract_features(x)[:, self._keep]
        if self.keras:
            probs = np.asarray(self.estimator.predict(x, verbose=0))[0]
        elif hasattr(self.estimator, "predict_proba"):
            p = self.estimator.predict_proba(x)[0]
            probs = np.zeros(len(self.classes))
            probs[np.asarray(self.estimator.classes_, dtype=int)] = p
        else:  # e.g. SVC trained without probability estimates
            probs = np.zeros(len(self.classes))
            probs[int(self.estimator.predict(x)[0])] = 1.0
        k = int(np.argmax(probs))
        label = self.classes[k]
        if self.target == "occupancy":
            occupied = label == "occupied"
            activity = "walk_stand" if occupied else "empty"  # interfaces 5.1
        else:
            occupied, activity = label != "empty", label
        return Prediction(occupied, activity, float(probs[k]), label)
