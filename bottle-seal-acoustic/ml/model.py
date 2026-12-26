"""Model building blocks shared by train / evaluate / predict.

The decision rule lives here so that evaluation measures exactly what the
live system will do, including UNKNOWN.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BUNDLE_FILE = "bottle_seal_model.joblib"
VALIDATION_FILE = "validation.json"

UNKNOWN = "unknown"


def make_model(name: str, seed: int = 42, **params: Any) -> Pipeline:
    if name == "random_forest":
        clf = RandomForestClassifier(n_estimators=params.get("n_estimators", 300),
                                     max_depth=params.get("max_depth"),
                                     min_samples_leaf=params.get("min_samples_leaf", 2),
                                     class_weight="balanced", random_state=seed, n_jobs=-1)
    elif name == "svm":
        warnings.filterwarnings("ignore", message=".*probability.*parameter was deprecated", category=FutureWarning)
        clf = SVC(kernel="rbf", C=params.get("C", 3.0), gamma=params.get("gamma", "scale"),
                  probability=True, class_weight="balanced", random_state=seed)
    else:
        raise ValueError(f"unknown model {name!r} (use random_forest or svm)")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


class OODDetector:
    """Flags feature vectors unlike anything in training (Mahalanobis distance).

    Fitted on standardised training features with Ledoit-Wolf shrinkage
    (stable with few examples). The threshold is a percentile of the
    training distances themselves, so it adapts to your data.
    """

    def __init__(self, percentile: float = 99.0) -> None:
        self.percentile = percentile
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.cov_: LedoitWolf | None = None
        self.threshold_: float | None = None

    def fit(self, X: np.ndarray) -> "OODDetector":
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        Z = (X - self.mean_) / self.scale_
        self.cov_ = LedoitWolf().fit(Z)
        d = self.distance(X)
        # small margin so the training data itself is not on the edge
        self.threshold_ = float(np.percentile(d, self.percentile) * 1.1)
        return self

    def distance(self, X: np.ndarray) -> np.ndarray:
        Z = (np.atleast_2d(X) - self.mean_) / self.scale_
        return np.sqrt(np.maximum(self.cov_.mahalanobis(Z), 0))

    def is_outlier(self, X: np.ndarray) -> np.ndarray:
        return self.distance(X) > self.threshold_


@dataclass
class Decision:
    label: str                      # sealed / loose / unsealed / unknown
    confidence: float               # probability of the reported class (0 for unknown)
    probabilities: dict[str, float]
    reason: str
    top_class: str = ""             # what the model leaned to, even when UNKNOWN
    ood_distance: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def decide(probs: np.ndarray, classes: list[str], dcfg: dict[str, Any], ood_distance: float | None = None,
           ood_threshold: float | None = None, validation: dict[str, Any] | None = None,
           enforce_validation: bool = True) -> Decision:
    """Turns class probabilities into the reported result.

    UNKNOWN whenever the event is unlike the training data, the top
    probability is low, or the top two are close. SEALED needs a higher
    confidence and (by default) a passed held-out validation, so a weak or
    unvalidated model can never default to SEALED.
    """
    p = {c: float(v) for c, v in zip(classes, probs)}
    order = np.argsort(probs)[::-1]
    top, top_p = classes[order[0]], float(probs[order[0]])
    second_p = float(probs[order[1]]) if len(order) > 1 else 0.0
    base = dict(probabilities=p, top_class=top, ood_distance=ood_distance)

    if ood_distance is not None and ood_threshold is not None and ood_distance > ood_threshold:
        return Decision(UNKNOWN, 0.0, reason=f"sound is unlike the training recordings "
                                             f"(distance {ood_distance:.1f} > {ood_threshold:.1f})", **base)
    min_conf = float(dcfg.get("min_confidence", 0.6))
    if top_p < min_conf:
        return Decision(UNKNOWN, 0.0, reason=f"low confidence ({top_p:.0%} < {min_conf:.0%})", **base)
    min_margin = float(dcfg.get("min_margin", 0.15))
    if top_p - second_p < min_margin:
        return Decision(UNKNOWN, 0.0, reason=f"two classes too close ({top_p:.0%} vs {second_p:.0%})", **base)
    if top == "sealed":
        need = float(dcfg.get("sealed_min_confidence", 0.75))
        if top_p < need:
            return Decision(UNKNOWN, 0.0, reason=f"not confident enough to call SEALED ({top_p:.0%} < {need:.0%})",
                            **base)
        if enforce_validation and dcfg.get("require_validation_for_sealed", True):
            ok, why = sealed_validated(validation, dcfg)
            if not ok:
                return Decision(UNKNOWN, 0.0, reason=f"SEALED blocked: {why}", **base)
    return Decision(top, top_p, reason="ok", **base)


def sealed_validated(validation: dict[str, Any] | None, dcfg: dict[str, Any]) -> tuple[bool, str]:
    if not validation:
        return False, "model has not been evaluated on held-out sessions yet (run ml.evaluate)"
    n = int(validation.get("sealed_test_examples", 0))
    need_n = int(dcfg.get("min_sealed_test_examples", 10))
    if n < need_n:
        return False, f"only {n} held-out SEALED examples were tested (need {need_n})"
    prec = validation.get("sealed_precision")
    need_p = float(dcfg.get("min_sealed_precision", 0.9))
    if prec is None or prec < need_p:
        return False, f"held-out SEALED precision {prec if prec is not None else 'n/a'} is below {need_p}"
    return True, "validated"


def save_bundle(bundle: dict[str, Any], model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / BUNDLE_FILE
    joblib.dump(bundle, path)
    # a new model invalidates the previous validation
    v = model_dir / VALIDATION_FILE
    if v.exists():
        v.rename(model_dir / f"validation_superseded_{bundle['trained_at'].replace(':', '-')}.json")
    return path


def load_bundle(model_dir: Path) -> dict[str, Any]:
    path = model_dir / BUNDLE_FILE
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Record data, then run: python -m ml.train")
    return joblib.load(path)


def load_validation(model_dir: Path) -> dict[str, Any] | None:
    p = model_dir / VALIDATION_FILE
    if not p.exists():
        return None
    return json.loads(p.read_text())
