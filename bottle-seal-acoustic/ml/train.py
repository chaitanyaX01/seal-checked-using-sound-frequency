"""Train the bottle-seal classifier on your recorded, verified takes.

    python -m ml.train                 # compare candidates, train, then evaluate
    python -m ml.train --model svm     # force one model
    python -m ml.train --split-by bottle

Steps:
 1. load data/metadata.csv (excluded takes are skipped)
 2. extract features from each take (chamber response, or the tightening event in event mode)
 3. split train/test by whole sessions (or bottles) - never by windows
 4. compare Random Forest and SVM with grouped cross-validation on the
    training part only (when there are enough sessions)
 5. fit the chosen model on the training part, fit the out-of-distribution
    detector, save ml/model/bottle_seal_model.joblib
 6. run ml.evaluate on the held-out test sessions
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from config_loader import load_config, model_dir
from ml.dataset import (CLASS_LABELS, SplitError, build_feature_table, feature_columns, group_split,
                        load_metadata, measurement_mode)
from ml.model import OODDetector, make_model, save_bundle

MIN_TAKES_PER_CLASS = 5  # absolute floor to even attempt training


def grouped_cv_score(name: str, X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> float | None:
    """Macro-F1 from grouped CV on the training part, or None if too few groups."""
    n_groups_per_class = min(len(set(groups[y == c])) for c in set(y))
    k = min(5, n_groups_per_class)
    if k < 2:
        return None
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    scores = []
    for tr, va in cv.split(X, y, groups):
        if len(set(y[tr])) < len(set(y)):
            continue
        m = make_model(name, seed).fit(X[tr], y[tr])
        scores.append(f1_score(y[va], m.predict(X[va]), average="macro"))
    return float(np.mean(scores)) if scores else None


def train(cfg: dict[str, Any], model_name: str | None = None, split_by: str | None = None,
          log: Callable[[str], None] = print, run_evaluation: bool = True) -> dict[str, Any]:
    mcfg = cfg["model"]
    seed = int(mcfg.get("random_state", 42))
    split_by = split_by or mcfg.get("test_split_by", "session")

    meta = load_metadata(cfg)
    if "missing" in meta and meta["missing"].any():
        for f in meta.loc[meta["missing"], "file"]:
            log(f"WARNING: listed in metadata but missing on disk: {f}")
        meta = meta[~meta["missing"]]
    counts = meta[meta["label"].isin(CLASS_LABELS)]["label"].value_counts().to_dict()
    log(f"Takes per class: {counts}")
    short = [c for c in CLASS_LABELS if counts.get(c, 0) < MIN_TAKES_PER_CLASS]
    if short:
        raise SplitError(f"Not enough recordings yet for: {', '.join(short)} "
                         f"(need at least {MIN_TAKES_PER_CLASS} each just to try; 40+ per class from several "
                         f"sessions and bottles is a sensible target). Record more with app/data_collection.py.")

    log("Extracting features (cached after the first run)...")
    table, skipped = build_feature_table(cfg, meta)
    for s in skipped:
        log(f"  skipped {s}")
    if table.empty:
        raise SplitError("No usable takes (see the skipped list above).")
    rates = table["sample_rate"].unique()
    if len(rates) > 1:
        raise ValueError(f"Recordings use different sample rates {list(rates)}; train one model per rate.")

    feats = feature_columns(table)
    train_idx, test_idx = group_split(table, split_by, float(mcfg.get("test_fraction", 0.25)), seed)
    tr, te = table.iloc[train_idx], table.iloc[test_idx]
    col = "session_id" if split_by == "session" else "bottle_id"
    log(f"Split by {split_by}: train {len(tr)} takes ({tr[col].nunique()} {split_by}s), "
        f"test {len(te)} takes ({te[col].nunique()} {split_by}s, never seen in training)")

    X, y, g = tr[feats].values.astype(float), tr["label"].values, tr[col].astype(str).values

    candidates = [model_name] if model_name else list(mcfg.get("candidates", ["random_forest", "svm"]))
    cv_scores: dict[str, float | None] = {}
    for name in candidates:
        cv_scores[name] = grouped_cv_score(name, X, y, g, seed)
        s = cv_scores[name]
        log(f"  {name}: grouped-CV macro-F1 on training sessions = {s:.3f}" if s is not None
            else f"  {name}: not enough training {split_by}s per class for cross-validation")
    scored = {k: v for k, v in cv_scores.items() if v is not None}
    chosen = max(scored, key=scored.get) if scored else candidates[0]
    if not scored and len(candidates) > 1:
        log(f"  Too few {split_by}s to compare models fairly; using {chosen} (interpretable default).")
    log(f"Chosen model: {chosen}")

    model = make_model(chosen, seed).fit(X, y)
    ood = OODDetector(float(cfg["decision"].get("ood_percentile", 99.0))).fit(X)

    importances = None
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = sorted(zip(feats, clf.feature_importances_.tolist()), key=lambda t: -t[1])

    bundle = {
        "model_id": uuid.uuid4().hex[:12],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model_name": chosen,
        "model": model,
        "classes": list(model.classes_),
        "feature_names": feats,
        "ood": ood,
        "sample_rate": int(rates[0]),
        "split_by": split_by,
        "train_files": tr["file"].tolist(),
        "test_files": te["file"].tolist(),
        "cv_scores": cv_scores,
        "feature_importances": importances,
        "config": {k: cfg[k] for k in ("audio", "event", "features", "decision", "measurement") if k in cfg},
        "measurement_mode": measurement_mode(cfg),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
    }
    path = save_bundle(bundle, model_dir(cfg))
    log(f"Saved model to {path}")
    if importances:
        log("Most used features: " + ", ".join(f"{n} ({v:.3f})" for n, v in importances[:8]))

    result = {"bundle_path": str(path), "chosen": chosen, "cv_scores": cv_scores}
    if run_evaluation:
        from ml.evaluate import evaluate

        result["evaluation"] = evaluate(cfg, log=log, table=table)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", choices=["random_forest", "svm"], default=None)
    ap.add_argument("--split-by", choices=["session", "bottle"], default=None)
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    try:
        train(cfg, a.model, a.split_by, run_evaluation=not a.no_eval)
    except (SplitError, ValueError, FileNotFoundError) as e:
        print(f"\nCannot train yet: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
