"""Evaluate the saved model on its held-out test sessions.

    python -m ml.evaluate

Reports, for takes from sessions/bottles the model never saw:
  * accuracy, precision, recall, F1 per class (plain top-1 prediction)
  * the same with the live decision rule, including how often it says
    UNKNOWN (coverage) and how accurate it is when it does answer
  * confusion matrices (PNG in results/)
and writes ml/model/validation.json, which is what allows the live system
to output SEALED at all.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from audio.visualization import plot_confusion_matrix
from config_loader import load_config, model_dir, project_path
from ml.dataset import build_feature_table, load_metadata
from ml.model import UNKNOWN, VALIDATION_FILE, decide
from ml.predict import Predictor


def evaluate(cfg: dict[str, Any], log: Callable[[str], None] = print, table: pd.DataFrame | None = None
             ) -> dict[str, Any]:
    pred = Predictor(cfg)
    b = pred.bundle
    if table is None:
        table, _ = build_feature_table(cfg, load_metadata(cfg))
    te = table[table["file"].isin(set(b["test_files"]))]
    if te.empty:
        raise ValueError("None of the model's test recordings could be loaded.")
    missing = set(b["test_files"]) - set(te["file"])
    if missing:
        log(f"WARNING: {len(missing)} test files are missing or now excluded; evaluating the rest.")

    X = te[pred.feature_names].values.astype(float)
    y = te["label"].values
    classes = pred.classes
    probs = b["model"].predict_proba(X)
    top1 = np.array(classes)[np.argmax(probs, axis=1)]
    dist = b["ood"].distance(X)
    # decision rule exactly as live, but without the validation gate (that is what we are measuring)
    decisions = [decide(p, classes, cfg["decision"], float(d), b["ood"].threshold_, None, enforce_validation=False)
                 for p, d in zip(probs, dist)]
    final = np.array([d.label for d in decisions])

    report_txt = classification_report(y, top1, labels=classes, zero_division=0)
    report = classification_report(y, top1, labels=classes, zero_division=0, output_dict=True)
    cm = confusion_matrix(y, top1, labels=classes)
    labels_u = classes + [UNKNOWN]
    cm_u = confusion_matrix(y, final, labels=labels_u)[: len(classes)]

    answered = final != UNKNOWN
    coverage = float(answered.mean())
    acc_answered = float((final[answered] == y[answered]).mean()) if answered.any() else None
    p_u, r_u, f_u, s_u = precision_recall_fscore_support(y, final, labels=classes, zero_division=0)

    sealed_i = classes.index("sealed") if "sealed" in classes else None
    sealed_said = final == "sealed"
    sealed_precision = float((y[sealed_said] == "sealed").mean()) if sealed_said.any() else None
    unsafe_sealed = int(((final == "sealed") & (y != "sealed")).sum())

    log("\n=== Held-out evaluation (sessions never used in training) ===")
    log(f"Test takes: {len(te)}  |  split by {b['split_by']}  |  model {b['model_name']} ({b['model_id']})")
    log("\n-- Top-1 prediction (no UNKNOWN option) --")
    log(report_txt)
    log("Confusion matrix (rows = true, cols = predicted): " + " / ".join(classes))
    log(str(cm))
    log("\n-- With the live decision rule (UNKNOWN allowed) --")
    log(f"Answered (not UNKNOWN): {coverage:.0%} of test takes")
    if acc_answered is not None:
        log(f"Accuracy when it answered: {acc_answered:.0%}")
    for c, p, r, f, s in zip(classes, p_u, r_u, f_u, s_u):
        log(f"  {c:9s} precision {p:.2f}  recall {r:.2f}  F1 {f:.2f}  (n={s})")
    log(f"Non-sealed bottles reported as SEALED: {unsafe_sealed}")
    log("Confusion matrix incl. UNKNOWN (cols = " + " / ".join(labels_u) + "):")
    log(str(cm_u))

    res_dir = project_path(cfg, "results")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    png = plot_confusion_matrix(cm, classes, f"Held-out top-1 ({len(te)} takes)", res_dir / f"confusion_{stamp}.png")
    png_u = res_dir / f"confusion_with_unknown_{stamp}.png"
    _plot_rect(cm_u, classes, labels_u, png_u)

    n_sealed_test = int((y == "sealed").sum())
    validation = {
        "model_id": b["model_id"],
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "n_test": int(len(te)),
        "split_by": b["split_by"],
        "accuracy_top1": float(accuracy_score(y, top1)),
        "macro_f1_top1": float(report["macro avg"]["f1-score"]),
        "per_class_top1": {c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                           for c in classes},
        "coverage": coverage,
        "accuracy_when_answered": acc_answered,
        "per_class_decision": {c: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                               for c, p, r, f, s in zip(classes, p_u, r_u, f_u, s_u)},
        "sealed_test_examples": n_sealed_test,
        "sealed_precision": sealed_precision,
        "unsafe_sealed_calls": unsafe_sealed,
        "confusion_top1": cm.tolist(),
        "confusion_with_unknown": cm_u.tolist(),
        "labels": classes,
        "labels_with_unknown": labels_u,
        "confusion_png": str(png),
        "confusion_unknown_png": str(png_u),
    }
    mdir = model_dir(cfg)
    (mdir / VALIDATION_FILE).write_text(json.dumps(validation, indent=2))
    (res_dir / f"evaluation_{stamp}.json").write_text(json.dumps(validation, indent=2))
    (res_dir / f"evaluation_{stamp}.txt").write_text(report_txt)

    from ml.model import sealed_validated

    ok, why = sealed_validated(validation, cfg["decision"])
    log(f"\nSEALED output enabled for live use: {'YES' if ok else 'NO - ' + why}")
    log(f"Saved: {png}\n       {png_u}\n       {mdir / VALIDATION_FILE}")
    return validation


def _plot_rect(cm: np.ndarray, rows: list[str], cols: list[str], out) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
    ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set(xlabel="Reported", ylabel="True (verified label)", title="Held-out, live decision rule")
    vmax = cm.max() if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > vmax / 2 else "black")
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    try:
        evaluate(load_config(a.config))
    except (FileNotFoundError, ValueError) as e:
        print(f"Cannot evaluate: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
