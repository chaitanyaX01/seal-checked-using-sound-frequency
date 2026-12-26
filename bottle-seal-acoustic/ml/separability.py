"""Are the classes acoustically distinguishable in YOUR recordings?

    python -m ml.separability

Run this after collecting data and before trusting any model. It answers,
using only real recordings and session-grouped cross-validation:
  * which features differ between classes (Kruskal-Wallis test per feature)
  * how well each PAIR of classes can be told apart (sealed vs loose is the
    hard, important one)
  * a 2-D LDA picture of the classes
and writes results/separability_report.md with an honest verdict and
suggestions when a pair cannot be separated.

The verdict bands (0.90 / 0.75 balanced accuracy) are rules of thumb for a
prototype, not validated standards.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config_loader import load_config, project_path
from ml.dataset import CLASS_LABELS, build_feature_table, feature_columns, load_metadata
from ml.model import make_model

SUGGESTIONS = [
    "Keep the microphone, foam and buzzer fixed in the chamber; start a new session whenever they move.",
    "Record in a quieter place or add foam around the inspection area; record more background takes.",
    "Place the bottle in exactly the same spot and close the chamber the same way every take; record more sessions per class.",
    "Replace the fixed-tone active buzzer with a passive piezo disc or small speaker and use a sweep stimulus (measurement.stimulus: sweep).",
    "Raise the sample rate (CFG RATE=32000 or 48000) if useful energy appears near the top of the spectrum.",
    "Add a second sensing method (torque driver, cap-height/angle camera check) for the final seal decision.",
]


def pairwise_separability(table: pd.DataFrame, feats: list[str], group_col: str, seed: int = 42
                          ) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    labels = [c for c in CLASS_LABELS if (table["label"] == c).any()]
    for a, b in itertools.combinations(labels, 2):
        d = table[table["label"].isin([a, b])]
        y = d["label"].values
        g = d[group_col].astype(str).values
        k = min(5, min(len(set(g[y == c])) for c in (a, b)))
        key = f"{a} vs {b}"
        if k < 2:
            out[key] = {"balanced_accuracy": None, "folds": 0, "n": int(len(d)),
                        "verdict": f"not testable yet: need takes from 2+ {group_col.replace('_id', '')}s per class"}
            continue
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        scores = []
        for tr, va in cv.split(d[feats].values, y, g):
            if len(set(y[tr])) < 2 or len(set(y[va])) < 2:
                continue
            m = make_model("random_forest", seed).fit(d[feats].values[tr], y[tr])
            scores.append(balanced_accuracy_score(y[va], m.predict(d[feats].values[va])))
        if not scores:
            out[key] = {"balanced_accuracy": None, "folds": 0, "n": int(len(d)), "verdict": "not testable yet"}
            continue
        ba = float(np.mean(scores))
        if ba >= 0.90:
            v = "clearly separable in these recordings"
        elif ba >= 0.75:
            v = "partly separable: expect a noticeable error rate"
        else:
            v = "NOT reliably separable with the current setup"
        out[key] = {"balanced_accuracy": ba, "std": float(np.std(scores)), "folds": len(scores),
                    "n": int(len(d)), "verdict": v}
    return out


def feature_tests(table: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    rows = []
    groups = [table[table["label"] == c] for c in CLASS_LABELS if (table["label"] == c).any()]
    for f in feats:
        vals = [g[f].values for g in groups]
        if len(vals) < 2 or all(np.ptp(v) == 0 for v in vals):
            continue
        try:
            h, p = stats.kruskal(*vals)
        except ValueError:
            continue
        row = {"feature": f, "H": float(h), "p_value": float(p)}
        for c, g in zip([c for c in CLASS_LABELS if (table["label"] == c).any()], groups):
            row[f"median_{c}"] = float(np.median(g[f]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("H", ascending=False).reset_index(drop=True)


def lda_plot(table: pd.DataFrame, feats: list[str], out_png) -> str | None:
    labels = table["label"].values
    if len(set(labels)) < 3 or len(table) < 6:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=2)).fit_transform(
        table[feats].values, labels)
    colors = {"sealed": "#16a34a", "loose": "#eab308", "unsealed": "#dc2626"}
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    for c in CLASS_LABELS:
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=22, alpha=0.8, label=f"{c} (n={m.sum()})", color=colors[c])
    ax.set(title="LDA projection of all takes (optimistic: fitted on all data)", xlabel="LD1", ylabel="LD2")
    ax.legend()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return str(out_png)


def analyze(cfg: dict[str, Any], group_by: str = "session", log: Callable[[str], None] = print) -> dict[str, Any]:
    table, skipped = build_feature_table(cfg, load_metadata(cfg))
    if table.empty:
        raise ValueError("No usable recordings yet. Record data first.")
    feats = feature_columns(table)
    group_col = "session_id" if group_by == "session" else "bottle_id"
    counts = table["label"].value_counts().to_dict()
    pairs = pairwise_separability(table, feats, group_col, int(cfg["model"].get("random_state", 42)))
    ft = feature_tests(table, feats)
    res = project_path(cfg, "results")
    res.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    png = lda_plot(table, feats, res / f"lda_{stamp}.png")
    ft.to_csv(res / f"feature_tests_{stamp}.csv", index=False)

    weak = [k for k, v in pairs.items() if v["balanced_accuracy"] is not None and v["balanced_accuracy"] < 0.9]
    lines = [f"# Separability report ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"Usable takes: {counts}. Skipped: {len(skipped)}.",
             f"Cross-validation grouped by **{group_by}** (a {group_by} is never in both train and validation).", "",
             "## Can each pair of classes be told apart?", "",
             "| Pair | Balanced accuracy | Verdict |", "|---|---|---|"]
    for k, v in pairs.items():
        ba = "n/a" if v["balanced_accuracy"] is None else f"{v['balanced_accuracy']:.2f} ± {v.get('std', 0):.2f}"
        lines.append(f"| {k} | {ba} | {v['verdict']} |")
    lines += ["", "Bands (rules of thumb, not standards): >= 0.90 clear, 0.75-0.90 partial, < 0.75 not reliable.",
              "", "## Features that differ most between classes (Kruskal-Wallis)", ""]
    lines.append("| Feature | H | p | " + " | ".join(f"median {c}" for c in CLASS_LABELS if f"median_{c}" in ft) + " |")
    lines.append("|---" * (3 + sum(f"median_{c}" in ft for c in CLASS_LABELS)) + "|")
    for r in ft.head(12).to_dict("records"):
        meds = " | ".join(f"{r[f'median_{c}']:.4g}" for c in CLASS_LABELS if f"median_{c}" in r)
        lines.append(f"| {r['feature']} | {r['H']:.1f} | {r['p_value']:.2g} | {meds} |")
    lines += ["", "A small p-value means the feature's distribution differs between classes in this data; it does "
                  "not by itself mean single takes can be classified reliably (see the pair table).", ""]
    if png:
        lines += [f"![LDA]({png})", ""]
    lines += ["## Limitations", "",
              "- The chamber response does not measure sealing torque. These results only show whether the "
              "*recorded responses* differ between classes.",
              "- With a fixed-tone buzzer the chamber is probed at one frequency only.",
              "- Results hold only for the bottle type, cap, chamber arrangement and room used here.", ""]
    if weak:
        lines += [f"## Suggested improvements (weak pairs: {', '.join(weak)})", ""] + [f"- {s}" for s in SUGGESTIONS]
    report_path = res / f"separability_report_{stamp}.md"
    report_path.write_text("\n".join(lines))
    out = {"counts": counts, "pairs": pairs, "top_features": ft.head(12).to_dict("records"),
           "lda_png": png, "report": str(report_path), "skipped": skipped}
    (res / f"separability_{stamp}.json").write_text(json.dumps(out, indent=2, default=str))
    for k, v in pairs.items():
        ba = "n/a" if v["balanced_accuracy"] is None else f"{v['balanced_accuracy']:.2f}"
        log(f"{k:22s} balanced accuracy {ba:>5s}  -> {v['verdict']}")
    log(f"Report: {report_path}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--group-by", choices=["session", "bottle"], default="session")
    a = ap.parse_args(argv)
    try:
        analyze(load_config(a.config), a.group_by)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
