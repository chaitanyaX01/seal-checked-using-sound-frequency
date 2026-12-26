"""Load the trained model and classify one recorded take.

    python -m ml.predict path/to/recording.wav

Results: SEALED, LOOSE, UNSEALED or UNKNOWN (with the reason). UNKNOWN is
returned when the stimulus was not heard clearly, the sound is unlike the training data,
confidence is low, or SEALED has not been validated on held-out sessions.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from audio.audio_processing import load_wav
from config_loader import load_config, model_dir
from ml.dataset import features_for_audio
from ml.model import UNKNOWN, Decision, decide, load_bundle, load_validation

DISPLAY = {
    "sealed": ("BOTTLE PROPERLY SEALED", "green"),
    "loose": ("BOTTLE NOT PROPERLY SEALED", "yellow"),
    "unsealed": ("BOTTLE UNSEALED", "red"),
    UNKNOWN: ("UNKNOWN - CHECK BOTTLE MANUALLY", "gray"),
}


class Predictor:
    def __init__(self, cfg: dict[str, Any], mdir: Path | None = None) -> None:
        self.cfg = cfg
        self.dir = mdir or model_dir(cfg)
        self.bundle = load_bundle(self.dir)
        self.validation = load_validation(self.dir)
        if self.validation and self.validation.get("model_id") != self.bundle.get("model_id"):
            self.validation = None  # report belongs to an older model
        # Feature/event settings must match the ones the model was trained with.
        self.model_cfg = dict(cfg)
        for k in ("audio", "event", "features", "measurement"):
            if k in self.bundle.get("config", {}):
                self.model_cfg[k] = self.bundle["config"][k]
        self.classes: list[str] = self.bundle["classes"]
        self.feature_names: list[str] = self.bundle["feature_names"]
        self.noise_profile: np.ndarray | None = None
        self.floor_db: float | None = None

    @property
    def sample_rate(self) -> int:
        return int(self.bundle["sample_rate"])

    def describe(self) -> dict[str, Any]:
        return {
            "model_id": self.bundle["model_id"], "model": self.bundle["model_name"],
            "trained_at": self.bundle["trained_at"], "classes": self.classes,
            "n_train": self.bundle.get("n_train"), "n_test": self.bundle.get("n_test"),
            "validated": bool(self.validation), "validation": self.validation,
        }

    def predict_features(self, feats: dict[str, float], enforce_validation: bool = True) -> Decision:
        x = np.array([[feats.get(n, 0.0) for n in self.feature_names]], dtype=float)
        probs = self.bundle["model"].predict_proba(x)[0]
        ood = self.bundle["ood"]
        dist = float(ood.distance(x)[0])
        return decide(probs, self.classes, self.cfg["decision"], dist, ood.threshold_,
                      self.validation, enforce_validation)

    @property
    def mode(self) -> str:
        return self.bundle.get("measurement_mode", "event")

    def predict_take(self, x: np.ndarray, sr: int, excite_mask: np.ndarray | None,
                     session_id: str | None = None, enforce_validation: bool = True) -> Decision:
        """Classifies one take in the mode the model was trained for."""
        if self.mode != "chamber":
            return self.predict_audio(x, sr, enforce_validation)
        if sr != self.sample_rate:
            return Decision(UNKNOWN, 0.0, {}, f"sample rate {sr} Hz differs from the model's {self.sample_rate} Hz")
        from audio.chamber import chamber_features
        from ml.dataset import session_references

        ref = None
        if self.model_cfg.get("measurement", {}).get("use_reference"):
            refs = session_references(self.model_cfg)
            ref = refs.get(session_id or "") or refs.get("*")
            if ref is None:
                return Decision(UNKNOWN, 0.0, {}, "no empty-chamber reference take recorded")
        feats, info = chamber_features(x, sr, excite_mask if excite_mask is not None else np.zeros(len(x), bool),
                                       self.model_cfg, ref)
        if feats is None:
            return Decision(UNKNOWN, 0.0, {}, info.get("problem", "stimulus not heard"), extra={"quality": info})
        d = self.predict_features(feats, enforce_validation)
        d.extra = {"quality": info, "features": feats}
        return d

    def predict_audio(self, x: np.ndarray, sr: int, enforce_validation: bool = True) -> Decision:
        if sr != self.sample_rate:
            return Decision(UNKNOWN, 0.0, {}, f"sample rate {sr} Hz differs from the model's {self.sample_rate} Hz")
        feats, info = features_for_audio(x, sr, self.model_cfg, self.noise_profile, self.floor_db)
        if feats is None:
            return Decision(UNKNOWN, 0.0, {}, "no tightening sound detected (a missing cap may make no sound: "
                                              "check the bottle)", extra={"event": info})
        d = self.predict_features(feats, enforce_validation)
        d.extra = {"event": info, "features": feats}
        return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", nargs="+")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    try:
        pred = Predictor(cfg)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    from ml.dataset import load_mask

    for w in a.wav:
        x, sr = load_wav(w)
        d = pred.predict_take(x, sr, load_mask(Path(w), len(x)))
        text, _ = DISPLAY[d.label]
        probs = ", ".join(f"{k} {v:.0%}" for k, v in d.probabilities.items())
        print(f"{w}: {text}  confidence={d.confidence:.0%}  [{probs}]  {'' if d.reason == 'ok' else d.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
