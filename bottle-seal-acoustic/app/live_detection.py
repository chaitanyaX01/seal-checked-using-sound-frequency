"""Live bottle inspection from the terminal.

Chamber method: put the capped bottle in the chamber, close it, press Enter.
The buzzer plays its bursts, the microphone records the response, the
model gives SEALED / LOOSE / UNSEALED / UNKNOWN, then the buzzer signals the
result (after the measurement has ended, so it is never measured).

    python -m app.live_detection              # Enter -> buzzer bursts -> result
    python -m app.live_detection --no-buzzer  # no result beeps

Every inspection is logged to results/detection_history.csv and its audio
saved under recordings/live/ for review (these are NOT added to training
data; label and copy them yourself if you verify the bottle).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from app.calibrate import load_calibration, load_noise_profile
from app.common import connect, record_take
from audio.audio_processing import save_wav
from audio.chamber import excite_segments, measure
from config_loader import load_config, project_path
from ml.model import Decision
from ml.predict import DISPLAY, Predictor

COLORS = {"green": "\033[42;30m", "yellow": "\033[43;30m", "red": "\033[41;97m", "gray": "\033[47;30m"}
RESET = "\033[0m"
HISTORY_FIELDS = ["time", "result", "confidence", "p_sealed", "p_loose", "p_unsealed", "reason", "top_class",
                  "audio_file", "model_id", "mode"]


def log_history(cfg: dict[str, Any], d: Decision, audio_file: str, model_id: str, mode: str) -> dict[str, Any]:
    path = project_path(cfg, "results") / "detection_history.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    row = {"time": datetime.now().isoformat(timespec="seconds"), "result": d.label,
           "confidence": round(d.confidence, 4),
           **{f"p_{c}": round(d.probabilities.get(c, 0.0), 4) for c in ("sealed", "loose", "unsealed")},
           "reason": d.reason, "top_class": d.top_class, "audio_file": audio_file, "model_id": model_id,
           "mode": mode}
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def pattern_seconds(cfg: dict[str, Any], label: str) -> float:
    steps = (cfg.get("buzzer", {}).get("patterns", {}) or {}).get(label.upper(), [600])
    return sum(steps) / 1000.0 + float(cfg["audio"].get("buzzer_guard_ms", 300)) / 1000.0 + 0.1


def show(d: Decision) -> None:
    text, color = DISPLAY[d.label]
    probs = "  ".join(f"{k}: {v:.0%}" for k, v in d.probabilities.items())
    print(f"\n   {COLORS[color]}  {text}  {RESET}   confidence {d.confidence:.0%}")
    if probs:
        print(f"   model probabilities  {probs}")
    if d.reason != "ok":
        print(f"   reason: {d.reason}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", action="store_true", help="trigger on sound instead of Enter")
    ap.add_argument("--no-buzzer", action="store_true")
    ap.add_argument("--session", default=None, help="session id (chooses its reference takes if used)")
    ap.add_argument("--port", default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)

    try:
        pred = Predictor(cfg)
    except FileNotFoundError as e:
        print(e)
        return 2
    info = pred.describe()
    print(f"Model {info['model']} ({info['model_id']}), trained {info['trained_at']}")
    if not info["validated"]:
        print("!! Model not validated on held-out sessions: SEALED will be reported as UNKNOWN. Run: python -m ml.evaluate")
    cal = load_calibration(cfg)
    floor = cal["noise_floor_db"] if cal else None
    pred.noise_profile = load_noise_profile(cfg)
    if a.auto and pred.mode == "chamber":
        print("--auto is for the event method; in the chamber method each measurement starts with Enter.")
        return 2
    if a.auto and floor is None:
        print("Auto mode needs a calibrated noise floor first: python -m app.calibrate noise")
        return 2

    link = connect(cfg, a.port)
    print(f"Connected on {link.status.port}")
    live_dir = project_path(cfg, "recordings") / "live"
    try:
        link.start_stream()
        while True:
            mask = None
            if pred.mode == "chamber":
                cmd = input("\nPut the bottle in the chamber, close it, press Enter (q = quit): ").strip().lower()
                if cmd == "q":
                    break
                print("   measuring... hands off")
                ct = measure(link, cfg)
                d = pred.predict_take(ct.audio, ct.sample_rate, ct.excite_mask, a.session)
                take_audio, take_sr, mask = ct.audio, ct.sample_rate, ct.excite_mask
            elif a.auto:
                print("\nListening... tighten a cap (Ctrl+C to quit)")
                ev = dict(cfg["event"])
                ev["max_capture_s"] = 30.0
                take = record_take(link, {**cfg, "event": ev}, auto_stop=True, floor_db=floor)
                if take.stopped_by == "max time":
                    continue  # nothing happened: re-arm silently
            else:
                cmd = input("\nPress Enter, then tighten the cap (q = quit): ").strip().lower()
                if cmd == "q":
                    break
                take = record_take(link, cfg, auto_stop=True, floor_db=floor)
            if pred.mode != "chamber":
                d = pred.predict_audio(take.audio, take.sample_rate)
                take_audio, take_sr = take.audio, take.sample_rate
            show(d)
            name = f"live_{datetime.now():%Y%m%d-%H%M%S}_{d.label}.wav"
            segs = excite_segments(mask) if mask is not None else []
            save_wav(live_dir / name, take_audio, take_sr, metadata={"excite_segments": segs, "result": d.label})
            log_history(cfg, d, str(Path("recordings/live") / name), info["model_id"], "auto" if a.auto else "operator")
            if not a.no_buzzer:
                try:
                    link.buzz(d.label)
                except Exception as e:  # noqa: BLE001
                    print(f"   buzzer command failed: {e}")
                time.sleep(pattern_seconds(cfg, d.label))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        try:
            link.stop_stream()
        except Exception:  # noqa: BLE001
            pass
        link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
