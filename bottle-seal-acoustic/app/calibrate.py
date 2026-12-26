"""Calibration: measure the room, then check whether the classes are separable.

Step 1 - room noise (needs background takes, see the recording guide):
    python -m app.calibrate noise
    python -m app.calibrate noise --record 5 --takes 3 --session S01   # record them now

Step 2 - event detection check on your labelled takes:
    python -m app.calibrate events

Step 3 - separability of sealed / loose / unsealed:
    python -m app.calibrate analyze

Results go to data/processed/calibration.json and results/. config.yaml is
never edited automatically: the tool prints the value to put there.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from audio.audio_processing import (detect_events, frame_energy_db, load_wav, noise_profile, preprocess)
from config_loader import load_config, project_path
from ml.dataset import CLASS_LABELS, add_recording, calibrated_floor_db, load_metadata

CALIBRATION_FILE = "calibration.json"
NOISE_PROFILE_FILE = "noise_profile.npy"


def load_calibration(cfg: dict[str, Any]) -> dict[str, Any] | None:
    p = project_path(cfg, "processed") / CALIBRATION_FILE
    return json.loads(p.read_text()) if p.exists() else None


def load_noise_profile(cfg: dict[str, Any]) -> np.ndarray | None:
    p = project_path(cfg, "processed") / NOISE_PROFILE_FILE
    return np.load(p) if p.exists() else None


def calibrate_noise(cfg: dict[str, Any]) -> dict[str, Any]:
    meta = load_metadata(cfg)
    bg = meta[meta["label"] == "background"]
    if bg.empty:
        raise ValueError("No background takes yet. Record some: python -m app.calibrate noise --record 5 --takes 3")
    root = Path(cfg["_root"])
    frame_ms = float(cfg["event"].get("frame_ms", 20))
    levels, profiles, sr0 = [], [], None
    for f in bg["file"]:
        x, sr = load_wav(root / f)
        sr0 = sr0 or sr
        if sr != sr0:
            continue
        y = preprocess(x, sr, {**cfg, "audio": {**cfg["audio"], "noise_reduction": False}})
        e_take = frame_energy_db(y, sr, frame_ms)
        skip = int(np.ceil(float(cfg["event"].get("ignore_first_s", 0.0)) * 1000 / frame_ms))
        levels.append(e_take[skip:])
        profiles.append(noise_profile(y, sr, int(cfg["features"]["n_fft"])))
    e = np.concatenate(levels)
    floor = float(np.median(e))
    p99 = float(np.percentile(e, 99))
    p999 = float(np.percentile(e, 99.9))
    # threshold must sit above the loudest normal background bursts
    recommended = float(np.ceil(max(8.0, (p999 - floor) + 4.0)))
    cal = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sample_rate": sr0,
        "background_takes": int(len(bg)),
        "background_seconds": float(len(e) * frame_ms / 1000),
        "noise_floor_db": floor,
        "noise_p99_db": p99,
        "noise_p999_db": p999,
        "recommended_threshold_db_above_floor": recommended,
    }
    out = project_path(cfg, "processed")
    out.mkdir(parents=True, exist_ok=True)
    (out / CALIBRATION_FILE).write_text(json.dumps(cal, indent=2))
    np.save(out / NOISE_PROFILE_FILE, np.mean(profiles, axis=0))
    print(f"Background: {cal['background_seconds']:.0f} s from {len(bg)} takes")
    print(f"Noise floor {floor:.1f} dBFS, 99th pct {p99:.1f}, 99.9th pct {p999:.1f}")
    cur = float(cfg["event"]["threshold_db_above_floor"])
    print(f"Recommended event threshold: {recommended:.0f} dB above floor (config.yaml now: {cur:g})")
    if abs(recommended - cur) >= 2:
        print(f"  -> edit config.yaml: event.threshold_db_above_floor: {recommended:.0f}")
    print(f"Saved {out / CALIBRATION_FILE} and {NOISE_PROFILE_FILE}")
    return cal


def check_chamber(cfg: dict[str, Any]) -> dict[str, Any]:
    """Chamber mode: did every take hear the buzzer clearly, and how consistent is it?"""
    from audio.chamber import take_quality
    from ml.dataset import load_mask

    meta = load_metadata(cfg)
    root = Path(cfg["_root"])
    res: dict[str, Any] = {}
    need = float(cfg.get("measurement", {}).get("min_stimulus_snr_db", 15))
    for lab in CLASS_LABELS + ("reference",):
        d = meta[meta["label"] == lab]
        q = []
        for f in d["file"]:
            x, sr = load_wav(root / f)
            q.append(take_quality(x, sr, load_mask(root / f, len(x))))
        ok = [v for v in q if v["bursts"] and v["snr_db"] >= need]
        lv = [v["stimulus_db"] for v in ok]
        res[lab] = {"takes": len(q), "usable": len(ok),
                    "stimulus_db_mean": float(np.mean(lv)) if lv else None,
                    "stimulus_db_spread": float(np.std(lv)) if lv else None}
        extra = f", stimulus {np.mean(lv):.1f} dBFS ± {np.std(lv):.1f}" if lv else ""
        print(f"{lab:10s} usable {len(ok)}/{len(q)}{extra}")
    return res


def check_events(cfg: dict[str, Any]) -> dict[str, Any]:
    from ml.dataset import measurement_mode

    if measurement_mode(cfg) == "chamber":
        return check_chamber(cfg)
    meta = load_metadata(cfg)
    root = Path(cfg["_root"])
    res: dict[str, Any] = {}
    for lab in CLASS_LABELS + ("background",):
        d = meta[meta["label"] == lab]
        n = len(d)
        hits, snrs, durs = 0, [], []
        for f in d["file"]:
            x, sr = load_wav(root / f)
            y = preprocess(x, sr, cfg)
            ev = detect_events(y, sr, cfg["event"], calibrated_floor_db(cfg))
            if ev:
                hits += 1
                best = max(ev, key=lambda e: e.peak_db)
                snrs.append(best.peak_db - best.floor_db)
                durs.append(best.duration / sr)
        res[lab] = {"takes": n, "with_event": hits, "median_snr_db": float(np.median(snrs)) if snrs else None,
                    "median_event_s": float(np.median(durs)) if durs else None}
        rate = f"{hits}/{n}" if n else "0/0"
        extra = f", median SNR {res[lab]['median_snr_db']:.1f} dB, length {res[lab]['median_event_s']:.2f} s" \
            if snrs else ""
        print(f"{lab:10s} event found in {rate}{extra}")
    if res["background"]["takes"] and res["background"]["with_event"]:
        print("!! Events were 'found' in background-only takes: raise event.threshold_db_above_floor "
              "or make the room quieter (run: python -m app.calibrate noise).")
    for lab in CLASS_LABELS:
        r = res[lab]
        if r["takes"] and r["with_event"] < r["takes"]:
            print(f"!! {r['takes'] - r['with_event']} {lab} takes have no detectable event; they are skipped "
                  f"in training. For 'unsealed' with no cap this is expected (no tightening sound).")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["noise", "events", "analyze"])
    ap.add_argument("--record", type=float, default=0.0, help="(noise) record background takes of N seconds first")
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--session", default="CAL")
    ap.add_argument("--port", default=None)
    ap.add_argument("--group-by", choices=["session", "bottle"], default="session")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    try:
        if a.step == "noise":
            if a.record > 0:
                from app.common import connect, record_take

                link = connect(cfg, a.port)
                try:
                    link.start_stream()
                    for i in range(a.takes):
                        input(f"Background take {i + 1}/{a.takes}: keep the area quiet as during normal use, "
                              f"press Enter...")
                        t = record_take(link, cfg, fixed_seconds=a.record)
                        row = add_recording(cfg, t.audio, t.sample_rate, "background", a.session, "none",
                                            bytes_per_sample=t.bytes_per_sample, verification="calibration",
                                            buzzer_frames=t.buzzer_frames, frame_gaps=t.frame_gaps)
                        print(f"  saved {row['file']}")
                finally:
                    link.close()
            calibrate_noise(cfg)
        elif a.step == "events":
            check_events(cfg)
        else:
            from ml.separability import analyze

            analyze(cfg, a.group_by)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
