"""Dataset bookkeeping: saving takes, the metadata table, features and splits.

Layout
    data/raw/<label>/<label>_<session>_<bottle>_<timestamp>_<id>.wav   (+ .json sidecar)
    data/metadata.csv        one row per take (the source of truth for labels)
    data/features/features.csv   cached feature vectors

Labels: sealed, loose, unsealed (classifier classes) and background
(room noise only: used for calibration and noise profiles, not as a class).

Recordings are never deleted or overwritten by this code. A bad take is
marked `excluded=1` with a reason, and the WAV stays on disk.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audio.audio_processing import extract_event, load_wav, preprocess, save_wav
from audio.feature_extraction import extract_features
from config_loader import project_path

CLASS_LABELS = ("sealed", "loose", "unsealed")
ALL_LABELS = CLASS_LABELS + ("reference", "background")
# reference  = chamber closed with NO bottle (optional, checks the buzzer/mic drift)
# background = no stimulus at all (event mode only)


def measurement_mode(cfg: dict[str, Any]) -> str:
    """'chamber' (buzzer plays, mic records the response) or 'event' (listen for a tightening)."""
    return str(cfg.get("measurement", {}).get("mode", "chamber"))

METADATA_COLUMNS = [
    "file", "label", "session_id", "bottle_id", "bottle_type", "cap_type", "operator",
    "recorded_at", "sample_rate", "bytes_per_sample", "duration_s", "event_detected",
    "event_start_s", "event_end_s", "snr_db", "buzzer_frames", "frame_gaps",
    "mic_distance_cm", "verification", "notes", "excluded", "exclude_reason",
    "stimulus", "bursts", "stimulus_db", "ambient_db",
]

_SAFE = re.compile(r"[^A-Za-z0-9-]+")


def safe_token(s: str, default: str = "na") -> str:
    s = _SAFE.sub("-", str(s).strip()).strip("-")
    return s[:40] or default


def new_recording_path(raw_dir: Path, label: str, session_id: str, bottle_id: str,
                       when: datetime | None = None) -> Path:
    """Unique file name; also guaranteed not to exist yet."""
    if label not in ALL_LABELS:
        raise ValueError(f"label must be one of {ALL_LABELS}, got {label!r}")
    when = when or datetime.now()
    for _ in range(100):
        name = (f"{label}_{safe_token(session_id)}_{safe_token(bottle_id)}_"
                f"{when:%Y%m%d-%H%M%S}_{uuid.uuid4().hex[:6]}.wav")
        p = raw_dir / label / name
        if not p.exists():
            return p
    raise RuntimeError("could not create a unique file name")


def calibrated_floor_db(cfg: dict[str, Any]) -> float | None:
    """Room noise floor measured by `app.calibrate noise`, if it exists and is enabled.

    Using the measured room floor (instead of estimating it from each take)
    matters when the tightening sound fills most of the take: then the take's
    own quiet part is the tightening itself and nothing looks like an event.
    """
    if not cfg.get("event", {}).get("use_calibrated_floor", True):
        return None
    p = project_path(cfg, "processed") / "calibration.json"
    if not p.exists():
        return None
    return float(json.loads(p.read_text())["noise_floor_db"])


def _metadata_path(cfg: dict[str, Any]) -> Path:
    return project_path(cfg, "metadata")


def add_recording(cfg: dict[str, Any], audio: np.ndarray, sr: int, label: str, session_id: str,
                  bottle_id: str, *, bytes_per_sample: int | None = None, bottle_type: str = "",
                  cap_type: str = "", operator: str = "", mic_distance_cm: str = "", verification: str = "",
                  notes: str = "",
                  buzzer_frames: int = 0, frame_gaps: int = 0, excite_mask: np.ndarray | None = None,
                  stimulus: str = "") -> dict[str, Any]:
    """Saves a WAV + JSON sidecar and appends a row to metadata.csv.

    excite_mask: per-sample "stimulus playing" flags of a chamber take; the
    burst positions are stored in the sidecar so features can be recomputed.
    """
    raw_dir = project_path(cfg, "raw")
    now = datetime.now()
    path = new_recording_path(raw_dir, label, session_id, bottle_id, now)

    event_info: dict[str, Any] = {}
    quality: dict[str, Any] = {}
    segments: list[tuple[int, int]] = []
    if excite_mask is not None:
        from audio.chamber import excite_segments, take_quality

        segments = excite_segments(excite_mask)
        quality = take_quality(audio, sr, excite_mask)
    elif label != "background":
        y = preprocess(audio, sr, cfg)
        seg, event_info = extract_event(y, sr, cfg["event"], calibrated_floor_db(cfg))
        event_info["detected"] = seg is not None

    row = {
        "file": str(path.relative_to(Path(cfg["_root"]))),
        "label": label,
        "session_id": session_id,
        "bottle_id": bottle_id,
        "bottle_type": bottle_type,
        "cap_type": cap_type,
        "operator": operator,
        "recorded_at": now.isoformat(timespec="seconds"),
        "sample_rate": sr,
        "bytes_per_sample": bytes_per_sample or "",
        "duration_s": round(len(audio) / sr, 3),
        "event_detected": int(bool(event_info.get("detected"))) if label != "background" else "",
        "event_start_s": round(event_info.get("start_s", 0.0), 3) if event_info.get("detected") else "",
        "event_end_s": round(event_info.get("end_s", 0.0), 3) if event_info.get("detected") else "",
        "snr_db": round(event_info.get("snr_db", 0.0), 1) if event_info.get("detected") else "",
        "buzzer_frames": buzzer_frames,
        "frame_gaps": frame_gaps,
        "mic_distance_cm": mic_distance_cm,
        "verification": verification,
        "notes": notes,
        "excluded": 0,
        "exclude_reason": "",
        "stimulus": stimulus,
        "bursts": quality.get("bursts", ""),
        "stimulus_db": round(quality["stimulus_db"], 1) if quality else "",
        "ambient_db": round(quality["ambient_db"], 1) if quality else "",
    }
    if quality:
        row["snr_db"] = round(quality["snr_db"], 1)
    sidecar = dict(row)
    sidecar["excite_segments"] = segments
    sidecar["settings"] = {
        "audio": cfg.get("audio", {}),
        "event": cfg.get("event", {}),
        "measurement": cfg.get("measurement", {}),
        "wav_subtype": "PCM_24",
    }
    save_wav(path, audio, sr, metadata=sidecar)
    append_metadata_row(cfg, row)
    return row


def append_metadata_row(cfg: dict[str, Any], row: dict[str, Any]) -> None:
    mp = _metadata_path(cfg)
    mp.parent.mkdir(parents=True, exist_ok=True)
    new = not mp.exists()
    with open(mp, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=METADATA_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def load_metadata(cfg: dict[str, Any], include_excluded: bool = False, check_files: bool = True) -> pd.DataFrame:
    mp = _metadata_path(cfg)
    if not mp.exists():
        return pd.DataFrame(columns=METADATA_COLUMNS)
    df = pd.read_csv(mp, dtype=str, keep_default_na=False)
    for c in METADATA_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df["excluded"] = df["excluded"].replace("", "0").astype(int)
    if check_files:
        root = Path(cfg["_root"])
        df["missing"] = ~df["file"].map(lambda p: (root / p).exists())
    if not include_excluded:
        df = df[df["excluded"] == 0]
    return df.reset_index(drop=True)


def set_excluded(cfg: dict[str, Any], file: str, excluded: bool, reason: str = "") -> None:
    """Marks a take as excluded (or re-includes it). The WAV is not touched."""
    mp = _metadata_path(cfg)
    df = pd.read_csv(mp, dtype=str, keep_default_na=False)
    if file not in set(df["file"]):
        raise KeyError(f"{file} is not in {mp}")
    df.loc[df["file"] == file, "excluded"] = "1" if excluded else "0"
    df.loc[df["file"] == file, "exclude_reason"] = reason if excluded else ""
    df.to_csv(mp, index=False)


def class_counts(cfg: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Takes, sessions and bottles per label (excluded takes not counted)."""
    df = load_metadata(cfg, check_files=False)
    out = {}
    for lab in ALL_LABELS:
        d = df[df["label"] == lab]
        out[lab] = {"takes": int(len(d)), "sessions": int(d["session_id"].nunique()),
                    "bottles": int(d["bottle_id"].nunique())}
    return out


# ------------------------------------------------------------------ features
def _feature_cfg_hash(cfg: dict[str, Any]) -> str:
    relevant = {k: cfg.get(k) for k in ("features", "event", "measurement")}
    relevant["highpass_hz"] = cfg.get("audio", {}).get("highpass_hz")
    relevant["noise_reduction"] = cfg.get("audio", {}).get("noise_reduction")
    relevant["floor_db"] = calibrated_floor_db(cfg)
    return hashlib.sha1(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()[:12]


def features_for_audio(x: np.ndarray, sr: int, cfg: dict[str, Any], noise_profile: np.ndarray | None = None,
                       floor_db: float | None = None) -> tuple[dict[str, float] | None, dict[str, Any]]:
    """Pre-process -> find the event -> features. (None, info) when there is no event."""
    if noise_profile is None and cfg.get("audio", {}).get("noise_reduction"):
        npf = project_path(cfg, "processed") / "noise_profile.npy"
        if not npf.exists():
            raise FileNotFoundError("audio.noise_reduction is on but there is no noise profile yet: "
                                    "run python -m app.calibrate noise")
        noise_profile = np.load(npf)
    y = preprocess(x, sr, cfg, noise_profile)
    if floor_db is None:
        floor_db = calibrated_floor_db(cfg)
    seg, info = extract_event(y, sr, cfg["event"], floor_db)
    if seg is None:
        return None, info
    return extract_features(seg, sr, cfg), info


def load_mask(wav_path: Path, n: int) -> np.ndarray:
    """Rebuilds the per-sample stimulus mask from a take's JSON sidecar."""
    side = wav_path.with_suffix(".json")
    mask = np.zeros(n, bool)
    if side.exists():
        for s, e in json.loads(side.read_text()).get("excite_segments", []):
            mask[int(s):int(e)] = True
    return mask


def session_references(cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Empty-chamber reference profile per session (plus '*' = all sessions)."""
    from audio.chamber import reference_profile

    md = load_metadata(cfg)
    md = md[md["label"] == "reference"]
    root = Path(cfg["_root"])
    out: dict[str, dict[str, float]] = {}
    groups = {s: g for s, g in md.groupby("session_id")}
    groups["*"] = md
    for s, g in groups.items():
        takes = []
        for f in g["file"]:
            x, sr = load_wav(root / f)
            takes.append((x, sr, load_mask(root / f, len(x))))
        prof = reference_profile(takes, cfg) if takes else None
        if prof:
            out[s] = prof
    return out


def features_for_file(cfg: dict[str, Any], path: Path, session_id: str | None = None,
                      refs: dict[str, dict[str, float]] | None = None
                      ) -> tuple[dict[str, float] | None, dict[str, Any]]:
    """Features of a saved take, in the configured measurement mode."""
    x, sr = load_wav(path)
    if measurement_mode(cfg) == "chamber":
        from audio.chamber import chamber_features

        ref = None
        if refs is not None:
            ref = refs.get(session_id or "") or refs.get("*")
            if ref is None:
                return None, {"problem": "no empty-chamber reference take recorded yet (measurement.use_reference)",
                              "sample_rate": sr}
        feats, info = chamber_features(x, sr, load_mask(path, len(x)), cfg, ref)
    else:
        feats, info = features_for_audio(x, sr, cfg)
    info["sample_rate"] = sr
    return feats, info


def build_feature_table(cfg: dict[str, Any], df: pd.DataFrame | None = None, use_cache: bool = True,
                        progress=None) -> tuple[pd.DataFrame, list[str]]:
    """Feature table for the labelled takes (one row per take with an event).

    Returns (table, skipped_messages). Table columns: file, label, session_id,
    bottle_id + one column per feature.
    """
    if df is None:
        df = load_metadata(cfg)
    df = df[df["label"].isin(CLASS_LABELS)]
    root = Path(cfg["_root"])
    cache_path = project_path(cfg, "features") / "features.csv"
    h = _feature_cfg_hash(cfg)
    cache: dict[str, dict[str, Any]] = {}
    if use_cache and cache_path.exists():
        c = pd.read_csv(cache_path)
        c = c[c["cfg_hash"] == h]
        cache = {r["file"]: r for r in c.to_dict("records")}

    refs = session_references(cfg) if measurement_mode(cfg) == "chamber" and \
        cfg.get("measurement", {}).get("use_reference") else None
    rows, skipped = [], []
    for i, r in enumerate(df.to_dict("records")):
        if progress:
            progress(i, len(df), r["file"])
        if r["file"] in cache:
            rows.append(cache[r["file"]])
            continue
        p = root / r["file"]
        if not p.exists():
            skipped.append(f"{r['file']}: file missing")
            continue
        feats, info = features_for_file(cfg, p, r.get("session_id"), refs)
        if feats is None:
            skipped.append(f"{r['file']}: {info.get('problem', 'no tightening event above the noise floor')}")
            continue
        sr = info["sample_rate"]
        row = {"file": r["file"], "label": r["label"], "session_id": r["session_id"],
               "bottle_id": r["bottle_id"], "cfg_hash": h, "sample_rate": sr}
        row.update(feats)
        rows.append(row)

    table = pd.DataFrame(rows)
    if len(table):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(cache_path, index=False)
    return table, skipped


META_COLS = ("file", "label", "session_id", "bottle_id", "cfg_hash", "sample_rate")


def feature_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in META_COLS]


# ------------------------------------------------------------------- splits
class SplitError(ValueError):
    pass


def group_split(table: pd.DataFrame, by: str = "session", test_fraction: float = 0.25, seed: int = 42,
                tries: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Train/test split by whole recording sessions (or bottles).

    Every take of one session/bottle ends up on the same side, so the test
    set measures performance on sessions the model has never heard. Both
    sides must contain every class; otherwise a SplitError explains what to
    record next.
    """
    col = {"session": "session_id", "bottle": "bottle_id"}[by]
    groups = table[col].astype(str).values
    labels = table["label"].values
    classes = sorted(set(labels))
    uniq = np.unique(groups)
    per_class_groups = {c: set(groups[labels == c]) for c in classes}
    short = [c for c, g in per_class_groups.items() if len(g) < 2]
    if short:
        raise SplitError(
            f"Need takes from at least 2 different {by}s for every class to hold one out for testing. "
            f"Too few {by}s for: {', '.join(short)}. Record another {by} for these classes.")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(tries):
        perm = rng.permutation(uniq)
        test_groups: set[str] = set()
        # make sure each class gets at least one test group
        for c in classes:
            if not per_class_groups[c] & test_groups:
                cand = [g for g in perm if g in per_class_groups[c]]
                test_groups.add(cand[0])
        for g in perm:
            if np.isin(groups, list(test_groups)).mean() >= test_fraction:
                break
            test_groups.add(g)
        test = np.isin(groups, list(test_groups))
        train = ~test
        if all((labels[train] == c).any() and (labels[test] == c).any() for c in classes):
            frac = test.mean()
            score = abs(frac - test_fraction)
            if best is None or score < best[0]:
                best = (score, np.where(train)[0], np.where(test)[0])
            if score < 0.05:
                break
    if best is None:
        raise SplitError(f"Could not split by {by} with every class on both sides. Record more {by}s.")
    return best[1], best[2]
