"""Audio clean-up, event detection and WAV input/output.

Everything works on float32 mono arrays in [-1, 1) plus a sample rate.
Nothing here uses a "magic" frequency threshold: the event detector only
compares energy against the measured noise floor of the same recording (or
a calibrated floor from calibrate.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal


# ------------------------------------------------------------------ basics
def as_float(x: np.ndarray) -> np.ndarray:
    """Any numeric array -> float32. Integer input is scaled by its dtype range."""
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        return (x.astype(np.float64) / max(abs(info.min), info.max)).astype(np.float32)
    return x.astype(np.float32, copy=False)


def remove_dc(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x)).astype(np.float32) if len(x) else x


def highpass(x: np.ndarray, sr: int, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth high-pass (removes DC offset and handling rumble)."""
    if cutoff_hz <= 0 or len(x) < 3 * (order + 1) * 2:
        return x.astype(np.float32)
    sos = signal.butter(order, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def peak_normalize(x: np.ndarray, target: float = 0.9) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x * (target / peak)).astype(np.float32) if peak > 1e-9 else x


def rms_normalize(x: np.ndarray, target_rms: float = 0.05) -> np.ndarray:
    r = rms(x)
    return (x * (target_rms / r)).astype(np.float32) if r > 1e-9 else x


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def to_db(v: float | np.ndarray, floor: float = 1e-10) -> float | np.ndarray:
    return 20.0 * np.log10(np.maximum(v, floor))


def preprocess(x: np.ndarray, sr: int, cfg: dict[str, Any], noise_profile: np.ndarray | None = None) -> np.ndarray:
    """Standard clean-up used identically for training and live prediction."""
    a = cfg.get("audio", {})
    y = remove_dc(as_float(x))
    y = highpass(y, sr, float(a.get("highpass_hz", 40)))
    if a.get("noise_reduction") and noise_profile is not None:
        y = spectral_gate(y, sr, noise_profile, n_fft=int(cfg["features"]["n_fft"]))
    return y


# --------------------------------------------------------- noise reduction
def noise_profile(noise: np.ndarray, sr: int, n_fft: int = 1024) -> np.ndarray:
    """Mean magnitude spectrum of a background-only recording."""
    _, _, Z = signal.stft(noise, fs=sr, nperseg=n_fft, noverlap=n_fft * 3 // 4)
    return np.mean(np.abs(Z), axis=1)


def spectral_gate(x: np.ndarray, sr: int, profile: np.ndarray, n_fft: int = 1024,
                  over_subtract: float = 1.5, floor_gain: float = 0.1) -> np.ndarray:
    """Spectral subtraction with a gain floor (keeps transients, avoids musical noise)."""
    if len(x) < n_fft:
        return x
    _, _, Z = signal.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft * 3 // 4)
    mag = np.abs(Z)
    if profile.shape[0] != mag.shape[0]:
        raise ValueError("noise profile was made with a different n_fft")
    gain = np.maximum(1.0 - over_subtract * profile[:, None] / np.maximum(mag, 1e-12), floor_gain)
    _, y = signal.istft(Z * gain, fs=sr, nperseg=n_fft, noverlap=n_fft * 3 // 4)
    return y[: len(x)].astype(np.float32)


# --------------------------------------------------------- event detection
def frame_energy_db(x: np.ndarray, sr: int, frame_ms: float = 20.0) -> np.ndarray:
    """RMS level (dBFS) of consecutive non-overlapping frames."""
    n = max(1, int(sr * frame_ms / 1000))
    k = len(x) // n
    if k == 0:
        return np.zeros(0)
    frames = x[: k * n].reshape(k, n).astype(np.float64)
    return to_db(np.sqrt(np.mean(frames ** 2, axis=1)))


def estimate_noise_floor_db(x: np.ndarray, sr: int, frame_ms: float = 20.0, percentile: float = 20.0) -> float:
    e = frame_energy_db(x, sr, frame_ms)
    return float(np.percentile(e, percentile)) if len(e) else -120.0


@dataclass
class Event:
    start: int          # sample index (inclusive)
    end: int            # sample index (exclusive)
    peak_db: float
    floor_db: float

    @property
    def duration(self) -> int:
        return self.end - self.start


def detect_events(x: np.ndarray, sr: int, ev_cfg: dict[str, Any], floor_db: float | None = None) -> list[Event]:
    """Finds bursts of sound clearly above the noise floor.

    floor_db: calibrated room noise floor (dBFS). If None it is estimated
    from the quiet part of this recording itself.
    """
    frame_ms = float(ev_cfg.get("frame_ms", 20))
    e = frame_energy_db(x, sr, frame_ms)
    if len(e) == 0:
        return []
    floor = estimate_noise_floor_db(x, sr, frame_ms) if floor_db is None else float(floor_db)
    thr = floor + float(ev_cfg.get("threshold_db_above_floor", 10.0))
    active = e > thr
    # Ignore the first moments of a take: pressing Enter / touching the setup
    # makes a thump right at the start that is not the cap being tightened.
    skip = int(np.ceil(float(ev_cfg.get("ignore_first_s", 0.0)) * 1000 / frame_ms))
    active[:skip] = False
    n = int(sr * frame_ms / 1000)
    max_gap = int(round(float(ev_cfg.get("max_gap_ms", 250)) / frame_ms))
    min_len = int(np.ceil(float(ev_cfg.get("min_event_ms", 80)) / frame_ms))

    # merge active frames separated by short gaps
    runs: list[list[int]] = []
    for i, a in enumerate(active):
        if not a:
            continue
        if runs and i - runs[-1][1] <= max_gap + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    events = []
    for s, t in runs:
        if t - s + 1 < min_len:
            continue
        events.append(Event(s * n, (t + 1) * n, float(np.max(e[s:t + 1])), floor))
    return events


def extract_event(x: np.ndarray, sr: int, ev_cfg: dict[str, Any], floor_db: float | None = None
                  ) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Returns the strongest event (with pre/post roll) and a description.

    Returns (None, info) when no event stands out of the noise; the caller
    must then report "no event", never a bottle class.
    """
    events = detect_events(x, sr, ev_cfg, floor_db)
    info: dict[str, Any] = {"n_events": len(events)}
    if not events:
        info["floor_db"] = estimate_noise_floor_db(x, sr) if floor_db is None else floor_db
        return None, info
    best = max(events, key=lambda ev: (ev.peak_db, ev.duration))
    pre = int(float(ev_cfg.get("pre_roll_s", 0.25)) * sr)
    post = int(float(ev_cfg.get("post_roll_s", 0.3)) * sr)
    s, t = max(0, best.start - pre), min(len(x), best.end + post)
    info.update({
        "start_s": s / sr, "end_s": t / sr, "event_duration_s": best.duration / sr,
        "peak_db": best.peak_db, "floor_db": best.floor_db, "snr_db": best.peak_db - best.floor_db,
    })
    return x[s:t].astype(np.float32), info


class LiveEventWatcher:
    """Streaming helper for auto-stop: says when an event has started and ended.

    Feed it audio chunks; `done` becomes True after an event followed by
    `auto_stop_silence_s` of quiet, or when max_capture_s is reached.
    """

    def __init__(self, sr: int, ev_cfg: dict[str, Any], floor_db: float | None = None) -> None:
        self.sr = sr
        self.cfg = ev_cfg
        self.frame = max(1, int(sr * float(ev_cfg.get("frame_ms", 20)) / 1000))
        self.floor_db = floor_db
        self._pending = np.zeros(0, np.float32)
        self._levels: list[float] = []
        self.in_event = False
        self.seen_event = False
        self.quiet_frames = 0
        self.total = 0
        self.done = False

    def feed(self, chunk: np.ndarray) -> None:
        self._pending = np.concatenate([self._pending, chunk.astype(np.float32)])
        self.total += len(chunk)
        while len(self._pending) >= self.frame:
            f, self._pending = self._pending[: self.frame], self._pending[self.frame:]
            lvl = float(to_db(rms(f)))
            if self.total - len(self._pending) <= float(self.cfg.get("ignore_first_s", 0.0)) * self.sr:
                continue  # start-of-take thump (Enter key, hand on the setup)
            self._levels.append(lvl)
            floor = self.floor_db
            if floor is None:  # adaptive: quiet percentile of what we have heard so far
                floor = float(np.percentile(self._levels, 20)) if len(self._levels) >= 10 else None
            if floor is None:
                continue
            loud = lvl > floor + float(self.cfg.get("threshold_db_above_floor", 10.0))
            if loud:
                self.in_event = self.seen_event = True
                self.quiet_frames = 0
            elif self.in_event:
                self.quiet_frames += 1
                if self.quiet_frames * self.frame >= float(self.cfg.get("auto_stop_silence_s", 1.0)) * self.sr:
                    self.in_event = False
                    self.done = True
        if self.total >= float(self.cfg.get("max_capture_s", 6.0)) * self.sr:
            self.done = True


# ------------------------------------------------------------------- WAV io
def save_wav(path: str | Path, x: np.ndarray, sr: int, subtype: str = "PCM_24",
             metadata: dict[str, Any] | None = None) -> Path:
    """Writes a WAV file. Refuses to overwrite an existing file.

    If metadata is given, a JSON sidecar with the same name is written too.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:  # "x" = fail if the file already exists
        sf.write(f, np.clip(as_float(x), -1.0, 1.0 - 1e-7), int(sr), subtype=subtype, format="WAV")
    if metadata is not None:
        with open(path.with_suffix(".json"), "x", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)
    return path


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Reads a WAV as float32 mono."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1).astype(np.float32), int(sr)
