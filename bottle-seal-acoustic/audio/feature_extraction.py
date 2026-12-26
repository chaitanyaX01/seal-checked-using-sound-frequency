"""Acoustic features for one tightening event.

The classifier never relies on a single frequency. Each event becomes a
fixed-length vector of time-domain, spectral and MFCC statistics; which of
them actually separate the classes is measured from your recordings
(see ml/separability.py), not assumed.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from audio.audio_processing import rms, to_db


def spectrum(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude spectrum (Hann window). Returns (freqs_hz, magnitude)."""
    if len(x) == 0:
        return np.zeros(0), np.zeros(0)
    w = np.hanning(len(x))
    mag = np.abs(np.fft.rfft(x * w)) / max(1.0, np.sum(w) / 2)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    return freqs, mag


def dominant_frequency(x: np.ndarray, sr: int, fmin: float = 20.0) -> float:
    """Frequency of the largest spectral peak above fmin (parabolic interpolation)."""
    f, m = spectrum(x, sr)
    if len(m) < 3:
        return 0.0
    valid = f >= fmin
    if not np.any(valid) or np.max(m[valid]) <= 0:
        return 0.0
    idx = int(np.argmax(np.where(valid, m, -1)))
    if 0 < idx < len(m) - 1:
        a, b, c = np.log(m[idx - 1] + 1e-20), np.log(m[idx] + 1e-20), np.log(m[idx + 1] + 1e-20)
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        return float(f[idx] + shift * (f[1] - f[0]))
    return float(f[idx])


def zero_crossing_rate(x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8)))))


def _stats(name: str, v: np.ndarray, out: dict[str, float]) -> None:
    v = np.asarray(v, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    out[f"{name}_mean"] = float(np.mean(v)) if len(v) else 0.0
    out[f"{name}_std"] = float(np.std(v)) if len(v) else 0.0


def extract_features(x: np.ndarray, sr: int, cfg: dict[str, Any]) -> dict[str, float]:
    """Returns an ordered dict of named features for one (pre-processed) event."""
    import librosa  # imported lazily: it is slow to import

    fc = cfg.get("features", {})
    n_fft = int(fc.get("n_fft", 1024))
    hop = int(fc.get("hop_length", 256))
    n_mfcc = int(fc.get("n_mfcc", 13))
    roll = float(fc.get("rolloff_percent", 0.85))
    bands = fc.get("bands", [[50, 250], [250, 500], [500, 1000], [1000, 2000], [2000, 4000], [4000, 8000]])

    x = np.asarray(x, dtype=np.float32)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    out: dict[str, float] = {}

    # ---- time domain
    r = rms(x)
    peak = float(np.max(np.abs(x)))
    out["duration_s"] = len(x) / sr
    out["rms"] = r
    out["rms_db"] = float(to_db(r))
    out["peak"] = peak
    out["crest_factor"] = peak / r if r > 0 else 0.0
    out["zcr"] = zero_crossing_rate(x)

    # ---- whole-event spectrum
    f, mag = spectrum(x, sr)
    out["dominant_freq_hz"] = dominant_frequency(x, sr)
    power = mag ** 2
    total = float(np.sum(power)) or 1e-20
    for lo, hi in bands:
        hi = min(hi, sr / 2)
        if lo >= hi:
            continue
        sel = (f >= lo) & (f < hi)
        out[f"band_{int(lo)}_{int(hi)}_ratio_db"] = float(10 * np.log10(np.sum(power[sel]) / total + 1e-12))

    # ---- frame-level spectral descriptors (librosa), summarised by mean/std
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop, center=True))
    _stats("spectral_centroid", librosa.feature.spectral_centroid(S=S, sr=sr), out)
    _stats("spectral_bandwidth", librosa.feature.spectral_bandwidth(S=S, sr=sr), out)
    _stats("spectral_rolloff", librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=roll), out)
    _stats("spectral_flatness", librosa.feature.spectral_flatness(S=S), out)
    flux = np.sqrt(np.sum(np.diff(S, axis=1).clip(min=0) ** 2, axis=0)) if S.shape[1] > 1 else np.zeros(1)
    _stats("spectral_flux", flux, out)
    _stats("frame_zcr", librosa.feature.zero_crossing_rate(x, frame_length=n_fft, hop_length=hop), out)
    frame_rms = librosa.feature.rms(S=S, frame_length=n_fft)
    _stats("frame_rms_db", 20 * np.log10(frame_rms + 1e-10), out)
    onset = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S, ref=np.max), sr=sr)
    _stats("onset_strength", onset, out)
    out["onset_count"] = float(len(librosa.onset.onset_detect(onset_envelope=onset, sr=sr, hop_length=hop)))

    # ---- MFCCs (timbre), mean and std of each coefficient
    n_mels = min(40, n_fft // 8)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=n_mels)),
                                n_mfcc=n_mfcc)
    for i in range(n_mfcc):
        out[f"mfcc{i:02d}_mean"] = float(np.mean(mfcc[i]))
        out[f"mfcc{i:02d}_std"] = float(np.std(mfcc[i]))

    for k, v in out.items():
        if not np.isfinite(v):
            out[k] = 0.0
    return out


def feature_names(cfg: dict[str, Any], sr: int) -> list[str]:
    """Names in the order extract_features produces them (for a given rate)."""
    return list(extract_features(np.zeros(int(0.2 * sr), np.float32) + 1e-6, sr, cfg).keys())
