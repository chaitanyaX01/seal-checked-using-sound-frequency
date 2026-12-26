"""Chamber measurement: the buzzer plays, the microphone records the response.

Your method: the INMP441 lies on foam at the bottom of a closed chamber,
the already-capped bottle stands in the middle, and the buzzer is at the
top. Nobody touches the bottle. One *take* is:

    quiet (pre_s) -> stimulus burst -> quiet ring-down (gap_s)   x repeats

The ESP32 flags every audio frame recorded while the stimulus plays
(FLAG_EXCITE), so Python knows exactly which samples are "stimulus on",
"ring-down" and "ambient".

Features describe how the chamber + bottle respond to the stimulus:
level, spectral shape in bands, the tone peak and its width, ring-down
(decay) after the stimulus stops, and MFCCs. When an empty-chamber
*reference* take from the same session exists, band levels are expressed
relative to it, which cancels slow drift in buzzer loudness and room.

Honest limitation: an active buzzer plays one fixed tone (yours measured
about 5 kHz). That probes the chamber at essentially one frequency (plus
whatever the buzzer's own harmonics/noise contain). A sweep over many
frequencies (passive piezo disc or small speaker) gives far more
information; `stimulus: sweep` is ready for that hardware.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import signal

from audio.audio_processing import highpass, remove_dc, rms, to_db


# ----------------------------------------------------------------- settings
def mcfg(cfg: dict[str, Any]) -> dict[str, Any]:
    m = dict(cfg.get("measurement", {}))
    m.setdefault("stimulus", "tone")
    m.setdefault("stimulus_ms", 1000)
    m.setdefault("repeats", 3)
    m.setdefault("pre_s", 0.5)
    m.setdefault("gap_s", 0.7)
    m.setdefault("min_stimulus_snr_db", 15.0)
    m.setdefault("band_edges_hz", [200, 400, 800, 1250, 1600, 2000, 2500, 3150, 4000, 4500, 5000, 5600, 6300, 7100, 7900])
    return m


def stimulus_command(cfg: dict[str, Any]) -> str:
    from audio.protocol import cmd_excite

    m = mcfg(cfg)
    kind = m["stimulus"]
    if kind == "tone":
        return cmd_excite("tone", int(m["stimulus_ms"]))
    if kind == "sweep":
        f0, f1 = m.get("sweep_hz", [1000, 7500])
        return cmd_excite("sweep", int(m["stimulus_ms"]), int(f0), int(f1))
    if kind == "steps":
        freqs = [int(f) for f in m.get("steps_hz", [2000, 3000, 4000, 5000, 6000])]
        return cmd_excite("steps", int(m.get("step_ms", 200)), freqs=freqs)
    raise ValueError(f"measurement.stimulus must be tone, sweep or steps (got {kind!r})")


def stimulus_seconds(cfg: dict[str, Any]) -> float:
    m = mcfg(cfg)
    if m["stimulus"] == "steps":
        return int(m.get("step_ms", 200)) * len(m.get("steps_hz", [2000, 3000, 4000, 5000, 6000])) / 1000
    return int(m["stimulus_ms"]) / 1000


# --------------------------------------------------------------- measuring
@dataclass
class ChamberTake:
    audio: np.ndarray
    sample_rate: int
    excite_mask: np.ndarray
    bytes_per_sample: int | None = None
    frame_gaps: int = 0
    read_errors: int = 0
    stimulus: str = ""
    segments: list[tuple[int, int]] = field(default_factory=list)


def measure(link, cfg: dict[str, Any], log=None) -> ChamberTake:
    """Runs one automatic take on the ESP32: quiet, stimulus bursts, ring-downs."""
    from audio.serial_receiver import Recorder

    m = mcfg(cfg)
    cmd = stimulus_command(cfg)
    stim = stimulus_seconds(cfg)
    rec = Recorder(link)
    if not link.status.streaming:
        link.start_stream()
    rec.start()
    try:
        time.sleep(float(m["pre_s"]))
        for i in range(int(m["repeats"])):
            if log:
                log(f"  stimulus {i + 1}/{m['repeats']}")
            link.request(cmd, (0x03,), ack_cmd="EXCITE")
            time.sleep(stim + float(m["gap_s"]))
    finally:
        audio = rec.stop()
        mask = rec.excite_mask()
    sr = rec.sample_rate or int(cfg["audio"]["sample_rate"])
    n = min(len(audio), len(mask))
    audio, mask = audio[:n], mask[:n]
    return ChamberTake(audio, sr, mask, rec.bytes_per_sample, rec.gaps, rec.read_errors, cmd,
                       excite_segments(mask))


def excite_segments(mask: np.ndarray, min_len: int = 64) -> list[tuple[int, int]]:
    """(start, end) sample indices of each stimulus burst."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


def refine_segments(y: np.ndarray, sr: int, segs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Snaps each burst's start/end to the real sound on/off.

    The ESP32 flags whole 16 ms frames, and the buzzer pin is switched between
    frames, so flag edges can be off by up to ~20 ms. Ring-down and attack
    need the true edges, found from a 2 ms envelope around each flagged edge.
    """
    fr = max(1, int(0.002 * sr))
    out = []
    for s, e in segs:
        mid = y[s + (e - s) // 4: e - (e - s) // 4]
        if len(mid) < fr:
            out.append((s, e))
            continue
        steady = float(to_db(rms(mid)))
        thr = steady - 6.0

        def env_db(a: int, b: int) -> tuple[np.ndarray, int]:
            a, b = max(0, a), min(len(y), b)
            k = (b - a) // fr
            seg = y[a:a + k * fr].reshape(k, fr) if k else np.zeros((0, fr))
            return to_db(np.sqrt(np.mean(seg ** 2, axis=1))) if k else np.zeros(0), a

        env, a0 = env_db(e - int(0.04 * sr), e + int(0.06 * sr))
        below = np.where(env < thr)[0]
        new_e = a0 + int(below[0]) * fr if len(below) else e
        env, a1 = env_db(s - int(0.06 * sr), s + int(0.06 * sr))
        above = np.where(env >= thr)[0]
        new_s = a1 + int(above[0]) * fr if len(above) else s
        out.append((new_s, max(new_s + fr, new_e)))
    return out


# ---------------------------------------------------------------- features
def _band_levels(f: np.ndarray, p: np.ndarray, edges: list[float]) -> np.ndarray:
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (f >= lo) & (f < hi)
        out.append(10 * np.log10(np.sum(p[sel]) + 1e-20) if sel.any() else -200.0)
    return np.array(out)


def band_names(cfg: dict[str, Any]) -> list[str]:
    e = mcfg(cfg)["band_edges_hz"]
    return [f"band_{int(lo)}_{int(hi)}" for lo, hi in zip(e[:-1], e[1:])]


def take_quality(audio: np.ndarray, sr: int, mask: np.ndarray) -> dict[str, float]:
    """Stimulus level vs ambient: says whether the microphone actually heard the buzzer."""
    segs = excite_segments(mask)
    y = remove_dc(audio)
    first = segs[0][0] if segs else len(y)
    amb = y[int(0.05 * sr):max(int(0.05 * sr) + 1, first - int(0.05 * sr))]
    on = np.concatenate([y[s + int(0.05 * sr):e] for s, e in segs]) if segs else np.zeros(0)
    a_db = float(to_db(rms(amb))) if len(amb) else -120.0
    s_db = float(to_db(rms(on))) if len(on) else -120.0
    return {"bursts": len(segs), "ambient_db": a_db, "stimulus_db": s_db, "snr_db": s_db - a_db}


def chamber_features(audio: np.ndarray, sr: int, mask: np.ndarray, cfg: dict[str, Any],
                     reference: dict[str, float] | None = None) -> tuple[dict[str, float] | None, dict[str, Any]]:
    """Features of one take. Returns (None, info) if the stimulus was not heard."""
    import librosa

    m = mcfg(cfg)
    info: dict[str, Any] = take_quality(audio, sr, mask)
    if info["bursts"] == 0:
        info["problem"] = "no stimulus frames: the buzzer command did not run during the take"
        return None, info
    if info["snr_db"] < float(m["min_stimulus_snr_db"]):
        info["problem"] = (f"stimulus only {info['snr_db']:.1f} dB above ambient "
                           f"(need {m['min_stimulus_snr_db']}): buzzer not heard properly")
        return None, info

    y = highpass(remove_dc(audio), sr, float(cfg.get("audio", {}).get("highpass_hz", 40)))
    segs = refine_segments(y, sr, excite_segments(mask))
    head, tail = int(0.05 * sr), int(0.02 * sr)
    steady = [y[s + head:e - tail] for s, e in segs if e - s > head + tail + 256]
    if not steady:
        info["problem"] = "stimulus bursts too short"
        return None, info
    n_fft = int(cfg["features"].get("n_fft", 1024))
    psds = []
    for seg in steady:
        f, p = signal.welch(seg, fs=sr, nperseg=min(n_fft, len(seg)), noverlap=None)
        psds.append(p)
    p = np.mean(psds, axis=0)
    total = float(np.sum(p)) or 1e-20
    out: dict[str, float] = {}

    # ---- level and repeatability
    lv = [float(to_db(rms(s))) for s in steady]
    out["stim_level_db"] = float(np.mean(lv))
    out["stim_level_spread_db"] = float(np.std(lv))
    out["snr_db"] = info["snr_db"]

    # ---- spectral shape in bands (absolute dB and relative to total)
    edges = m["band_edges_hz"]
    bands = _band_levels(f, p, [e for e in edges])
    for name, v in zip(band_names(cfg), bands):
        out[f"{name}_rel_db"] = float(v - 10 * np.log10(total))
        if reference and f"{name}_abs_db" in reference:
            out[f"{name}_vs_ref_db"] = float(v - reference[f"{name}_abs_db"])
    if reference and "stim_level_db" in reference:
        out["stim_level_vs_ref_db"] = out["stim_level_db"] - reference["stim_level_db"]

    # ---- the tone peak: where, how strong, how wide
    pk = int(np.argmax(p))
    out["peak_freq_hz"] = float(f[pk])
    out["peak_rel_db"] = float(10 * np.log10(p[pk] / total + 1e-20))
    half = p[pk] / 2
    lo = pk
    while lo > 0 and p[lo] > half:
        lo -= 1
    hi = pk
    while hi < len(p) - 1 and p[hi] > half:
        hi += 1
    out["peak_width_hz"] = float(f[hi] - f[lo])
    # energy away from the peak (harmonics, rattles, other resonances)
    away = np.ones_like(p, bool)
    away[max(0, lo - 2):hi + 3] = False
    out["off_peak_rel_db"] = float(10 * np.log10(np.sum(p[away]) / total + 1e-20))

    # ---- frame-level spectral descriptors during the steady part
    x = np.concatenate(steady).astype(np.float32)
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=n_fft // 4))
    for name, v in (("spectral_centroid", librosa.feature.spectral_centroid(S=S, sr=sr)),
                    ("spectral_bandwidth", librosa.feature.spectral_bandwidth(S=S, sr=sr)),
                    ("spectral_rolloff", librosa.feature.spectral_rolloff(S=S, sr=sr)),
                    ("spectral_flatness", librosa.feature.spectral_flatness(S=S))):
        out[f"{name}_mean"] = float(np.mean(v))
        out[f"{name}_std"] = float(np.std(v))
    flux = np.sqrt(np.sum(np.diff(S, axis=1).clip(min=0) ** 2, axis=0)) if S.shape[1] > 1 else np.zeros(1)
    out["spectral_flux_mean"] = float(np.mean(flux))
    mf = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=40)),
                              n_mfcc=int(cfg["features"].get("n_mfcc", 13)))
    for i in range(mf.shape[0]):
        out[f"mfcc{i:02d}_mean"] = float(np.mean(mf[i]))

    # ---- ring-down after each burst (how fast the chamber + bottle go quiet)
    fr = int(0.005 * sr)
    decays, tails = [], []
    for s, e in segs:
        post = y[e:e + int(0.15 * sr)]
        if len(post) < 4 * fr:
            continue
        k = len(post) // fr
        env = to_db(np.sqrt(np.mean(post[:k * fr].reshape(k, fr) ** 2, axis=1)))
        ref_lvl = float(to_db(rms(y[max(s, e - int(0.05 * sr)):e])))
        t = np.arange(k) * fr / sr
        use = env > info["ambient_db"] + 3
        if use.sum() >= 3:
            slope = np.polyfit(t[use], env[use], 1)[0]
        else:
            slope = -2000.0  # dropped to ambient within one frame
        decays.append(slope)
        tails.append(float(np.mean(env[: max(1, int(0.03 * sr) // fr)])) - ref_lvl)
    out["decay_db_per_s"] = float(np.mean(decays)) if decays else -2000.0
    out["tail_30ms_rel_db"] = float(np.mean(tails)) if tails else -60.0

    # ---- attack: time from burst start to 90% of steady level
    atk = []
    for s, e in segs:
        seg = y[s:min(e, s + int(0.1 * sr))]
        if len(seg) < 2 * fr:
            continue
        k = len(seg) // fr
        env = np.sqrt(np.mean(seg[:k * fr].reshape(k, fr) ** 2, axis=1))
        target = 0.9 * np.max(env)
        atk.append(float(np.argmax(env >= target) * fr / sr))
    out["attack_s"] = float(np.mean(atk)) if atk else 0.0

    for k2, v in out.items():
        if not np.isfinite(v):
            out[k2] = 0.0
    return out, info


def reference_profile(takes: list[tuple[np.ndarray, int, np.ndarray]], cfg: dict[str, Any]) -> dict[str, float] | None:
    """Average absolute band levels of empty-chamber reference takes."""
    rows = []
    for audio, sr, mask in takes:
        q = take_quality(audio, sr, mask)
        if q["bursts"] == 0 or q["snr_db"] < float(mcfg(cfg)["min_stimulus_snr_db"]):
            continue
        y = highpass(remove_dc(audio), sr, float(cfg.get("audio", {}).get("highpass_hz", 40)))
        head, tail = int(0.05 * sr), int(0.02 * sr)
        segs = [y[s + head:e - tail] for s, e in excite_segments(mask) if e - s > head + tail + 256]
        if not segs:
            continue
        n_fft = int(cfg["features"].get("n_fft", 1024))
        p = np.mean([signal.welch(s, fs=sr, nperseg=min(n_fft, len(s)))[1] for s in segs], axis=0)
        f = signal.welch(segs[0], fs=sr, nperseg=min(n_fft, len(segs[0])))[0]
        r = {f"{n}_abs_db": float(v) for n, v in zip(band_names(cfg), _band_levels(f, p, mcfg(cfg)["band_edges_hz"]))}
        r["stim_level_db"] = float(np.mean([to_db(rms(s)) for s in segs]))
        rows.append(r)
    if not rows:
        return None
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
