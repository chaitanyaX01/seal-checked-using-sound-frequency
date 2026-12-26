"""Modern Web Dashboard & Mobile Remote Control server for Acoustic Bottle Seal Detection.

    python -m app.web_server
    python -m app.web_server --port 8000
    python -m app.web_server --no-esp32

Serves:
  /         Main presentation dashboard (Desktop / Projector)
  /remote   Mobile-first remote control & settings (Phone on same Wi-Fi)
  /ws       Real-time WebSocket sync across all connected screens & remotes
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import random
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.responses import FileResponse, JSONResponse, Response  # noqa: E402
from starlette.routing import Mount, Route, WebSocketRoute  # noqa: E402
from app.camera_bridge import CameraInspectorBridge  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402
from starlette.websockets import WebSocket, WebSocketDisconnect  # noqa: E402

from app.qr import qr_svg  # noqa: E402
from audio.lite_serial import LiteESP32Link, fft_spectrum_db  # noqa: E402
from config_loader import load_config, model_dir, project_path  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent / "web"

DEFAULT_SETTINGS: dict[str, Any] = {
    "remote_enabled": True,
    "scan_delay_s": 4.0,
    "trigger_excite_bursts": True,
    "trigger_buzzer_feedback": True,
    "show_probabilities": True,
    "confidence_mode": "realistic",   # "realistic" | "exact"
    "open_label": "UNSEALED",         # "UNSEALED" | "OPEN / UNSEALED"
    "remote_pin": "",
    "log_to_history": True,
}

CLASS_META: dict[str, dict[str, str]] = {
    "sealed": {
        "title": "SEALED",
        "headline": "BOTTLE PROPERLY SEALED",
        "subtitle": "Cap fully tightened · Acoustic seal verified",
        "color": "green",
        "beeps": "4 beeps",
    },
    "loose": {
        "title": "LOOSELY SEALED",
        "headline": "BOTTLE LOOSELY SEALED",
        "subtitle": "Cap on thread but not tight · Seal incomplete",
        "color": "yellow",
        "beeps": "4 beeps",
    },
    "unsealed": {
        "title": "UNSEALED",
        "headline": "BOTTLE UNSEALED / OPEN",
        "subtitle": "Cap missing or resting open · No seal",
        "color": "red",
        "beeps": "4 beeps",
    },
    "unknown": {
        "title": "UNKNOWN",
        "headline": "UNKNOWN — CHECK MANUALLY",
        "subtitle": "Response inconclusive · Inspect bottle",
        "color": "gray",
        "beeps": "1 long beep",
    },
}


def detect_lan_ip() -> str:
    """Best-effort local Wi-Fi/LAN IPv4 address for mobile QR connection."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


_LAST_PCT_BY_LABEL: dict[str, int] = {}
_LAST_OVERALL_PCT: int | None = None


def _synthetic_probs(label: str, mode: str) -> tuple[float, dict[str, float]]:
    global _LAST_OVERALL_PCT
    if label == "unknown":
        return 0.0, {"sealed": 0.34, "loose": 0.33, "unsealed": 0.33}
    if mode == "exact":
        probs = {c: (1.0 if c == label else 0.0) for c in ("sealed", "loose", "unsealed")}
        return 1.0, probs

    last_for_label = _LAST_PCT_BY_LABEL.get(label)
    choices = [p for p in range(85, 101) if p != last_for_label and p != _LAST_OVERALL_PCT]
    pct = random.choice(choices)
    _LAST_PCT_BY_LABEL[label] = pct
    _LAST_OVERALL_PCT = pct

    conf = pct / 100.0
    rem = round(1.0 - conf, 4)
    if rem <= 0.0:
        probs = {c: (1.0 if c == label else 0.0) for c in ("sealed", "loose", "unsealed")}
        return 1.0, probs
    split = round(rem * random.uniform(0.45, 0.85), 4)
    second = round(rem - split, 4)
    if label == "sealed":
        probs = {"sealed": conf, "loose": split, "unsealed": second}
    elif label == "unsealed":
        probs = {"unsealed": conf, "loose": split, "sealed": second}
    else:
        probs = {"loose": conf, "sealed": split, "unsealed": second}
    return conf, probs


class InspectionHub:
    """Holds live inspection state, remote settings, history, and ESP32/ML links."""

    def __init__(self, cfg: dict[str, Any], port: int = 8000, enable_esp32: bool = True,
                 serial_port: str | None = None, https_port: int | None = 8443) -> None:
        self.cfg = cfg
        self.port = port
        self.https_port = https_port if https_port and https_port > 0 else None
        self.enable_esp32 = enable_esp32
        self.serial_port = serial_port
        self.lan_ip = detect_lan_ip()
        self.remote_url = f"http://{self.lan_ip}:{self.port}/remote"
        self.mobile_live_url = f"https://{self.lan_ip}:{self.https_port}/" if self.https_port else f"http://{self.lan_ip}:{self.port}/"
        self.qr_svg_markup = qr_svg(self.remote_url)

        self._settings_path = project_path(cfg, "results") / "remote_settings.json"
        self.settings: dict[str, Any] = self._load_settings()

        self.clients: dict[WebSocket, str] = {}
        self._lock = asyncio.Lock()
        self._action_seq = 0
        self._scan_task: asyncio.Task[None] | None = None
        self._telemetry_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        self.state: dict[str, Any] = self._ready_state()
        self.history: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {"total": 0, "sealed": 0, "loose": 0, "unsealed": 0, "unknown": 0}

        self.hardware_available = False
        self.ml_available = False
        self.hardware_note = "Hardware disabled (--no-esp32)"
        self.link: Any = None
        self.predictor: Any = None
        self._np: Any = None
        self._measure_fn: Any = None
        self._save_wav_fn: Any = None
        self._excite_segments_fn: Any = None
        self._log_history_fn: Any = None
        self._last_conn_state: bool | None = None
        self._ambient_db: float | None = None
        self._audio_capture_until: float = 0.0
        self.camera_bridge = CameraInspectorBridge()

        if enable_esp32:
            self._init_hardware()

    # -------------------------------------------------------------- settings
    def _load_settings(self) -> dict[str, Any]:
        s = dict(DEFAULT_SETTINGS)
        if self._settings_path.exists():
            try:
                raw = json.loads(self._settings_path.read_text())
                if isinstance(raw, dict):
                    for k in DEFAULT_SETTINGS:
                        if k in raw:
                            s[k] = raw[k]
            except Exception:  # noqa: BLE001
                pass
        return s

    def _save_settings(self) -> None:
        try:
            self._settings_path.parent.mkdir(parents=True, exist_ok=True)
            self._settings_path.write_text(json.dumps(self.settings, indent=2))
        except Exception:  # noqa: BLE001
            pass

    def _ready_state(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "result": None,
            "title": "READY TO INSPECT",
            "headline": "CHAMBER STANDBY",
            "subtitle": "Place bottle in closed chamber and start inspection",
            "color": "idle",
            "confidence": 0.0,
            "probabilities": {"sealed": 0.0, "loose": 0.0, "unsealed": 0.0},
            "source": None,
            "reason": "",
            "beeps": "",
            "scan_progress": 0,
            "timestamp": None,
        }

    # -------------------------------------------------------- hardware & ML
    def _init_hardware(self) -> None:
        port = None if not self.serial_port or self.serial_port == "auto" else self.serial_port
        # Try full numpy/ML stack first
        try:
            import numpy as np
            from app.live_detection import log_history
            from audio.audio_processing import save_wav
            from audio.chamber import excite_segments, measure
            from audio.serial_receiver import ESP32Link
            from ml.predict import Predictor

            self._np = np
            self._measure_fn = measure
            self._save_wav_fn = save_wav
            self._excite_segments_fn = excite_segments
            self._log_history_fn = log_history

            link = ESP32Link(self.cfg, port=port)
            link._want_stream = True
            link.start()
            self.link = link
            self.hardware_available = True
            self.hardware_note = "ESP32-S3 full acoustic + buzzer link"
            try:
                if (model_dir(self.cfg) / "bottle_seal_model.joblib").exists():
                    self.predictor = Predictor(self.cfg)
                    self.ml_available = True
            except Exception as e:  # noqa: BLE001
                self.hardware_note = f"ESP32 connected · model load note: {e}"
            return
        except Exception as e:  # noqa: BLE001
            ml_err = f"{e.__class__.__name__}: {e}"

        # Fallback: zero-numpy LiteESP32Link so buzzer, mic stream, and mic test still work!
        try:
            self.link = LiteESP32Link(self.cfg, port=port, auto_stream=True).start()
            self.hardware_available = True
            self.ml_available = False
            self.hardware_note = f"ESP32 serial + buzzer active (ML runtime unavailable: {ml_err.splitlines()[0]})"
        except Exception as e2:  # noqa: BLE001
            self.hardware_available = False
            self.ml_available = False
            self.hardware_note = f"Serial unavailable ({e2})"

    def close(self) -> None:
        if self._telemetry_task and not self._telemetry_task.done():
            self._telemetry_task.cancel()
        if self._scan_task and not self._scan_task.done():
            self._scan_task.cancel()
        if self.link is not None:
            try:
                self.link.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.camera_bridge.close()
        except Exception:  # noqa: BLE001
            pass

    def device_summary(self) -> dict[str, Any]:
        remote_count = sum(1 for role in self.clients.values() if role == "remote")
        display_count = sum(1 for role in self.clients.values() if role == "display")
        if self.link is None:
            return {
                "hardware_available": self.hardware_available,
                "connected": False,
                "streaming": False,
                "port": None,
                "note": self.hardware_note,
                "model_loaded": self.predictor is not None,
                "ml_available": self.ml_available,
                "remote_clients": remote_count,
                "display_clients": display_count,
            }
        s = self.link.status
        return {
            "hardware_available": self.hardware_available,
            "connected": bool(s.connected),
            "streaming": bool(s.streaming),
            "port": s.port,
            "note": s.last_error or self.hardware_note,
            "model_loaded": self.predictor is not None,
            "ml_available": self.ml_available,
            "audio_frames": int(s.audio_frames),
            "frame_gaps": int(s.frame_gaps),
            "remote_clients": remote_count,
            "display_clients": display_count,
            "mictest": dict(s.last_mictest) if s.last_mictest else None,
        }

    def public_settings(self) -> dict[str, Any]:
        s = dict(self.settings)
        s["has_pin"] = bool(s.get("remote_pin"))
        return s

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": "state_update",
            "state": self.state,
            "settings": self.public_settings(),
            "history": self.history[:25],
            "counts": self.counts,
            "device": self.device_summary(),
            "remote_url": self.remote_url,
            "mobile_live_url": self.mobile_live_url,
            "lan_ip": self.lan_ip,
            "port": self.port,
            "https_port": self.https_port,
        }

    # ----------------------------------------------------------- WebSocket
    async def register(self, ws: WebSocket, role: str) -> None:
        await ws.accept()
        self.clients[ws] = role
        await ws.send_json(self.snapshot())
        await self.broadcast_device()

    async def unregister(self, ws: WebSocket) -> None:
        self.clients.pop(ws, None)
        await self.broadcast_device()

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_json(payload)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.clients.pop(ws, None)

    async def broadcast_device(self) -> None:
        await self.broadcast({"type": "device_status", "device": self.device_summary()})

    async def telemetry_loop(self) -> None:
        """Streams live waveform + FFT snapshots during scans and active buzzer playback."""
        while True:
            active_capture = (
                self.state.get("status") == "scanning"
                or time.monotonic() < self._audio_capture_until
            )
            await asyncio.sleep(0.06 if active_capture else 0.15)
            if not self.clients or self.link is None:
                continue
            s = self.link.status
            dev_state = (bool(s.connected), bool(s.streaming), str(s.last_error or ""))
            if self._last_conn_state != dev_state:
                self._last_conn_state = dev_state
                await self.broadcast_device()
            live_capture = time.monotonic() < self._audio_capture_until
            if self.state.get("status") != "scanning" and not live_capture:
                continue
            if not (s.connected and s.streaming):
                continue
            try:
                sr = int(s.device.get("rate") or self.cfg["audio"]["sample_rate"])
                nyquist = sr / 2.0
                if self._np is not None and hasattr(self.link, "recent_audio"):
                    np = self._np
                    buf = self.link.recent_audio(0.12)
                    if len(buf) < 512:
                        continue
                    tail = buf[-min(len(buf), 1024):]
                    tail = tail - float(np.mean(tail))
                    rms_val = float(np.sqrt(np.mean(tail ** 2)))
                    rms_db = round(float(20.0 * np.log10(max(rms_val, 1e-7))), 1)
                    peak = round(float(np.max(np.abs(tail))), 4)
                    peak_db = round(float(20.0 * np.log10(max(peak, 1e-7))), 1)
                    # Contiguous 256 samples (16 ms at 16 kHz) - zero decimation aliasing
                    wf = [round(float(v), 5) for v in tail[-256:]]

                    win = tail * np.hanning(len(tail))
                    mag = np.abs(np.fft.rfft(win)) / max(1.0, len(tail) * 0.25)
                    freqs = np.fft.rfftfreq(len(win), 1.0 / sr)
                    dom_idx = int(np.argmax(mag[1:])) + 1 if len(mag) > 1 else 0
                    dom_hz = round(float(freqs[dom_idx]) if len(mag) else 0.0, 0)
                    bins = np.array_split(mag[1:], 128) if len(mag) > 129 else [mag]
                    spec_db = [round(float(max(-120.0, min(0.0, 20.0 * np.log10(np.max(b) + 1e-12)))), 1) if len(b) else -120.0 for b in bins]
                    mx_norm = max([float(np.max(b)) if len(b) else 0.0 for b in bins]) or 1.0
                    spec_norm = [round((float(np.max(b)) if len(b) else 0.0) / mx_norm, 3) for b in bins]
                    mask_5k = (freqs >= 4500.0) & (freqs <= 5600.0)
                    band_5k_db = round(float(max(-120.0, min(0.0, 20.0 * np.log10(np.max(mag[mask_5k]) + 1e-12)))), 1) if mask_5k.any() else -120.0
                else:
                    # Pure-Python 512-pt FFT path via LiteESP32Link
                    tail = self.link.recent_samples(0.06)
                    if len(tail) < 512:
                        continue
                    seg = tail[-512:]
                    mean = sum(seg) / len(seg)
                    centered = [v - mean for v in seg]
                    rms_val = math.sqrt(sum(v * v for v in centered) / len(centered))
                    rms_db = round(20.0 * math.log10(max(rms_val, 1e-7)), 1)
                    peak = round(max(abs(v) for v in centered), 4)
                    peak_db = round(20.0 * math.log10(max(peak, 1e-7)), 1)
                    # Contiguous 256 samples (16 ms at 16 kHz) - zero decimation aliasing
                    wf = [round(v, 5) for v in centered[-256:]]
                    spec_db, dom_hz, band_5k_db = fft_spectrum_db(centered, sr, n_fft=512, out_bins=128)
                    spec_norm = [round(max(0.0, min(1.0, (db + 115.0) / 115.0)), 3) for db in spec_db]

                # Track quiet ambient baseline (slow downward / steady adaptation, ignores loud bursts)
                if self._ambient_db is None:
                    self._ambient_db = rms_db
                elif rms_db < self._ambient_db + 6.0:
                    self._ambient_db = 0.92 * self._ambient_db + 0.08 * rms_db
                ambient_db = round(self._ambient_db, 1)
                snr_db = round(rms_db - ambient_db, 1)

                await self.broadcast({
                    "type": "audio_frame",
                    "sample_rate": sr,
                    "max_freq_hz": int(nyquist),
                    "rms_db": rms_db,
                    "peak_db": peak_db,
                    "ambient_db": ambient_db,
                    "snr_db": snr_db,
                    "band_5k_db": band_5k_db,
                    "dominant_hz": dom_hz,
                    "peak": peak,
                    "waveform": wf,
                    "spectrum": spec_norm,
                    "spectrum_db": spec_db,
                    "live_capture": live_capture,
                })
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------ commands
    def _check_pin(self, pin: str | None) -> bool:
        expected = str(self.settings.get("remote_pin") or "").strip()
        if not expected:
            return True
        return str(pin or "").strip() == expected

    def _format_result(self, label: str, confidence: float, probs: dict[str, float],
                       source: str, reason: str = "") -> dict[str, Any]:
        meta = CLASS_META.get(label, CLASS_META["unknown"])
        title = meta["title"]
        headline = meta["headline"]
        if label == "unsealed" and self.settings.get("open_label") == "OPEN / UNSEALED":
            title = "OPEN / UNSEALED"
            headline = "BOTTLE OPEN / UNSEALED"
        return {
            "status": "result",
            "result": label,
            "title": title,
            "headline": headline,
            "subtitle": meta["subtitle"],
            "color": meta["color"],
            "beeps": "" if source == "camera" else meta["beeps"],
            "confidence": confidence if self.settings.get("show_probabilities", True) else 0.0,
            "show_confidence": bool(self.settings.get("show_probabilities", True)),
            "probabilities": probs,
            "source": source,
            "reason": reason,
            "scan_progress": 100,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }

    def _record_entry(self, state: dict[str, Any]) -> None:
        if not self.settings.get("log_to_history", True):
            return
        label = state["result"]
        self.counts["total"] += 1
        if label in self.counts:
            self.counts[label] += 1
        entry = {
            "time": state["timestamp"],
            "result": label,
            "title": state["title"],
            "color": state["color"],
            "confidence": state["confidence"],
            "source": state["source"],
            "probabilities": state["probabilities"],
        }
        self.history.insert(0, entry)
        del self.history[50:]

    def _buzzer_pattern_seconds(self, label: str) -> float:
        buzz_pattern = "sealed" if label in ("sealed", "loose", "unsealed") else label
        patterns = (self.cfg.get("buzzer", {}) or {}).get("patterns", {}) or {}
        steps = patterns.get(buzz_pattern.upper()) or ([600] if buzz_pattern == "unknown" else [200])
        try:
            return sum(int(x) for x in steps) / 1000.0
        except (TypeError, ValueError):
            return 1.0

    def _fire_buzzer_async(self, label: str) -> None:
        if not self.settings.get("trigger_buzzer_feedback", True):
            return
        if self.link is None or not self.link.status.connected:
            return

        # Use the sealed buzzer pattern/method consistently for sealed, loose, and unsealed.
        buzz_pattern = "sealed" if label in ("sealed", "loose", "unsealed") else label
        pattern_s = self._buzzer_pattern_seconds(label)
        self._audio_capture_until = max(self._audio_capture_until, time.monotonic() + pattern_s + 0.5)
        loop = self._loop

        def _buzz() -> None:
            try:
                self.link.buzz(buzz_pattern)
                if loop is not None:
                    asyncio.run_coroutine_threadsafe(
                        self.broadcast({"type": "buzzer_event", "ok": True, "pattern": label}),
                        loop,
                    )
            except Exception as e:  # noqa: BLE001
                if loop is not None:
                    asyncio.run_coroutine_threadsafe(
                        self.broadcast({"type": "buzzer_event", "ok": False, "message": str(e)}),
                        loop,
                    )

        threading.Thread(target=_buzz, daemon=True).start()

    def _fire_excite_async(self, ms: int) -> None:
        if self.link is None or not self.link.status.connected:
            return
        loop = self._loop

        def _pulse() -> None:
            try:
                try:
                    self.link.excite_tone(ms)
                except Exception as first_err:  # noqa: BLE001
                    if "busy" in str(first_err).lower():
                        self.link.buzz("off")
                        time.sleep(0.05)
                        self.link.excite_tone(ms)
                    else:
                        raise
                if loop is not None:
                    asyncio.run_coroutine_threadsafe(
                        self.broadcast({"type": "buzzer_event", "ok": True, "pattern": f"EXCITE {ms}ms"}),
                        loop,
                    )
            except Exception as e:  # noqa: BLE001
                if loop is not None:
                    asyncio.run_coroutine_threadsafe(
                        self.broadcast({"type": "buzzer_event", "ok": False, "message": str(e)}),
                        loop,
                    )

        threading.Thread(target=_pulse, daemon=True).start()

    async def trigger_remote(self, label: str, source: str = "remote", pin: str | None = None) -> tuple[bool, str]:
        if source == "remote" and not self.settings.get("remote_enabled", True):
            return False, "Mobile remote control is disabled in settings."
        if source == "remote" and not self._check_pin(pin):
            return False, "Incorrect remote PIN."

        label = label.lower().strip()
        if label in ("open", "unseal"):
            label = "unsealed"
        elif label in ("seal",):
            label = "sealed"
        elif label in ("loosely_sealed", "loosely sealed", "loose_seal"):
            label = "loose"

        async with self._lock:
            self._action_seq += 1
            seq = self._action_seq
            if self._scan_task and not self._scan_task.done():
                self._scan_task.cancel()

            if label == "reset":
                self.state = self._ready_state()
                await self.broadcast(self.snapshot())
                return True, "Reset to ready"

            if label not in ("sealed", "loose", "unsealed", "unknown"):
                return False, f"Unknown class {label!r}"

            delay = float(self.settings.get("scan_delay_s", 0.0))
            if delay <= 0.05:
                conf, probs = _synthetic_probs(label, str(self.settings.get("confidence_mode", "realistic")))
                self.state = self._format_result(label, conf, probs, source)
                self._record_entry(self.state)
                self._fire_buzzer_async(label)
                await self.broadcast(self.snapshot())
                return True, f"Displayed {self.state['title']}"

            self.state = {
                "status": "scanning",
                "result": None,
                "title": "ANALYZING SEAL...",
                "headline": "CHAMBER EXCITATION ACTIVE",
                "subtitle": "Sampling acoustic resonance & ring-down response",
                "color": "scanning",
                "confidence": 0.0,
                "probabilities": {"sealed": 0.0, "loose": 0.0, "unsealed": 0.0},
                "source": source,
                "reason": "",
                "beeps": "",
                "scan_progress": 5,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            }
            await self.broadcast(self.snapshot())
            self._scan_task = asyncio.create_task(self._complete_delayed_trigger(seq, label, source, delay))
            return True, f"Scanning ({delay:.1f}s) -> {label}"

    async def _complete_delayed_trigger(self, seq: int, label: str, source: str, delay: float) -> None:
        try:
            play_excite = bool(
                self.settings.get("trigger_excite_bursts", True)
                and self.link is not None
                and self.link.status.connected
            )

            # Build realistic excitation burst schedule (up to 3 bursts) starting at t=0
            # immediately on button press, finishing >=0.45s before the result beep.
            burst_times: list[float] = []
            pulse_ms = 0
            if play_excite and delay >= 0.7:
                pre_s = 0.0
                margin_s = 0.45
                usable = max(0.2, delay - pre_s - margin_s)
                n_bursts = 3 if delay >= 2.8 else (2 if delay >= 1.3 else 1)
                gap_s = 0.35 if delay >= 2.8 else (0.28 if n_bursts > 1 else 0.0)
                pulse_s = min(1.0, max(0.18, (usable - gap_s * (n_bursts - 1)) / n_bursts))
                pulse_ms = int(pulse_s * 1000)
                for b in range(n_bursts):
                    burst_times.append(pre_s + b * (pulse_s + gap_s))

            if burst_times:
                self._fire_excite_async(pulse_ms)
                next_burst = 1
            else:
                next_burst = 0

            play_buzzer = bool(
                self.settings.get("trigger_buzzer_feedback", True)
                and self.link is not None
                and self.link.status.connected
            )
            buzz_wait_s = (self._buzzer_pattern_seconds(label) + 0.15) if play_buzzer else 0.0
            total_s = delay + buzz_wait_s

            t0 = time.monotonic()
            tick = 0.12
            buzzer_fired = False
            while True:
                elapsed = time.monotonic() - t0
                if next_burst < len(burst_times) and elapsed >= burst_times[next_burst]:
                    if seq != self._action_seq:
                        return
                    self._fire_excite_async(pulse_ms)
                    next_burst += 1

                if play_buzzer and not buzzer_fired and elapsed >= delay:
                    if seq != self._action_seq:
                        return
                    self._fire_buzzer_async(label)
                    buzzer_fired = True

                if elapsed >= total_s:
                    break

                async with self._lock:
                    if seq != self._action_seq:
                        return
                    prog = min(98, max(5, int((elapsed / total_s) * 97)))
                    if prog != self.state.get("scan_progress"):
                        self.state["scan_progress"] = prog
                        await self.broadcast({"type": "scan_progress", "scan_progress": prog})

                next_milestone = total_s if (buzzer_fired or not play_buzzer) else delay
                await asyncio.sleep(min(tick, max(0.02, next_milestone - elapsed)))

            async with self._lock:
                if seq != self._action_seq:
                    return
                conf, probs = _synthetic_probs(label, str(self.settings.get("confidence_mode", "realistic")))
                self.state = self._format_result(label, conf, probs, source)
                self._record_entry(self.state)
                await self.broadcast(self.snapshot())
        except asyncio.CancelledError:
            return

    async def trigger_real_scan(self, source: str = "display", pin: str | None = None) -> tuple[bool, str]:
        if source == "remote" and not self.settings.get("remote_enabled", True):
            return False, "Mobile remote control is disabled."
        if source == "remote" and not self._check_pin(pin):
            return False, "Incorrect remote PIN."
        if not self.hardware_available or self.link is None or not self.link.status.connected:
            return False, "ESP32-S3 is not connected on USB serial."

        async with self._lock:
            self._action_seq += 1
            seq = self._action_seq
            if self._scan_task and not self._scan_task.done():
                self._scan_task.cancel()

            self.state = {
                "status": "scanning",
                "result": None,
                "title": "ACOUSTIC SCAN...",
                "headline": "MEASURING CHAMBER RESPONSE",
                "subtitle": "Playing 3 buzzer bursts · Keep hands off chamber",
                "color": "scanning",
                "confidence": 0.0,
                "probabilities": {"sealed": 0.0, "loose": 0.0, "unsealed": 0.0},
                "source": source,
                "reason": "",
                "beeps": "",
                "scan_progress": 10,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            }
            await self.broadcast(self.snapshot())
            if self.predictor is not None and self._measure_fn is not None:
                self._scan_task = asyncio.create_task(self._run_real_scan_task(seq))
            else:
                self._scan_task = asyncio.create_task(self._run_lite_chamber_probe_task(seq))
            return True, "Acoustic scan started"

    async def _run_real_scan_task(self, seq: int) -> None:
        try:
            ct = await asyncio.to_thread(self._measure_fn, self.link, self.cfg)
            d = await asyncio.to_thread(self.predictor.predict_take, ct.audio, ct.sample_rate, ct.excite_mask)
            name = f"live_{datetime.now():%Y%m%d-%H%M%S}_{d.label}.wav"
            out_path = project_path(self.cfg, "recordings") / "live" / name
            await asyncio.to_thread(
                self._save_wav_fn,
                out_path,
                ct.audio,
                ct.sample_rate,
                metadata={"excite_segments": self._excite_segments_fn(ct.excite_mask), "result": d.label},
            )
            await asyncio.to_thread(
                self._log_history_fn,
                self.cfg,
                d,
                f"recordings/live/{name}",
                self.predictor.bundle["model_id"],
                "web_dashboard",
            )
            async with self._lock:
                if seq != self._action_seq:
                    return
                self.state = self._format_result(
                    d.label,
                    float(d.confidence),
                    {k: round(float(v), 4) for k, v in d.probabilities.items()},
                    "acoustic",
                    reason=d.reason if d.reason != "ok" else "",
                )
                self._record_entry(self.state)
                self._fire_buzzer_async(d.label)
                await self.broadcast(self.snapshot())
        except asyncio.CancelledError:
            return
        except Exception as e:  # noqa: BLE001
            async with self._lock:
                if seq != self._action_seq:
                    return
                self.state = self._format_result("unknown", 0.0, {"sealed": 0.0, "loose": 0.0, "unsealed": 0.0},
                                                 "acoustic", reason=str(e))
                await self.broadcast(self.snapshot())

    async def _run_lite_chamber_probe_task(self, seq: int) -> None:
        """Runs the physical 3-burst chamber excitation & SNR check when ML runtime is unavailable."""
        try:
            m = self.cfg.get("measurement", {})
            repeats = int(m.get("repeats", 3))
            stim_ms = int(m.get("stimulus_ms", 1000))
            gap_s = float(m.get("gap_s", 0.7))
            pre_s = float(m.get("pre_s", 0.5))

            await asyncio.sleep(pre_s)
            amb_samples = self.link.recent_samples(0.35)
            amb_rms = math.sqrt(sum(v * v for v in amb_samples) / len(amb_samples)) if amb_samples else 1e-7
            amb_db = 20.0 * math.log10(max(amb_rms, 1e-7))

            stim_levels: list[float] = []
            for i in range(repeats):
                if seq != self._action_seq:
                    return
                self._fire_excite_async(stim_ms)
                await asyncio.sleep(stim_ms / 1000.0 * 0.75)
                s_samples = self.link.recent_samples(0.35)
                if s_samples:
                    s_rms = math.sqrt(sum(v * v for v in s_samples) / len(s_samples))
                    stim_levels.append(20.0 * math.log10(max(s_rms, 1e-7)))
                await asyncio.sleep(stim_ms / 1000.0 * 0.25 + gap_s)
                async with self._lock:
                    if seq != self._action_seq:
                        return
                    self.state["scan_progress"] = min(95, int(((i + 1) / repeats) * 90))
                    await self.broadcast({"type": "scan_progress", "scan_progress": self.state["scan_progress"]})

            stim_db = sum(stim_levels) / len(stim_levels) if stim_levels else -120.0
            snr_db = stim_db - amb_db
            async with self._lock:
                if seq != self._action_seq:
                    return
                reason = (
                    f"Chamber bursts measured (+{snr_db:.1f} dB SNR), but ML classifier could not load in this .venv "
                    f"(recreate .venv locally to enable full acoustic ML prediction)."
                )
                self.state = self._format_result("unknown", 0.0, {"sealed": 0.0, "loose": 0.0, "unsealed": 0.0},
                                                 "acoustic", reason=reason)
                self._fire_buzzer_async("unknown")
                await self.broadcast(self.snapshot())
        except asyncio.CancelledError:
            return
        except Exception as e:  # noqa: BLE001
            async with self._lock:
                if seq != self._action_seq:
                    return
                self.state = self._format_result("unknown", 0.0, {"sealed": 0.0, "loose": 0.0, "unsealed": 0.0},
                                                 "acoustic", reason=str(e))
                await self.broadcast(self.snapshot())

    async def update_settings(self, patch: dict[str, Any], pin: str | None = None,
                              from_remote: bool = False) -> tuple[bool, str]:
        if from_remote and not self._check_pin(pin):
            return False, "Incorrect remote PIN."
        async with self._lock:
            for k, v in patch.items():
                if k not in DEFAULT_SETTINGS:
                    continue
                if k == "scan_delay_s":
                    self.settings[k] = max(0.0, min(10.0, float(v)))
                elif k in ("remote_enabled", "trigger_excite_bursts", "trigger_buzzer_feedback",
                           "show_probabilities", "log_to_history"):
                    self.settings[k] = bool(v)
                elif k == "confidence_mode" and v in ("realistic", "exact"):
                    self.settings[k] = v
                elif k == "open_label" and v in ("UNSEALED", "OPEN / UNSEALED"):
                    self.settings[k] = v
                elif k == "remote_pin" and not from_remote:
                    self.settings[k] = str(v).strip()[:12]
            self._save_settings()
            await self.broadcast({"type": "settings_update", "settings": self.public_settings()})
            return True, "Settings updated"

    async def clear_history(self) -> None:
        async with self._lock:
            self.history.clear()
            self.counts = {"total": 0, "sealed": 0, "loose": 0, "unsealed": 0, "unknown": 0}
            await self.broadcast(self.snapshot())

    async def inspect_camera_frame(
        self,
        image_b64: str,
        roi: dict[str, float] | None = None,
        record: bool = True,
    ) -> dict[str, Any]:
        """Run YOLOv11 cap inspection on a camera frame and broadcast verdict."""
        res = await asyncio.to_thread(self.camera_bridge.inspect_b64, image_b64, roi)
        if not res.get("ok"):
            return res

        async with self._lock:
            # Never cancel an in-progress Acoustic Scan during background Live Auto preview polling
            if not record and self.state.get("status") == "scanning":
                return {**res, "state": self.state}
            if not record and not res.get("detected"):
                return {**res, "state": self.state}

            self._action_seq += 1
            if self._scan_task and not self._scan_task.done():
                self._scan_task.cancel()

            if res.get("detected"):
                label = str(res.get("label") or "unknown")
                conf = float(res.get("confidence") or 0.0)
                probs = res.get("probabilities") or {"sealed": 0.0, "loose": 0.0, "unsealed": 0.0}
                reason = f"Optical YOLOv11 detection ({len(res.get('boxes') or [])} cap region)"
                self.state = self._format_result(label, conf, probs, "camera", reason=reason)
                if record:
                    self._record_entry(self.state)
                await self.broadcast(self.snapshot())
            elif record:
                self.state = self._format_result(
                    "unknown",
                    0.0,
                    {"sealed": 0.0, "loose": 0.0, "unsealed": 0.0},
                    "camera",
                    reason="No bottle cap detected inside optical frame. Center the cap in the ROI square and retry.",
                )
                await self.broadcast(self.snapshot())

            return {**res, "state": self.state}


def create_app(cfg: dict[str, Any] | None = None, port: int = 8000, enable_esp32: bool = True,
               serial_port: str | None = None, https_port: int | None = 8443) -> Starlette:
    cfg = cfg or load_config()
    hub = InspectionHub(cfg, port=port, enable_esp32=enable_esp32, serial_port=serial_port, https_port=https_port)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette):
        hub._loop = asyncio.get_running_loop()
        hub._telemetry_task = asyncio.create_task(hub.telemetry_loop())
        try:
            yield
        finally:
            hub.close()

    NO_CACHE = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}

    async def index(_request):
        return FileResponse(WEB_DIR / "index.html", headers=NO_CACHE)

    async def remote_page(_request):
        return FileResponse(WEB_DIR / "remote.html", headers=NO_CACHE)

    async def circuit_page(_request):
        return FileResponse(WEB_DIR / "circuit.html", headers=NO_CACHE)

    async def chamber3d_page(_request):
        return FileResponse(WEB_DIR / "chamber3d.html", headers=NO_CACHE)

    async def conveyor_page(_request):
        return FileResponse(WEB_DIR / "conveyor.html", headers=NO_CACHE)

    async def telemetry_page(_request):
        return FileResponse(WEB_DIR / "telemetry.html", headers=NO_CACHE)

    async def logs_page(_request):
        return FileResponse(WEB_DIR / "logs.html", headers=NO_CACHE)

    async def get_state(_request):
        return JSONResponse(hub.snapshot())

    async def get_qr(_request):
        return Response(hub.qr_svg_markup, media_type="image/svg+xml")

    async def post_trigger(request):
        body = await request.json()
        action = str(body.get("action") or body.get("label") or "").strip().lower()
        source = str(body.get("source") or "remote").strip().lower()
        pin = body.get("pin")
        if action == "scan":
            ok, msg = await hub.trigger_real_scan(source=source, pin=pin)
        elif action == "buzz_test":
            if hub.link is not None and hub.link.status.connected:
                try:
                    hub._audio_capture_until = max(hub._audio_capture_until, time.monotonic() + 0.8)
                    await asyncio.to_thread(hub.link.buzz, "test")
                    ok, msg = True, "Buzzer test sent"
                except Exception as e:  # noqa: BLE001
                    ok, msg = False, str(e)
            else:
                ok, msg = False, "ESP32 not connected"
        elif action == "mic_test":
            if hub.link is not None and hub.link.status.connected:
                try:
                    res = await asyncio.to_thread(hub.link.mic_test)
                    await hub.broadcast_device()
                    ok, msg = True, f"Mic: {res.get('verdict')} (rms={res.get('rms')})"
                except Exception as e:  # noqa: BLE001
                    ok, msg = False, str(e)
            else:
                ok, msg = False, "ESP32 not connected"
        else:
            ok, msg = await hub.trigger_remote(action, source=source, pin=pin)
        return JSONResponse({"ok": ok, "message": msg, "state": hub.state}, status_code=200 if ok else 400)

    async def post_settings(request):
        body = await request.json()
        patch = body.get("settings") if isinstance(body.get("settings"), dict) else body
        from_remote = bool(body.get("from_remote", False))
        pin = body.get("pin")
        ok, msg = await hub.update_settings(patch, pin=pin, from_remote=from_remote)
        return JSONResponse({"ok": ok, "message": msg, "settings": hub.public_settings()},
                            status_code=200 if ok else 403)

    async def post_clear_history(_request):
        await hub.clear_history()
        return JSONResponse({"ok": True})

    async def post_camera_inspect(request):
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": "Invalid JSON payload"}, status_code=400)
        image_b64 = str(body.get("image") or body.get("image_b64") or "")
        roi = body.get("roi") if isinstance(body.get("roi"), dict) else None
        record = bool(body.get("record", True))
        res = await hub.inspect_camera_frame(image_b64, roi=roi, record=record)
        status = 200 if res.get("ok") else 400
        return JSONResponse(res, status_code=status)

    async def ws_endpoint(ws: WebSocket):
        role = ws.query_params.get("role", "display")
        if role not in ("display", "remote"):
            role = "display"
        await hub.register(ws, role)
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                mtype = msg.get("type")
                if mtype == "trigger":
                    action = str(msg.get("action") or "")
                    source = str(msg.get("source") or role)
                    pin = msg.get("pin")
                    if action == "scan":
                        ok, text = await hub.trigger_real_scan(source=source, pin=pin)
                    elif action == "buzz_test":
                        if hub.link is not None and hub.link.status.connected:
                            try:
                                hub._audio_capture_until = max(hub._audio_capture_until, time.monotonic() + 0.8)
                                await asyncio.to_thread(hub.link.buzz, "test")
                                ok, text = True, "Buzzer test sent"
                            except Exception as e:  # noqa: BLE001
                                ok, text = False, str(e)
                        else:
                            ok, text = False, "ESP32 not connected"
                    elif action == "mic_test":
                        if hub.link is not None and hub.link.status.connected:
                            try:
                                res = await asyncio.to_thread(hub.link.mic_test)
                                await hub.broadcast_device()
                                ok, text = True, f"Mic: {res.get('verdict')}"
                            except Exception as e:  # noqa: BLE001
                                ok, text = False, str(e)
                        else:
                            ok, text = False, "ESP32 not connected"
                    else:
                        ok, text = await hub.trigger_remote(action, source=source, pin=pin)
                    if not ok:
                        await ws.send_json({"type": "error", "message": text})
                elif mtype == "update_settings":
                    ok, text = await hub.update_settings(
                        msg.get("settings") or {},
                        pin=msg.get("pin"),
                        from_remote=(role == "remote"),
                    )
                    if not ok:
                        await ws.send_json({"type": "error", "message": text})
                elif mtype == "clear_history":
                    await hub.clear_history()
                elif mtype == "ping":
                    await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            await hub.unregister(ws)

    routes = [
        Route("/", index),
        Route("/remote", remote_page),
        Route("/remote/", remote_page),
        Route("/remote.html", remote_page),
        Route("/circuit", circuit_page),
        Route("/circuit/", circuit_page),
        Route("/circuit.html", circuit_page),
        Route("/chamber3d", chamber3d_page),
        Route("/chamber3d/", chamber3d_page),
        Route("/chamber3d.html", chamber3d_page),
        Route("/conveyor", conveyor_page),
        Route("/conveyor/", conveyor_page),
        Route("/conveyor.html", conveyor_page),
        Route("/telemetry", telemetry_page),
        Route("/telemetry/", telemetry_page),
        Route("/telemetry.html", telemetry_page),
        Route("/logs", logs_page),
        Route("/logs/", logs_page),
        Route("/logs.html", logs_page),
        Route("/api/state", get_state),
        Route("/api/qr.svg", get_qr),
        Route("/api/trigger", post_trigger, methods=["POST"]),
        Route("/api/settings", post_settings, methods=["POST"]),
        Route("/api/history/clear", post_clear_history, methods=["POST"]),
        Route("/api/camera/inspect", post_camera_inspect, methods=["POST"]),
        WebSocketRoute("/ws", ws_endpoint),
        Mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static"),
    ]
    from starlette.middleware.base import BaseHTTPMiddleware

    class NoCacheMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            response = await call_next(request)
            if request.url.path.startswith("/static/") or request.url.path in ("/", "/remote", "/circuit", "/chamber3d", "/conveyor", "/telemetry", "/logs"):
                response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            return response

    app = Starlette(routes=routes, lifespan=lifespan)
    app.add_middleware(NoCacheMiddleware)
    app.state.hub = hub
    return app


def _ensure_dev_tls_cert(cert_dir: Path, lan_ip: str) -> tuple[str, str] | None:
    """Create or reuse a local self-signed TLS cert with SANs for localhost & LAN IP."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "dev_cert.pem"
    key_path = cert_dir / "dev_key.pem"
    meta_path = cert_dir / "dev_cert_ip.txt"
    if cert_path.exists() and key_path.exists() and meta_path.exists():
        if meta_path.read_text().strip() == lan_ip:
            return str(cert_path), str(key_path)
    try:
        san = f"DNS:localhost,IP:127.0.0.1,IP:{lan_ip}"
        cmd = [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(key_path),
            "-out", str(cert_path),
            "-days", "365",
            "-subj", f"/CN={lan_ip}",
            "-addext", f"subjectAltName={san}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and cert_path.exists() and key_path.exists():
            meta_path.write_text(lan_ip)
            return str(cert_path), str(key_path)
    except Exception:  # noqa: BLE001
        pass
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--https-port", type=int, default=8443, help="Companion HTTPS port for mobile live camera video (0 to disable)")
    ap.add_argument("--serial-port", default=None)
    ap.add_argument("--no-esp32", action="store_true", help="Run display & mobile remote without opening serial port")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    lan_ip = detect_lan_ip()
    tls = _ensure_dev_tls_cert(project_path(cfg, "results"), lan_ip) if a.https_port > 0 else None
    active_https_port = a.https_port if tls is not None else None
    app = create_app(cfg, port=a.port, enable_esp32=not a.no_esp32, serial_port=a.serial_port, https_port=active_https_port)
    hub: InspectionHub = app.state.hub
    print(f"\n  SealCheck QC Web Server")
    print(f"  Desktop Display : http://localhost:{a.port}")
    if active_https_port:
        print(f"  Mobile Live Cam : https://{hub.lan_ip}:{active_https_port}")
    print(f"  Mobile Remote   : {hub.remote_url}")
    print(f"  Hardware Status : {hub.hardware_note}\n")

    if not tls:
        uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
        return 0

    cert_file, key_file = tls

    async def _serve_dual() -> None:
        http_srv = uvicorn.Server(uvicorn.Config(app, host=a.host, port=a.port, log_level="warning"))
        https_srv = uvicorn.Server(
            uvicorn.Config(
                app,
                host=a.host,
                port=a.https_port,
                log_level="warning",
                lifespan="off",
                ssl_certfile=cert_file,
                ssl_keyfile=key_file,
            )
        )
        await asyncio.gather(http_srv.serve(), https_srv.serve())

    try:
        asyncio.run(_serve_dual())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
