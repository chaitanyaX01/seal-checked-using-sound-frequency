"""Helpers shared by the command-line tools."""
from __future__ import annotations

import select
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from audio.audio_processing import LiveEventWatcher
from audio.serial_receiver import DeviceError, ESP32Link, Recorder, list_candidate_ports


def connect(cfg: dict[str, Any], port: str | None = None, timeout: float = 6.0) -> ESP32Link:
    """Opens the link and waits until the board answers. Exits with help text if it can't."""
    link = ESP32Link(cfg, port=port).start()
    if not link.wait_connected(timeout):
        link.close()
        ports = list_candidate_ports()
        print("\nCould not connect to the ESP32-S3.")
        print(f"Reason: {link.status.last_error or 'no serial port found'}")
        print("Serial ports seen:")
        for p in ports:
            print(f"   {p['device']:40s} {p['kind'] or p['description']}")
        print("Check the USB data cable, close Arduino Serial Monitor, or pass --port /dev/cu.usbmodemXXXX")
        sys.exit(2)
    # wait for the configuration exchange to finish
    end = time.time() + timeout
    while time.time() < end:
        try:
            link.ping()
            if link.status.device.get("rate"):
                break
        except DeviceError:
            pass
        time.sleep(0.2)
    return link


def stdin_line_ready(timeout: float = 0.0) -> bool:
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    return bool(r)


@dataclass
class Take:
    audio: np.ndarray
    sample_rate: int
    bytes_per_sample: int | None
    buzzer_frames: int
    frame_gaps: int
    read_errors: int
    stopped_by: str


def record_take(link: ESP32Link, cfg: dict[str, Any], auto_stop: bool = True, fixed_seconds: float | None = None,
                floor_db: float | None = None, show_level: bool = True) -> Take:
    """Operator-triggered capture.

    Starts immediately. Stops when (a) fixed_seconds elapse, or (b) the user
    presses Enter, or (c) auto_stop and the event watcher saw a sound followed
    by quiet, or (d) the max capture time is reached.
    """
    ev = cfg["event"]
    rec = Recorder(link)
    sr = int(cfg["audio"]["sample_rate"])
    watcher = LiveEventWatcher(sr, ev, floor_db)
    rec.on_frame = watcher.feed
    if not link.status.streaming:
        link.start_stream()
    rec.start()
    limit = fixed_seconds if fixed_seconds else float(ev.get("max_capture_s", 6.0))
    stopped_by = "max time"
    t0 = time.time()
    last_draw = 0.0
    while True:
        el = time.time() - t0
        if el >= limit:
            stopped_by = "fixed time" if fixed_seconds else "max time"
            break
        if stdin_line_ready(0.05):
            sys.stdin.readline()
            stopped_by = "operator"
            break
        if auto_stop and not fixed_seconds and watcher.done and watcher.seen_event:
            stopped_by = "event ended"
            break
        if show_level and time.time() - last_draw > 0.1:
            last = link.recent_audio(0.1)
            lvl = float(np.sqrt(np.mean(last ** 2))) if len(last) else 0.0
            db = 20 * np.log10(max(lvl, 1e-7))
            bar = "#" * int(max(0, min(40, (db + 90) / 2)))
            state = "EVENT" if watcher.in_event else ("heard" if watcher.seen_event else "waiting")
            sys.stdout.write(f"\r  {el:4.1f}s  {db:6.1f} dBFS |{bar:<40s}| {state:7s}  (Enter = stop) ")
            sys.stdout.flush()
            last_draw = time.time()
    audio = rec.stop()
    if show_level:
        sys.stdout.write("\n")
    return Take(audio, rec.sample_rate or sr, rec.bytes_per_sample, rec.buzzer_frames, rec.gaps, rec.read_errors,
                stopped_by)
