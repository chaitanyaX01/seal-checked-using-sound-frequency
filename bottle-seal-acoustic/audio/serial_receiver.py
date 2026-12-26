"""USB-serial link to the ESP32-S3.

ESP32Link runs one background thread that
  * finds and opens the serial port (and keeps retrying if it is unplugged),
  * parses framed packets (audio, status, acks, errors),
  * keeps the last few seconds of audio in a ring buffer for live plots,
  * hands every audio frame to subscribers (e.g. a Recorder),
  * re-applies the configuration when the board resets or reconnects.

Commands are sent as text lines and never share the device->Mac direction
with audio, so they cannot corrupt the audio stream.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

from audio import protocol as P

log = logging.getLogger("bottleseal.serial")

# USB vendor ids of the usual ESP32-S3 dev board connections.
KNOWN_VIDS = {
    0x303A: "Espressif native USB",
    0x1A86: "WCH CH34x USB-UART",
    0x10C4: "Silicon Labs CP210x USB-UART",
    0x0403: "FTDI USB-UART",
}


class DeviceError(RuntimeError):
    """The ESP32 answered with an ERROR packet, or did not answer."""


class Transport(Protocol):
    def read(self, n: int) -> bytes: ...
    def write(self, data: bytes) -> int: ...
    def close(self) -> None: ...


def list_candidate_ports() -> list[dict[str, Any]]:
    """Serial ports that look like an ESP32 board, best match first."""
    from serial.tools import list_ports

    out = []
    for p in list_ports.comports():
        score = 0
        if p.vid in KNOWN_VIDS:
            score = 3 if p.vid == 0x303A else 2
        elif "usbmodem" in p.device or "usbserial" in p.device or "wchusbserial" in p.device:
            score = 1
        if "Bluetooth" in p.device or "debug-console" in p.device:
            score = -1
        out.append({
            "device": p.device,
            "description": p.description,
            "vid": p.vid,
            "pid": p.pid,
            "kind": KNOWN_VIDS.get(p.vid, ""),
            "score": score,
        })
    out.sort(key=lambda d: -d["score"])
    return out


def find_port() -> str | None:
    """Best guess for the ESP32 port, or None. On macOS prefer /dev/cu.* names."""
    for c in list_candidate_ports():
        if c["score"] > 0:
            dev = c["device"]
            return dev.replace("/dev/tty.", "/dev/cu.") if dev.startswith("/dev/tty.") else dev
    return None


def _open_pyserial(port: str, baud: int) -> Transport:
    import serial

    # Set DTR/RTS low *before* opening: on USB-UART ("COM") ports these lines
    # drive EN/BOOT, and toggling them would reset the board into the bootloader.
    s = serial.Serial()
    s.port = port
    s.baudrate = baud
    s.timeout = 0.05
    s.write_timeout = 1.0
    s.dtr = False
    s.rts = False
    s.open()
    return s


@dataclass
class LinkStatus:
    connected: bool = False
    port: str | None = None
    streaming: bool = False
    last_error: str = ""
    device: dict[str, str] = field(default_factory=dict)  # latest STATUS / HELLO fields
    last_mictest: dict[str, str] = field(default_factory=dict)
    last_packet_time: float = 0.0
    audio_frames: int = 0
    buzzer_frames: int = 0
    frame_gaps: int = 0
    reconnects: int = 0


class ESP32Link:
    def __init__(self, cfg: dict[str, Any], port: str | None = None,
                 open_fn: Callable[[str, int], Transport] | None = None,
                 port_finder: Callable[[], str | None] | None = None,
                 history_seconds: float = 4.0) -> None:
        self.cfg = cfg
        scfg = cfg.get("serial", {})
        self.requested_port = port or scfg.get("port", "auto")
        self.baud = int(scfg.get("baud", 921600))
        self.reconnect_s = float(scfg.get("reconnect_seconds", 2.0))
        self.cmd_timeout = float(scfg.get("command_timeout_s", 2.0))
        self._open_fn = open_fn or _open_pyserial
        self._find_port = port_finder or find_port

        acfg = cfg.get("audio", {})
        self.sample_rate = int(acfg.get("sample_rate", 16000))
        self._history = deque(maxlen=int(history_seconds * self.sample_rate))
        self._hist_lock = threading.Lock()

        self.status = LinkStatus()
        self._ser: Transport | None = None
        self._write_lock = threading.Lock()
        self._req_lock = threading.RLock()
        self._parser = P.PacketParser()
        self._responses: "queue.Queue[P.Packet]" = queue.Queue()
        self._subscribers: list[Callable[[P.AudioFrame], None]] = []
        self._sub_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._want_stream = False
        self._last_frame_index: int | None = None
        self.events: deque[str] = deque(maxlen=200)

    # ------------------------------------------------------------- lifecycle
    def start(self) -> "ESP32Link":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="esp32-link", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._disconnect("closed")

    def __enter__(self) -> "ESP32Link":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def wait_connected(self, timeout: float = 5.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self.status.connected:
                return True
            time.sleep(0.05)
        return self.status.connected

    # ---------------------------------------------------------- subscribers
    def subscribe(self, fn: Callable[[P.AudioFrame], None]) -> None:
        with self._sub_lock:
            self._subscribers.append(fn)

    def unsubscribe(self, fn: Callable[[P.AudioFrame], None]) -> None:
        with self._sub_lock:
            if fn in self._subscribers:
                self._subscribers.remove(fn)

    def recent_audio(self, seconds: float | None = None) -> np.ndarray:
        with self._hist_lock:
            data = np.fromiter(self._history, dtype=np.float32, count=len(self._history))
        if seconds is not None:
            data = data[-int(seconds * self.sample_rate):]
        return data

    # -------------------------------------------------------------- commands
    def send_line(self, line: str) -> None:
        ser = self._ser
        if ser is None:
            raise DeviceError("ESP32 not connected")
        data = (line.strip() + "\n").encode("ascii")
        try:
            with self._write_lock:
                ser.write(data)
        except Exception as e:  # noqa: BLE001
            self._disconnect(f"write failed: {e}")
            raise DeviceError(f"write failed: {e}") from e
        self._event(f"> {line.strip()}")

    def request(self, line: str, expect: tuple[int, ...], timeout: float | None = None,
                ack_cmd: str | None = None) -> P.Packet:
        """Sends a command and waits for the matching reply packet."""
        with self._req_lock:
            return self._request(line, expect, timeout, ack_cmd)

    def _request(self, line: str, expect: tuple[int, ...], timeout: float | None,
                 ack_cmd: str | None) -> P.Packet:
        # drop stale replies first
        try:
            while True:
                self._responses.get_nowait()
        except queue.Empty:
            pass
        self.send_line(line)
        end = time.time() + (timeout or self.cmd_timeout)
        while time.time() < end:
            try:
                pkt = self._responses.get(timeout=max(0.01, end - time.time()))
            except queue.Empty:
                break
            if pkt.ptype == P.PKT_ERROR:
                raise DeviceError(f"ESP32 rejected '{line}': {pkt.text()}")
            if pkt.ptype in expect:
                if ack_cmd and pkt.ptype == P.PKT_ACK and pkt.fields().get("cmd") != ack_cmd:
                    continue  # an ACK for an earlier command
                return pkt
        raise DeviceError(f"no reply to '{line}' within {timeout or self.cmd_timeout:.1f}s")

    def ping(self) -> dict[str, str]:
        return self.request("PING", (P.PKT_ACK,), ack_cmd="PING").fields()

    def query_status(self) -> dict[str, str]:
        f = self.request("STATUS", (P.PKT_STATUS,)).fields()
        self.status.device.update(f)
        return f

    def mic_test(self) -> dict[str, str]:
        f = self.request("MICTEST", (P.PKT_MICTEST,), timeout=4.0).fields()
        self.status.last_mictest = f
        return f

    def start_stream(self) -> None:
        self._want_stream = True
        self._last_frame_index = None
        self.request("START", (P.PKT_ACK,), ack_cmd="START")
        self.status.streaming = True

    def stop_stream(self) -> None:
        self._want_stream = False
        try:
            self.request("STOP", (P.PKT_ACK,), ack_cmd="STOP")
        finally:
            self.status.streaming = False

    def buzz(self, result: str) -> None:
        self.request(P.cmd_buzz(result), (P.PKT_ACK,), ack_cmd="BUZZ")

    def apply_config(self) -> None:
        """Sends sample rate, frame size, format, guard time and buzzer settings."""
        a = self.cfg.get("audio", {})
        self.request(P.cmd_cfg(rate=int(a.get("sample_rate", 16000)), frame=int(a.get("frame_samples", 256)),
                               bps=int(a.get("bytes_per_sample", 4)), gain=int(a.get("gain_shift", 0)),
                               guard_ms=int(a.get("buzzer_guard_ms", 300)), slot=str(a.get("mic_slot", "L"))),
                     (P.PKT_ACK,))
        b = self.cfg.get("buzzer", {})
        if b:
            self.request(P.cmd_buzzmode(b.get("mode", "active"), int(b.get("tone_hz", 2700))), (P.PKT_ACK,),
                         ack_cmd="BUZZMODE")
            for name, steps in (b.get("patterns") or {}).items():
                self.request(P.cmd_pattern(name, list(steps)), (P.PKT_ACK,), ack_cmd="PATTERN")

    # -------------------------------------------------------------- internals
    def _event(self, msg: str) -> None:
        self.events.append(f"{time.strftime('%H:%M:%S')} {msg}")
        log.debug(msg)

    def _connect(self) -> bool:
        port = self.requested_port
        if not port or port == "auto":
            port = self._find_port()
            if not port:
                self.status.last_error = "No ESP32 serial port found. Is the board plugged in with a data cable?"
                return False
        try:
            self._ser = self._open_fn(port, self.baud)
        except Exception as e:  # noqa: BLE001
            self.status.last_error = f"Cannot open {port}: {e}"
            self._ser = None
            return False
        self._parser.reset()
        self.status.connected = True
        self.status.port = port
        self.status.last_error = ""
        self._event(f"connected to {port}")
        return True

    def _disconnect(self, reason: str) -> None:
        ser, self._ser = self._ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:  # noqa: BLE001
                pass
            self._event(f"disconnected: {reason}")
            self.status.last_error = reason
        self.status.connected = False
        self.status.streaming = False

    def _after_connect(self) -> None:
        """Configures the board; runs in its own thread so replies can be read."""
        try:
            try:
                self.send_line("STOP")
            except DeviceError:
                return
            self.ping()
            self.apply_config()
            self.query_status()
            if self._want_stream:
                self.request("START", (P.PKT_ACK,), ack_cmd="START")
                self.status.streaming = True
        except DeviceError as e:
            self.status.last_error = str(e)
            self._event(f"setup failed: {e}")

    def _run(self) -> None:
        next_try = 0.0
        while not self._stop.is_set():
            if self._ser is None:
                if time.time() < next_try:
                    time.sleep(0.05)
                    continue
                if not self._connect():
                    next_try = time.time() + self.reconnect_s
                    continue
                if self.status.audio_frames or self.status.reconnects or self.status.device:
                    self.status.reconnects += 1
                threading.Thread(target=self._after_connect, daemon=True).start()
            ser = self._ser
            if ser is None:
                continue
            try:
                data = ser.read(4096)
            except Exception as e:  # noqa: BLE001 - unplugged cable raises SerialException/OSError
                self._disconnect(f"read failed: {e}")
                next_try = time.time() + self.reconnect_s
                continue
            if data:
                for pkt in self._parser.feed(data):
                    self._handle(pkt)

    def _handle(self, pkt: P.Packet) -> None:
        self.status.last_packet_time = time.time()
        if pkt.ptype == P.PKT_AUDIO:
            try:
                frame = P.decode_audio(pkt)
            except ValueError as e:
                self._event(f"bad audio packet: {e}")
                return
            self._on_audio(frame)
            return
        text = pkt.text()
        self._event(f"< {pkt.name} {text}")
        if pkt.ptype in (P.PKT_STATUS, P.PKT_HELLO):
            self.status.device.update(pkt.fields())
        if pkt.ptype == P.PKT_HELLO and self.status.connected:
            # The board rebooted (e.g. reset button): restore its configuration.
            threading.Thread(target=self._after_connect, daemon=True).start()
            return
        self._responses.put(pkt)

    def _on_audio(self, frame: P.AudioFrame) -> None:
        st = self.status
        st.audio_frames += 1
        if frame.buzzer:
            st.buzzer_frames += 1
        if self._last_frame_index is not None and frame.frame_index != self._last_frame_index + 1 \
                and frame.frame_index != 0:
            st.frame_gaps += 1
        self._last_frame_index = frame.frame_index
        with self._hist_lock:
            self._history.extend(frame.samples.tolist())
        with self._sub_lock:
            subs = list(self._subscribers)
        for fn in subs:
            try:
                fn(frame)
            except Exception as e:  # noqa: BLE001 - a bad subscriber must not kill the link
                self._event(f"subscriber error: {e}")


class Recorder:
    """Collects audio frames from an ESP32Link between start() and stop().

    Frames flagged BUZZER (beep sounding or within its guard time) are
    replaced by silence and counted, so a beep can never be classified.
    Missing frames (USB drops) are filled with silence to keep timing and
    are counted in `gaps`.
    """

    def __init__(self, link: ESP32Link) -> None:
        self.link = link
        self._chunks: list[np.ndarray] = []
        self._mask_chunks: list[np.ndarray] = []  # True where the chamber stimulus was playing
        self._lock = threading.Lock()
        self.recording = False
        self.sample_rate: int | None = None
        self.bytes_per_sample: int | None = None
        self.buzzer_frames = 0
        self.gaps = 0
        self.read_errors = 0
        self._last_index: int | None = None
        self._frame_len = 0
        self.started_at: float | None = None
        self.on_frame: Callable[[np.ndarray], None] | None = None

    def start(self) -> None:
        with self._lock:
            self._chunks = []
            self._mask_chunks = []
            self.buzzer_frames = self.gaps = self.read_errors = 0
            self._last_index = None
            self.recording = True
            self.started_at = time.time()
        self.link.subscribe(self._on_frame)

    def stop(self) -> np.ndarray:
        self.link.unsubscribe(self._on_frame)
        with self._lock:
            self.recording = False
            return np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)

    def excite_mask(self) -> np.ndarray:
        """Per-sample flag: the chamber stimulus was playing (from the ESP32's frame flags)."""
        with self._lock:
            return np.concatenate(self._mask_chunks) if self._mask_chunks else np.zeros(0, bool)

    def snapshot(self) -> np.ndarray:
        with self._lock:
            return np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)

    @property
    def duration_s(self) -> float:
        with self._lock:
            n = sum(len(c) for c in self._chunks)
        return n / self.sample_rate if self.sample_rate else 0.0

    def _on_frame(self, frame: P.AudioFrame) -> None:
        with self._lock:
            if not self.recording:
                return
            self.sample_rate = frame.sample_rate
            self.bytes_per_sample = frame.bytes_per_sample
            n = len(frame.samples)
            if self._last_index is not None and frame.frame_index > self._last_index + 1:
                missing = frame.frame_index - self._last_index - 1
                self.gaps += missing
                self._chunks.append(np.zeros(missing * (self._frame_len or n), np.float32))
                self._mask_chunks.append(np.zeros(missing * (self._frame_len or n), bool))
            self._last_index = frame.frame_index
            self._frame_len = n
            if frame.read_error:
                self.read_errors += 1
            if frame.buzzer:
                self.buzzer_frames += 1
                samples = np.zeros(n, np.float32)
            else:
                samples = frame.samples
            self._chunks.append(samples)
            self._mask_chunks.append(np.full(n, frame.excite, bool))
        if self.on_frame:
            self.on_frame(samples)
