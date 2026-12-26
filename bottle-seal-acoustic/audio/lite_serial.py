"""Zero-numpy USB-serial link to the ESP32-S3.

Provides the same framed protocol, auto-reconnect, configuration handshake,
buzzer control, and live audio ring-buffer as audio/serial_receiver.py using
only the Python standard library + pyserial. This ensures the ESP32 buzzer,
microphone stream, and hardware tests work even in environments where numpy
C-extensions cannot load.
"""
from __future__ import annotations

import array
import math
import queue
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

SYNC = b"\xA5\x5A"
HEADER_LEN = 7
CRC_LEN = 2
MAX_PAYLOAD = 4096
AUDIO_HEADER_LEN = 12

PKT_AUDIO = 0x01
PKT_STATUS = 0x02
PKT_ACK = 0x03
PKT_ERROR = 0x04
PKT_LOG = 0x05
PKT_HELLO = 0x06
PKT_MICTEST = 0x07

FULL_SCALE = {2: 32768.0, 4: 8388608.0}
BUZZ_COMMANDS = ("BUZZ_SEALED", "BUZZ_LOOSE", "BUZZ_UNSEALED", "BUZZ_UNKNOWN", "BUZZ_TEST", "BUZZ_OFF")

KNOWN_VIDS = {
    0x303A: "Espressif native USB",
    0x1A86: "WCH CH34x USB-UART",
    0x10C4: "Silicon Labs CP210x USB-UART",
    0x0403: "FTDI USB-UART",
}


class LiteDeviceError(RuntimeError):
    """The ESP32 answered with an ERROR packet, or did not answer."""


def crc16(data: bytes, crc: int = 0xFFFF) -> int:
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i] == " ":
            i += 1
        start = i
        while i < n and text[i] not in "= ":
            i += 1
        key = text[start:i]
        if i < n and text[i] == "=":
            i += 1
            if i < n and text[i] == '"':
                end = text.find('"', i + 1)
                end = n if end < 0 else end
                out[key] = text[i + 1:end]
                i = end + 1
            else:
                start = i
                while i < n and text[i] != " ":
                    i += 1
                out[key] = text[start:i]
        elif key:
            out[key] = ""
    return out


@dataclass
class LitePacket:
    ptype: int
    seq: int
    payload: bytes

    def text(self) -> str:
        return self.payload.decode("ascii", errors="replace")

    def fields(self) -> dict[str, str]:
        return parse_kv(self.text())


class LitePacketParser:
    def __init__(self) -> None:
        self._buf = bytearray()

    def reset(self) -> None:
        self._buf.clear()

    def feed(self, data: bytes) -> list[LitePacket]:
        self._buf.extend(data)
        out: list[LitePacket] = []
        buf = self._buf
        while True:
            idx = buf.find(SYNC)
            if idx < 0:
                keep = 1 if buf.endswith(SYNC[:1]) else 0
                del buf[:len(buf) - keep]
                break
            if idx:
                del buf[:idx]
            if len(buf) < HEADER_LEN:
                break
            ptype, seq, length = struct.unpack_from("<BHH", buf, 2)
            if length > MAX_PAYLOAD:
                del buf[:1]
                continue
            total = HEADER_LEN + length + CRC_LEN
            if len(buf) < total:
                break
            body = bytes(buf[2:HEADER_LEN + length])
            (crc_rx,) = struct.unpack_from("<H", buf, HEADER_LEN + length)
            if crc16(body) != crc_rx:
                del buf[:1]
                continue
            payload = bytes(buf[HEADER_LEN:HEADER_LEN + length])
            del buf[:total]
            out.append(LitePacket(ptype, seq, payload))
        return out


def find_esp32_port() -> str | None:
    from serial.tools import list_ports

    cands = []
    for p in list_ports.comports():
        score = 0
        if p.vid in KNOWN_VIDS:
            score = 3 if p.vid == 0x303A else 2
        elif "usbmodem" in p.device or "usbserial" in p.device or "wchusbserial" in p.device:
            score = 1
        if "Bluetooth" in p.device or "debug-console" in p.device:
            score = -1
        if score > 0:
            cands.append((score, p.device))
    cands.sort(key=lambda t: -t[0])
    if not cands:
        return None
    dev = cands[0][1]
    return dev.replace("/dev/tty.", "/dev/cu.") if dev.startswith("/dev/tty.") else dev


def _open_pyserial(port: str, baud: int):
    import serial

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
class LiteLinkStatus:
    connected: bool = False
    port: str | None = None
    streaming: bool = False
    last_error: str = ""
    device: dict[str, str] = field(default_factory=dict)
    last_mictest: dict[str, str] = field(default_factory=dict)
    last_packet_time: float = 0.0
    audio_frames: int = 0
    buzzer_frames: int = 0
    frame_gaps: int = 0
    reconnects: int = 0


def _fft_radix2(re: list[float], im: list[float]) -> None:
    """In-place Cooley-Tukey radix-2 FFT (len(re) must be a power of 2)."""
    n = len(re)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]
    size = 2
    while size <= n:
        half = size >> 1
        step_angle = -2.0 * math.pi / size
        w_step_r = math.cos(step_angle)
        w_step_i = math.sin(step_angle)
        for start in range(0, n, size):
            wr, wi = 1.0, 0.0
            for k in range(half):
                even = start + k
                odd = even + half
                tr = wr * re[odd] - wi * im[odd]
                ti = wr * im[odd] + wi * re[odd]
                re[odd] = re[even] - tr
                im[odd] = im[even] - ti
                re[even] += tr
                im[even] += ti
                wr, wi = wr * w_step_r - wi * w_step_i, wr * w_step_i + wi * w_step_r
        size <<= 1


def fft_spectrum_db(samples: list[float], sample_rate: int, n_fft: int = 512,
                    out_bins: int = 128) -> tuple[list[float], float, float]:
    """Pure-Python 512-pt Hann FFT in dBFS (-120..0), dominant Hz, and 5 kHz band dBFS."""
    if len(samples) < n_fft:
        padded = [0.0] * (n_fft - len(samples)) + list(samples)
    else:
        padded = list(samples[-n_fft:])
    mean = sum(padded) / n_fft
    re = [(padded[i] - mean) * (0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n_fft - 1))) for i in range(n_fft)]
    im = [0.0] * n_fft
    _fft_radix2(re, im)

    half = n_fft // 2
    norm_scale = n_fft * 0.25  # single-sided Hann coherent gain
    dbs_full: list[float] = []
    freqs_full: list[float] = []
    for k in range(half + 1):
        mag = math.hypot(re[k], im[k]) / norm_scale
        db = max(-120.0, min(0.0, 20.0 * math.log10(mag + 1e-12)))
        dbs_full.append(db)
        freqs_full.append(k * sample_rate / n_fft)

    dom_idx = max(range(1, len(dbs_full)), key=dbs_full.__getitem__)
    dom_hz = round(freqs_full[dom_idx], 1)
    band_5k = [db for f, db in zip(freqs_full, dbs_full) if 4500.0 <= f <= 5600.0]
    band_5k_db = round(max(band_5k), 1) if band_5k else -120.0

    # Downsample to out_bins using local max so narrowband peaks stay razor-sharp
    step = len(dbs_full) / out_bins
    binned = []
    for b in range(out_bins):
        lo = int(b * step)
        hi = max(lo + 1, int((b + 1) * step))
        binned.append(round(max(dbs_full[lo:hi]), 1))
    return binned, dom_hz, band_5k_db


def goertzel_spectrum(samples: list[float], sample_rate: int, n_bins: int = 40,
                      f_min: float = 250.0, f_max: float = 7800.0) -> tuple[list[float], float]:
    """Pure-Python Goertzel normalized energy across frequency bins + dominant frequency."""
    spec_db, dom_hz, _ = goertzel_spectrum_db(samples, sample_rate, n_bins=n_bins, f_min=f_min, f_max=f_max)
    norm = [round(max(0.0, min(1.0, (db + 115.0) / 115.0)), 3) for db in spec_db]
    return norm, dom_hz


def goertzel_spectrum_db(samples: list[float], sample_rate: int, n_bins: int = 48,
                         f_min: float = 100.0, f_max: float = 7900.0) -> tuple[list[float], float, float]:
    """Pure-Python Goertzel single-sided magnitude spectrum in dBFS, dominant Hz, and 5 kHz band dBFS."""
    n = len(samples)
    if n < 32:
        return [-120.0] * n_bins, 0.0, -120.0
    win = [samples[i] * (0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n - 1))) for i in range(n)]
    norm_scale = max(1.0, n * 0.25)
    dbs: list[float] = []
    freqs: list[float] = []
    step = (f_max - f_min) / max(1, n_bins - 1)
    for b in range(n_bins):
        f = f_min + b * step
        freqs.append(f)
        k = (f * n) / sample_rate
        omega = (2.0 * math.pi * k) / n
        coeff = 2.0 * math.cos(omega)
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for x in win:
            s0 = x + coeff * s1 - s2
            s2 = s1
            s1 = s0
        power = max(0.0, s1 * s1 + s2 * s2 - coeff * s1 * s2)
        amp = math.sqrt(power) / norm_scale
        db = max(-120.0, min(0.0, 20.0 * math.log10(amp + 1e-12)))
        dbs.append(round(db, 1))
    dom_idx = max(range(len(dbs)), key=dbs.__getitem__)
    band_5k = [db for f, db in zip(freqs, dbs) if 4500.0 <= f <= 5600.0]
    band_5k_db = round(max(band_5k), 1) if band_5k else -120.0
    return dbs, round(freqs[dom_idx], 0), band_5k_db


class LiteESP32Link:
    """Thread-safe framed serial link to ESP32-S3 with zero numpy dependency."""

    def __init__(self, cfg: dict[str, Any], port: str | None = None,
                 open_fn: Callable[[str, int], Any] | None = None,
                 port_finder: Callable[[], str | None] | None = None,
                 auto_stream: bool = True, history_seconds: float = 2.0) -> None:
        self.cfg = cfg
        scfg = cfg.get("serial", {})
        self.requested_port = port or scfg.get("port", "auto")
        self.baud = int(scfg.get("baud", 921600))
        self.reconnect_s = float(scfg.get("reconnect_seconds", 2.0))
        self.cmd_timeout = float(scfg.get("command_timeout_s", 2.0))
        self._open_fn = open_fn or _open_pyserial
        self._find_port = port_finder or find_esp32_port
        self._want_stream = auto_stream

        self.sample_rate = int(cfg.get("audio", {}).get("sample_rate", 16000))
        self._history: deque[float] = deque(maxlen=int(history_seconds * self.sample_rate))
        self._hist_lock = threading.Lock()

        self.status = LiteLinkStatus()
        self._ser: Any = None
        self._write_lock = threading.Lock()
        self._req_lock = threading.RLock()
        self._parser = LitePacketParser()
        self._responses: queue.Queue[LitePacket] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_frame_index: int | None = None
        self.events: deque[str] = deque(maxlen=200)

    def start(self) -> "LiteESP32Link":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="lite-esp32-link", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._disconnect("closed")

    def wait_connected(self, timeout: float = 5.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self.status.connected:
                return True
            time.sleep(0.05)
        return self.status.connected

    def recent_samples(self, seconds: float = 0.18) -> list[float]:
        n = int(seconds * self.sample_rate)
        with self._hist_lock:
            if not self._history:
                return []
            if len(self._history) <= n:
                return list(self._history)
            return list(self._history)[-n:]

    def send_line(self, line: str) -> None:
        ser = self._ser
        if ser is None:
            raise LiteDeviceError("ESP32 not connected")
        data = (line.strip() + "\n").encode("ascii")
        try:
            with self._write_lock:
                ser.write(data)
        except Exception as e:  # noqa: BLE001
            self._disconnect(f"write failed: {e}")
            raise LiteDeviceError(f"write failed: {e}") from e
        self._event(f"> {line.strip()}")

    def request(self, line: str, expect: tuple[int, ...], timeout: float | None = None,
                ack_cmd: str | None = None) -> LitePacket:
        with self._req_lock:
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
                if pkt.ptype == PKT_ERROR:
                    raise LiteDeviceError(f"ESP32 rejected '{line}': {pkt.text()}")
                if pkt.ptype in expect:
                    if ack_cmd and pkt.ptype == PKT_ACK and pkt.fields().get("cmd") != ack_cmd:
                        continue
                    return pkt
            raise LiteDeviceError(f"no reply to '{line}' within {timeout or self.cmd_timeout:.1f}s")

    def ping(self) -> dict[str, str]:
        return self.request("PING", (PKT_ACK,), ack_cmd="PING").fields()

    def query_status(self) -> dict[str, str]:
        f = self.request("STATUS", (PKT_STATUS,)).fields()
        self.status.device.update(f)
        return f

    def mic_test(self) -> dict[str, str]:
        f = self.request("MICTEST", (PKT_MICTEST,), timeout=4.0).fields()
        self.status.last_mictest = f
        return f

    def start_stream(self) -> None:
        self._want_stream = True
        self._last_frame_index = None
        self.request("START", (PKT_ACK,), ack_cmd="START")
        self.status.streaming = True

    def stop_stream(self) -> None:
        self._want_stream = False
        try:
            self.request("STOP", (PKT_ACK,), ack_cmd="STOP")
        finally:
            self.status.streaming = False

    def buzz(self, result: str) -> None:
        cmd = f"BUZZ_{result.strip().upper()}"
        if cmd not in BUZZ_COMMANDS:
            raise ValueError(f"no buzzer command for {result!r}")
        self.request(cmd, (PKT_ACK,), ack_cmd="BUZZ")

    def excite_tone(self, ms: int) -> None:
        ms = max(10, min(5000, int(ms)))
        self.request(f"EXCITE TONE {ms}", (PKT_ACK,), ack_cmd="EXCITE")

    def apply_config(self) -> None:
        a = self.cfg.get("audio", {})
        cfg_line = (
            f"CFG RATE={int(a.get('sample_rate', 16000))} "
            f"FRAME={int(a.get('frame_samples', 256))} "
            f"BPS={int(a.get('bytes_per_sample', 4))} "
            f"GAIN={int(a.get('gain_shift', 0))} "
            f"GUARD={int(a.get('buzzer_guard_ms', 300))} "
            f"SLOT={str(a.get('mic_slot', 'L')).upper()[:1]}"
        )
        self.request(cfg_line, (PKT_ACK,))
        b = self.cfg.get("buzzer", {})
        if b:
            mode = str(b.get("mode", "active")).upper()
            bm = "BUZZMODE ACTIVE" if mode == "ACTIVE" else f"BUZZMODE PASSIVE {int(b.get('tone_hz', 2700))}"
            self.request(bm, (PKT_ACK,), ack_cmd="BUZZMODE")
            for name, steps in (b.get("patterns") or {}).items():
                pline = f"PATTERN {name.upper()} " + ",".join(str(int(s)) for s in steps)
                self.request(pline, (PKT_ACK,), ack_cmd="PATTERN")

    def _event(self, msg: str) -> None:
        self.events.append(f"{time.strftime('%H:%M:%S')} {msg}")

    def _connect(self) -> bool:
        port = self.requested_port
        if not port or port == "auto":
            port = self._find_port()
            if not port:
                self.status.last_error = "No ESP32 serial port found."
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
        try:
            # Wait for USB-UART auto-reset bootloader (~1.8s on CH340/CP2102) by retrying PING
            for attempt in range(8):
                if self._stop.is_set() or self._ser is None:
                    return
                try:
                    self.send_line("STOP")
                except LiteDeviceError:
                    return
                try:
                    self.request("PING", (PKT_ACK,), timeout=0.6, ack_cmd="PING")
                    break
                except LiteDeviceError:
                    if attempt == 7:
                        raise
                    time.sleep(0.35)
            self.status.last_error = ""
            self.apply_config()
            self.query_status()
            if self._want_stream:
                self.request("START", (PKT_ACK,), ack_cmd="START")
                self.status.streaming = True
        except LiteDeviceError as e:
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
            except Exception as e:  # noqa: BLE001
                self._disconnect(f"read failed: {e}")
                next_try = time.time() + self.reconnect_s
                continue
            if data:
                for pkt in self._parser.feed(data):
                    self._handle(pkt)

    def _handle(self, pkt: LitePacket) -> None:
        self.status.last_packet_time = time.time()
        if pkt.ptype == PKT_AUDIO:
            p = pkt.payload
            if len(p) < AUDIO_HEADER_LEN:
                return
            frame_idx, rate, n, bps, flags = struct.unpack_from("<IIHBB", p, 0)
            raw = p[AUDIO_HEADER_LEN:]
            if bps not in FULL_SCALE or len(raw) != n * bps:
                return
            self.status.audio_frames += 1
            if flags & 0x01:
                self.status.buzzer_frames += 1
            if self._last_frame_index is not None and frame_idx != self._last_frame_index + 1:
                self.status.frame_gaps += 1
            self._last_frame_index = frame_idx

            typecode = "i" if bps == 4 else "h"
            arr = array.array(typecode)
            arr.frombytes(raw)
            scale = FULL_SCALE[bps]
            samples = [v / scale for v in arr]
            with self._hist_lock:
                self._history.extend(samples)
        elif pkt.ptype == PKT_HELLO:
            self.status.device.update(pkt.fields())
            self._event(f"< HELLO {pkt.text()}")
        elif pkt.ptype == PKT_LOG:
            self._event(f"< LOG {pkt.text()}")
        else:
            self._responses.put(pkt)
