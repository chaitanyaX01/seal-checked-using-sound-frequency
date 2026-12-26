"""Framed serial protocol between the ESP32-S3 and the Mac.

Mirror of firmware/esp32_microphone/protocol.h. Packet layout:

    A5 5A | type u8 | seq u16 LE | len u16 LE | payload | crc16 u16 LE

The CRC is CRC-16/CCITT-FALSE over type..payload. The parser is a
byte-stream state machine: it tolerates garbage, split reads, corrupted
packets and boot-loader text (it re-synchronises on the next A5 5A).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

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

PACKET_NAMES = {
    PKT_AUDIO: "AUDIO",
    PKT_STATUS: "STATUS",
    PKT_ACK: "ACK",
    PKT_ERROR: "ERROR",
    PKT_LOG: "LOG",
    PKT_HELLO: "HELLO",
    PKT_MICTEST: "MICTEST",
}

FLAG_BUZZER = 0x01
FLAG_READ_ERR = 0x02
FLAG_DROPPED = 0x04
FLAG_EXCITE = 0x08  # chamber stimulus playing during this frame

# Full scale for each wire format, used to convert to float in [-1, 1).
FULL_SCALE = {2: 32768.0, 4: 8388608.0}  # int16, signed 24-bit held in int32

BUZZ_COMMANDS = ("BUZZ_SEALED", "BUZZ_LOOSE", "BUZZ_UNSEALED", "BUZZ_UNKNOWN", "BUZZ_TEST", "BUZZ_OFF")


def crc16(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE. crc16(b"123456789") == 0x29B1."""
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def build_packet(ptype: int, seq: int, payload: bytes) -> bytes:
    """Builds a packet exactly as the firmware does (used by tests and tools)."""
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload too large")
    body = struct.pack("<BHH", ptype, seq & 0xFFFF, len(payload)) + payload
    return SYNC + body + struct.pack("<H", crc16(body))


def build_audio_payload(frame_index: int, sample_rate: int, samples: np.ndarray, bytes_per_sample: int,
                        flags: int = 0) -> bytes:
    if bytes_per_sample == 4:
        data = np.asarray(samples, dtype="<i4").tobytes()
    elif bytes_per_sample == 2:
        data = np.asarray(samples, dtype="<i2").tobytes()
    else:
        raise ValueError("bytes_per_sample must be 2 or 4")
    hdr = struct.pack("<IIHBB", frame_index, sample_rate, len(samples), bytes_per_sample, flags)
    return hdr + data


@dataclass
class Packet:
    ptype: int
    seq: int
    payload: bytes

    @property
    def name(self) -> str:
        return PACKET_NAMES.get(self.ptype, f"0x{self.ptype:02X}")

    def text(self) -> str:
        return self.payload.decode("ascii", errors="replace")

    def fields(self) -> dict[str, str]:
        return parse_kv(self.text())


@dataclass
class AudioFrame:
    frame_index: int
    sample_rate: int
    bytes_per_sample: int
    flags: int
    samples: np.ndarray  # float32 in [-1, 1)
    seq: int = 0

    @property
    def buzzer(self) -> bool:
        return bool(self.flags & FLAG_BUZZER)

    @property
    def read_error(self) -> bool:
        return bool(self.flags & FLAG_READ_ERR)

    @property
    def excite(self) -> bool:
        return bool(self.flags & FLAG_EXCITE)

    @property
    def dropped_before(self) -> bool:
        return bool(self.flags & FLAG_DROPPED)


def decode_samples(raw: bytes, bytes_per_sample: int) -> np.ndarray:
    """Converts little-endian wire samples to float32 in [-1, 1)."""
    if bytes_per_sample not in FULL_SCALE:
        raise ValueError(f"unsupported bytes_per_sample={bytes_per_sample}")
    if len(raw) % bytes_per_sample:
        raise ValueError("sample data length is not a multiple of the sample size")
    dtype = "<i4" if bytes_per_sample == 4 else "<i2"
    ints = np.frombuffer(raw, dtype=dtype)
    return (ints.astype(np.float64) / FULL_SCALE[bytes_per_sample]).astype(np.float32)


def i2s_slot_to_24bit(slot: np.ndarray) -> np.ndarray:
    """INMP441: 24-bit value left-aligned in a 32-bit slot -> signed 24-bit int.

    Same as the firmware's arithmetic shift (kept here for tests and for any
    tool that receives raw 32-bit slots).
    """
    return np.asarray(slot, dtype=np.int32) >> 8


def decode_audio(packet: Packet) -> AudioFrame:
    p = packet.payload
    if len(p) < AUDIO_HEADER_LEN:
        raise ValueError("audio payload shorter than its header")
    frame_index, rate, n, bps, flags = struct.unpack_from("<IIHBB", p, 0)
    data = p[AUDIO_HEADER_LEN:]
    if len(data) != n * bps:
        raise ValueError(f"audio length mismatch: header says {n}x{bps} bytes, got {len(data)}")
    return AudioFrame(frame_index, rate, bps, flags, decode_samples(data, bps), packet.seq)


def parse_kv(text: str) -> dict[str, str]:
    """Parses 'a=1 b="two words" c=3' into a dict."""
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
class ParserStats:
    packets: int = 0
    crc_errors: int = 0
    length_errors: int = 0
    bytes_skipped: int = 0
    seq_gaps: int = 0


class PacketParser:
    """Incremental parser: feed() any chunk of bytes, get complete packets back."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.stats = ParserStats()
        self._last_seq: int | None = None

    def reset(self) -> None:
        self._buf.clear()
        self._last_seq = None

    def feed(self, data: bytes) -> list[Packet]:
        self._buf.extend(data)
        out: list[Packet] = []
        buf = self._buf
        while True:
            idx = buf.find(SYNC)
            if idx < 0:
                # keep a trailing 0xA5 that may be the first half of a sync
                keep = 1 if buf.endswith(SYNC[:1]) else 0
                self.stats.bytes_skipped += len(buf) - keep
                del buf[: len(buf) - keep]
                break
            if idx:
                self.stats.bytes_skipped += idx
                del buf[:idx]
            if len(buf) < HEADER_LEN:
                break
            ptype, seq, length = struct.unpack_from("<BHH", buf, 2)
            if length > MAX_PAYLOAD:
                self.stats.length_errors += 1
                del buf[:1]  # false sync, search again
                continue
            total = HEADER_LEN + length + CRC_LEN
            if len(buf) < total:
                break
            body = bytes(buf[2:HEADER_LEN + length])
            (crc_rx,) = struct.unpack_from("<H", buf, HEADER_LEN + length)
            if crc16(body) != crc_rx:
                self.stats.crc_errors += 1
                del buf[:1]
                continue
            payload = bytes(buf[HEADER_LEN:HEADER_LEN + length])
            del buf[:total]
            if self._last_seq is not None and seq != (self._last_seq + 1) & 0xFFFF:
                self.stats.seq_gaps += 1
            self._last_seq = seq
            self.stats.packets += 1
            out.append(Packet(ptype, seq, payload))
        return out


# --------------------------------------------------------------------------
# Commands (Mac -> ESP32): plain ASCII lines
# --------------------------------------------------------------------------
def cmd_cfg(rate: int | None = None, frame: int | None = None, bps: int | None = None,
            gain: int | None = None, guard_ms: int | None = None, slot: str | None = None) -> str:
    parts = ["CFG"]
    if rate is not None:
        if not 8000 <= rate <= 48000:
            raise ValueError("rate must be 8000..48000")
        parts.append(f"RATE={int(rate)}")
    if frame is not None:
        if not 32 <= frame <= 1000:
            raise ValueError("frame must be 32..1000")
        parts.append(f"FRAME={int(frame)}")
    if bps is not None:
        if bps not in (2, 4):
            raise ValueError("bps must be 2 or 4")
        parts.append(f"BPS={int(bps)}")
    if gain is not None:
        parts.append(f"GAIN={int(gain)}")
    if guard_ms is not None:
        parts.append(f"GUARD={int(guard_ms)}")
    if slot is not None:
        s = slot.upper()[:1]
        if s not in ("L", "R"):
            raise ValueError("slot must be L or R")
        parts.append(f"SLOT={s}")
    return " ".join(parts)


def cmd_buzz(result: str) -> str:
    """Maps a result label (sealed/loose/unsealed/unknown/test/off) to its command."""
    cmd = f"BUZZ_{result.strip().upper()}"
    if cmd not in BUZZ_COMMANDS:
        raise ValueError(f"no buzzer command for {result!r}")
    return cmd


def cmd_pattern(name: str, steps_ms: list[int]) -> str:
    name = name.upper()
    if name not in ("SEALED", "LOOSE", "UNSEALED", "UNKNOWN", "TEST"):
        raise ValueError(f"unknown pattern {name}")
    if not 1 <= len(steps_ms) <= 16 or any(not 1 <= int(s) <= 5000 for s in steps_ms):
        raise ValueError("pattern needs 1..16 steps of 1..5000 ms")
    return f"PATTERN {name} " + ",".join(str(int(s)) for s in steps_ms)


def cmd_buzzmode(mode: str, tone_hz: int = 2700) -> str:
    mode = mode.upper()
    if mode == "ACTIVE":
        return "BUZZMODE ACTIVE"
    if mode == "PASSIVE":
        return f"BUZZMODE PASSIVE {int(tone_hz)}"
    raise ValueError("mode must be active or passive")


def cmd_excite(kind: str, ms: int, f0: int | None = None, f1: int | None = None,
               freqs: list[int] | None = None) -> str:
    """Chamber stimulus command.

    tone : the buzzer as it is (an active buzzer plays its own ~5 kHz tone)
    sweep: exponential sweep f0 -> f1 Hz over ms (needs a passive piezo or speaker)
    steps: each frequency in freqs for ms (needs a passive piezo or speaker)
    """
    kind = kind.lower()
    if kind == "tone":
        total = ms
        line = f"EXCITE TONE {int(ms)}"
    elif kind == "sweep":
        if f0 is None or f1 is None or not (100 <= f0 <= 10000 and 100 <= f1 <= 10000):
            raise ValueError("sweep needs f0, f1 in 100..10000 Hz")
        total = ms
        line = f"EXCITE SWEEP {int(f0)} {int(f1)} {int(ms)}"
    elif kind == "steps":
        if not freqs or len(freqs) > 16 or any(not 100 <= f <= 10000 for f in freqs):
            raise ValueError("steps needs 1..16 frequencies in 100..10000 Hz")
        total = ms * len(freqs)
        line = f"EXCITE STEPS {int(ms)} " + ",".join(str(int(f)) for f in freqs)
    else:
        raise ValueError("stimulus kind must be tone, sweep or steps")
    if ms < 10 or total > 5000:
        raise ValueError("stimulus must last 10..5000 ms in total")
    return line
