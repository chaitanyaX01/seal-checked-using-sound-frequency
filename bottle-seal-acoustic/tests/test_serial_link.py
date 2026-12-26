"""ESP32Link / Recorder against a simulated device (no hardware).

FakeESP32 speaks the same framed protocol as the firmware: it answers
commands and streams audio packets, and can be "unplugged".
"""
import threading
import time

import numpy as np
import pytest

from audio import protocol as P
from audio.serial_receiver import DeviceError, ESP32Link, Recorder


class FakeESP32:
    def __init__(self, frame=160):
        self.out = bytearray()
        self.lock = threading.Lock()
        self.seq = 0
        self.streaming = False
        self.frame = frame
        self.frame_index = 0
        self.unplugged = False
        self.closed = False
        self.lines: list[str] = []
        self.buzz_frames_left = 0
        self.skip_next_frames = 0
        self.rate = 16000
        self.bps = 4

    # transport API --------------------------------------------------
    def write(self, data):
        if self.unplugged:
            raise OSError("device not configured")
        for line in data.decode().splitlines():
            self.lines.append(line)
            self._handle(line.strip())
        return len(data)

    def read(self, n):
        if self.unplugged:
            raise OSError("[Errno 6] Device not configured")
        time.sleep(0.002)
        with self.lock:
            if self.streaming:
                self._emit_audio()
            chunk = bytes(self.out[:n])
            del self.out[:n]
        return chunk

    def close(self):
        self.closed = True

    # device behaviour -------------------------------------------------
    def _send(self, ptype, payload):
        self.out += P.build_packet(ptype, self.seq, payload)
        self.seq += 1

    def _emit_audio(self):
        if self.skip_next_frames:
            self.skip_next_frames -= 1
            self.frame_index += 1
            return
        flags = 0
        if self.buzz_frames_left:
            flags |= P.FLAG_BUZZER
            self.buzz_frames_left -= 1
        samples = np.full(self.frame, 1000 + self.frame_index, dtype=np.int32)
        self._send(P.PKT_AUDIO, P.build_audio_payload(self.frame_index, self.rate, samples, self.bps, flags))
        self.frame_index += 1

    def _handle(self, line):
        with self.lock:
            word = line.split()[0] if line else ""
            if word == "PING":
                self._send(P.PKT_ACK, b"cmd=PING pong=1 fw=1.0.0 i2s_ok=1")
            elif word == "STATUS":
                self._send(P.PKT_STATUS, f"fw=1.0.0 i2s_ok=1 rate={self.rate} frame={self.frame} bps={self.bps}".encode())
            elif word == "START":
                self.streaming = True
                self.frame_index = 0
                self._send(P.PKT_ACK, b"cmd=START streaming=1")
            elif word == "STOP":
                self.streaming = False
                self._send(P.PKT_ACK, b"cmd=STOP streaming=0")
            elif word == "MICTEST":
                self._send(P.PKT_MICTEST, b"verdict=OK samples=8000 rms=0.001")
            elif word == "CFG":
                kv = dict(t.split("=") for t in line.split()[1:])
                self.rate = int(kv.get("RATE", self.rate))
                self.bps = int(kv.get("BPS", self.bps))
                self._send(P.PKT_ACK, f"fw=1.0.0 rate={self.rate} bps={self.bps}".encode())
            elif word.startswith("BUZZ_"):
                name = word[5:]
                if name not in ("SEALED", "LOOSE", "UNSEALED", "UNKNOWN", "TEST", "OFF"):
                    self._send(P.PKT_ERROR, b'event=bad_command reason="unknown buzz pattern"')
                else:
                    self.buzz_frames_left = 5
                    self._send(P.PKT_ACK, f"cmd=BUZZ pattern={name}".encode())
            elif word == "PATTERN":
                self._send(P.PKT_ACK, f"cmd=PATTERN pattern={line.split()[1]}".encode())
            elif word == "BUZZMODE":
                self._send(P.PKT_ACK, b"cmd=BUZZMODE mode=active")
            else:
                self._send(P.PKT_ERROR, b"event=unknown_command")


@pytest.fixture
def link_and_dev(cfg):
    devices = []

    def open_fn(port, baud):
        d = FakeESP32()
        devices.append(d)
        return d

    cfg["serial"]["reconnect_seconds"] = 0.1
    link = ESP32Link(cfg, port="/dev/fake", open_fn=open_fn).start()
    assert link.wait_connected(2)
    _wait(lambda: link.status.device.get("rate") == "16000")
    yield link, devices
    link.close()


def _wait(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def test_connect_configures_device(link_and_dev):
    link, devs = link_and_dev
    lines = devs[0].lines
    assert lines[0] == "STOP"
    assert any(l.startswith("CFG RATE=16000") for l in lines)
    assert any(l.startswith("PATTERN SEALED") for l in lines)
    assert link.ping()["fw"] == "1.0.0"
    assert link.mic_test()["verdict"] == "OK"


def test_buzzer_commands(link_and_dev):
    link, devs = link_and_dev
    for r in ("sealed", "loose", "unsealed", "unknown"):
        link.buzz(r)
        assert devs[0].lines[-1] == f"BUZZ_{r.upper()}"
    with pytest.raises(ValueError):
        link.buzz("party")
    with pytest.raises(DeviceError, match="unknown buzz"):
        link.request("BUZZ_PARTY", (P.PKT_ACK,))


def test_recorder_collects_and_silences_buzzer_frames(link_and_dev):
    link, devs = link_and_dev
    rec = Recorder(link)
    link.start_stream()
    rec.start()
    _wait(lambda: rec.duration_s > 0.05)
    link.buzz("sealed")  # next 5 frames are flagged
    _wait(lambda: rec.buzzer_frames >= 5)
    audio = rec.stop()
    link.stop_stream()
    assert rec.sample_rate == 16000 and rec.bytes_per_sample == 4
    assert rec.buzzer_frames == 5
    frames = audio.reshape(-1, 160)
    silent = np.all(frames == 0, axis=1)
    assert silent.sum() == 5                         # beep frames replaced by silence
    nz = frames[~silent][:, 0]
    assert np.all(nz > 0)


def test_recorder_fills_dropped_frames(link_and_dev):
    link, devs = link_and_dev
    rec = Recorder(link)
    link.start_stream()
    rec.start()
    _wait(lambda: rec.duration_s > 0.02)
    devs[0].skip_next_frames = 3
    _wait(lambda: rec.gaps >= 3)
    _wait(lambda: rec.duration_s > 0.2)
    audio = rec.stop()
    assert rec.gaps == 3
    assert len(audio) % 160 == 0                     # timing preserved with silence


def test_disconnect_and_reconnect(link_and_dev):
    link, devs = link_and_dev
    link.start_stream()
    _wait(lambda: link.status.audio_frames > 5)
    devs[0].unplugged = True                         # cable pulled
    _wait(lambda: not link.status.connected)
    assert "read failed" in link.status.last_error
    with pytest.raises(DeviceError):
        link.ping()
    _wait(lambda: len(devs) >= 2 and link.status.connected)   # reopened a new port handle
    _wait(lambda: devs[1].streaming)                 # streaming resumed automatically
    assert any(l.startswith("CFG") for l in devs[1].lines)
    assert link.status.reconnects >= 1
    n = link.status.audio_frames
    _wait(lambda: link.status.audio_frames > n + 5)


def test_no_port_found_reports_error(cfg):
    link = ESP32Link(cfg, port="auto", port_finder=lambda: None).start()
    try:
        time.sleep(0.2)
        assert not link.status.connected
        assert "No ESP32 serial port" in link.status.last_error
    finally:
        link.close()
