"""Unit & integration tests for the web dashboard and mobile remote server."""
from __future__ import annotations

import asyncio
import copy
import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest
import uvicorn

from app.qr import qr_matrix, qr_svg
from app.web_server import InspectionHub, create_app
from config_loader import load_config


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = _opener()
    try:
        with opener.open(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_qr_svg_renders_valid_matrix():
    mat = qr_matrix("http://192.168.1.10:8000/remote")
    assert len(mat) == 29
    assert all(len(row) == 29 for row in mat)
    svg = qr_svg("http://192.168.1.10:8000/remote")
    assert svg.startswith("<svg ")
    assert "http://192.168.1.10:8000/remote" in svg


def test_hub_triggers_and_settings(tmp_path):
    c = copy.deepcopy(load_config())
    c["_root"] = str(tmp_path)
    hub = InspectionHub(c, port=8000, enable_esp32=False)

    async def _run():
        ok, _ = await hub.update_settings({"scan_delay_s": 0, "open_label": "OPEN / UNSEALED"})
        assert ok

        for action, expected_result, expected_title in [
            ("seal", "sealed", "SEALED"),
            ("loosely_sealed", "loose", "LOOSELY SEALED"),
            ("unsealed", "unsealed", "OPEN / UNSEALED"),
            ("open", "unsealed", "OPEN / UNSEALED"),
        ]:
            ok, _ = await hub.trigger_remote(action, source="remote")
            assert ok
            assert hub.state["result"] == expected_result
            assert hub.state["title"] == expected_title

        assert hub.counts["total"] == 4
        assert hub.counts["sealed"] == 1
        assert hub.counts["loose"] == 1
        assert hub.counts["unsealed"] == 2

        # PIN enforcement + disable remote
        await hub.update_settings({"remote_pin": "1234"})
        ok, _ = await hub.trigger_remote("sealed", source="remote", pin="0000")
        assert not ok
        ok, _ = await hub.trigger_remote("sealed", source="remote", pin="1234")
        assert ok

        await hub.update_settings({"remote_enabled": False})
        ok, _ = await hub.trigger_remote("sealed", source="remote", pin="1234")
        assert not ok

    asyncio.run(_run())


def test_live_http_and_websocket_sync(tmp_path):
    import websockets

    c = copy.deepcopy(load_config())
    c["_root"] = str(tmp_path)
    port = _free_port()
    app = create_app(c, port=port, enable_esp32=False)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    server.install_signal_handlers = lambda: None
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    # Wait until listening
    deadline = time.time() + 5.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    try:
        opener = _opener()
        # HTML routes & QR SVG
        with opener.open(f"http://127.0.0.1:{port}/", timeout=3.0) as r:
            assert r.status == 200
            html_index = r.read().decode("utf-8")
            assert "SealCheck QC" in html_index
            assert "Inspection Log" in html_index
        with opener.open(f"http://127.0.0.1:{port}/circuit", timeout=3.0) as r:
            assert r.status == 200
            html_circuit = r.read().decode("utf-8")
            assert "INMP441" in html_circuit and "D3 (GPIO4)" in html_circuit and "D8 (GPIO7)" in html_circuit
        with opener.open(f"http://127.0.0.1:{port}/chamber3d", timeout=3.0) as r:
            assert r.status == 200
            html_3d = r.read().decode("utf-8")
            assert "Interactive 3D Acoustic Excitation Chamber" in html_3d
            assert "btnSpinToggle" in html_3d
        with opener.open(f"http://127.0.0.1:{port}/conveyor", timeout=3.0) as r:
            assert r.status == 200
            html_conv = r.read().decode("utf-8")
            assert "Inline Line" in html_conv and "conveyor3d" in html_conv
        with opener.open(f"http://127.0.0.1:{port}/telemetry", timeout=3.0) as r:
            assert r.status == 200
            assert "Signals" in r.read().decode("utf-8")
        with opener.open(f"http://127.0.0.1:{port}/logs", timeout=3.0) as r:
            assert r.status == 200
            assert "Quality Control Audit Log" in r.read().decode("utf-8")
        with opener.open(f"http://127.0.0.1:{port}/remote", timeout=3.0) as r:
            assert r.status == 200
            assert "AcousticSeal Remote" in r.read().decode("utf-8")
        with opener.open(f"http://127.0.0.1:{port}/api/qr.svg", timeout=3.0) as r:
            assert r.status == 200
            assert "<svg " in r.read().decode("utf-8")

        # Instant mode for fast test
        code, body = _http_json(f"http://127.0.0.1:{port}/api/settings", "POST", {"scan_delay_s": 0})
        assert code == 200 and body["ok"]

        async def _ws_check():
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws?role=display", proxy=None) as disp_ws:
                init_msg = json.loads(await disp_ws.recv())
                assert init_msg["type"] == "state_update"
                dev_msg = json.loads(await disp_ws.recv())
                assert dev_msg["type"] == "device_status"

                async with websockets.connect(f"ws://127.0.0.1:{port}/ws?role=remote", proxy=None) as rem_ws:
                    _ = json.loads(await rem_ws.recv())  # initial state
                    _ = json.loads(await rem_ws.recv())  # device status for remote
                    _ = json.loads(await disp_ws.recv())  # device status update (1 remote)

                    await rem_ws.send(json.dumps({"type": "trigger", "action": "sealed", "source": "remote"}))
                    for _ in range(5):
                        msg = json.loads(await disp_ws.recv())
                        if msg.get("type") == "state_update" and msg["state"]["result"] == "sealed":
                            break
                    else:
                        pytest.fail("Display WebSocket did not receive SEALED update")

                    # Test LOOSELY SEALED and UNSEALED via HTTP POST /api/trigger
                    c2, b2 = _http_json(f"http://127.0.0.1:{port}/api/trigger", "POST",
                                        {"action": "loose", "source": "remote"})
                    assert c2 == 200 and b2["state"]["result"] == "loose"
                    c3, b3 = _http_json(f"http://127.0.0.1:{port}/api/trigger", "POST",
                                        {"action": "unsealed", "source": "remote"})
                    assert c3 == 200 and b3["state"]["result"] == "unsealed"

                    # Test delayed scan animation transition -> result
                    c4, _ = _http_json(f"http://127.0.0.1:{port}/api/settings", "POST", {"scan_delay_s": 0.2})
                    assert c4 == 200
                    c5, b5 = _http_json(f"http://127.0.0.1:{port}/api/trigger", "POST",
                                        {"action": "sealed", "source": "remote"})
                    assert c5 == 200 and b5["state"]["status"] == "scanning"
                    await asyncio.sleep(0.35)
                    _, st_after = _http_json(f"http://127.0.0.1:{port}/api/state")
                    assert st_after["state"]["status"] == "result"
                    assert st_after["state"]["result"] == "sealed"

        asyncio.run(_ws_check())
        c6, _ = _http_json(f"http://127.0.0.1:{port}/api/history/clear", "POST", {})
        assert c6 == 200
        _, st_cleared = _http_json(f"http://127.0.0.1:{port}/api/state")
        assert st_cleared["counts"]["total"] == 0
    finally:
        server.should_exit = True
        th.join(timeout=3.0)


def test_lite_serial_link_and_buzzer_commands(tmp_path):
    import struct
    from audio.lite_serial import PKT_ACK, PKT_AUDIO, PKT_STATUS, LiteESP32Link, crc16, goertzel_spectrum

    def make_pkt(ptype: int, seq: int, payload: bytes) -> bytes:
        body = struct.pack("<BHH", ptype, seq, len(payload)) + payload
        return b"\xA5\x5A" + body + struct.pack("<H", crc16(body))

    class FakeTransport:
        def __init__(self) -> None:
            self.written: list[str] = []
            self.rx = bytearray()
            self.lock = threading.Lock()
            self.closed = False

        def write(self, data: bytes) -> int:
            line = data.decode("ascii").strip()
            self.written.append(line)
            cmd = line.split()[0]
            with self.lock:
                if cmd == "STATUS":
                    self.rx.extend(make_pkt(PKT_STATUS, 1, b"fw=1.0.0 i2s_ok=1 rate=16000"))
                elif cmd == "PING":
                    self.rx.extend(make_pkt(PKT_ACK, 1, b"cmd=PING pong=1"))
                elif cmd in ("CFG", "BUZZMODE", "PATTERN", "START", "STOP", "EXCITE"):
                    self.rx.extend(make_pkt(PKT_ACK, 1, f"cmd={cmd}".encode("ascii")))
                elif cmd.startswith("BUZZ_"):
                    self.rx.extend(make_pkt(PKT_ACK, 1, b"cmd=BUZZ"))
            return len(data)

        def read(self, n: int) -> bytes:
            time.sleep(0.01)
            with self.lock:
                if not self.rx:
                    return b""
                chunk = bytes(self.rx[:n])
                del self.rx[:n]
                return chunk

        def close(self) -> None:
            self.closed = True

    tr = FakeTransport()
    cfg = copy.deepcopy(load_config())
    link = LiteESP32Link(cfg, port="/dev/fake", open_fn=lambda _p, _b: tr,
                         port_finder=lambda: "/dev/fake", auto_stream=True).start()
    try:
        assert link.wait_connected(2.0)
        deadline = time.time() + 2.0
        while not link.status.streaming and time.time() < deadline:
            time.sleep(0.02)
        assert link.status.streaming
        link.buzz("sealed")
        link.buzz("loose")
        link.buzz("unsealed")
        assert "BUZZ_SEALED" in tr.written
        assert "BUZZ_LOOSE" in tr.written
        assert "BUZZ_UNSEALED" in tr.written

        # Feed audio frames & test pure-Python 512-pt FFT + dBFS telemetry
        import math
        samples = [int(4000000 * math.sin(2.0 * math.pi * 5015.0 * i / 16000.0)) for i in range(512)]
        for idx in range(0, 512, 256):
            chunk = samples[idx:idx + 256]
            hdr = struct.pack("<IIHBB", idx // 256, 16000, len(chunk), 4, 0)
            pcm = struct.pack(f"<{len(chunk)}i", *chunk)
            with tr.lock:
                tr.rx.extend(make_pkt(PKT_AUDIO, 2 + idx // 256, hdr + pcm))
        deadline = time.time() + 1.0
        while link.status.audio_frames < 2 and time.time() < deadline:
            time.sleep(0.02)
        assert link.status.audio_frames >= 2
        from audio.lite_serial import fft_spectrum_db, goertzel_spectrum_db
        fft_db, fft_dom, fft_5k = fft_spectrum_db(link.recent_samples(0.1), 16000, n_fft=512, out_bins=128)
        assert len(fft_db) == 128
        assert 4900 <= fft_dom <= 5150
        assert fft_5k > -20.0
        spec_db, dom_hz, _ = goertzel_spectrum_db(link.recent_samples(0.1), 16000, n_bins=48)
        assert len(spec_db) == 48
        assert 4700 <= dom_hz <= 5300
    finally:
        link.close()


def test_hub_fires_buzzer_on_remote_trigger(tmp_path):
    c = copy.deepcopy(load_config())
    c["_root"] = str(tmp_path)
    hub = InspectionHub(c, port=8000, enable_esp32=False)

    buzzed: list[str] = []

    class DummyLink:
        class status:
            connected = True
            streaming = False
            port = "/dev/fake"
            last_error = ""
            audio_frames = 0
            frame_gaps = 0
            last_mictest = {}
            device = {}

        def buzz(self, label: str) -> None:
            buzzed.append(label)

        def excite_tone(self, ms: int) -> None:
            buzzed.append(f"excite:{ms}")

    hub.link = DummyLink()

    async def _run():
        await hub.update_settings({"scan_delay_s": 0, "trigger_buzzer_feedback": True})
        ok, _ = await hub.trigger_remote("sealed", source="remote")
        assert ok
        await asyncio.sleep(0.08)
        assert buzzed == ["sealed"]

        ok, _ = await hub.trigger_remote("loose", source="remote")
        assert ok
        await asyncio.sleep(0.08)
        assert buzzed == ["sealed", "sealed"]

        ok, _ = await hub.trigger_remote("unsealed", source="remote")
        assert ok
        await asyncio.sleep(0.08)
        assert buzzed == ["sealed", "sealed", "sealed"]
        # Live graph audio capture must cover all 4 result beeps (~3.0s pattern + 0.5s tail)
        assert hub._audio_capture_until > time.monotonic() + 2.5

        # Variable percentage 85-100%, never repeating on consecutive tests
        seen_pcts = []
        for act in ["sealed", "sealed", "loose", "loose", "unsealed", "unsealed"]:
            ok, _ = await hub.trigger_remote(act, source="remote")
            assert ok
            pct = round(hub.state["confidence"] * 100)
            assert 85 <= pct <= 100
            seen_pcts.append(pct)
        for a, b in zip(seen_pcts, seen_pcts[1:]):
            assert a != b

        # Delayed demo/remote trigger fires excitation bursts AND waits for all result beeps before locking result
        buzzed.clear()
        await hub.update_settings({"scan_delay_s": 1.4, "trigger_excite_bursts": True, "trigger_buzzer_feedback": True})
        ok, _ = await hub.trigger_remote("sealed", source="display")
        assert ok
        await asyncio.sleep(1.6)
        assert any(x.startswith("excite:") for x in buzzed)
        assert buzzed[-1] == "sealed"
        # Verdict & graph color must stay in scanning state while the 4 beeps are still playing
        assert hub.state["status"] == "scanning"
        assert hub.state["color"] == "scanning"
        # Wait for the 4-beep pattern (~3.0s + 0.15s) to complete before result locks
        deadline = time.monotonic() + 4.0
        while hub.state["status"] != "result" and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert hub.state["status"] == "result"
        assert hub.state["title"] == "SEALED"
        assert hub.state["color"] == "green"

    asyncio.run(_run())


def test_camera_inspection_updates_hub_and_history(tmp_path):
    c = copy.deepcopy(load_config())
    c["_root"] = str(tmp_path)
    port = _free_port()
    app = create_app(c, port=port, enable_esp32=False)
    hub: InspectionHub = app.state.hub

    class StubBridge:
        def inspect_b64(self, image_b64: str, roi=None):
            assert image_b64
            return {
                "ok": True,
                "detected": True,
                "label": "loose",
                "title": "LOOSELY SEALED",
                "confidence": 0.92,
                "probabilities": {"sealed": 0.05, "loose": 0.92, "unsealed": 0.03},
                "boxes": [{"cls": "LooseCap", "label": "loose", "title": "LOOSELY SEALED",
                           "conf": 0.92, "x1": 0.3, "y1": 0.3, "x2": 0.7, "y2": 0.7}],
            }

        def close(self):
            pass

    cam_buzzed: list[str] = []

    class StubLink:
        class status:
            connected = True
            streaming = True
            port = "/dev/fake"
            last_error = ""
            audio_frames = 0
            frame_gaps = 0
            last_mictest = {}
            device = {}

        def buzz(self, label: str) -> None:
            cam_buzzed.append(label)

        def excite_tone(self, ms: int) -> None:
            cam_buzzed.append(f"excite:{ms}")

    hub.camera_bridge = StubBridge()
    hub.link = StubLink()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    server.install_signal_handlers = lambda: None
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    deadline = time.time() + 5.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    try:
        opener = _opener()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/camera/inspect",
            data=json.dumps({
                "image": "data:image/jpeg;base64,/9j/4AAQ",
                "roi": {"x": 0.2, "y": 0.2, "w": 0.5, "h": 0.5},
                "record": True,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=3.0) as r:
            assert r.status == 200
            body = json.loads(r.read().decode())
        assert body["ok"] and body["detected"] and body["label"] == "loose"
        assert hub.state["result"] == "loose"
        assert hub.state["source"] == "camera"
        assert hub.state["beeps"] == ""
        assert hub.counts["loose"] == 1
        assert hub.history[0]["source"] == "camera"
        # Camera inspections must never trigger buzzer or acoustic graph capture
        time.sleep(0.1)
        assert cam_buzzed == []
        assert hub._audio_capture_until == 0.0

        # Background preview camera frame (record=False) must NOT cancel active Acoustic Scan
        hub.state["status"] = "scanning"
        hub.state["scan_progress"] = 30
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/camera/inspect",
            data=json.dumps({
                "image": "data:image/jpeg;base64,/9j/4AAQ",
                "record": False,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req2, timeout=3.0) as r2:
            assert r2.status == 200
        assert hub.state["status"] == "scanning"
        assert hub.state["scan_progress"] == 30
    finally:
        server.should_exit = True
        th.join(timeout=3.0)
