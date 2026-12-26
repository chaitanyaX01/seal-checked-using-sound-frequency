"""Hardware health check: serial port, firmware, microphone, stream, buzzer.

    python -m app.check_device --list           # just list serial ports
    python -m app.check_device                  # full check (auto-detect port)
    python -m app.check_device --port /dev/cu.usbmodem1101 --buzzer
    python -m app.check_device --record-test 5  # save a 5 s test WAV to recordings/

This never writes into data/ (the training set).
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

import numpy as np

from audio.audio_processing import save_wav
from audio.feature_extraction import dominant_frequency
from audio.serial_receiver import DeviceError, Recorder, list_candidate_ports
from config_loader import load_config, project_path
from app.common import connect

MIC_HINTS = {
    "OK": "Microphone is producing changing audio.",
    "SILENT": "All samples are zero: check SD -> GPIO6, that L/R is tied to GND, VDD is 3V3. "
              "If L/R is tied to 3V3 instead, set audio.mic_slot: R in config.yaml.",
    "STUCK": "Data is constant: SD line is probably floating or shorted. Re-seat the SD wire.",
    "CLIPPING": "Audio is saturating: move the microphone further away or reduce the noise source.",
    "VERY_QUIET": "Very low level: check the microphone is powered (VDD 3V3) and not covered.",
    "NO_DATA": "I2S returned nothing: check SCK -> GPIO4 and WS -> GPIO5.",
    "NO_I2S": "I2S driver failed to start: check the firmware and pin numbers.",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--list", action="store_true", help="only list serial ports")
    ap.add_argument("--buzzer", action="store_true", help="play every buzzer pattern")
    ap.add_argument("--stream-seconds", type=float, default=3.0)
    ap.add_argument("--record-test", type=float, default=0.0, help="save a test WAV of this many seconds")
    a = ap.parse_args(argv)

    ports = list_candidate_ports()
    print("Serial ports:")
    for p in ports:
        tag = "  <- likely ESP32" if p["score"] > 0 else ""
        print(f"   {p['device']:40s} {p['kind'] or p['description']}{tag}")
    if a.list:
        return 0

    cfg = load_config(a.config)
    link = connect(cfg, a.port)
    ok = True
    try:
        print(f"\n[1] Connected on {link.status.port}")
        pong = link.ping()
        print(f"[2] Firmware answered PING: fw={pong.get('fw')} i2s_ok={pong.get('i2s_ok')}")
        st = link.query_status()
        print(f"[3] Status: rate={st.get('rate')} Hz, frame={st.get('frame')}, bytes/sample={st.get('bps')}, "
              f"slot={st.get('slot')}, buzzer={st.get('buzzer_mode')} on GPIO{st.get('buzzer_pin')}")
        if st.get("i2s_ok") != "1":
            print("    !! I2S failed to initialise on the ESP32.")
            ok = False

        mt = link.mic_test()
        verdict = mt.get("verdict", "?")
        print(f"[4] Microphone test: {verdict}  rms={mt.get('rms')} peak={mt.get('peak')} dc={mt.get('dc')}")
        print(f"    {MIC_HINTS.get(verdict, '')}")
        ok &= verdict == "OK"

        print(f"[5] Streaming {a.stream_seconds:.0f} s (make a sound near the mic)...")
        rec = Recorder(link)
        link.start_stream()
        rec.start()
        t0 = time.time()
        time.sleep(a.stream_seconds)
        audio = rec.stop()
        el = time.time() - t0
        link.stop_stream()
        sr = rec.sample_rate or int(cfg["audio"]["sample_rate"])
        got_rate = len(audio) / el if el else 0
        print(f"    received {len(audio)} samples in {el:.1f} s  (~{got_rate:.0f} samples/s, expected {sr})")
        print(f"    dropped frames: {rec.gaps}, read errors: {rec.read_errors}, "
              f"parser CRC errors: {link._parser.stats.crc_errors}")
        if len(audio):
            lvl = float(np.sqrt(np.mean(audio ** 2)))
            print(f"    level {20 * np.log10(max(lvl, 1e-9)):.1f} dBFS, peak {np.max(np.abs(audio)):.3f}, "
                  f"dominant {dominant_frequency(audio, sr):.0f} Hz")
        if got_rate < 0.9 * sr:
            print("    !! Fewer samples than expected. On the UART ('COM') port set audio.bytes_per_sample: 2.")
            ok = False
        if rec.gaps:
            print("    !! Frames were dropped (USB busy). Close other serial programs; prefer the native USB port.")

        if a.record_test > 0:
            rec = Recorder(link)
            link.start_stream()
            rec.start()
            print(f"[6] Recording {a.record_test:.0f} s test clip...")
            time.sleep(a.record_test)
            audio = rec.stop()
            link.stop_stream()
            out = project_path(cfg, "recordings") / f"test_{datetime.now():%Y%m%d-%H%M%S}.wav"
            save_wav(out, audio, sr)
            print(f"    saved {out}   (play: afplay '{out}')")

        if a.buzzer:
            for name in ("SEALED", "LOOSE", "UNSEALED", "UNKNOWN"):
                print(f"[B] Buzzer pattern {name}")
                link.buzz(name.lower())
                time.sleep(2.0)
            print("    If you heard nothing: check polarity (+ to GPIO7 side / transistor collector), and whether "
                  "your buzzer is passive (then set buzzer.mode: passive in config.yaml).")
    except DeviceError as e:
        print(f"\nDevice error: {e}")
        ok = False
    finally:
        link.close()
    print("\nRESULT:", "all checks passed" if ok else "some checks need attention (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
