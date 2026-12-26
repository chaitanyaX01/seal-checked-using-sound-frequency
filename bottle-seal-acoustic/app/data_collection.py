"""Interactive dataset recorder (chamber method).

Chamber method (default, measurement.mode: chamber): put the already-capped
bottle in the chamber, close it, press Enter, and keep hands off. The ESP32
plays the buzzer stimulus several times while the microphone records; the
take ends by itself. Nobody tightens anything during a take.

    python -m app.data_collection --label sealed --session S01 --bottle B01 --count 10
    python -m app.data_collection --label reference --session S01 --bottle none --count 3   # empty chamber

    python -m app.data_collection
    python -m app.data_collection --label sealed --session S01 --bottle B03 --count 10
    python -m app.data_collection --label background --session S01 --seconds 5 --count 5
    python -m app.data_collection --summary

For each take: press Enter, tighten the cap, and the take stops by itself
after the sound ends (or press Enter again). You then keep or discard it.
Kept takes are saved as data/raw/<label>/<unique name>.wav with a JSON
sidecar and a row in data/metadata.csv. Nothing is ever overwritten.

Commands at the prompt:
  Enter  record a take          p  play last take       i  inspect last take (plot)
  x      exclude last take      l  change label         b  change bottle id
  s      summary per class      q  quit
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from app.common import connect, record_take
from audio.audio_processing import extract_event, preprocess
from audio.visualization import plot_recording
from config_loader import load_config, project_path
from audio.chamber import mcfg, measure, take_quality
from ml.dataset import ALL_LABELS, add_recording, calibrated_floor_db, class_counts, measurement_mode, set_excluded

VERIFY_HINT = {
    "sealed": "How did you verify it is properly sealed? (e.g. 'hand check firm', 'torque 1.5 Nm', 'squeeze test no leak')",
    "loose": "How did you verify it is loose? (e.g. 'turned back 1/4 turn', 'cap rotates by hand')",
    "unsealed": "Describe the unsealed state (e.g. 'cap placed not threaded', 'no cap', 'cross-threaded')",
    "background": "What background is this? (e.g. 'lab quiet', 'fan on', 'people talking')",
    "reference": "Describe the reference (e.g. 'empty chamber, lid closed')",
}


def ask(prompt: str, default: str = "") -> str:
    s = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip()
    return s or default


def print_summary(cfg) -> None:
    counts = class_counts(cfg)
    print("\nDataset summary (excluded takes not counted):")
    for lab, c in counts.items():
        print(f"   {lab:10s} {c['takes']:4d} takes  {c['sessions']:3d} sessions  {c['bottles']:3d} bottles")
    print("   Target for a first model: 40+ takes per class from 3+ sessions and several bottles.\n")


def describe_take(take, cfg) -> dict:
    a = take.audio
    sr = take.sample_rate
    info = {"duration": len(a) / sr if sr else 0.0, "peak": float(np.max(np.abs(a))) if len(a) else 0.0}
    seg, ev = extract_event(preprocess(a, sr, cfg), sr, cfg["event"], calibrated_floor_db(cfg))
    info["event"] = ev if seg is not None else None
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", choices=ALL_LABELS)
    ap.add_argument("--session", help="recording session id, e.g. S01 (new id each sitting/day/setup)")
    ap.add_argument("--bottle", help="bottle id, e.g. B01 (label your physical bottles)")
    ap.add_argument("--count", type=int, default=0, help="stop after this many kept takes")
    ap.add_argument("--seconds", type=float, default=None, help="fixed take length (default: auto stop)")
    ap.add_argument("--operator", default="")
    ap.add_argument("--bottle-type", default="")
    ap.add_argument("--cap-type", default="")
    ap.add_argument("--mic-distance", default="", help="microphone distance to cap in cm")
    ap.add_argument("--port", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.summary:
        print_summary(cfg)
        return 0

    print(__doc__.split("Commands")[0])
    print_summary(cfg)
    label = a.label or ask(f"Class to record {ALL_LABELS}", "sealed")
    if label not in ALL_LABELS:
        print(f"Unknown class {label}")
        return 2
    session = a.session or ask("Session id (same for this sitting, e.g. S01)", "S01")
    bottle = a.bottle or ask("Bottle id (e.g. B01)", "B01")
    verification = ask(VERIFY_HINT[label])
    fixed = a.seconds if a.seconds else (5.0 if label == "background" else None)

    link = connect(cfg, a.port)
    print(f"Connected on {link.status.port}. Microphone check: ", end="")
    mt = link.mic_test()
    print(mt.get("verdict"), f"(rms {mt.get('rms')})")
    if mt.get("verdict") != "OK":
        print("Microphone is not healthy. Run: python -m app.check_device")
        if ask("Continue anyway? y/N", "n").lower() != "y":
            link.close()
            return 1

    kept = 0
    last_row = None
    try:
        link.start_stream()
        while True:
            if a.count and kept >= a.count:
                print(f"Recorded {kept} takes.")
                break
            prompt = ("Close the chamber with the bottle inside, then Enter=measure" if measurement_mode(cfg) == "chamber"
                      else "Enter=record")
            cmd = input(f"\n[{label} | session {session} | bottle {bottle} | kept {kept}] "
                        f"{prompt}, p/i/x/l/b/s/q: ").strip().lower()
            if cmd == "q":
                break
            if cmd == "s":
                print_summary(cfg)
                continue
            if cmd == "l":
                new = ask(f"New class {ALL_LABELS}", label)
                if new in ALL_LABELS:
                    label = new
                    verification = ask(VERIFY_HINT[label])
                    fixed = a.seconds if a.seconds else (5.0 if label == "background" else None)
                continue
            if cmd == "b":
                bottle = ask("Bottle id", bottle)
                continue
            if cmd in ("p", "i", "x"):
                if not last_row:
                    print("No take saved yet in this run.")
                    continue
                path = Path(cfg["_root"]) / last_row["file"]
                if cmd == "p":
                    subprocess.run(["afplay", str(path)], check=False)
                elif cmd == "i":
                    from audio.audio_processing import load_wav

                    x, sr = load_wav(path)
                    ev = (float(last_row["event_start_s"]), float(last_row["event_end_s"])) \
                        if last_row.get("event_start_s") != "" else None
                    png = project_path(cfg, "recordings") / "inspect" / (path.stem + ".png")
                    plot_recording(x, sr, path.name, png, ev)
                    print(f"Plot: {png}")
                    subprocess.run(["open", str(png)], check=False)
                else:
                    reason = ask("Reason for excluding", "bad take")
                    set_excluded(cfg, last_row["file"], True, reason)
                    kept -= 1
                    print(f"Excluded (file kept on disk): {last_row['file']}")
                continue
            if cmd:
                print("Unknown command.")
                continue

            if measurement_mode(cfg) == "chamber":
                print("  Measuring: keep hands off the chamber until it finishes...")
                ct = measure(link, cfg)
                q = take_quality(ct.audio, ct.sample_rate, ct.excite_mask)
                print(f"  {len(ct.audio) / ct.sample_rate:.1f} s, {q['bursts']} stimulus bursts, "
                      f"stimulus {q['stimulus_db']:.1f} dBFS vs ambient {q['ambient_db']:.1f} dBFS "
                      f"(+{q['snr_db']:.1f} dB)")
                ok = q["bursts"] > 0 and q["snr_db"] >= float(mcfg(cfg)["min_stimulus_snr_db"])
                if not ok:
                    print("  !! The microphone did not hear the buzzer clearly in this take.")
                if ct.frame_gaps:
                    print(f"  !! {ct.frame_gaps} frames lost over USB in this take (consider discarding).")
                if float(np.max(np.abs(ct.audio))) >= 0.99:
                    print("  !! Clipping: the stimulus saturated the microphone.")
                if ask("  Keep this take? Y/n", "y" if ok else "n").lower() != "y":
                    print("  Discarded (not saved).")
                    continue
                last_row = add_recording(cfg, ct.audio, ct.sample_rate, label, session, bottle,
                                         bytes_per_sample=ct.bytes_per_sample, bottle_type=a.bottle_type,
                                         cap_type=a.cap_type, operator=a.operator, mic_distance_cm=a.mic_distance,
                                         verification=verification, frame_gaps=ct.frame_gaps,
                                         excite_mask=ct.excite_mask, stimulus=ct.stimulus)
                kept += 1
                print(f"  Saved {last_row['file']}")
                print("  Next: open the chamber, take the bottle out, put it back (or the next bottle), close it.")
                continue
            if label == "background":
                print(f"  Recording {fixed:.0f} s of background. Do NOT tighten a cap now.")
            else:
                print("  Recording... tighten the cap now.")
            take = record_take(link, cfg, auto_stop=True, fixed_seconds=fixed, floor_db=calibrated_floor_db(cfg))
            if cfg.get("buzzer", {}).get("beep_after_take", True):
                try:
                    link.buzz("test")  # short beep: take finished (recording already stopped)
                except Exception:  # noqa: BLE001 - feedback only
                    pass
            info = describe_take(take, cfg)
            print(f"  {info['duration']:.1f} s, peak {info['peak']:.3f}, stopped by {take.stopped_by}")
            if take.frame_gaps:
                print(f"  !! {take.frame_gaps} frames lost over USB in this take (consider discarding).")
            if take.buzzer_frames:
                print(f"  !! {take.buzzer_frames} frames overlapped a buzzer beep (they were silenced).")
            if info["peak"] >= 0.99:
                print("  !! Clipping: the sound saturated the microphone.")
            if label != "background":
                if info["event"]:
                    e = info["event"]
                    print(f"  event {e['start_s']:.2f}-{e['end_s']:.2f} s, SNR {e['snr_db']:.1f} dB")
                else:
                    print("  !! No tightening event stood out of the noise in this take.")
            keep = ask("  Keep this take? Y/n", "y").lower()
            if keep != "y":
                print("  Discarded (not saved).")
                continue
            last_row = add_recording(cfg, take.audio, take.sample_rate, label, session, bottle,
                                     bytes_per_sample=take.bytes_per_sample, bottle_type=a.bottle_type,
                                     cap_type=a.cap_type, operator=a.operator, mic_distance_cm=a.mic_distance,
                                     verification=verification, buzzer_frames=take.buzzer_frames,
                                     frame_gaps=take.frame_gaps)
            kept += 1
            print(f"  Saved {last_row['file']}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        try:
            link.stop_stream()
        except Exception:  # noqa: BLE001
            pass
        link.close()
    print_summary(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
