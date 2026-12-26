"""AI Bottle Seal Detection System - Streamlit dashboard.

    streamlit run app/dashboard.py

Everything shown comes from the connected ESP32-S3, your recordings and
your trained model. When something is missing (no board, no model, no
validation) the dashboard says so instead of showing placeholder values.
"""
from __future__ import annotations

import io
import json
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.calibrate import load_calibration, load_noise_profile  # noqa: E402
from app.live_detection import log_history, pattern_seconds  # noqa: E402
from audio.audio_processing import LiveEventWatcher, extract_event, preprocess, save_wav  # noqa: E402
from audio.feature_extraction import dominant_frequency  # noqa: E402
from audio.serial_receiver import DeviceError, ESP32Link, Recorder, list_candidate_ports  # noqa: E402
from audio.visualization import plotly_confusion, plotly_spectrum, plotly_waveform  # noqa: E402
from config_loader import load_config, model_dir, project_path  # noqa: E402
from audio.chamber import excite_segments, measure, take_quality  # noqa: E402
from ml.dataset import ALL_LABELS, add_recording, calibrated_floor_db, class_counts, load_metadata, measurement_mode  # noqa: E402
from ml.model import load_validation  # noqa: E402
from ml.predict import DISPLAY, Predictor  # noqa: E402

st.set_page_config(page_title="AI Bottle Seal Detection System", page_icon="🍶", layout="wide")

STATUS_CSS = {
    "green": ("#dcfce7", "#166534", "#22c55e"),
    "yellow": ("#fef9c3", "#854d0e", "#eab308"),
    "red": ("#fee2e2", "#991b1b", "#ef4444"),
    "gray": ("#f1f5f9", "#334155", "#94a3b8"),
}

st.markdown("""
<style>
.block-container {padding-top: 1.4rem;}
.result-card {border-radius: 14px; padding: 22px 26px; border: 3px solid; margin-bottom: 10px;}
.result-card h2 {margin: 0; font-size: 1.9rem; letter-spacing: .02em;}
.result-card p {margin: 6px 0 0 0; font-size: 1.05rem;}
.pill {display:inline-block; padding:3px 10px; border-radius:999px; font-weight:600; font-size:.85rem;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- resources
@st.cache_resource
def get_cfg():
    return load_config()


@st.cache_resource
def get_link(port: str) -> ESP32Link:
    cfg = get_cfg()
    return ESP32Link(cfg, port=None if port == "auto" else port).start()


def get_predictor() -> Predictor | None:
    """Reloaded when the model file changes."""
    cfg = get_cfg()
    f = model_dir(cfg) / "bottle_seal_model.joblib"
    if not f.exists():
        return None
    key = (f.stat().st_mtime, (model_dir(cfg) / "validation.json").exists())
    if st.session_state.get("_pred_key") != key:
        p = Predictor(cfg)
        p.noise_profile = load_noise_profile(cfg)
        st.session_state["_predictor"] = p
        st.session_state["_pred_key"] = key
    return st.session_state["_predictor"]


def pill(text: str, color: str) -> str:
    bg, fg, _ = STATUS_CSS[color]
    return f'<span class="pill" style="background:{bg};color:{fg}">{text}</span>'


def result_card(label: str, confidence: float, reason: str) -> None:
    text, color = DISPLAY[label]
    bg, fg, border = STATUS_CSS[color]
    sub = f"Confidence {confidence:.0%}" if label != "unknown" else reason
    st.markdown(f'<div class="result-card" style="background:{bg};color:{fg};border-color:{border}">'
                f'<h2>{text}</h2><p>{sub}</p></div>', unsafe_allow_html=True)


cfg = get_cfg()
ss = st.session_state
ss.setdefault("port", "auto")
ss.setdefault("rec_mode", None)  # None | "inspect" | "dataset"
ss.setdefault("last_result", None)
ss.setdefault("pending_take", None)
ss.setdefault("buzzer_status", "idle")
ss.setdefault("log", "")

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Device")
    ports = ["auto"] + [p["device"] for p in list_candidate_ports() if p["score"] >= 0]
    ss.port = st.selectbox("Serial port", ports, index=ports.index(ss.port) if ss.port in ports else 0)
    link = get_link(ss.port)
    s = link.status
    if s.connected:
        st.markdown(f"ESP32-S3 {pill('CONNECTED', 'green')}<br><small>{s.port}</small>", unsafe_allow_html=True)
    else:
        st.markdown(f"ESP32-S3 {pill('NOT CONNECTED', 'red')}", unsafe_allow_html=True)
        if s.last_error:
            st.caption(s.last_error)
    i2s = s.device.get("i2s_ok")
    mt = s.last_mictest.get("verdict")
    mic_color = "green" if mt == "OK" else ("red" if mt else ("gray" if i2s is None else ("green" if i2s == "1" else "red")))
    mic_text = f"MIC {mt}" if mt else ("I2S OK (untested)" if i2s == "1" else ("I2S FAILED" if i2s == "0" else "UNKNOWN"))
    st.markdown(f"Microphone {pill(mic_text, mic_color)}", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    if c1.button("Mic test", disabled=not s.connected, use_container_width=True):
        try:
            r = link.mic_test()
            st.toast(f"Mic: {r.get('verdict')}  rms={r.get('rms')}")
        except DeviceError as e:
            st.error(str(e))
    if c2.button("Reconnect", use_container_width=True):
        link.close()
        get_link.clear()
        st.rerun()
    st.markdown(f"Buzzer {pill(ss.buzzer_status.upper(), 'gray')}", unsafe_allow_html=True)
    if s.device:
        st.caption(f"fw {s.device.get('fw', '?')} · {s.device.get('rate', '?')} Hz · "
                   f"{s.device.get('bps', '?')} B/sample · frames {s.audio_frames} · gaps {s.frame_gaps}")
    st.divider()
    pred = get_predictor()
    st.header("Model")
    if pred is None:
        st.markdown(pill("NOT TRAINED", "gray"), unsafe_allow_html=True)
        st.caption("Collect data, then train in the 'Calibration & training' tab.")
    else:
        d = pred.describe()
        st.markdown(f"{d['model']} · {pill('VALIDATED' if d['validated'] else 'NOT VALIDATED', 'green' if d['validated'] else 'yellow')}",
                    unsafe_allow_html=True)
        st.caption(f"id {d['model_id']} · trained {d['trained_at']} · {d['n_train']} train / {d['n_test']} test takes")

st.title("AI Bottle Seal Detection System")
st.caption("Chamber: buzzer stimulus → bottle → INMP441 → ESP32-S3 → USB → response features → classifier → SEALED / LOOSE / UNSEALED / UNKNOWN")

tab_live, tab_data, tab_train, tab_hist, tab_dev = st.tabs(
    ["Live inspection", "Dataset collection", "Calibration & training", "Detection history", "Device log"])


# ------------------------------------------------------------ recording core
CHAMBER = measurement_mode(cfg) == "chamber"


def run_chamber_measurement(mode: str) -> None:
    """Chamber method: one automatic take (bursts + ring-downs), then classify or keep."""
    if not link.status.connected:
        st.error("ESP32 not connected.")
        return
    with st.spinner("Measuring: the buzzer plays its bursts. Keep hands off the chamber..."):
        try:
            ct = measure(link, cfg)
        except DeviceError as e:
            st.error(str(e))
            return
    if mode == "inspect":
        finish_inspection(ct.audio, ct.sample_rate, ct.excite_mask)
    else:
        ss.pending_take = ct


def start_recording(mode: str) -> None:
    if CHAMBER:
        run_chamber_measurement(mode)
        return
    if not link.status.connected:
        st.error("ESP32 not connected.")
        return
    try:
        if not link.status.streaming:
            link.start_stream()
    except DeviceError as e:
        st.error(str(e))
        return
    rec = Recorder(link)
    cal = load_calibration(cfg)
    watcher = LiveEventWatcher(int(cfg["audio"]["sample_rate"]), cfg["event"], cal["noise_floor_db"] if cal else None)
    rec.on_frame = watcher.feed
    rec.start()
    ss.recorder, ss.watcher, ss.rec_mode, ss.rec_t0 = rec, watcher, mode, time.time()


def stop_recording() -> tuple[np.ndarray, int, Recorder] | None:
    rec: Recorder | None = ss.get("recorder")
    if rec is None:
        return None
    audio = rec.stop()
    ss.recorder = None
    mode, ss.rec_mode = ss.rec_mode, None
    return audio, rec.sample_rate or int(cfg["audio"]["sample_rate"]), rec


def finish_inspection(audio: np.ndarray, sr: int, mask: np.ndarray | None = None) -> None:
    pred = get_predictor()
    if pred is None:
        st.warning("No trained model: the take was recorded but not classified.")
        return
    d = pred.predict_take(audio, sr, mask)
    name = f"live_{datetime.now():%Y%m%d-%H%M%S}_{d.label}.wav"
    save_wav(project_path(cfg, "recordings") / "live" / name, audio, sr,
             metadata={"excite_segments": excite_segments(mask) if mask is not None else [], "result": d.label})
    log_history(cfg, d, f"recordings/live/{name}", pred.bundle["model_id"], "dashboard")
    ss.last_result = {"label": d.label, "confidence": d.confidence, "reason": d.reason,
                      "probs": d.probabilities, "time": datetime.now().strftime("%H:%M:%S"),
                      "event": d.extra.get("event"), "audio": audio, "sr": sr}
    if ss.get("buzz_enabled", True):
        try:
            link.buzz(d.label)
            ss.buzzer_status = f"{d.label} pattern"
            ss.buzz_until = time.time() + pattern_seconds(cfg, d.label)
        except DeviceError as e:
            ss.buzzer_status = "error"
            st.error(f"Buzzer: {e}")


@st.fragment(run_every=0.35)
def live_panel(mode: str) -> None:
    """Live waveform / spectrum / levels, and auto-stop of the current take."""
    if ss.get("buzz_until") and time.time() > ss.buzz_until:
        ss.buzzer_status, ss.buzz_until = "idle", None
    sr = int(link.status.device.get("rate") or cfg["audio"]["sample_rate"])
    recent = link.recent_audio(2.0)
    rec_active = ss.rec_mode == mode and ss.get("recorder") is not None
    c1, c2, c3, c4 = st.columns(4)
    if len(recent) >= 256 and link.status.streaming:
        tail = recent[-int(0.5 * sr):]
        r = float(np.sqrt(np.mean(tail ** 2)))
        c1.metric("RMS level", f"{20 * np.log10(max(r, 1e-9)):.1f} dBFS")
        c2.metric("Dominant frequency", f"{dominant_frequency(tail, sr):.0f} Hz")
        c3.metric("Peak", f"{np.max(np.abs(tail)):.3f}")
    else:
        c1.metric("RMS level", "—")
        c2.metric("Dominant frequency", "—")
        c3.metric("Peak", "—")
    if rec_active:
        w = ss.watcher
        state = "sound detected" if w.in_event else ("event ended" if w.done else "waiting for sound")
        c4.metric("Recording", f"{time.time() - ss.rec_t0:.1f} s", state)
    else:
        c4.metric("Recording", "stopped")
    g1, g2 = st.columns(2)
    if len(recent):
        g1.plotly_chart(plotly_waveform(recent, sr, "Live waveform (last 2 s)"), use_container_width=True,
                        key=f"wf_{mode}")
        g2.plotly_chart(plotly_spectrum(recent[-int(0.5 * sr):], sr, "Live FFT spectrum (last 0.5 s)"),
                        use_container_width=True, key=f"sp_{mode}")
    else:
        st.info("No audio yet. Connect the ESP32 and press Start recording (or Monitor microphone).")
    if rec_active and ss.get("auto_stop", True):
        w = ss.watcher
        if (w.done and w.seen_event) or time.time() - ss.rec_t0 > float(cfg["event"]["max_capture_s"]):
            ss.auto_stop_fired = mode
            st.rerun(scope="app")


def handle_auto_stop(mode: str) -> None:
    if ss.get("auto_stop_fired") == mode and ss.rec_mode == mode:
        ss.auto_stop_fired = None
        out = stop_recording()
        if out:
            if mode == "inspect":
                finish_inspection(out[0], out[1])
            else:
                ss.pending_take = out


# ------------------------------------------------------------------ live tab
with tab_live:
    handle_auto_stop("inspect")
    left, right = st.columns([1.1, 1])
    with left:
        b1, b2, b3 = st.columns(3)
        recording = ss.rec_mode == "inspect"
        if b1.button("▶ Start recording", type="primary", disabled=recording or not link.status.connected,
                     use_container_width=True, key="start_insp"):
            start_recording("inspect")
            st.rerun()
        if b2.button("■ Stop recording", disabled=not recording, use_container_width=True, key="stop_insp"):
            out = stop_recording()
            if out:
                finish_inspection(out[0], out[1])
            st.rerun()
        if b3.button("Monitor microphone", disabled=not link.status.connected or link.status.streaming,
                     use_container_width=True):
            try:
                link.start_stream()
            except DeviceError as e:
                st.error(str(e))
        o1, o2 = st.columns(2)
        ss.auto_stop = o1.toggle("Auto-stop when the sound ends", value=ss.get("auto_stop", True))
        ss.buzz_enabled = o2.toggle("Buzzer feedback", value=ss.get("buzz_enabled", True))
        st.caption("Put the capped bottle in the chamber, close it, press Start and keep hands off. "
                   "The buzzer plays its bursts and the take ends by itself." if CHAMBER else
                   "Press Start, tighten the cap, and the take ends by itself after the sound stops.")
    with right:
        r = ss.last_result
        if r is None:
            st.markdown('<div class="result-card" style="background:#f8fafc;color:#475569;border-color:#cbd5e1">'
                        '<h2>No inspection yet</h2><p>Results appear here after a recording.</p></div>',
                        unsafe_allow_html=True)
        else:
            result_card(r["label"], r["confidence"], r["reason"])
            if r["probs"]:
                st.caption(f"{r['time']} · model probabilities: " +
                           " · ".join(f"{k} {v:.0%}" for k, v in r["probs"].items()))
            if get_predictor() and not get_predictor().validation:
                st.caption("Model not validated yet: SEALED is reported as UNKNOWN until ml.evaluate passes.")
    live_panel("inspect")
    if ss.last_result is not None and len(ss.last_result.get("audio", [])):
        r = ss.last_result
        with st.expander("Last captured take", expanded=False):
            st.plotly_chart(plotly_waveform(r["audio"], r["sr"], "Captured take"), use_container_width=True)
            st.plotly_chart(plotly_spectrum(r["audio"], r["sr"], "Spectrum of the take"), use_container_width=True)
            if r.get("event"):
                st.json({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["event"].items()})


# --------------------------------------------------------------- dataset tab
with tab_data:
    handle_auto_stop("dataset")
    st.subheader("Record labelled examples")
    counts = class_counts(cfg)
    cc = st.columns(len(ALL_LABELS))
    for i, lab in enumerate(ALL_LABELS):
        cc[i].metric(lab.capitalize(), counts[lab]["takes"], f"{counts[lab]['sessions']} sessions · "
                     f"{counts[lab]['bottles']} bottles", delta_color="off")
    f1, f2, f3 = st.columns(3)
    label = f1.selectbox("Class being recorded", ALL_LABELS, key="ds_label")
    ss.setdefault("ds_session", "S01")
    ss.setdefault("ds_bottle", "B01")
    session = f2.text_input("Session id", key="ds_session")
    bottle = f3.text_input("Bottle id", key="ds_bottle")
    verification = st.text_input("How was this label verified? (required)", key="ds_verif",
                                 placeholder="e.g. 'hand check firm', 'turned back 1/4 turn', 'no cap'")
    d1, d2, _ = st.columns([1, 1, 2])
    recording = ss.rec_mode == "dataset"
    can_start = link.status.connected and not recording and ss.rec_mode is None and bool(verification.strip())
    if d1.button("▶ Start recording", type="primary", disabled=not can_start, use_container_width=True, key="start_ds"):
        ss.pending_take = None
        start_recording("dataset")
        st.rerun()
    if d2.button("■ Stop recording", disabled=not recording, use_container_width=True, key="stop_ds"):
        ss.pending_take = stop_recording()
        st.rerun()
    if not verification.strip():
        st.caption("Enter how the label was verified to enable recording. Unverified labels make the model untrustworthy.")
    if label == "background":
        st.caption("Background: record the room as it normally is. Use Stop after ~5 s.")

    pt = ss.get("pending_take")
    if pt:
        if CHAMBER:
            audio, sr = pt.audio, pt.sample_rate
            q = take_quality(audio, sr, pt.excite_mask)
            st.markdown(f"**Take:** {len(audio) / sr:.1f} s · {q['bursts']} bursts · stimulus "
                        f"{q['stimulus_db']:.1f} dBFS vs ambient {q['ambient_db']:.1f} dBFS (+{q['snr_db']:.1f} dB) · "
                        f"lost frames {pt.frame_gaps}")
            if q["snr_db"] < float(cfg["measurement"].get("min_stimulus_snr_db", 15)) or not q["bursts"]:
                st.warning("The microphone did not hear the buzzer clearly. Discard this take.")
        else:
            audio, sr, rec = pt
            seg, ev = extract_event(preprocess(audio, sr, cfg), sr, cfg["event"], calibrated_floor_db(cfg))
            st.markdown(f"**Take:** {len(audio) / sr:.1f} s · peak {np.max(np.abs(audio)) if len(audio) else 0:.3f} · "
                        f"lost frames {rec.gaps} · buzzer frames {rec.buzzer_frames}")
        if not CHAMBER and label != "background":
            st.write(f"Event {ev['start_s']:.2f}–{ev['end_s']:.2f} s, SNR {ev['snr_db']:.1f} dB" if seg is not None
                     else "⚠️ No tightening event stood out of the noise.")
        st.plotly_chart(plotly_waveform(audio, sr, "Take waveform"), use_container_width=True)
        buf = io.BytesIO()
        import soundfile as sf

        sf.write(buf, audio, sr, format="WAV", subtype="PCM_24")
        st.audio(buf.getvalue(), format="audio/wav")
        k1, k2 = st.columns(2)
        if k1.button("✓ Keep take", type="primary", use_container_width=True):
            if CHAMBER:
                row = add_recording(cfg, audio, sr, label, session, bottle, bytes_per_sample=pt.bytes_per_sample,
                                    verification=verification, frame_gaps=pt.frame_gaps,
                                    excite_mask=pt.excite_mask, stimulus=pt.stimulus)
            else:
                row = add_recording(cfg, audio, sr, label, session, bottle, bytes_per_sample=rec.bytes_per_sample,
                                    verification=verification, buzzer_frames=rec.buzzer_frames, frame_gaps=rec.gaps)
            ss.pending_take = None
            st.success(f"Saved {row['file']}")
            st.rerun()
        if k2.button("✗ Discard", use_container_width=True):
            ss.pending_take = None
            st.rerun()
    live_panel("dataset")

    meta = load_metadata(cfg, include_excluded=True, check_files=False)
    if len(meta):
        st.subheader("Recent takes")
        show = meta.tail(15).iloc[::-1][["recorded_at", "label", "session_id", "bottle_id", "duration_s",
                                         "event_detected", "snr_db", "verification", "excluded", "file"]]
        st.dataframe(show, use_container_width=True, hide_index=True)
        pick = st.selectbox("Replay a take", meta["file"].iloc[::-1].tolist()[:50])
        if pick and (ROOT / pick).exists():
            st.audio(str(ROOT / pick))


# ------------------------------------------------------------- training tab
def run_and_capture(fn, *args, **kwargs):
    out = io.StringIO()
    try:
        with redirect_stdout(out):
            res = fn(*args, **kwargs)
        return res, out.getvalue(), None
    except Exception as e:  # noqa: BLE001 - shown to the user
        return None, out.getvalue(), str(e)


with tab_train:
    st.subheader("1 · Calibrate  2 · Check separability  3 · Train  4 · Evaluate on held-out sessions")
    b1, b2, b3, b4, b5 = st.columns(5)
    action = None
    if b1.button("Noise calibration", use_container_width=True, disabled=CHAMBER,
                 help="Event method only; the chamber method measures ambient inside every take"):
        from app.calibrate import calibrate_noise
        action = ("Noise calibration", calibrate_noise, (cfg,))
    if b2.button("Take quality check" if CHAMBER else "Event check", use_container_width=True):
        from app.calibrate import check_events
        action = ("Event check", check_events, (cfg,))
    if b3.button("Separability", use_container_width=True):
        from ml.separability import analyze
        action = ("Separability", analyze, (cfg,))
    if b4.button("Train model", type="primary", use_container_width=True):
        from ml.train import train
        action = ("Training", train, (cfg,))
    if b5.button("Evaluate", use_container_width=True):
        from ml.evaluate import evaluate
        action = ("Evaluation", evaluate, (cfg,))
    if action:
        with st.spinner(f"{action[0]}…"):
            _, text, err = run_and_capture(action[1], *action[2])
        ss.log = f"## {action[0]} ({datetime.now():%H:%M:%S})\n" + text + (f"\nERROR: {err}" if err else "")
    if ss.log:
        st.code(ss.log, language=None)

    cal = load_calibration(cfg)
    if cal:
        st.caption(f"Calibration {cal['created_at']}: noise floor {cal['noise_floor_db']:.1f} dBFS, recommended "
                   f"threshold {cal['recommended_threshold_db_above_floor']:.0f} dB (config: "
                   f"{cfg['event']['threshold_db_above_floor']})")
    val = load_validation(model_dir(cfg))
    pred = get_predictor()
    if pred is None:
        st.info("Model training status: no model trained yet.")
    elif not val or val.get("model_id") != pred.bundle["model_id"]:
        st.warning("Model trained but not evaluated on held-out sessions yet.")
    else:
        st.markdown(f"**Model evaluation** — held-out {val['n_test']} takes (split by {val['split_by']}), "
                    f"evaluated {val['evaluated_at']}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Top-1 accuracy", f"{val['accuracy_top1']:.0%}")
        m2.metric("Macro F1", f"{val['macro_f1_top1']:.2f}")
        m3.metric("Answered (not UNKNOWN)", f"{val['coverage']:.0%}")
        m4.metric("Non-sealed called SEALED", val["unsafe_sealed_calls"])
        rows = [{"class": c, **{k: round(v, 3) for k, v in d.items()}} for c, d in val["per_class_top1"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        g1, g2 = st.columns(2)
        g1.plotly_chart(plotly_confusion(np.array(val["confusion_top1"]), val["labels"], "Confusion matrix (top-1)"),
                        use_container_width=True)
        cmu = np.array(val["confusion_with_unknown"])
        import plotly.graph_objects as go
        fig = go.Figure(go.Heatmap(z=cmu, x=val["labels_with_unknown"], y=val["labels"], colorscale="Blues",
                                   text=cmu, texttemplate="%{text}", showscale=False))
        fig.update_layout(title="With UNKNOWN (live rule)", height=360, yaxis_autorange="reversed",
                          xaxis_title="Reported", yaxis_title="True")
        g2.plotly_chart(fig, use_container_width=True)
    reports = sorted(project_path(cfg, "results").glob("separability_report_*.md"))
    if reports:
        with st.expander(f"Latest separability report ({reports[-1].name})"):
            st.markdown(reports[-1].read_text())


# -------------------------------------------------------------- history tab
with tab_hist:
    hp = project_path(cfg, "results") / "detection_history.csv"
    if hp.exists():
        h = pd.read_csv(hp)
        st.dataframe(h.iloc[::-1], use_container_width=True, hide_index=True)
        st.bar_chart(h["result"].value_counts())
    else:
        st.info("No inspections yet.")


# --------------------------------------------------------------- device tab
with tab_dev:
    st.write("Buzzer test (sends the same commands the live system uses):")
    bc = st.columns(5)
    for i, name in enumerate(["sealed", "loose", "unsealed", "unknown", "off"]):
        if bc[i].button(f"BUZZ_{name.upper()}", disabled=not link.status.connected, use_container_width=True):
            try:
                link.buzz(name)
                ss.buzzer_status = f"{name} pattern"
                ss.buzz_until = time.time() + (0 if name == "off" else pattern_seconds(cfg, name))
            except DeviceError as e:
                st.error(str(e))
    st.json({"link": {k: v for k, v in vars(link.status).items() if k not in ("device", "last_mictest")},
             "device_status": link.status.device, "mic_test": link.status.last_mictest,
             "parser": vars(link._parser.stats)})
    st.code("\n".join(list(link.events)[-60:]) or "(no events)", language=None)
