import numpy as np
import pytest

from audio import audio_processing as A
from tests.conftest import SR, make_clip, tone


def test_as_float_scales_integers():
    np.testing.assert_allclose(A.as_float(np.array([16384, -32768], np.int16)), [0.5, -1.0])


def test_highpass_removes_dc():
    x = tone(500, 1.0) + 0.2
    y = A.highpass(x, SR, 40)
    assert abs(float(np.mean(y))) < 1e-3
    assert abs(A.rms(y) - A.rms(tone(500, 1.0))) < 0.01


def test_event_found_at_burst():
    rng = np.random.default_rng(0)
    x = make_clip(rng, 0)
    cfg = {"frame_ms": 20, "threshold_db_above_floor": 10, "min_event_ms": 80, "max_gap_ms": 250,
           "pre_roll_s": 0.1, "post_roll_s": 0.1}
    ev = A.detect_events(x, SR, cfg)
    assert len(ev) == 1
    assert abs(ev[0].start / SR - 0.8) < 0.05
    seg, info = A.extract_event(x, SR, cfg)
    assert seg is not None and info["snr_db"] > 20


def test_no_event_in_plain_noise():
    x = np.random.default_rng(1).normal(0, 0.01, 2 * SR).astype(np.float32)
    seg, info = A.extract_event(x, SR, {"threshold_db_above_floor": 10})
    assert seg is None and info["n_events"] == 0


def test_short_gaps_are_merged():
    x = np.zeros(2 * SR, np.float32) + 1e-4
    x[int(0.5 * SR):int(0.6 * SR)] = tone(1000, 0.1)
    x[int(0.7 * SR):int(0.8 * SR)] = tone(1000, 0.1)
    ev = A.detect_events(x, SR, {"max_gap_ms": 250, "min_event_ms": 40}, floor_db=-80)
    assert len(ev) == 1
    ev = A.detect_events(x, SR, {"max_gap_ms": 50, "min_event_ms": 40}, floor_db=-80)
    assert len(ev) == 2


def test_live_watcher_stops_after_silence():
    rng = np.random.default_rng(2)
    x = make_clip(rng, 1, total=3.0)
    w = A.LiveEventWatcher(SR, {"frame_ms": 20, "threshold_db_above_floor": 10, "auto_stop_silence_s": 0.5,
                                "max_capture_s": 10})
    for i in range(0, len(x), 256):
        w.feed(x[i:i + 256])
        if w.done:
            break
    assert w.seen_event and w.done
    assert 1.1 * SR < w.total < 2.2 * SR   # stopped ~0.5 s after the burst, not at the end


def test_spectral_gate_reduces_noise():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.02, 2 * SR).astype(np.float32)
    prof = A.noise_profile(noise, SR)
    sig = tone(1000, 2.0, amp=0.2) + rng.normal(0, 0.02, 2 * SR).astype(np.float32)
    y = A.spectral_gate(sig, SR, prof)
    resid_before = A.rms(sig - tone(1000, 2.0, amp=0.2))
    resid_after = A.rms(y - tone(1000, 2.0, amp=0.2))
    assert resid_after < resid_before


def test_wav_roundtrip_and_no_overwrite(tmp_path):
    x = tone(440, 0.5, amp=0.5)
    p = A.save_wav(tmp_path / "a.wav", x, SR, metadata={"label": "sealed"})
    y, sr = A.load_wav(p)
    assert sr == SR and len(y) == len(x)
    assert np.max(np.abs(y - x)) < 1e-6       # 24-bit precision
    assert (tmp_path / "a.json").exists()
    with pytest.raises(FileExistsError):
        A.save_wav(p, x, SR)


def test_start_thump_is_ignored():
    x = np.zeros(3 * SR, np.float32) + 1e-4
    x[: int(0.1 * SR)] = tone(100, 0.1)              # thump when Enter is pressed
    cfg = {"min_event_ms": 40, "ignore_first_s": 0.4}
    assert A.detect_events(x, SR, cfg, floor_db=-80) == []
    x[int(1.5 * SR):int(1.8 * SR)] = tone(1500, 0.3)  # the real tightening sound
    ev = A.detect_events(x, SR, cfg, floor_db=-80)
    assert len(ev) == 1 and abs(ev[0].start / SR - 1.5) < 0.03
    w = A.LiveEventWatcher(SR, {"ignore_first_s": 0.4, "auto_stop_silence_s": 0.3}, floor_db=-80)
    w.feed(x[: int(1.0 * SR)])
    assert not w.seen_event
    w.feed(x[int(1.0 * SR):])
    assert w.seen_event and w.done
