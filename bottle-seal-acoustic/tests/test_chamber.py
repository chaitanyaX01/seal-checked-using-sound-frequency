"""Chamber method: stimulus bursts, response features, training and the ESP32 EXCITE flow.

Signals here are generated unit-test fixtures (written only to pytest's temp
folders). They exercise the code; they say nothing about real bottles.
"""
import numpy as np
import pytest

from audio import chamber as C
from audio import protocol as P
from ml import dataset as DS
from tests.conftest import SR

LABELS = ["sealed", "loose", "unsealed"]


def fake_take(rng, gain=0.05, freq=5000.0, extra=0.0, ring=0.0, repeats=3, ambient=0.0005):
    """Ambient noise + `repeats` tone bursts with a matching stimulus mask."""
    pre, burst, gap = int(0.5 * SR), int(1.0 * SR), int(0.7 * SR)
    n = pre + repeats * (burst + gap)
    x = rng.normal(0, ambient, n).astype(np.float32)
    mask = np.zeros(n, bool)
    t = np.arange(burst) / SR
    for i in range(repeats):
        s = pre + i * (burst + gap)
        sig = gain * np.sin(2 * np.pi * freq * t) + extra * np.sin(2 * np.pi * 1700 * t)
        x[s:s + burst] += sig.astype(np.float32)
        if ring:
            tt = np.arange(int(0.15 * SR)) / SR
            x[s + burst:s + burst + len(tt)] += (gain * ring * np.exp(-tt * 40) * np.sin(2 * np.pi * freq * tt)).astype(np.float32)
        mask[s:s + burst] = True
    return x, mask


def test_segments_and_quality():
    x, m = fake_take(np.random.default_rng(0))
    segs = C.excite_segments(m)
    assert len(segs) == 3 and segs[0][0] == int(0.5 * SR)
    q = C.take_quality(x, SR, m)
    assert q["bursts"] == 3 and q["snr_db"] > 30


def test_features_and_peak(cfg):
    x, m = fake_take(np.random.default_rng(1))
    f, info = C.chamber_features(x, SR, m, cfg)
    assert f is not None
    assert abs(f["peak_freq_hz"] - 5000) < 30
    assert all(np.isfinite(v) for v in f.values())
    assert "decay_db_per_s" in f and "band_4500_5000_rel_db" in f


def test_ringdown_feature_responds(cfg):
    a, m = fake_take(np.random.default_rng(2), ring=0.0)
    b, _ = fake_take(np.random.default_rng(2), ring=0.8)
    fa, _ = C.chamber_features(a, SR, m, cfg)
    fb, _ = C.chamber_features(b, SR, m, cfg)
    assert fb["tail_30ms_rel_db"] > fa["tail_30ms_rel_db"] + 6


def test_stimulus_not_heard_is_rejected(cfg):
    x, m = fake_take(np.random.default_rng(3), gain=0.0005)
    f, info = C.chamber_features(x, SR, m, cfg)
    assert f is None and "not heard" in info["problem"]
    f, info = C.chamber_features(x, SR, np.zeros(len(x), bool), cfg)
    assert f is None and "no stimulus" in info["problem"]


def test_stimulus_commands(cfg):
    assert C.stimulus_command(cfg) == "EXCITE TONE 1000"
    cfg["measurement"]["stimulus"] = "sweep"
    assert C.stimulus_command(cfg) == "EXCITE SWEEP 1000 7500 1000"
    cfg["measurement"]["stimulus"] = "steps"
    assert C.stimulus_command(cfg) == "EXCITE STEPS 200 2000,3000,4000,5000,6000"
    with pytest.raises(ValueError):
        P.cmd_excite("tone", 9000)


def populate(cfg, sessions=4, per=4):
    rng = np.random.default_rng(0)
    # fixture classes differ in stimulus level and an extra component
    params = {"sealed": (0.05, 0.0), "loose": (0.035, 0.01), "unsealed": (0.02, 0.03)}
    for s in range(sessions):
        for lab in LABELS:
            g, e = params[lab]
            for i in range(per):
                x, m = fake_take(rng, gain=g * rng.uniform(0.95, 1.05), extra=e)
                DS.add_recording(cfg, x, SR, lab, f"S{s}", f"B{lab[0]}{i}", verification="test fixture",
                                 excite_mask=m, stimulus="EXCITE TONE 1000")


def test_saved_take_keeps_bursts(cfg):
    from pathlib import Path

    rng = np.random.default_rng(4)
    x, m = fake_take(rng)
    row = DS.add_recording(cfg, x, SR, "sealed", "S1", "B1", excite_mask=m, stimulus="EXCITE TONE 1000")
    assert row["bursts"] == 3 and row["snr_db"] > 30
    p = Path(cfg["_root"]) / row["file"]
    y, sr = DS.load_wav(p)
    np.testing.assert_array_equal(DS.load_mask(p, len(y)), m)


def test_train_and_predict_chamber(cfg):
    from ml.predict import Predictor
    from ml.train import train
    from ml.model import UNKNOWN

    populate(cfg)
    res = train(cfg, log=lambda *_: None)
    assert res["evaluation"]["n_test"] > 0
    p = Predictor(cfg)
    assert p.mode == "chamber"
    rng = np.random.default_rng(9)
    x, m = fake_take(rng, gain=0.035, extra=0.01)
    d = p.predict_take(x, SR, m)
    assert d.label in ("loose", UNKNOWN) and set(d.probabilities) == set(LABELS)
    d = p.predict_take(x, SR, np.zeros(len(x), bool))
    assert d.label == UNKNOWN and "no stimulus" in d.reason


def test_reference_normalisation(cfg):
    cfg["measurement"]["use_reference"] = True
    rng = np.random.default_rng(5)
    for _ in range(2):
        x, m = fake_take(rng, gain=0.06)
        DS.add_recording(cfg, x, SR, "reference", "S0", "none", excite_mask=m)
    x, m = fake_take(rng, gain=0.03)
    row = DS.add_recording(cfg, x, SR, "sealed", "S0", "B1", excite_mask=m)
    table, skipped = DS.build_feature_table(cfg)
    assert not skipped
    assert abs(table.loc[0, "stim_level_vs_ref_db"] - 20 * np.log10(0.5)) < 1.0


def test_measure_with_fake_device(cfg):
    from tests.test_serial_link import FakeESP32, _wait
    from audio.serial_receiver import ESP32Link

    class ChamberFake(FakeESP32):
        def _handle(self, line):
            if line.startswith("EXCITE"):
                with self.lock:
                    self.excite_frames_left = 12
                    self._send(P.PKT_ACK, b"cmd=EXCITE kind=1 duration_ms=200")
                return
            super()._handle(line)

        def _emit_audio(self):
            flags = 0
            if getattr(self, "excite_frames_left", 0):
                flags = P.FLAG_EXCITE
                self.excite_frames_left -= 1
            amp = 400000 if flags else 1000
            samples = (amp * np.sin(np.arange(self.frame) * 2 * np.pi * 5000 / 16000)).astype(np.int32)
            self._send(P.PKT_AUDIO, P.build_audio_payload(self.frame_index, 16000, samples, 4, flags))
            self.frame_index += 1

    cfg["measurement"].update({"stimulus_ms": 200, "repeats": 2, "pre_s": 0.2, "gap_s": 0.2})
    link = ESP32Link(cfg, port="/dev/fake", open_fn=lambda p, b: ChamberFake()).start()
    try:
        _wait(lambda: link.status.device.get("rate") == "16000")
        ct = C.measure(link, cfg)
    finally:
        link.close()
    assert len(ct.segments) == 2
    assert ct.excite_mask.sum() == 2 * 12 * 160
    q = C.take_quality(ct.audio, ct.sample_rate, ct.excite_mask)
    assert q["snr_db"] > 40
