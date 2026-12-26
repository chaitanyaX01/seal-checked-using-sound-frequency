"""Dataset, training, evaluation and prediction end to end, in a temp folder.

The clips are generated unit-test fixtures (see conftest.py). They prove the
pipeline runs; they say nothing about real bottle-cap accuracy.
"""
import numpy as np
import pandas as pd
import pytest

from ml import dataset as DS
from ml.model import UNKNOWN
from tests.conftest import SR, make_clip

LABELS = ["sealed", "loose", "unsealed"]


@pytest.fixture
def cfg(cfg):
    cfg["measurement"]["mode"] = "event"  # these tests cover the tightening-event method
    return cfg


def populate(cfg, sessions=4, per=4, seed=0):
    rng = np.random.default_rng(seed)
    for s in range(sessions):
        for k, lab in enumerate(LABELS):
            for i in range(per):
                DS.add_recording(cfg, make_clip(rng, k), SR, lab, f"S{s}", f"B{k}{i}", verification="test fixture")


def test_add_recording_unique_and_metadata(cfg):
    rng = np.random.default_rng(0)
    r1 = DS.add_recording(cfg, make_clip(rng, 0), SR, "sealed", "S1", "B1", verification="hand check")
    r2 = DS.add_recording(cfg, make_clip(rng, 0), SR, "sealed", "S1", "B1", verification="hand check")
    assert r1["file"] != r2["file"]
    assert r1["file"].startswith("data/raw/sealed/sealed_S1_B1_")
    md = DS.load_metadata(cfg)
    assert len(md) == 2 and not md["missing"].any()
    assert md.loc[0, "event_detected"] == "1" and md.loc[0, "verification"] == "hand check"
    with pytest.raises(ValueError):
        DS.add_recording(cfg, make_clip(rng, 0), SR, "maybe", "S1", "B1")


def test_exclude_keeps_file(cfg):
    rng = np.random.default_rng(0)
    r = DS.add_recording(cfg, make_clip(rng, 0), SR, "loose", "S1", "B1")
    DS.set_excluded(cfg, r["file"], True, "bumped table")
    assert len(DS.load_metadata(cfg)) == 0
    all_rows = DS.load_metadata(cfg, include_excluded=True)
    assert all_rows.loc[0, "exclude_reason"] == "bumped table"
    from pathlib import Path
    assert (Path(cfg["_root"]) / r["file"]).exists()


def test_group_split_keeps_sessions_apart(cfg):
    populate(cfg, sessions=4, per=2)
    table, skipped = DS.build_feature_table(cfg)
    assert not skipped
    tr, te = DS.group_split(table, "session", 0.25, 1)
    assert set(table.iloc[tr]["session_id"]).isdisjoint(table.iloc[te]["session_id"])
    for lab in LABELS:
        assert (table.iloc[tr]["label"] == lab).any() and (table.iloc[te]["label"] == lab).any()


def test_split_error_with_single_session(cfg):
    populate(cfg, sessions=1, per=3)
    table, _ = DS.build_feature_table(cfg)
    with pytest.raises(DS.SplitError, match="at least 2"):
        DS.group_split(table, "session")


def test_feature_cache_reused(cfg):
    populate(cfg, sessions=2, per=1)
    t1, _ = DS.build_feature_table(cfg)
    calls = []
    t2, _ = DS.build_feature_table(cfg, progress=lambda i, n, f: calls.append(f))
    pd.testing.assert_frame_equal(t1.reset_index(drop=True), t2.reset_index(drop=True), check_dtype=False)


def test_train_evaluate_predict(cfg):
    from ml.predict import Predictor
    from ml.train import train

    populate(cfg, sessions=4, per=4)
    res = train(cfg, log=lambda *_: None)
    v = res["evaluation"]
    assert v["n_test"] > 0 and 0 <= v["accuracy_top1"] <= 1
    assert len(v["confusion_top1"]) == 3

    p = Predictor(cfg)
    assert p.validation is not None and p.validation["model_id"] == p.bundle["model_id"]
    rng = np.random.default_rng(99)
    d = p.predict_audio(make_clip(rng, 1), SR)        # an 'loose'-type fixture
    assert d.label in ("loose", UNKNOWN)
    assert set(d.probabilities) == {"sealed", "loose", "unsealed"}

    silence = rng.normal(0, 0.002, 2 * SR).astype(np.float32)
    d = p.predict_audio(silence, SR)
    assert d.label == UNKNOWN and "no tightening sound" in d.reason

    d = p.predict_audio(make_clip(rng, 1), 8000)
    assert d.label == UNKNOWN and "sample rate" in d.reason


def test_not_enough_data_message(cfg):
    from ml.train import train

    populate(cfg, sessions=1, per=2)
    with pytest.raises(DS.SplitError, match="Not enough recordings"):
        train(cfg, log=lambda *_: None)


def test_unvalidated_model_cannot_say_sealed(cfg):
    from ml.predict import Predictor
    from ml.train import train

    populate(cfg, sessions=4, per=4)
    train(cfg, log=lambda *_: None, run_evaluation=False)
    p = Predictor(cfg)
    assert p.validation is None
    rng = np.random.default_rng(5)
    for _ in range(5):
        assert p.predict_audio(make_clip(rng, 0), SR).label != "sealed"


def test_separability_report(cfg):
    from ml.separability import analyze

    populate(cfg, sessions=3, per=3)
    out = analyze(cfg, log=lambda *_: None)
    assert set(out["pairs"]) == {"sealed vs loose", "sealed vs unsealed", "loose vs unsealed"}
    assert all(v["balanced_accuracy"] is not None for v in out["pairs"].values())
    from pathlib import Path
    assert Path(out["report"]).exists()
