import numpy as np

from audio.feature_extraction import dominant_frequency, extract_features, feature_names, zero_crossing_rate
from tests.conftest import SR, tone


def test_dominant_frequency_of_tone():
    assert abs(dominant_frequency(tone(1000, 0.5), SR) - 1000) < 3
    assert abs(dominant_frequency(tone(3150, 0.5), SR) - 3150) < 3


def test_zero_crossing_rate_scales_with_frequency():
    assert zero_crossing_rate(tone(2000, 0.5)) > 3 * zero_crossing_rate(tone(500, 0.5))


def test_features_complete_and_finite(cfg):
    f = extract_features(tone(1000, 0.4), SR, cfg)
    for k in ("rms", "peak", "zcr", "dominant_freq_hz", "spectral_centroid_mean", "spectral_bandwidth_mean",
              "spectral_rolloff_mean", "spectral_flux_mean", "mfcc00_mean", "mfcc12_std", "crest_factor"):
        assert k in f
    assert all(np.isfinite(v) for v in f.values())
    assert abs(f["rms"] - 0.3 / np.sqrt(2)) < 0.01
    assert abs(f["dominant_freq_hz"] - 1000) < 3


def test_centroid_tracks_timbre(cfg):
    lo = extract_features(tone(500, 0.4), SR, cfg)
    hi = extract_features(tone(4000, 0.4), SR, cfg)
    assert hi["spectral_centroid_mean"] > lo["spectral_centroid_mean"]


def test_feature_order_is_stable(cfg):
    names = feature_names(cfg, SR)
    assert names == list(extract_features(tone(800, 1.0), SR, cfg).keys())
    assert len(names) == len(set(names))


def test_very_short_input_is_padded(cfg):
    f = extract_features(tone(800, 0.01), SR, cfg)
    assert all(np.isfinite(v) for v in f.values())
