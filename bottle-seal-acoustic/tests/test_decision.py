import numpy as np

from ml.model import UNKNOWN, decide

CLASSES = ["loose", "sealed", "unsealed"]
D = {"min_confidence": 0.6, "min_margin": 0.15, "sealed_min_confidence": 0.75,
     "require_validation_for_sealed": True, "min_sealed_precision": 0.9, "min_sealed_test_examples": 10}
GOOD_VAL = {"sealed_test_examples": 20, "sealed_precision": 0.95}


def test_confident_loose():
    d = decide(np.array([0.8, 0.1, 0.1]), CLASSES, D)
    assert d.label == "loose" and abs(d.confidence - 0.8) < 1e-9


def test_low_confidence_is_unknown_not_sealed():
    d = decide(np.array([0.3, 0.4, 0.3]), CLASSES, D, validation=GOOD_VAL)
    assert d.label == UNKNOWN and d.top_class == "sealed"


def test_close_call_is_unknown():
    d = decide(np.array([0.0, 0.55, 0.45]), CLASSES, {**D, "min_confidence": 0.5})
    assert d.label == UNKNOWN and "close" in d.reason


def test_sealed_needs_validation():
    p = np.array([0.05, 0.9, 0.05])
    assert decide(p, CLASSES, D, validation=None).label == UNKNOWN
    assert decide(p, CLASSES, D, validation={"sealed_test_examples": 3, "sealed_precision": 1.0}).label == UNKNOWN
    assert decide(p, CLASSES, D, validation={"sealed_test_examples": 30, "sealed_precision": 0.7}).label == UNKNOWN
    assert decide(p, CLASSES, D, validation=GOOD_VAL).label == "sealed"


def test_sealed_needs_higher_confidence():
    d = decide(np.array([0.2, 0.7, 0.1]), CLASSES, D, validation=GOOD_VAL)
    assert d.label == UNKNOWN


def test_out_of_distribution_is_unknown():
    d = decide(np.array([0.0, 1.0, 0.0]), CLASSES, D, ood_distance=50.0, ood_threshold=10.0, validation=GOOD_VAL)
    assert d.label == UNKNOWN and "unlike" in d.reason
