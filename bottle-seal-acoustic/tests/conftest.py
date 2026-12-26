"""Shared fixtures.

IMPORTANT: the signals made here (tones, clicks, noise) are unit-test
fixtures that exercise the code paths. They are written only to pytest's
temporary folders, never to data/, and are never used as training data for
the real model.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from config_loader import load_config

SR = 16000


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["_root"] = str(tmp_path)  # every path (data/, results/, ml/model) now points into tmp
    return c


def tone(freq, seconds, sr=SR, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def make_clip(rng, kind, sr=SR, total=2.0, noise=0.002):
    """Quiet noise with one burst in the middle; `kind` changes the burst's timbre."""
    x = rng.normal(0, noise, int(total * sr)).astype(np.float32)
    start, dur = int(0.8 * sr), int(0.35 * sr)
    t = np.arange(dur) / sr
    env = np.exp(-t * 6)
    if kind == 0:
        burst = np.sin(2 * np.pi * (900 + rng.normal(0, 30)) * t)
    elif kind == 1:
        burst = np.sin(2 * np.pi * (2500 + rng.normal(0, 60)) * t)
    else:
        burst = rng.normal(0, 1, dur)  # broadband
    x[start:start + dur] += (0.25 * env * burst).astype(np.float32)
    return x
