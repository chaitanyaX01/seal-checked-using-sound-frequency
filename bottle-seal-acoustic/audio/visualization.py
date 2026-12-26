"""Plots: waveform, FFT spectrum, spectrogram, confusion matrix.

Matplotlib versions are saved as PNG files (recording inspection, reports);
Plotly versions are used by the Streamlit dashboard.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from audio.feature_extraction import dominant_frequency, spectrum


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_recording(x: np.ndarray, sr: int, title: str, out_path: str | Path,
                   event: tuple[float, float] | None = None) -> Path:
    """Waveform + spectrum + spectrogram in one PNG."""
    plt = _mpl()
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    t = np.arange(len(x)) / sr
    axes[0].plot(t, x, lw=0.6, color="#1f4e79")
    axes[0].set(title=title, xlabel="Time (s)", ylabel="Amplitude (FS)")
    if event:
        axes[0].axvspan(event[0], event[1], color="#f0b400", alpha=0.2, label="detected event")
        axes[0].legend(loc="upper right")
    f, m = spectrum(x, sr)
    axes[1].plot(f, 20 * np.log10(m + 1e-12), lw=0.7, color="#1f4e79")
    dom = dominant_frequency(x, sr)
    axes[1].axvline(dom, color="#c0392b", ls="--", lw=1, label=f"dominant {dom:.0f} Hz")
    axes[1].set(xlabel="Frequency (Hz)", ylabel="Magnitude (dB)", xlim=(0, sr / 2))
    axes[1].legend(loc="upper right")
    if len(x) >= 512:
        axes[2].specgram(x, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
    axes[2].set(xlabel="Time (s)", ylabel="Frequency (Hz)")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(cm: np.ndarray, labels: Sequence[str], title: str, out_path: str | Path) -> Path:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(5.5, 4.8), constrained_layout=True)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Predicted", ylabel="True (verified label)", title=title)
    vmax = cm.max() if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > vmax / 2 else "black")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# ------------------------------------------------------------------ plotly
def plotly_waveform(x: np.ndarray, sr: int, title: str = "Waveform", max_points: int = 4000):
    import plotly.graph_objects as go

    step = max(1, len(x) // max_points)
    t = np.arange(0, len(x), step) / sr
    fig = go.Figure(go.Scatter(x=t, y=x[::step], mode="lines", line=dict(width=1, color="#2563eb")))
    fig.update_layout(title=title, height=260, margin=dict(l=40, r=10, t=40, b=35),
                      xaxis_title="Time (s)", yaxis_title="Amplitude", yaxis_range=[-1, 1] if len(x) == 0 else None)
    return fig


def plotly_spectrum(x: np.ndarray, sr: int, title: str = "FFT spectrum"):
    import plotly.graph_objects as go

    f, m = spectrum(x, sr)
    fig = go.Figure(go.Scatter(x=f, y=20 * np.log10(m + 1e-12), mode="lines", line=dict(width=1, color="#7c3aed")))
    if len(x):
        dom = dominant_frequency(x, sr)
        fig.add_vline(x=dom, line_dash="dash", line_color="#dc2626",
                      annotation_text=f"{dom:.0f} Hz", annotation_position="top right")
    fig.update_layout(title=title, height=260, margin=dict(l=40, r=10, t=40, b=35),
                      xaxis_title="Frequency (Hz)", yaxis_title="dB")
    return fig


def plotly_confusion(cm: np.ndarray, labels: Sequence[str], title: str = "Confusion matrix"):
    import plotly.graph_objects as go

    fig = go.Figure(go.Heatmap(z=cm, x=list(labels), y=list(labels), colorscale="Blues", text=cm,
                               texttemplate="%{text}", showscale=False))
    fig.update_layout(title=title, height=360, xaxis_title="Predicted", yaxis_title="True",
                      yaxis_autorange="reversed", margin=dict(l=60, r=10, t=40, b=50))
    return fig
