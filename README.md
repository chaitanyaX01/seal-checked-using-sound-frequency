# SealCheck — Dual-Mode Bottle Seal Inspection System

Automated quality-control system for classifying capped plastic bottles into **Sealed**, **Loose / Loosely Sealed**, or **Unsealed** using two complementary inspection methodologies:

1. **Method 1 — Acoustic Chamber Inspection (`bottle-seal-acoustic/`)**
   - Uses an **ESP32-S3** connected to an **INMP441 I2S microphone** and a **piezo buzzer (~5 kHz active)** inside a closed chamber.
   - Emits controlled acoustic bursts, captures ambient, stimulus, and ring-down response frames (16 kHz), extracts spectral/envelope/MFCC features, and classifies seal integrity via a **Starlette / Uvicorn** web & mobile dashboard with live waveform visualization, hardware telemetry, QC logs, and Cloudflare HTTPS tunnel support (`./run_project.sh`).

2. **Method 2 — Optical Camera Inspection (`BottleCapDetection/`)**
   - Real-time computer-vision inspection powered by **OpenCV** and **YOLO (YOLOv8 / YOLOv11)** trained to detect `GoodCap`, `LooseCap`, and `NoCap` from live camera feeds, videos, or screen captures.
   - Integrated directly into the unified web & mobile dashboards (`app/camera_bridge.py` + `app/yolo_worker_script.py`) as well as standalone scripts (`run_bottle_check.py`).

## Repository Structure

```text
.
├── bottle-seal-acoustic/   # ESP32-S3 firmware, acoustic ML pipeline, FastAPI web/mobile dashboard, docs & launcher
└── BottleCapDetection/     # YOLOv8/YOLOv11 weights, OpenCV live camera inference & training notebook
```

## Quick Start (Unified Web & Mobile Dashboard)

```bash
cd bottle-seal-acoustic
./run_project.sh
```
