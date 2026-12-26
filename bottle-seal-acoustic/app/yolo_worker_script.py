"""Persistent stdin/stdout YOLOv11 worker executed inside BottleCapDetection/.venv."""
from __future__ import annotations

import base64
import json
import sys

import cv2
import numpy as np
from ultralytics import YOLO

CLASS_TO_LABEL = {
    "GoodCap": ("sealed", "SEALED"),
    "LooseCap": ("loose", "LOOSELY SEALED"),
    "NoCap": ("unsealed", "UNSEALED"),
}


def _decode_image(b64_text: str):
    if "," in b64_text and b64_text.lstrip().startswith("data:"):
        b64_text = b64_text.split(",", 1)[1]
    raw = base64.b64decode(b64_text)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _run_model(model: YOLO, img, conf: float, offset_x: int = 0, offset_y: int = 0,
               full_w: int = 1, full_h: int = 1) -> list[dict]:
    res = model(img, conf=conf, verbose=False)[0]
    out: list[dict] = []
    for box in res.boxes:
        cls_name = model.names[int(box.cls[0])]
        score = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        label, title = CLASS_TO_LABEL.get(cls_name, ("unknown", cls_name.upper()))
        out.append({
            "cls": cls_name,
            "label": label,
            "title": title,
            "conf": round(score, 4),
            "x1": max(0.0, min(1.0, (x1 + offset_x) / full_w)),
            "y1": max(0.0, min(1.0, (y1 + offset_y) / full_h)),
            "x2": max(0.0, min(1.0, (x2 + offset_x) / full_w)),
            "y2": max(0.0, min(1.0, (y2 + offset_y) / full_h)),
        })
    return out


def inspect_frame(model: YOLO, req: dict) -> dict:
    img_b64 = req.get("image_b64") or ""
    conf = float(req.get("conf", 0.25))
    roi = req.get("roi")

    img = _decode_image(img_b64)
    if img is None:
        return {"ok": False, "error": "Could not decode image frame"}

    h, w = img.shape[:2]
    boxes: list[dict] = []

    # 1) Prioritize padded ROI region around the square reticle so smaller webcam caps retain detail
    if isinstance(roi, dict) and all(k in roi for k in ("x", "y", "w", "h")):
        rx = float(roi["x"])
        ry = float(roi["y"])
        rw = float(roi["w"])
        rh = float(roi["h"])
        pad_x = rw * 0.35
        pad_y = rh * 0.35
        px1 = max(0, int((rx - pad_x) * w))
        py1 = max(0, int((ry - pad_y) * h))
        px2 = min(w, int((rx + rw + pad_x) * w))
        py2 = min(h, int((ry + rh + pad_y) * h))
        if (px2 - px1) >= 48 and (py2 - py1) >= 48:
            crop = img[py1:py2, px1:px2]
            boxes = _run_model(model, crop, conf, px1, py1, w, h)

    # 2) Fallback to full camera frame if ROI crop did not catch a bottle cap
    if not boxes:
        boxes = _run_model(model, img, conf, 0, 0, w, h)

    if not boxes:
        return {
            "ok": True,
            "detected": False,
            "label": "unknown",
            "title": "NO BOTTLE DETECTED",
            "confidence": 0.0,
            "probabilities": {"sealed": 0.0, "loose": 0.0, "unsealed": 0.0},
            "boxes": [],
            "image_size": [w, h],
        }

    # Highest-confidence detection drives primary verdict
    boxes.sort(key=lambda b: b["conf"], reverse=True)
    top = boxes[0]
    top_label = top["label"]
    top_conf = top["conf"]

    raw_scores = {"sealed": 0.01, "loose": 0.01, "unsealed": 0.01}
    for b in boxes:
        if b["label"] in raw_scores:
            raw_scores[b["label"]] = max(raw_scores[b["label"]], b["conf"])
    if top_label in raw_scores:
        rem = max(0.01, 1.0 - top_conf)
        others = [k for k in raw_scores if k != top_label]
        other_sum = sum(raw_scores[k] for k in others) or 1.0
        probs = {top_label: round(top_conf, 4)}
        for k in others:
            probs[k] = round(rem * (raw_scores[k] / other_sum), 4)
    else:
        total = sum(raw_scores.values()) or 1.0
        probs = {k: round(v / total, 4) for k, v in raw_scores.items()}

    return {
        "ok": True,
        "detected": True,
        "label": top_label,
        "title": top["title"],
        "confidence": round(top_conf, 4),
        "probabilities": probs,
        "boxes": boxes,
        "image_size": [w, h],
    }


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: yolo_worker_script.py <weights_path>\n")
        return 2
    model_path = sys.argv[1]
    model = YOLO(model_path)
    sys.stdout.write(json.dumps({"ready": True, "names": model.names}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            out = inspect_frame(model, req)
        except Exception as exc:  # noqa: BLE001
            out = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
