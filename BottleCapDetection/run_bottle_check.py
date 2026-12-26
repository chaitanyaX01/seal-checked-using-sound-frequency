import os
import sys
import cv2
from ultralytics import YOLO

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models/yolo11s.pt/runs/detect/train/weights/yolo11s.pt")
COLOURS = {"GoodCap": (0, 200, 0), "LooseCap": (0, 165, 255), "NoCap": (0, 0, 255)}
LABELS = {"GoodCap": "SEALED", "LooseCap": "LOOSE", "NoCap": "NO CAP"}

source = sys.argv[1] if len(sys.argv) > 1 else "0"
is_camera = source.isdigit()
cap = cv2.VideoCapture(int(source) if is_camera else source)
if not cap.isOpened():
    sys.exit(f"Could not open {source}. For a camera, try another number (0, 1, 2).")

model = YOLO(MODEL)
writer = None
if not is_camera:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_name = "result_" + source.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0] + ".mp4"
    writer = cv2.VideoWriter(out_name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

while True:
    ok, frame = cap.read()
    if not ok:
        break
    verdict = "No bottle seen"
    best_conf = 0.0
    for box in model(frame, conf=0.5, verbose=False)[0].boxes:
        name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        colour = COLOURS.get(name, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 3)
        cv2.putText(frame, f"{LABELS.get(name, name)} {conf:.0%}", (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
        if conf > best_conf:
            best_conf, verdict = conf, LABELS.get(name, name)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(frame, f"RESULT: {verdict}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    if writer:
        writer.write(frame)
    cv2.imshow("Bottle cap check (Q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
if writer:
    writer.release()
    print("Saved", out_name)
cv2.destroyAllWindows()
