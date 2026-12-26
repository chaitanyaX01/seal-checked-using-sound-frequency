"""Thread-safe bridge from web_server.py to BottleCapDetection YOLOv11 weights."""
from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_DETECTOR_DIR = WORKSPACE_ROOT / "BottleCapDetection"
DEFAULT_PYTHON = DEFAULT_DETECTOR_DIR / ".venv" / "bin" / "python"
DEFAULT_WEIGHTS = DEFAULT_DETECTOR_DIR / "models" / "yolo11s.pt" / "runs" / "detect" / "train" / "weights" / "yolo11s.pt"
WORKER_SCRIPT = Path(__file__).resolve().parent / "yolo_worker_script.py"


class CameraInspectorBridge:
    """Lazy-starts and communicates with the persistent YOLOv11 worker process."""

    def __init__(
        self,
        python_path: Path | None = None,
        weights_path: Path | None = None,
    ) -> None:
        self.python_path = Path(python_path) if python_path else DEFAULT_PYTHON
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    @property
    def available(self) -> bool:
        return self.python_path.exists() and self.weights_path.exists() and WORKER_SCRIPT.exists()

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.available:
            raise FileNotFoundError(
                f"YOLO camera model unavailable (python={self.python_path.exists()}, weights={self.weights_path.exists()})"
            )
        env = os.environ.copy()
        # Strip host PYTHONPATH (e.g. ROS2) so BottleCapDetection/.venv runs isolated
        env.pop("PYTHONPATH", None)
        proc = subprocess.Popen(
            [str(self.python_path), str(WORKER_SCRIPT), str(self.weights_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            err_txt = proc.stderr.read() if proc.stderr else ""
            proc.kill()
            raise RuntimeError(f"YOLO worker failed to start: {err_txt.strip()}")
        info = json.loads(ready_line)
        if not info.get("ready"):
            proc.kill()
            raise RuntimeError(f"Unexpected YOLO worker handshake: {info}")
        self._proc = proc

    def inspect_b64(self, image_b64: str, roi: dict[str, float] | None = None,
                    conf: float = 0.25) -> dict[str, Any]:
        """Run YOLOv11 seal classification on a base64-encoded camera frame."""
        if not image_b64:
            return {"ok": False, "error": "Missing image frame data"}
        with self._lock:
            self._ensure_started()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            payload = json.dumps({"image_b64": image_b64, "roi": roi, "conf": conf})
            try:
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
            except Exception as exc:  # noqa: BLE001
                self.close()
                return {"ok": False, "error": f"Worker communication failed: {exc}"}
            if not line:
                self.close()
                return {"ok": False, "error": "YOLO worker terminated unexpectedly"}
            return json.loads(line)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                proc.kill()
