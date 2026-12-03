"""Visual snapshots of an object's last known location.

Each snapshot is the frame region around the object (box + context margin)
with the object outlined and a timestamp burned in, saved as JPEG. Only the
newest ``keep`` snapshots per object are retained. Snapshots stay on the local
disk — nothing is uploaded anywhere.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .render import draw_label


class SnapshotStore:
    def __init__(self, directory: str | Path, keep: int = 5, context: float = 2.5, max_side: int = 640):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep, self.context, self.max_side = keep, context, max_side

    def save(self, object_id: int, name: str, frame: np.ndarray, box, ts: float, source: str) -> str | None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(x2 - x1, y2 - y1, 40) * self.context / 2
        half_w, half_h = half * 1.5, half
        X1, Y1 = int(max(0, cx - half_w)), int(max(0, cy - half_h))
        X2, Y2 = int(min(w, cx + half_w)), int(min(h, cy + half_h))
        if X2 - X1 < 8 or Y2 - Y1 < 8:
            return None
        crop = frame[Y1:Y2, X1:X2].copy()
        cv2.rectangle(crop, (int(x1 - X1), int(y1 - Y1)), (int(x2 - X1), int(y2 - Y1)), (0, 220, 255), 2)
        scale = min(1.0, self.max_side / max(crop.shape[:2]))
        if scale < 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        elif max(crop.shape[:2]) < 320:
            f = 320 / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
        tag = " SIMULATED" if source == "simulation" else ""
        draw_label(crop, f"{name} | {stamp}{tag}", (6, 22), (30, 30, 30), 0.45)
        path = self.dir / f"obj{object_id}_{int(ts * 1000)}.jpg"
        cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        self._prune(object_id)
        return str(path)

    def _prune(self, object_id: int) -> None:
        files = sorted(self.dir.glob(f"obj{object_id}_*.jpg"))
        for f in files[:-self.keep]:
            f.unlink(missing_ok=True)

    def latest(self, object_id: int) -> Path | None:
        files = sorted(self.dir.glob(f"obj{object_id}_*.jpg"))
        return files[-1] if files else None

    def clear(self) -> None:
        for f in self.dir.glob("obj*_*.jpg"):
            f.unlink(missing_ok=True)
