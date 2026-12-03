"""Ultralytics YOLO backends.

* ``YoloDetector`` — closed-set detection with YOLO11n trained on COCO (80
  classes). COCO covers phones, remotes, cups, books, bags, laptops … but
  **not** keys, wallets or glasses. For those, fine-tune on your own photos
  (see ``scripts/train_custom.py``) or use the open-vocabulary backend.
* ``YoloWorldDetector`` — open-vocabulary detection: pass text prompts such as
  ``["keys", "wallet", "glasses"]``. Heavier and less accurate than a
  fine-tuned model; good for getting started.

Ultralytics (and PyTorch) are optional dependencies, imported lazily so that
simulation mode, the API and the tests run without them.
"""

from __future__ import annotations

import time

import numpy as np

from ..core.types import Detection
from .base import Detector


def _require_ultralytics():
    try:
        import ultralytics  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "Camera mode needs Ultralytics YOLO: pip install -r requirements-yolo.txt"
        ) from exc


class YoloDetector(Detector):
    name = "yolo"

    def __init__(self, model: str = "yolo11n.pt", confidence: float = 0.35, iou: float = 0.5,
                 imgsz: int = 640, device: str = "cpu", classes: list[str] | None = None):
        _require_ultralytics()
        from ultralytics import YOLO

        self.model_name = model
        self.model = YOLO(model)
        self.confidence, self.iou, self.imgsz, self.device = confidence, iou, imgsz, device
        names = self.model.names
        self.names = names if isinstance(names, dict) else dict(enumerate(names))
        self.class_ids = None
        if classes:
            wanted = {c.lower() for c in classes}
            self.class_ids = [i for i, n in self.names.items() if n.lower() in wanted]
            unknown = wanted - {n.lower() for n in self.names.values()}
            self.unknown_classes = sorted(unknown)
        else:
            self.unknown_classes = []
        self.last_inference_ms = 0.0

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter()
        results = self.model.predict(frame_bgr, conf=self.confidence, iou=self.iou, imgsz=self.imgsz,
                                     device=self.device, classes=self.class_ids, verbose=False)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000
        dets: list[Detection] = []
        for r in results:
            if r.boxes is None:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            for b, c, k in zip(xyxy, conf, cls):
                dets.append(Detection(box=b, class_name=str(self.names.get(int(k), k)), confidence=float(c),
                                      source="camera"))
        return dets

    def info(self) -> dict:
        return {"name": self.name, "model": self.model_name, "confidence": self.confidence,
                "classes": [self.names[i] for i in self.class_ids] if self.class_ids else "all",
                "unsupported_classes": self.unknown_classes, "device": self.device}


class YoloWorldDetector(YoloDetector):
    name = "yolo-world"

    def __init__(self, model: str = "yolov8s-worldv2.pt", vocabulary: list[str] | None = None, **kw):
        _require_ultralytics()
        from ultralytics import YOLOWorld

        self.model_name = model
        self.model = YOLOWorld(model)
        self.vocabulary = vocabulary or ["keys", "wallet", "glasses", "phone"]
        self.model.set_classes(self.vocabulary)
        self.names = dict(enumerate(self.vocabulary))
        self.class_ids = None
        self.unknown_classes = []
        self.confidence = kw.get("confidence", 0.2)
        self.iou = kw.get("iou", 0.5)
        self.imgsz = kw.get("imgsz", 640)
        self.device = kw.get("device", "cpu")
        self.last_inference_ms = 0.0

    def info(self) -> dict:
        return {"name": self.name, "model": self.model_name, "vocabulary": self.vocabulary,
                "confidence": self.confidence, "device": self.device}


def build_detector(cfg: dict) -> Detector:
    d = cfg["detector"]
    common = dict(confidence=d.get("confidence", 0.35), iou=d.get("iou", 0.5), imgsz=d.get("imgsz", 640),
                  device=d.get("device", "cpu"))
    if d.get("backend") == "yolo-world":
        model = d.get("model") if "world" in str(d.get("model", "")) else "yolov8s-worldv2.pt"
        return YoloWorldDetector(model=model, vocabulary=d.get("vocabulary"), **common)
    return YoloDetector(model=d.get("model", "yolo11n.pt"), classes=d.get("classes"), **common)
