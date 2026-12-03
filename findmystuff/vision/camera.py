"""Threaded frame grabber for webcams, video files and network streams.

A background thread keeps only the newest frame, so slow inference never
builds up latency from a queue of stale frames.
"""

from __future__ import annotations

import threading
import time

import numpy as np


class CameraSource:
    def __init__(self, source=0, width: int | None = None, height: int | None = None):
        import cv2

        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open camera source {source!r}")
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._is_file = isinstance(self.source, str) and not self.source.startswith(("rtsp://", "http://", "https://"))
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="camera")
        self._thread.start()

    def _run(self) -> None:
        import cv2

        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                if self._is_file:  # loop video files for demos
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.05)
                continue
            with self._lock:
                self._frame, self._ts = frame, time.time()
            if self._is_file:
                time.sleep(1.0 / fps)

    def read(self, timeout: float = 2.0) -> np.ndarray | None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._frame is not None:
                    return self._frame.copy()
            time.sleep(0.01)
        return None

    @property
    def size(self) -> tuple[int, int]:
        import cv2

        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.cap.release()
