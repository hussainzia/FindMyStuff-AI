"""Detector interface. Any backend that returns :class:`Detection` objects plugs in."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..core.types import Detection


class Detector(ABC):
    name: str = "detector"

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detect objects in a BGR frame."""

    def info(self) -> dict:
        return {"name": self.name}

    def close(self) -> None:  # pragma: no cover - optional hook
        pass
