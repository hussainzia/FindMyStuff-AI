"""Shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    """One detector output for one frame."""

    box: np.ndarray                  # (x1, y1, x2, y2) pixels
    class_name: str
    confidence: float
    feature: np.ndarray | None = None
    source: str = "camera"           # "camera" | "simulation"
    truth_id: str | None = None      # simulation only: ground-truth object key (never used for matching)

    def __post_init__(self):
        self.box = np.asarray(self.box, dtype=float).reshape(4)


@dataclass
class TrackSnapshot:
    """Public, serialisable view of a live track."""

    track_id: int
    class_name: str
    box: list[float]
    confidence: float
    hits: int
    age: int
    time_since_update: int
    confirmed: bool
    object_id: int | None = None
    object_name: str | None = None
    match_score: float | None = None
    room_xy: list[float] | None = None
    zone: str | None = None
    source: str = "camera"


@dataclass
class Observation:
    """A confirmed track resolved to room coordinates, ready for the memory layer."""

    track_id: int
    class_name: str
    box: np.ndarray
    confidence: float
    feature: np.ndarray | None
    room_xy: np.ndarray
    zone: str | None
    timestamp: float
    source: str = "camera"
    extra: dict = field(default_factory=dict)
