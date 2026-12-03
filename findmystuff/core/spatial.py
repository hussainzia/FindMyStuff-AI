"""Room zones and image → room coordinate mapping.

Room coordinates are centimetres on a floor plan: ``x`` to the right, ``y``
"down" the plan (same handedness as image coordinates), origin at the room's
top-left corner. Zones are named polygons in room coordinates.

Two mapping modes:

* **homography** — a calibrated 3×3 ``H`` maps image pixels to room cm
  (see :func:`findmystuff.algorithms.homography.a4_calibration`).
* **linear** — uncalibrated fallback for a roughly overhead camera: the image
  is stretched linearly onto the room rectangle. Good enough for zone-level
  answers, not for centimetre accuracy.

The point of a detection used for localisation (``anchor``) is either the box
centre (flat objects seen from above) or the bottom-centre (objects standing
on the calibrated plane, seen at an angle).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..algorithms.homography import apply_homography


@dataclass
class Zone:
    name: str
    polygon: list[list[float]]           # [[x, y], ...] in room cm
    color: str = "#6b7280"
    kind: str = "surface"                # surface | storage | floor
    aliases: list[str] = field(default_factory=list)

    def contains(self, point) -> bool:
        return point_in_polygon(point, self.polygon)

    def centroid(self) -> np.ndarray:
        return polygon_centroid(self.polygon)

    def to_dict(self) -> dict:
        return {"name": self.name, "polygon": self.polygon, "color": self.color,
                "kind": self.kind, "aliases": self.aliases}


def point_in_polygon(point, polygon) -> bool:
    """Even–odd ray casting test. Points on the boundary count as inside."""
    x, y = float(point[0]), float(point[1])
    poly = np.asarray(polygon, dtype=float)
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        # Boundary check: point on segment (i, j).
        cross = (x - xi) * (yj - yi) - (y - yi) * (xj - xi)
        if abs(cross) < 1e-9 and min(xi, xj) - 1e-9 <= x <= max(xi, xj) + 1e-9 \
                and min(yi, yj) - 1e-9 <= y <= max(yi, yj) + 1e-9:
            return True
        if (yi > y) != (yj > y):
            x_int = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_int:
                inside = not inside
        j = i
    return inside


def polygon_centroid(polygon) -> np.ndarray:
    """Area-weighted centroid (shoelace formula); falls back to vertex mean."""
    p = np.asarray(polygon, dtype=float)
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2
    if abs(area) < 1e-9:
        return p.mean(axis=0)
    cx = ((x + x1) * cross).sum() / (6 * area)
    cy = ((y + y1) * cross).sum() / (6 * area)
    return np.array([cx, cy])


def distance_to_polygon(point, polygon) -> float:
    """Euclidean distance from a point to a polygon (0 if inside)."""
    if point_in_polygon(point, polygon):
        return 0.0
    p = np.asarray(point, dtype=float)
    poly = np.asarray(polygon, dtype=float)
    best = np.inf
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


class SpatialMapper:
    def __init__(self, room_size_cm, zones: list[Zone], image_size=(1280, 720),
                 homography=None, anchor: str = "center", zone_snap_cm: float = 15.0):
        self.room_w, self.room_h = map(float, room_size_cm)
        self.zones = zones
        self.image_size = tuple(image_size)
        self.H = None if homography is None else np.asarray(homography, dtype=float)
        self.anchor = anchor
        self.zone_snap_cm = zone_snap_cm

    @property
    def mode(self) -> str:
        return "homography" if self.H is not None else "linear"

    def set_homography(self, H) -> None:
        self.H = None if H is None else np.asarray(H, dtype=float)

    def anchor_point(self, box) -> np.ndarray:
        x1, y1, x2, y2 = box
        if self.anchor == "bottom_center":
            return np.array([(x1 + x2) / 2, y2])
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2])

    def image_to_room(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        if self.H is not None:
            return apply_homography(self.H, pts)
        w, h = self.image_size
        return pts * np.array([self.room_w / w, self.room_h / h])

    def box_to_room(self, box) -> np.ndarray:
        return self.image_to_room(self.anchor_point(box))[0]

    def zone_of(self, room_xy) -> str | None:
        """Zone containing the point; otherwise the nearest zone within ``zone_snap_cm``.

        When zones overlap, the smallest one wins (a tray on a table beats the table).
        """
        hits = [z for z in self.zones if z.contains(room_xy)]
        if hits:
            return min(hits, key=lambda z: abs(_area(z.polygon))).name
        best, best_d = None, self.zone_snap_cm
        for z in self.zones:
            d = distance_to_polygon(room_xy, z.polygon)
            if d <= best_d:
                best, best_d = z.name, d
        return best

    def get_zone(self, name: str) -> Zone | None:
        return next((z for z in self.zones if z.name.lower() == name.lower()), None)


def _area(polygon) -> float:
    p = np.asarray(polygon, dtype=float)
    return 0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
