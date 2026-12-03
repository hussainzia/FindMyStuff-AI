"""Simulated room and camera — run the whole system without hardware.

The simulator renders a top-down floor plan (floor, furniture zones, an A4
calibration sheet and the virtual objects), then warps it through a known
perspective homography to imitate a tilted ceiling camera. The resulting frame
goes through the **same** pipeline as a real camera frame: appearance features
are extracted from pixel crops, the tracker and memory never see ground truth.

Detections are produced from ground truth with realistic imperfections:

* Gaussian jitter on box corners (``position_noise_px``)
* random missed detections (``miss_rate``)
* confidence sampled from ``confidence_range``
* optional spurious detections (``false_positive_rate``)
* objects inside ``storage`` zones (e.g. a drawer) are hidden from the camera

Every simulated record is tagged ``source="simulation"`` all the way to the
database and the dashboard.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from ..algorithms.homography import A4_HEIGHT_CM, A4_WIDTH_CM, apply_homography, estimate_homography
from ..core.spatial import Zone, point_in_polygon, polygon_centroid
from ..core.types import Detection
from .base import Detector

TOPDOWN_PX_PER_CM = 2.0


def _hex_to_bgr(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return (b, g, r)


@dataclass
class SimObject:
    name: str
    class_name: str
    color: str
    size_cm: tuple[float, float]
    shape: str
    xy: np.ndarray
    angle_deg: float = 0.0
    hidden: bool = False
    target: np.ndarray | None = None
    speed_cm_s: float = 160.0
    hide_on_arrival: bool = False

    def corners(self) -> np.ndarray:
        w, h = self.size_cm
        local = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
        t = math.radians(self.angle_deg)
        rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        return local @ rot.T + self.xy

    def to_dict(self, zone: str | None) -> dict:
        return {"name": self.name, "class_name": self.class_name, "color": self.color,
                "x": round(float(self.xy[0]), 1), "y": round(float(self.xy[1]), 1), "zone": zone,
                "hidden": self.hidden, "moving": self.target is not None,
                "size_cm": list(self.size_cm), "angle_deg": round(self.angle_deg, 1)}


class SimulatedRoom:
    """Ground-truth world state plus a virtual perspective camera."""

    def __init__(self, room_size_cm, zones: list[Zone], objects_cfg: list[dict], sim_cfg: dict,
                 image_size=(1280, 720)):
        self.room_w, self.room_h = map(float, room_size_cm)
        self.zones = zones
        self.cfg = sim_cfg
        self.image_size = tuple(image_size)
        self.rng = np.random.default_rng(sim_cfg.get("seed", 7))
        self._objects_cfg = objects_cfg
        self._lock = threading.RLock()
        self.a4_origin = np.array([self.room_w * 0.52, self.room_h * 0.42])
        self._build_camera(float(sim_cfg.get("camera_tilt", 0.18)))
        self.reset()

    # ------------------------------------------------------------- geometry
    def _build_camera(self, tilt: float) -> None:
        W, H = self.image_size
        mx, mt, mb = 70.0, 40.0, 30.0
        inset = tilt * (W - 2 * mx) / 2
        room = np.array([[0, 0], [self.room_w, 0], [self.room_w, self.room_h], [0, self.room_h]])
        img = np.array([[mx + inset, mt], [W - mx - inset, mt], [W - mx, H - mb], [mx, H - mb]])
        self.H_room_to_img = estimate_homography(room, img)
        self.H_img_to_room = np.linalg.inv(self.H_room_to_img)
        self.H_img_to_room /= self.H_img_to_room[2, 2]
        S = np.diag([TOPDOWN_PX_PER_CM, TOPDOWN_PX_PER_CM, 1.0])
        self.H_topdown_to_img = self.H_room_to_img @ np.linalg.inv(S)
        self.tilt = tilt

    def ground_truth_homography(self) -> np.ndarray:
        """Exact image→room homography of the virtual camera (for evaluation)."""
        return self.H_img_to_room.copy()

    def a4_corners_room(self) -> np.ndarray:
        o = self.a4_origin
        return np.array([o, o + [A4_WIDTH_CM, 0], o + [A4_WIDTH_CM, A4_HEIGHT_CM], o + [0, A4_HEIGHT_CM]])

    # --------------------------------------------------------------- state
    def reset(self) -> None:
        with self._lock:
            self.objects: dict[str, SimObject] = {}
            for o in self._objects_cfg:
                zone = self._zone(o.get("zone"))
                xy = self._random_point_in(zone) if zone else np.array([self.room_w / 2, self.room_h / 2])
                self.objects[o["name"]] = SimObject(
                    name=o["name"], class_name=o["class_name"], color=o.get("color", "#3b82f6"),
                    size_cm=tuple(o.get("size_cm", [12, 8])), shape=o.get("shape", "rect"), xy=xy,
                    angle_deg=float(self.rng.uniform(-25, 25)),
                    hidden=bool(zone and zone.kind == "storage"))
            self._background = None

    def _zone(self, name: str | None) -> Zone | None:
        if not name:
            return None
        return next((z for z in self.zones if z.name.lower() == name.lower()), None)

    def zone_at(self, xy) -> str | None:
        for z in self.zones:
            if point_in_polygon(xy, z.polygon):
                return z.name
        return None

    def _random_point_in(self, zone: Zone, margin: float = 12.0) -> np.ndarray:
        poly = np.asarray(zone.polygon, dtype=float)
        lo, hi = poly.min(axis=0) + margin, poly.max(axis=0) - margin
        if np.any(hi <= lo):
            return polygon_centroid(zone.polygon)
        for _ in range(100):
            p = self.rng.uniform(lo, hi)
            if point_in_polygon(p, zone.polygon):
                return p
        return polygon_centroid(zone.polygon)

    def move(self, name: str, xy=None, zone: str | None = None, animate: bool = True) -> dict:
        """Move an object to a point (room cm) or a random spot in a zone."""
        with self._lock:
            obj = self._get(name)
            if zone is not None:
                z = self._zone(zone)
                if z is None:
                    raise KeyError(f"unknown zone {zone!r}")
                target = self._random_point_in(z)
            elif xy is not None:
                target = np.clip(np.asarray(xy, dtype=float), [5, 5], [self.room_w - 5, self.room_h - 5])
            else:
                raise ValueError("give xy or zone")
            z_name = self.zone_at(target)
            z_obj = self._zone(z_name)
            going_hidden = bool(z_obj and z_obj.kind == "storage")
            if animate and not obj.hidden:
                obj.target = target
                obj.hide_on_arrival = going_hidden
            else:
                obj.xy, obj.target, obj.hidden = target, None, going_hidden
            obj.angle_deg = float(self.rng.uniform(-30, 30))
            return obj.to_dict(z_name)

    def set_hidden(self, name: str, hidden: bool) -> dict:
        with self._lock:
            obj = self._get(name)
            obj.hidden = bool(hidden)
            obj.target = None
            return obj.to_dict(self.zone_at(obj.xy))

    def shuffle(self, n: int = 2) -> list[dict]:
        """Move ``n`` random visible objects to random surface zones."""
        with self._lock:
            names = list(self.objects)
            self.rng.shuffle(names)
            surfaces = [z for z in self.zones if z.kind != "storage"]
            out = []
            for name in names[:n]:
                cur = self.zone_at(self.objects[name].xy)
                choices = [z for z in surfaces if z.name != cur] or surfaces
                z = choices[int(self.rng.integers(len(choices)))]
                self.objects[name].hidden = False
                out.append(self.move(name, zone=z.name))
            return out

    def step(self, dt: float) -> None:
        """Advance animations by ``dt`` seconds."""
        with self._lock:
            for obj in self.objects.values():
                if obj.target is None:
                    continue
                delta = obj.target - obj.xy
                dist = float(np.linalg.norm(delta))
                stride = obj.speed_cm_s * dt
                if dist <= stride:
                    obj.xy = obj.target
                    obj.target = None
                    if obj.hide_on_arrival:
                        obj.hidden = True
                else:
                    obj.xy = obj.xy + delta / dist * stride

    def _get(self, name: str) -> SimObject:
        for k, o in self.objects.items():
            if k.lower() == name.lower():
                return o
        raise KeyError(f"unknown simulated object {name!r}")

    def export_world(self) -> dict:
        """Serialisable ground-truth world state (persisted between runs)."""
        with self._lock:
            return {o.name: {"xy": [float(v) for v in (o.target if o.target is not None else o.xy)],
                             "angle_deg": o.angle_deg,
                             "hidden": bool(o.hide_on_arrival if o.target is not None else o.hidden)}
                    for o in self.objects.values()}

    def import_world(self, world: dict) -> None:
        with self._lock:
            for name, st in (world or {}).items():
                o = self.objects.get(name)
                if o is None:
                    continue
                o.xy = np.asarray(st["xy"], dtype=float)
                o.angle_deg = float(st.get("angle_deg", 0.0))
                o.hidden = bool(st.get("hidden", False))
                o.target = None

    def state(self) -> list[dict]:
        with self._lock:
            return [o.to_dict(self.zone_at(o.xy)) for o in self.objects.values()]

    # ------------------------------------------------------------ rendering
    def _render_background(self) -> np.ndarray:
        s = TOPDOWN_PX_PER_CM
        w, h = int(self.room_w * s), int(self.room_h * s)
        img = np.full((h, w, 3), (58, 52, 46), np.uint8)  # floor
        # Floor boards.
        for y in range(0, h, int(40 * s)):
            cv2.line(img, (0, y), (w, y), (66, 60, 53), 1)
        for z in self.zones:
            poly = (np.asarray(z.polygon) * s).astype(np.int32)
            base = np.array(_hex_to_bgr(z.color), float)
            fill = tuple(int(v) for v in base * 0.45 + 40)
            cv2.fillPoly(img, [poly], fill)
            cv2.polylines(img, [poly], True, tuple(int(v) for v in base * 0.8 + 30), 2)
            if z.kind == "storage":
                c = polygon_centroid(z.polygon) * s
                cv2.rectangle(img, (int(c[0] - 10), int(c[1] - 3)), (int(c[0] + 10), int(c[1] + 3)), (200, 200, 200), -1)
        # A4 calibration sheet.
        a4 = (self.a4_corners_room() * s).astype(np.int32)
        cv2.fillPoly(img, [a4], (245, 245, 245))
        return img

    def _draw_object(self, img: np.ndarray, obj: SimObject) -> None:
        s = TOPDOWN_PX_PER_CM
        color = _hex_to_bgr(obj.color)
        pts = (obj.corners() * s).astype(np.int32)
        c = (obj.xy * s).astype(int)
        w, h = obj.size_cm[0] * s, obj.size_cm[1] * s
        light = tuple(min(255, int(v * 0.5 + 128)) for v in color)
        if obj.shape == "ring":
            cv2.ellipse(img, tuple(c), (int(w / 2), int(h / 2)), obj.angle_deg, 0, 360, color, max(3, int(w / 6)))
            cv2.circle(img, tuple(c), int(w / 7), light, -1)
        elif obj.shape == "glasses":
            r = int(min(w / 4, h / 2))
            t = math.radians(obj.angle_deg)
            off = np.array([math.cos(t), math.sin(t)]) * w / 4
            for sign in (-1, 1):
                cv2.circle(img, tuple((c + sign * off).astype(int)), r, color, 3)
            cv2.line(img, tuple((c - off * 0.4).astype(int)), tuple((c + off * 0.4).astype(int)), color, 2)
        elif obj.shape == "keys":
            cv2.fillPoly(img, [pts], color)
            cv2.circle(img, tuple(pts[0]), int(min(w, h) / 3), light, 2)
            cv2.line(img, tuple(pts[0]), tuple(pts[2]), light, 2)
        elif obj.shape == "phone":
            cv2.fillPoly(img, [pts], color)
            inner = ((obj.corners() - obj.xy) * 0.78 + obj.xy) * s
            cv2.fillPoly(img, [inner.astype(np.int32)], (120, 90, 40))
        else:
            cv2.fillPoly(img, [pts], color)
            cv2.polylines(img, [pts], True, light, 2)

    def render(self) -> np.ndarray:
        with self._lock:
            if self._background is None:
                self._background = self._render_background()
            top = self._background.copy()
            for obj in self.objects.values():
                if not obj.hidden:
                    self._draw_object(top, obj)
        W, H = self.image_size
        frame = cv2.warpPerspective(top, self.H_topdown_to_img, (W, H), flags=cv2.INTER_LINEAR,
                                    borderValue=(28, 24, 22))
        # Sensor noise from a small pool of pre-generated patterns (fast, saturating add/subtract).
        if not hasattr(self, "_noise_pool") or self._noise_pool[0][0].shape != frame.shape:
            self._noise_pool = []
            for _ in range(4):
                n = self.rng.normal(0, 3.0, frame.shape)
                self._noise_pool.append((np.clip(n, 0, 255).astype(np.uint8), np.clip(-n, 0, 255).astype(np.uint8)))
        pos, neg = self._noise_pool[int(self.rng.integers(len(self._noise_pool)))]
        return cv2.subtract(cv2.add(frame, pos), neg)

    # ---------------------------------------------------------- detections
    def detections(self) -> list[Detection]:
        cfg = self.cfg
        lo, hi = cfg.get("confidence_range", [0.55, 0.95])
        noise = float(cfg.get("position_noise_px", 2.0))
        miss = float(cfg.get("miss_rate", 0.08))
        W, H = self.image_size
        dets = []
        with self._lock:
            for obj in self.objects.values():
                if obj.hidden or self.rng.random() < miss:
                    continue
                img_pts = apply_homography(self.H_room_to_img, obj.corners())
                box = np.array([*img_pts.min(axis=0), *img_pts.max(axis=0)])
                pad = 0.12 * np.array([-(box[2] - box[0]), -(box[3] - box[1]), box[2] - box[0], box[3] - box[1]])
                box = box + pad + self.rng.normal(0, noise, 4)
                box = np.clip(box, [0, 0, 0, 0], [W - 1, H - 1, W - 1, H - 1])
                conf = float(self.rng.uniform(lo, hi))
                if obj.target is not None:
                    conf *= 0.85  # motion blur
                dets.append(Detection(box=box, class_name=obj.class_name, confidence=conf, source="simulation",
                                      truth_id=obj.name))
            fp_rate = float(cfg.get("false_positive_rate", 0.0))
            if fp_rate > 0 and self.rng.random() < fp_rate:
                cx, cy = self.rng.uniform([100, 100], [W - 100, H - 100])
                sz = self.rng.uniform(15, 40)
                cls = self.rng.choice([o.class_name for o in self.objects.values()])
                dets.append(Detection(box=[cx - sz, cy - sz, cx + sz, cy + sz], class_name=str(cls),
                                      confidence=float(self.rng.uniform(lo, (lo + hi) / 2)), source="simulation"))
        return dets


class SimulatedDetector(Detector):
    """Detector adapter: returns the simulator's noisy ground-truth detections."""

    name = "simulation"

    def __init__(self, room: SimulatedRoom):
        self.room = room
        self.last_inference_ms = 0.0

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        return self.room.detections()

    def info(self) -> dict:
        c = self.room.cfg
        return {"name": self.name, "miss_rate": c.get("miss_rate"), "position_noise_px": c.get("position_noise_px"),
                "confidence_range": c.get("confidence_range"), "camera_tilt": self.room.tilt}
