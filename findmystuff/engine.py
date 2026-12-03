"""The processing engine: source → detector → features → tracker → spatial → memory.

One :class:`Engine` owns everything for the active mode. Simulation and camera
modes use **separate SQLite databases** (``simulation.db`` / ``camera.db``) so
simulated data can never be confused with real detections; every record is
also tagged with its source.

The loop runs in a background thread, but :meth:`Engine.step` is a plain
function of ``(now, dt)`` so tests and the demo-history generator can drive it
with a virtual clock.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from .algorithms.homography import a4_calibration, apply_homography, detect_a4_corners, reprojection_error
from .algorithms.reid import extract_features
from .config import load_config
from .core.answers import QueryEngine
from .core.memory import MemoryConfig, SpatialMemory
from .core.spatial import SpatialMapper, Zone
from .core.tracker import MultiObjectTracker, TrackerConfig
from .detectors.simulation import SimulatedDetector, SimulatedRoom
from .integrations.base import build_sinks, publish_all
from .storage.db import Database
from .vision.render import annotate, encode_jpeg
from .vision.snapshots import SnapshotStore

log = logging.getLogger("findmystuff")

STAGES = ("capture", "detect", "features", "track", "memory", "render")


def _pick(d: dict, cls) -> dict:
    fields = cls.__dataclass_fields__
    return {k: v for k, v in (d or {}).items() if k in fields}


class Engine:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.data_dir = Path(self.cfg["data_dir"])
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._frame_cond = threading.Condition()
        self.latest_jpeg: bytes = b""
        self.latest_raw: np.ndarray | None = None
        self.frame_id = 0
        self.error: str | None = None
        self.recent_events: deque = deque(maxlen=50)
        self.stats = {s: 0.0 for s in STAGES}
        self.fps = 0.0
        self.n_detections = 0
        self.started_at = time.time()
        self.camera = None
        self.room: SimulatedRoom | None = None
        self.detector = None
        self.mode = None
        self.sinks = build_sinks(self.cfg)
        self._setup(self.cfg["mode"])

    # ------------------------------------------------------------- set-up
    def _setup(self, mode: str) -> None:
        cfg = self.cfg
        self.mode = mode
        self.error = None
        self.db = Database(self.data_dir / f"{mode}.db")
        if not self.db.zones():
            self.db.replace_zones(cfg["room"]["zones"])
        self.zones = [Zone(**z) for z in self.db.zones()]
        self.snapshots = SnapshotStore(self.data_dir / "snapshots" / mode)

        mem_cfg = MemoryConfig(**_pick(cfg.get("memory"), MemoryConfig))
        if mode == "simulation" and "missing_after_s" in cfg.get("simulation", {}):
            mem_cfg.missing_after_s = float(cfg["simulation"]["missing_after_s"])
        self.memory = SpatialMemory(self.db, mem_cfg, self.snapshots)
        self.tracker = MultiObjectTracker(TrackerConfig(**_pick(cfg.get("tracker"), TrackerConfig)))
        self.queries = QueryEngine(self.db, self.memory)

        if mode == "simulation":
            self.image_size = (1280, 720)
            self.room = SimulatedRoom(cfg["room"]["size_cm"], self.zones, cfg["simulation"]["objects"],
                                      cfg["simulation"], self.image_size)
            self.detector = SimulatedDetector(self.room)
            self.target_fps = float(cfg["simulation"].get("fps", 10))
        else:
            self.room = None
            self.target_fps = float(cfg["camera"].get("fps", 15))
            self.image_size = (int(cfg["camera"]["width"]), int(cfg["camera"]["height"]))
            try:
                from .detectors.yolo import build_detector
                from .vision.camera import CameraSource

                self.detector = build_detector(cfg)
                self.camera = CameraSource(cfg["camera"]["source"], *self.image_size)
                w, h = self.camera.size
                if w and h:
                    self.image_size = (w, h)
            except Exception as exc:  # keep the API up and report the problem
                self.error = f"camera mode unavailable: {exc}"
                log.error(self.error)
                self.detector = None

        sp = cfg.get("spatial", {})
        self.mapper = SpatialMapper(cfg["room"]["size_cm"], self.zones, self.image_size,
                                    anchor=sp.get("anchor", "center"), zone_snap_cm=sp.get("zone_snap_cm", 15))
        calib = self.db.get_setting("calibration")
        if calib and calib.get("H"):
            self.mapper.set_homography(calib["H"])
        elif mode == "simulation":
            self._auto_calibrate_sim()
        if mode == "simulation":
            world = self.db.get_setting("sim_world")
            if world:
                self.room.import_world(world)
            self._enroll_sim_objects()

    def _auto_calibrate_sim(self) -> None:
        frame = self.room.render()
        result = self.calibrate_auto(frame=frame, origin_cm=self.room.a4_origin.tolist(), portrait=True)
        if not result.get("ok"):
            log.warning("A4 auto-calibration failed in simulation (%s); using linear mapping", result.get("error"))

    def _enroll_sim_objects(self) -> None:
        """Register the simulated objects (with an appearance prototype from the first frame)."""
        known = {o["name"].lower() for o in self.db.list_objects()}
        frame = self.room.render()
        for o in self.room.objects.values():
            if o.name.lower() in known:
                continue
            pts = apply_homography(self.room.H_room_to_img, o.corners())
            box = [*pts.min(axis=0), *pts.max(axis=0)]
            feat = None if o.hidden else extract_features(frame, box)
            self.db.add_object(o.name, o.class_name, o.color, prototype=feat, registered_from="simulation")
        self.memory.reload()

    # ------------------------------------------------------------- control
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="engine")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self._thread = None
        self.memory.flush()
        self.save_world()

    def save_world(self) -> None:
        if self.room is not None:
            self.db.set_setting("sim_world", self.room.export_world())

    def close(self) -> None:
        self.stop()
        if self.camera:
            self.camera.close()
            self.camera = None
        for s in self.sinks:
            s.close()
        self.db.close()

    def set_mode(self, mode: str) -> dict:
        if mode not in ("simulation", "camera"):
            raise ValueError("mode must be simulation or camera")
        with self._lock:
            running = self._thread is not None
            self.stop()
            if self.camera:
                self.camera.close()
                self.camera = None
            self.db.close()
            self._setup(mode)
            self.tracker.reset()
            self.recent_events.clear()
            if running:
                self.start()
        return self.status()

    def _run(self) -> None:
        last = time.time()
        fps_ema = None
        while not self._stop.is_set():
            t0 = time.time()
            dt = max(t0 - last, 1e-3)
            last = t0
            try:
                self.step(now=t0, dt=dt)
            except Exception as exc:  # never kill the loop on one bad frame
                log.exception("engine step failed")
                self.error = f"processing error: {exc}"
                time.sleep(0.5)
            if self.frame_id > 1:  # the first interval includes start-up time
                inst = 1.0 / dt
                fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst
                self.fps = fps_ema
            spent = time.time() - t0
            self._stop.wait(max(0.0, 1.0 / self.target_fps - spent))

    # ---------------------------------------------------------------- step
    def step(self, now: float | None = None, dt: float | None = None, render: bool = True) -> list[dict]:
        now = time.time() if now is None else now
        dt = 1.0 / self.target_fps if dt is None else dt
        with self._lock:
            if self.detector is None:
                return []
            lat = {}
            t = time.perf_counter()
            if self.room is not None:
                self.room.step(dt)
                frame = self.room.render()
                source = "simulation"
            else:
                frame = self.camera.read() if self.camera else None
                source = "camera"
                if frame is None:
                    self.error = "no frame from camera"
                    return []
            lat["capture"] = time.perf_counter() - t

            t = time.perf_counter()
            dets = self.detector.detect(frame)
            lat["detect"] = time.perf_counter() - t

            t = time.perf_counter()
            for d in dets:
                d.feature = extract_features(frame, d.box)
            lat["features"] = time.perf_counter() - t

            t = time.perf_counter()
            tracks = self.tracker.update(dets, dt)
            for tr in tracks:
                tr.room_xy = self.mapper.box_to_room(tr.box)
                tr.zone = self.mapper.zone_of(tr.room_xy)
            lat["track"] = time.perf_counter() - t

            t = time.perf_counter()
            events = self.memory.process(tracks, now, frame)
            for e in events:
                self.recent_events.appendleft(e)
            if events and self.sinks:
                publish_all(self.sinks, events)
            lat["memory"] = time.perf_counter() - t

            t = time.perf_counter()
            jpeg = None
            if render:
                colors = {rt.object_id: rt.color for rt in self.memory.objects.values()}
                annotated = annotate(frame, tracks, colors, source, self.zones, self.mapper.H)
                jpeg = encode_jpeg(annotated)
            lat["render"] = time.perf_counter() - t

            for k, v in lat.items():
                self.stats[k] = 0.9 * self.stats[k] + 0.1 * v * 1000 if self.frame_id else v * 1000
            self.n_detections = len(dets)
            self.latest_raw = frame
            self.frame_id += 1
            if self.error and self.error.startswith(("no frame", "processing")):
                self.error = None
        if jpeg is not None:
            with self._frame_cond:
                self.latest_jpeg = jpeg
                self._frame_cond.notify_all()
        return events

    def wait_frame(self, last_id: int, timeout: float = 2.0) -> tuple[int, bytes]:
        with self._frame_cond:
            self._frame_cond.wait_for(lambda: self.frame_id != last_id, timeout=timeout)
            return self.frame_id, self.latest_jpeg

    # ----------------------------------------------------------- calibration
    def calibrate_manual(self, corners, origin_cm=(0, 0), rotation_deg: float = 0.0, portrait=None) -> dict:
        H = a4_calibration(corners, origin_cm, rotation_deg, portrait)
        return self._store_calibration(H, "a4-manual", corners, origin_cm, rotation_deg, portrait)

    def calibrate_auto(self, frame=None, origin_cm=(0, 0), rotation_deg: float = 0.0, portrait=None) -> dict:
        frame = self.latest_raw if frame is None else frame
        if frame is None:
            return {"ok": False, "error": "no frame available yet"}
        corners = detect_a4_corners(frame)
        if corners is None:
            return {"ok": False, "error": "no A4 sheet found; place a white A4 sheet flat in view or pick corners manually"}
        H = a4_calibration(corners, origin_cm, rotation_deg, portrait)
        return self._store_calibration(H, "a4-auto", corners, origin_cm, rotation_deg, portrait)

    def _store_calibration(self, H, method, corners, origin_cm, rotation_deg, portrait=None) -> dict:
        H = np.asarray(H, dtype=float)
        from .algorithms.homography import a4_world_corners, order_corners

        img = order_corners(corners)
        if portrait is None:
            portrait = np.linalg.norm(img[3] - img[0]) + np.linalg.norm(img[2] - img[1]) >= \
                np.linalg.norm(img[1] - img[0]) + np.linalg.norm(img[2] - img[3])
        rep = reprojection_error(H, img, a4_world_corners(origin_cm, rotation_deg, portrait))
        info = {"H": H.tolist(), "method": method, "corners_px": np.asarray(img).round(1).tolist(),
                "origin_cm": list(map(float, origin_cm)), "rotation_deg": float(rotation_deg), "portrait": bool(portrait),
                "reprojection_error_cm": round(rep, 4), "created_at": time.time()}
        if self.room is not None:
            info["ground_truth_error_cm"] = round(self._sim_calibration_error(H), 3)
        self.db.set_setting("calibration", info)
        self.mapper.set_homography(H)
        return {"ok": True, **info}

    def _sim_calibration_error(self, H) -> float:
        """Mean room-coordinate error of ``H`` vs the simulator's exact camera, over a floor grid."""
        xs, ys = np.meshgrid(np.linspace(20, self.room.room_w - 20, 12), np.linspace(20, self.room.room_h - 20, 10))
        room_pts = np.stack([xs.ravel(), ys.ravel()], axis=1)
        img_pts = apply_homography(self.room.H_room_to_img, room_pts)
        est = apply_homography(H, img_pts)
        return float(np.mean(np.linalg.norm(est - room_pts, axis=1)))

    def clear_calibration(self) -> None:
        self.db.set_setting("calibration", None)
        self.mapper.set_homography(None)

    def calibration(self) -> dict:
        c = self.db.get_setting("calibration")
        return {"mapping": self.mapper.mode, **(c or {})}

    # ------------------------------------------------------------- objects
    def reload_zones(self, zones: list[dict]) -> None:
        with self._lock:
            self.db.replace_zones(zones)
            self.zones[:] = [Zone(**z) for z in self.db.zones()]
            self.mapper.zones = self.zones
            if self.room is not None:
                self.room.zones = self.zones
                self.room._background = None

    def register_track(self, track_id: int, name: str, color: str = "#3b82f6", aliases=None) -> dict:
        with self._lock:
            t = self.tracker.get(track_id)
            if t is None:
                raise KeyError(f"track {track_id} is not active")
            oid = self.db.add_object(name, t.class_name, color, aliases, prototype=t.feature,
                                     registered_from="track")
            self.memory.reload()
            return self.db.get_object(oid)

    def live_tracks(self) -> list[dict]:
        with self._lock:
            return [t.snapshot().__dict__ for t in self.tracker.tracks if t.time_since_update == 0]

    def reset_memory(self) -> None:
        with self._lock:
            self.db.reset_memory()
            self.snapshots.clear()
            self.memory.reload()
            self.memory.unbind_all()
            self.tracker.reset()
            self.recent_events.clear()

    # --------------------------------------------------------------- status
    def status(self) -> dict:
        return {
            "mode": self.mode,
            "data_source": "simulation" if self.mode == "simulation" else "camera",
            "running": bool(self._thread and self._thread.is_alive()),
            "error": self.error,
            "fps": round(self.fps, 2),
            "target_fps": self.target_fps,
            "latency_ms": {k: round(v, 2) for k, v in self.stats.items()},
            "total_latency_ms": round(sum(self.stats.values()), 2),
            "frame_id": self.frame_id,
            "detections": self.n_detections,
            "active_tracks": sum(1 for t in self.tracker.tracks if t.time_since_update == 0),
            "confirmed_tracks": sum(1 for t in self.tracker.tracks if t.confirmed and t.time_since_update == 0),
            "detector": self.detector.info() if self.detector else None,
            "calibration": {"mapping": self.mapper.mode,
                            **{k: v for k, v in (self.db.get_setting("calibration") or {}).items() if k != "H"}},
            "image_size": list(self.image_size),
            "room": {"name": self.cfg["room"].get("name"), "size_cm": self.cfg["room"]["size_cm"]},
            "db": self.db.counts(),
            "uptime_s": round(time.time() - self.started_at, 1),
        }
