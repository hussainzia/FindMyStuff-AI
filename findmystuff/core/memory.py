"""Spatial memory: persistent identities, temporal event processing and belief updating.

The memory layer sits between the tracker (short-lived track IDs) and the
database (long-lived objects). Every frame it:

1. **Re-identifies** confirmed tracks as registered objects. For a track *t*
   and object *o* of the same class::

       score(t, o) = w_app · max(cos(f_t, p_o), 0)
                   + w_loc · (½ + ½ · exp(−‖x_t − x_o‖² / 2σ²))
                   + w_conf · c_t

   Location is a soft prior bounded to [½, 1] because objects do move.
   Association runs in two stages: objects with a learned appearance first;
   then objects registered by name only (no prototype yet) may claim leftover
   tracks of their class, unless the track resembles a known object
   (cosine ≥ ``known_similarity``). Each stage assigns tracks to objects with
   the Hungarian algorithm on ``1 − score`` and rejects pairs below
   ``min_match_score``. A binding is sticky for the track's lifetime but is released if
   its score stays below ``release_score``.

2. **Debounces locations** (temporal event processing). A new position is
   held as *pending* until it has persisted for ``commit_after_s`` seconds and
   ``min_observations`` frames. Its committed value is the per-axis median,
   which rejects outlier detections. Commits emit events:

   * ``first_seen`` — object located for the first time
   * ``moved`` — zone changed, or displacement > ``displacement_cm``
   * ``reappeared`` — seen again after being marked missing
   * ``missing`` — not seen for ``missing_after_s`` seconds *and* ``missing_min_frames`` frames

3. **Updates belief** in the stored location. With evidence
   ``q = detection_conf · match_score`` and evidence weight ``λ``::

       b ← 1 − (1 − b)(1 − λ q)              (consistent re-observation)
       b ← mean(q over pending observations)  (location replaced)
       b ← b · missing_factor                 (negative evidence: missing)

   and when read it decays with time since last seen::

       b(t) = b · 2^(−(t − t_seen) / half_life)
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np

from ..algorithms.hungarian import linear_assignment
from ..algorithms.reid import cosine_similarity, update_prototype
from ..storage.db import Database
from .tracker import Track


@dataclass
class MemoryConfig:
    w_app: float = 0.55
    w_loc: float = 0.30
    w_conf: float = 0.15
    loc_sigma_cm: float = 80.0
    unknown_appearance: float = 0.6   # appearance term when a track has no feature vector
    known_similarity: float = 0.6     # a track this similar to a known object is never given to a name-only object
    min_match_score: float = 0.55
    release_score: float = 0.35
    release_frames: int = 15
    commit_after_s: float = 1.0
    min_observations: int = 3
    displacement_cm: float = 25.0
    missing_after_s: float = 30.0
    missing_min_frames: int = 10      # …and absent from at least this many consecutive frames
    missing_factor: float = 0.5
    evidence_weight: float = 0.3
    half_life_s: float = 6 * 3600.0
    sighting_interval_s: float = 2.0
    state_write_interval_s: float = 0.5
    snapshot_interval_s: float = 60.0
    prototype_beta: float = 0.05
    prototype_min_score: float = 0.7
    auto_register: bool = False
    auto_register_classes: list[str] = field(default_factory=list)


@dataclass
class _Pending:
    zone: str | None
    xys: list = field(default_factory=list)
    qs: list = field(default_factory=list)
    since: float = 0.0
    last: float = 0.0


@dataclass
class ObjectRuntime:
    object_id: int
    name: str
    class_name: str
    color: str
    prototype: np.ndarray | None
    n_features: int = 0
    xy: np.ndarray | None = None
    zone: str | None = None
    belief: float = 0.0
    last_seen: float | None = None
    first_seen: float | None = None
    status: str = "unknown"
    pending: _Pending | None = None
    bound_track: int | None = None
    low_score_frames: int = 0
    last_sighting_ts: float = 0.0
    last_state_write: float = 0.0
    last_snapshot_ts: float = 0.0
    last_det_conf: float = 0.0
    last_match: float = 0.0
    source: str | None = None
    proto_dirty: int = 0
    last_obs_xy: np.ndarray | None = None
    last_obs_zone: str | None = None
    unseen_frames: int = 0


def decayed_confidence(belief: float, last_seen: float | None, now: float, half_life_s: float) -> float:
    if not last_seen or belief <= 0:
        return 0.0
    dt = max(0.0, now - last_seen)
    return float(belief * math.pow(2.0, -dt / max(half_life_s, 1e-6)))


class SpatialMemory:
    def __init__(self, db: Database, config: MemoryConfig | None = None, snapshot_store=None):
        self.db = db
        self.config = config or MemoryConfig()
        self.snapshots = snapshot_store
        self.objects: dict[int, ObjectRuntime] = {}
        self.session_start: float | None = None  # first frame processed by this run
        self._lock = threading.RLock()
        self.reload()

    # ----------------------------------------------------------- lifecycle
    def reload(self) -> None:
        """Re-read the object registry from the database (after API edits)."""
        with self._lock:
            old = self.objects
            fresh: dict[int, ObjectRuntime] = {}
            for o in self.db.list_objects(with_prototype=True):
                rt = old.get(o["id"])
                if rt is None:
                    rt = ObjectRuntime(o["id"], o["name"], o["class_name"], o["color"], o["prototype"],
                                       o["n_features"] or 0)
                    if o["x"] is not None:
                        rt.xy = np.array([o["x"], o["y"]], dtype=float)
                    rt.zone = o["zone"]
                    rt.belief = o["confidence"] or 0.0
                    rt.last_seen = o["last_seen"]
                    rt.first_seen = o["first_seen"]
                    rt.status = o["status"] or "unknown"
                    rt.source = o["source"]
                else:
                    rt.name, rt.class_name, rt.color = o["name"], o["class_name"], o["color"]
                    if o["prototype"] is not None and rt.prototype is None:
                        rt.prototype = o["prototype"]
                    if o["status"] == "unknown" and o["last_seen"] is None:  # memory was reset
                        rt.xy, rt.zone, rt.belief, rt.last_seen, rt.first_seen = None, None, 0.0, None, None
                        rt.status, rt.pending = "unknown", None
                fresh[o["id"]] = rt
            self.objects = fresh

    def unbind_all(self) -> None:
        with self._lock:
            for rt in self.objects.values():
                rt.bound_track = None
                rt.pending = None

    # -------------------------------------------------------- re-identification
    def match_score(self, track: Track, obj: ObjectRuntime, room_xy) -> float:
        """Confidence that ``track`` shows ``obj`` (0 = impossible, 1 = certain).

        Location is only a *soft* prior (range 0.5–1): objects legitimately move,
        so a far-away sighting must not veto a strong appearance match.
        """
        if track.class_name != obj.class_name:
            return 0.0
        cfg = self.config
        if obj.prototype is not None and track.feature is not None:
            app = max(cosine_similarity(track.feature, obj.prototype), 0.0)
        else:
            app = cfg.unknown_appearance
        if obj.xy is not None and room_xy is not None:
            d2 = float(np.sum((np.asarray(room_xy) - obj.xy) ** 2))
            loc = 0.5 + 0.5 * math.exp(-d2 / (2 * cfg.loc_sigma_cm ** 2))
        else:
            loc = 0.5
        w = cfg.w_app + cfg.w_loc + cfg.w_conf
        return (cfg.w_app * app + cfg.w_loc * loc + cfg.w_conf * float(track.confidence)) / w

    def class_only_score(self, track: Track, obj: ObjectRuntime) -> float:
        """Score for an object without an appearance prototype: class, location prior, confidence."""
        if track.class_name != obj.class_name:
            return 0.0
        cfg = self.config
        loc = 0.5
        if obj.xy is not None and track.room_xy is not None:
            d2 = float(np.sum((np.asarray(track.room_xy) - obj.xy) ** 2))
            loc = 0.5 + 0.5 * math.exp(-d2 / (2 * cfg.loc_sigma_cm ** 2))
        return (cfg.w_loc * loc + cfg.w_conf * float(track.confidence)) / (cfg.w_loc + cfg.w_conf)

    def _resembles_known(self, track: Track) -> bool:
        if track.feature is None:
            return False
        return any(o.prototype is not None and o.class_name == track.class_name
                   and cosine_similarity(track.feature, o.prototype) >= self.config.known_similarity
                   for o in self.objects.values())

    def _bind(self, track: Track, rt: ObjectRuntime, score: float, by_track: dict) -> None:
        rt.bound_track = track.track_id
        rt.low_score_frames = 0
        by_track[track.track_id] = rt
        track.match_score = score

    def _associate(self, tracks: list[Track], live_ids: set[int]) -> None:
        """Bind visible confirmed ``tracks`` to objects.

        ``live_ids`` are all tracks the tracker still holds. An object whose
        bound track is alive but *not visible this frame* (e.g. the track was
        lost while the object was carried across the room) is available for
        re-binding, so a fresh track can claim it immediately instead of
        waiting for the stale track to expire.
        """
        cfg = self.config
        visible_ids = {t.track_id for t in tracks}
        for rt in self.objects.values():
            if rt.bound_track is not None and rt.bound_track not in live_ids:
                rt.bound_track = None  # the track ended; the object is free to re-bind
        by_track = {rt.bound_track: rt for rt in self.objects.values() if rt.bound_track in visible_ids}

        # Verify sticky bindings of visible tracks.
        for t in tracks:
            rt = by_track.get(t.track_id)
            if rt is None:
                continue
            s = self.match_score(t, rt, t.room_xy)
            t.match_score = s
            if s < cfg.release_score:
                rt.low_score_frames += 1
                if rt.low_score_frames >= cfg.release_frames:
                    rt.bound_track = None
                    del by_track[t.track_id]
            else:
                rt.low_score_frames = 0

        # Stage 1: objects with a learned appearance compete on the full score.
        free_tracks = [t for t in tracks if t.track_id not in by_track]
        free_objs = [rt for rt in self.objects.values() if rt.bound_track not in visible_ids]
        known = [rt for rt in free_objs if rt.prototype is not None]
        if free_tracks and known:
            score = np.array([[self.match_score(t, o, t.room_xy) for o in known] for t in free_tracks])
            matches, _, _ = linear_assignment(1.0 - score, 1.0 - cfg.min_match_score)
            for ti, oi in matches:
                self._bind(free_tracks[ti], known[oi], float(score[ti, oi]), by_track)

        # Stage 2: objects registered by name only (no appearance yet) may claim
        # leftover tracks of their class, but never a track that looks like an
        # object we already know (that track is probably that object, re-found).
        free_tracks = [t for t in tracks if t.track_id not in by_track]
        unknown = [rt for rt in free_objs if rt.prototype is None and rt.bound_track not in visible_ids
                   and rt not in by_track.values()]
        if free_tracks and unknown:
            score = np.zeros((len(free_tracks), len(unknown)))
            for i, t in enumerate(free_tracks):
                if self._resembles_known(t):
                    continue
                for j, o in enumerate(unknown):
                    score[i, j] = self.class_only_score(t, o)
            matches, _, _ = linear_assignment(1.0 - score, 1.0 - cfg.min_match_score)
            for ti, oi in matches:
                self._bind(free_tracks[ti], unknown[oi], float(score[ti, oi]), by_track)

        for t in tracks:
            rt = by_track.get(t.track_id)
            if rt is None:
                continue
            s = self.match_score(t, rt, t.room_xy)
            t.match_score = s
            if s < cfg.release_score:
                rt.low_score_frames += 1
                if rt.low_score_frames >= cfg.release_frames:
                    rt.bound_track = None
                    del by_track[t.track_id]
            else:
                rt.low_score_frames = 0

        free_tracks = [t for t in tracks if t.track_id not in by_track]
        free_objs = [rt for rt in self.objects.values() if rt.bound_track not in visible_ids]
        if free_tracks and free_objs:
            score = np.array([[self.match_score(t, o, t.room_xy) for o in free_objs] for t in free_tracks])
            matches, _, _ = linear_assignment(1.0 - score, 1.0 - cfg.min_match_score)
            for ti, oi in matches:
                t, rt = free_tracks[ti], free_objs[oi]
                rt.bound_track = t.track_id
                rt.low_score_frames = 0
                by_track[t.track_id] = rt
                t.match_score = float(score[ti, oi])

        for t in tracks:
            rt = by_track.get(t.track_id)
            if rt is not None:
                t.object_id, t.object_name = rt.object_id, rt.name
            else:
                t.object_id = t.object_name = None
                if t.match_score is None:
                    t.match_score = 0.0

    # ------------------------------------------------------------ main step
    def process(self, tracks: list[Track], now: float, frame=None) -> list[dict]:
        """Update memory from the confirmed tracks visible this frame.

        ``tracks`` must already carry ``room_xy`` / ``zone``. Returns the list
        of events emitted during this step.
        """
        events: list[dict] = []
        with self._lock:
            if self.session_start is None:
                self.session_start = now
            visible = [t for t in tracks if t.confirmed and t.time_since_update == 0]
            if self.config.auto_register:
                self._auto_register(visible)
            self._associate(visible, {t.track_id for t in tracks})
            seen = set()
            for t in visible:
                if t.object_id is None or t.object_id not in self.objects:
                    continue
                seen.add(t.object_id)
                events.extend(self._observe(self.objects[t.object_id], t, now, frame))
            for oid, rt in self.objects.items():
                rt.unseen_frames = 0 if oid in seen else rt.unseen_frames + 1
            events.extend(self._check_missing(now))
        return events

    def _observe(self, rt: ObjectRuntime, t: Track, now: float, frame) -> list[dict]:
        cfg = self.config
        events = []
        q = float(t.confidence) * float(t.match_score or 0.0)
        xy = np.asarray(t.room_xy, dtype=float)
        rt.last_obs_xy, rt.last_obs_zone = xy, t.zone
        rt.last_det_conf, rt.last_match, rt.source = float(t.confidence), float(t.match_score or 0), t.source

        # Appearance prototype: learn slowly from confident matches only.
        confident = (t.match_score or 0) >= cfg.prototype_min_score and t.confidence >= 0.5
        if t.feature is not None and (confident or rt.prototype is None):
            rt.prototype = update_prototype(rt.prototype, t.feature,
                                            1.0 if rt.prototype is None else cfg.prototype_beta)
            rt.n_features += 1
            rt.proto_dirty += 1
            if rt.proto_dirty >= 25 or rt.n_features == 1:
                self.db.set_prototype(rt.object_id, rt.prototype, rt.n_features)
                rt.proto_dirty = 0

        was_missing = rt.status == "missing"
        same_place = rt.xy is not None and rt.zone == t.zone and \
            float(np.linalg.norm(xy - rt.xy)) <= cfg.displacement_cm

        if same_place:
            rt.pending = None
            rt.belief = 1.0 - (1.0 - rt.belief) * (1.0 - cfg.evidence_weight * q)
            rt.last_seen = now
            if was_missing:
                rt.status = "present"
                events.append(self._event(rt, now, "reappeared", rt.zone, rt.zone, 0.0, rt.belief))
            rt.status = "present"
            # Gentle smoothing of the stored point within the same place.
            rt.xy = 0.9 * rt.xy + 0.1 * xy
        else:
            p = rt.pending
            if p is None or p.zone != t.zone or (p.xys and np.linalg.norm(np.median(p.xys, axis=0) - xy) > cfg.displacement_cm):
                p = rt.pending = _Pending(zone=t.zone, since=now)
            p.xys.append(xy)
            p.qs.append(q)
            p.last = now
            if now - p.since >= cfg.commit_after_s and len(p.xys) >= cfg.min_observations:
                new_xy = np.median(np.asarray(p.xys), axis=0)
                new_belief = float(np.mean(p.qs))
                if rt.xy is None:
                    ev = "reappeared" if was_missing else "first_seen"
                    events.append(self._event(rt, now, ev, None, t.zone, None, new_belief))
                    if rt.first_seen is None:
                        rt.first_seen = now
                else:
                    dist = float(np.linalg.norm(new_xy - rt.xy))
                    events.append(self._event(rt, now, "moved", rt.zone, t.zone, dist, new_belief,
                                              {"from_xy": _r(rt.xy), "to_xy": _r(new_xy),
                                               "was_missing": was_missing}))
                rt.xy, rt.zone, rt.belief = new_xy, t.zone, new_belief
                rt.last_seen, rt.status, rt.pending = now, "present", None
                self._write_state(rt, now, force=True)
                self._sighting(rt, t, now, force=True)
                self._snapshot(rt, t, now, frame, force=True)
                return events

        self._write_state(rt, now)
        self._sighting(rt, t, now)
        self._snapshot(rt, t, now, frame)
        return events

    def _check_missing(self, now: float) -> list[dict]:
        cfg = self.config
        events = []
        for rt in self.objects.values():
            # Measure absence from the later of the last sighting and the start of
            # this run, so restarting the system doesn't flag everything as missing.
            ref = max(rt.last_seen or 0.0, self.session_start or 0.0)
            if rt.status == "present" and rt.last_seen is not None and rt.bound_track is None \
                    and now - ref > cfg.missing_after_s and rt.unseen_frames >= cfg.missing_min_frames:
                rt.status = "missing"
                rt.belief *= cfg.missing_factor
                rt.pending = None
                details = {"unseen_s": round(now - rt.last_seen, 1)}
                if rt.last_obs_xy is not None:  # where it was last glimpsed (may differ from committed spot)
                    details["vanish_xy"] = _r(rt.last_obs_xy)
                    details["vanish_zone"] = rt.last_obs_zone
                events.append(self._event(rt, now, "missing", rt.zone, None, None, rt.belief, details))
                self._write_state(rt, now, force=True)
        return events

    # ---------------------------------------------------------- persistence
    def _event(self, rt, now, type_, from_zone, to_zone, dist, conf, details=None) -> dict:
        ev_id = self.db.add_event(rt.object_id, now, type_, from_zone, to_zone, dist, conf,
                                  rt.source or "camera", details)
        return {"id": ev_id, "object_id": rt.object_id, "object_name": rt.name, "ts": now, "type": type_,
                "from_zone": from_zone, "to_zone": to_zone, "distance_cm": dist, "confidence": conf,
                "source": rt.source, "details": details or {}}

    def _write_state(self, rt: ObjectRuntime, now: float, force: bool = False) -> None:
        if not force and now - rt.last_state_write < self.config.state_write_interval_s:
            return
        rt.last_state_write = now
        self.db.update_state(
            rt.object_id,
            x=None if rt.xy is None else float(rt.xy[0]), y=None if rt.xy is None else float(rt.xy[1]),
            zone=rt.zone, confidence=float(rt.belief), last_seen=rt.last_seen, first_seen=rt.first_seen,
            last_detection_conf=rt.last_det_conf, status=rt.status, source=rt.source,
        )

    def _sighting(self, rt: ObjectRuntime, t: Track, now: float, force: bool = False) -> None:
        if not force and now - rt.last_sighting_ts < self.config.sighting_interval_s:
            return
        rt.last_sighting_ts = now
        self.db.add_sighting(rt.object_id, now, t.room_xy[0], t.room_xy[1], t.zone, t.confidence,
                             t.match_score or 0.0, t.box, t.source)

    def _snapshot(self, rt: ObjectRuntime, t: Track, now: float, frame, force: bool = False) -> None:
        if self.snapshots is None or frame is None:
            return
        if not force and now - rt.last_snapshot_ts < self.config.snapshot_interval_s:
            return
        rt.last_snapshot_ts = now
        path = self.snapshots.save(rt.object_id, rt.name, frame, t.box, now, t.source)
        if path:
            self.db.update_state(rt.object_id, snapshot_path=path)

    def _auto_register(self, tracks: list[Track]) -> None:
        cfg = self.config
        bound = {rt.bound_track for rt in self.objects.values()}
        for t in tracks:
            if t.track_id in bound or (cfg.auto_register_classes and t.class_name not in cfg.auto_register_classes):
                continue
            if any(o.class_name == t.class_name and o.bound_track is None for o in self.objects.values()):
                continue  # an existing unbound object may still claim it
            n = sum(1 for o in self.objects.values() if o.class_name == t.class_name) + 1
            name = f"{t.class_name} {n}"
            while self.db.find_object_by_name(name):
                n += 1
                name = f"{t.class_name} {n}"
            self.db.add_object(name, t.class_name, prototype=t.feature, registered_from="auto")
            self.reload()

    # --------------------------------------------------------------- reads
    def current_confidence(self, object_id: int, now: float) -> float:
        rt = self.objects.get(object_id)
        if rt is None:
            return 0.0
        return decayed_confidence(rt.belief, rt.last_seen, now, self.config.half_life_s)

    def flush(self) -> None:
        with self._lock:
            for rt in self.objects.values():
                if rt.last_seen is not None:
                    self._write_state(rt, rt.last_seen, force=True)
                if rt.proto_dirty and rt.prototype is not None:
                    self.db.set_prototype(rt.object_id, rt.prototype, rt.n_features)
                    rt.proto_dirty = 0


def _r(xy) -> list[float]:
    return [round(float(v), 1) for v in xy]
