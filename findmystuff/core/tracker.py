"""Multi-object tracker: Kalman prediction + IoU/appearance cost + Hungarian assignment.

Per frame:

1. **Predict** every track's box with its constant-velocity Kalman filter.
2. **Cost matrix** between predicted tracks (rows) and detections (columns)::

       cost = w_iou · (1 − IoU) + w_app · (1 − cos_sim)/2

   Pairs with different classes, or whose Kalman Mahalanobis distance exceeds
   the χ²(4 dof, 99%) gate *and* whose IoU is zero, are forbidden.
3. **Assign** with the Hungarian algorithm, rejecting pairs above ``max_cost``.
4. **Update** matched tracks; create tentative tracks for unmatched
   detections; age unmatched tracks and delete them after ``max_age`` frames.

Tracks become *confirmed* after ``n_init`` consecutive hits — this suppresses
single-frame false positives before anything is written to memory.

Track IDs are short-lived (they end when an object leaves the view). Long-term,
persistent identities are assigned by :mod:`findmystuff.core.memory`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..algorithms.hungarian import linear_assignment
from ..algorithms.iou import iou_matrix
from ..algorithms.kalman import BoxKalmanFilter
from ..algorithms.reid import cosine_similarity_matrix, update_prototype
from .types import Detection, TrackSnapshot

CHI2_4DOF_99 = 13.277
FORBIDDEN = 1e6


@dataclass
class TrackerConfig:
    max_age: int = 15          # frames a track survives without detections
    n_init: int = 3            # consecutive hits before confirmation
    max_cost: float = 0.75     # gating threshold on the combined cost
    w_iou: float = 0.6
    w_app: float = 0.4
    feature_beta: float = 0.2  # EMA rate of the per-track appearance


class Track:
    def __init__(self, track_id: int, det: Detection, dt: float):
        self.track_id = track_id
        self.class_name = det.class_name
        self.kf = BoxKalmanFilter(det.box, dt=dt)
        self.feature = det.feature
        self.confidence = det.confidence
        self.source = det.source
        self.truth_id = det.truth_id
        self.hits = 1
        self.hit_streak = 1
        self.age = 1
        self.time_since_update = 0
        self.confirmed = False
        self.last_box = det.box.copy()
        # Filled in by the memory layer:
        self.object_id: int | None = None
        self.object_name: str | None = None
        self.match_score: float | None = None
        self.room_xy: np.ndarray | None = None
        self.zone: str | None = None

    def predict(self, dt: float) -> np.ndarray:
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.kf.predict(dt)

    def update(self, det: Detection, beta: float, n_init: int) -> None:
        self.kf.update(det.box)
        self.last_box = det.box.copy()
        self.feature = update_prototype(self.feature, det.feature, beta)
        self.confidence = 0.7 * self.confidence + 0.3 * det.confidence
        self.source = det.source
        self.truth_id = det.truth_id
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0
        if self.hit_streak >= n_init:
            self.confirmed = True

    @property
    def box(self) -> np.ndarray:
        return self.kf.box

    def snapshot(self) -> TrackSnapshot:
        return TrackSnapshot(
            track_id=self.track_id,
            class_name=self.class_name,
            box=[round(float(v), 1) for v in self.box],
            confidence=round(float(self.confidence), 3),
            hits=self.hits,
            age=self.age,
            time_since_update=self.time_since_update,
            confirmed=self.confirmed,
            object_id=self.object_id,
            object_name=self.object_name,
            match_score=None if self.match_score is None else round(float(self.match_score), 3),
            room_xy=None if self.room_xy is None else [round(float(v), 1) for v in self.room_xy],
            zone=self.zone,
            source=self.source,
        )


class MultiObjectTracker:
    def __init__(self, config: TrackerConfig | None = None):
        self.config = config or TrackerConfig()
        self.tracks: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1

    def cost_matrix(self, tracks: list[Track], dets: list[Detection]) -> np.ndarray:
        cfg = self.config
        if not tracks or not dets:
            return np.zeros((len(tracks), len(dets)))
        t_boxes = np.array([t.box for t in tracks])
        d_boxes = np.array([d.box for d in dets])
        ious = iou_matrix(t_boxes, d_boxes)

        # Appearance distance in [0, 1]: (1 − cos)/2. Pairs without features get
        # the neutral value 0.5 (cos = 0). Without any features, use IoU only.
        app = np.full_like(ious, 0.5)
        has_tf = [i for i, t in enumerate(tracks) if t.feature is not None]
        has_df = [j for j, d in enumerate(dets) if d.feature is not None]
        if has_tf and has_df:
            sims = cosine_similarity_matrix([tracks[i].feature for i in has_tf], [dets[j].feature for j in has_df])
            app[np.ix_(has_tf, has_df)] = (1.0 - sims) / 2.0
            cost = cfg.w_iou * (1.0 - ious) + cfg.w_app * app
        else:
            cost = 1.0 - ious

        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                if t.class_name != d.class_name:
                    cost[i, j] = FORBIDDEN
                elif ious[i, j] == 0.0 and t.kf.gating_distance(d.box) > CHI2_4DOF_99:
                    cost[i, j] = FORBIDDEN
        return cost

    def update(self, detections: list[Detection], dt: float = 1 / 15) -> list[Track]:
        """Advance one frame. Returns the list of live tracks."""
        cfg = self.config
        for t in self.tracks:
            t.predict(dt)

        cost = self.cost_matrix(self.tracks, detections)
        matches, unmatched_t, unmatched_d = linear_assignment(cost, cfg.max_cost)

        for ti, di in matches:
            self.tracks[ti].update(detections[di], cfg.feature_beta, cfg.n_init)
        for di in unmatched_d:
            self.tracks.append(Track(self._next_id, detections[di], dt))
            self._next_id += 1
            if cfg.n_init <= 1:
                self.tracks[-1].confirmed = True

        self.tracks = [
            t for t in self.tracks
            if t.time_since_update <= cfg.max_age and not (not t.confirmed and t.time_since_update > 1)
        ]
        return self.tracks

    def visible_confirmed(self) -> list[Track]:
        """Confirmed tracks that were detected in the current frame."""
        return [t for t in self.tracks if t.confirmed and t.time_since_update == 0]

    def get(self, track_id: int) -> Track | None:
        return next((t for t in self.tracks if t.track_id == track_id), None)
