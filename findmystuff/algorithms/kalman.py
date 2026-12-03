"""Linear Kalman filter and a constant-velocity bounding-box model.

State (8-D):        x = [cx, cy, w, h, vx, vy, vw, vh]ᵀ
Measurement (4-D):  z = [cx, cy, w, h]ᵀ

Predict::

    x⁻ = F x
    P⁻ = F P Fᵀ + Q

Update::

    y = z − H x⁻                 (innovation)
    S = H P⁻ Hᵀ + R              (innovation covariance)
    K = P⁻ Hᵀ S⁻¹                (Kalman gain)
    x = x⁻ + K y
    P = (I − K H) P⁻ (I − K H)ᵀ + K R Kᵀ   (Joseph form, numerically stable)

``F`` integrates velocity over ``dt`` seconds. Process and measurement noise
scale with box size (as in DeepSORT) so that large and small objects are
treated consistently. The squared Mahalanobis distance ``yᵀ S⁻¹ y`` is exposed
for gating implausible associations.
"""

from __future__ import annotations

import numpy as np


class KalmanFilter:
    """Generic linear Kalman filter."""

    def __init__(self, F, H, Q, R, x0, P0):
        self.F = np.asarray(F, dtype=float)
        self.H = np.asarray(H, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.x = np.asarray(x0, dtype=float).reshape(-1)
        self.P = np.asarray(P0, dtype=float)

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def innovation(self, z):
        z = np.asarray(z, dtype=float).reshape(-1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        return y, S

    def mahalanobis_sq(self, z) -> float:
        y, S = self.innovation(z)
        return float(y @ np.linalg.solve(S, y))

    def update(self, z) -> np.ndarray:
        y, S = self.innovation(z)
        K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T  # P Hᵀ S⁻¹
        self.x = self.x + K @ y
        I_KH = np.eye(len(self.x)) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x


def xyxy_to_cxcywh(box) -> np.ndarray:
    x1, y1, x2, y2 = map(float, box)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, 1e-3), max(y2 - y1, 1e-3)])


def cxcywh_to_xyxy(state) -> np.ndarray:
    cx, cy, w, h = state[:4]
    w, h = max(w, 1e-3), max(h, 1e-3)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class BoxKalmanFilter:
    """Constant-velocity Kalman filter for a single bounding box."""

    def __init__(self, box_xyxy, dt: float = 1.0, std_pos: float = 1 / 20, std_vel: float = 1 / 160):
        self.std_pos = std_pos
        self.std_vel = std_vel
        z = xyxy_to_cxcywh(box_xyxy)
        F = np.eye(8)
        H = np.eye(4, 8)
        size = max(z[2], z[3])
        P0 = np.diag(np.square([
            2 * std_pos * size, 2 * std_pos * size, 2 * std_pos * size, 2 * std_pos * size,
            10 * std_vel * size, 10 * std_vel * size, 10 * std_vel * size, 10 * std_vel * size,
        ]))
        x0 = np.concatenate([z, np.zeros(4)])
        self.kf = KalmanFilter(F, H, np.eye(8), np.eye(4), x0, P0)
        self.set_dt(dt)

    def set_dt(self, dt: float) -> None:
        dt = max(float(dt), 1e-3)
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        self.kf.F = F
        self._dt = dt

    def _noise(self):
        size = max(self.kf.x[2], self.kf.x[3], 1.0)
        q_pos = (self.std_pos * size) ** 2 * self._dt
        q_vel = (self.std_vel * size) ** 2 * self._dt
        self.kf.Q = np.diag([q_pos] * 4 + [q_vel] * 4)
        self.kf.R = np.diag([(self.std_pos * size) ** 2] * 4)

    def predict(self, dt: float | None = None) -> np.ndarray:
        if dt is not None:
            self.set_dt(dt)
        self._noise()
        # Keep width/height positive even if velocity would shrink them past zero.
        if self.kf.x[2] + self.kf.x[6] * self._dt <= 0:
            self.kf.x[6] = 0.0
        if self.kf.x[3] + self.kf.x[7] * self._dt <= 0:
            self.kf.x[7] = 0.0
        self.kf.predict()
        return self.box

    def update(self, box_xyxy) -> np.ndarray:
        self._noise()
        self.kf.update(xyxy_to_cxcywh(box_xyxy))
        return self.box

    def gating_distance(self, box_xyxy) -> float:
        self._noise()
        return self.kf.mahalanobis_sq(xyxy_to_cxcywh(box_xyxy))

    @property
    def box(self) -> np.ndarray:
        return cxcywh_to_xyxy(self.kf.x)

    @property
    def velocity(self) -> np.ndarray:
        return self.kf.x[4:6].copy()
