"""Planar homography estimation and A4-sheet calibration.

A homography ``H`` (3×3, defined up to scale) maps points on one plane to
another plane under perspective projection::

    s · [x', y', 1]ᵀ = H · [x, y, 1]ᵀ

We estimate ``H`` from ≥4 correspondences with the normalised Direct Linear
Transform (Hartley & Zisserman, Alg. 4.2):

1. Normalise each point set: translate the centroid to the origin and scale so
   the mean distance from the origin is √2 (similarity transforms ``T``, ``T'``).
2. Each correspondence contributes two rows to ``A``::

       [ -x  -y  -1   0   0   0   x'x  x'y  x' ]
       [  0   0   0  -x  -y  -1   y'x  y'y  y' ]

3. ``h`` is the right singular vector of ``A`` for the smallest singular value.
4. De-normalise: ``H = T'⁻¹ · Ĥ · T`` and scale so ``H[2, 2] = 1``.

**A4 calibration.** An ISO A4 sheet is exactly 210 mm × 297 mm. Laying one
flat on the surface of interest and locating its four corners in the image
gives four exact correspondences, which fixes the image→surface homography in
real-world units. Placing the sheet at a known position in the room
(``origin_cm``, ``rotation_deg``) then maps image pixels to room coordinates.

The mapping is only valid for points **on that plane**. Objects resting on a
different surface (e.g. a table top when the floor was calibrated) are
misplaced by an amount that grows with height difference; see docs/MATH.md.
"""

from __future__ import annotations

import math

import numpy as np

A4_WIDTH_CM = 21.0
A4_HEIGHT_CM = 29.7


def _normalisation(points: np.ndarray) -> np.ndarray:
    centroid = points.mean(axis=0)
    mean_dist = np.mean(np.linalg.norm(points - centroid, axis=1))
    scale = math.sqrt(2) / mean_dist if mean_dist > 0 else 1.0
    return np.array([
        [scale, 0, -scale * centroid[0]],
        [0, scale, -scale * centroid[1]],
        [0, 0, 1],
    ])


def to_homogeneous(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return np.hstack([points, np.ones((len(points), 1))])


def estimate_homography(src, dst) -> np.ndarray:
    """Estimate ``H`` such that ``dst ~ H · src`` (normalised DLT, least squares)."""
    src = np.asarray(src, dtype=float).reshape(-1, 2)
    dst = np.asarray(dst, dtype=float).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError("need at least 4 point correspondences")

    T_src, T_dst = _normalisation(src), _normalisation(dst)
    s = (T_src @ to_homogeneous(src).T).T
    d = (T_dst @ to_homogeneous(dst).T).T

    rows = []
    for (x, y, _), (xp, yp, _) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, xp * x, xp * y, xp])
        rows.append([0, 0, 0, -x, -y, -1, yp * x, yp * y, yp])
    A = np.asarray(rows)
    _, sing, vt = np.linalg.svd(A)
    if len(src) == 4 and sing[-2] < 1e-10:
        raise ValueError("degenerate configuration (three or more collinear points)")
    H_norm = vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    if abs(H[2, 2]) < 1e-12:
        raise ValueError("degenerate homography")
    return H / H[2, 2]


def apply_homography(H, points) -> np.ndarray:
    """Map ``(N, 2)`` points through ``H`` (with perspective division)."""
    pts = to_homogeneous(points)
    mapped = (np.asarray(H, dtype=float) @ pts.T).T
    w = mapped[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return mapped[:, :2] / w


def reprojection_error(H, src, dst) -> float:
    """Root-mean-square distance between ``H·src`` and ``dst``."""
    diff = apply_homography(H, src) - np.asarray(dst, dtype=float).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))


def order_corners(corners) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left (image coords)."""
    pts = np.asarray(corners, dtype=float).reshape(4, 2)
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    pts = pts[np.argsort(angles)]  # clockwise in image coords (y points down)
    start = int(np.argmin(pts.sum(axis=1)))  # top-left has the smallest x + y
    return np.roll(pts, -start, axis=0)


def a4_world_corners(origin_cm=(0.0, 0.0), rotation_deg: float = 0.0, portrait: bool = True) -> np.ndarray:
    """Room coordinates (cm) of the A4 sheet's corners in TL, TR, BR, BL order.

    ``origin_cm`` is where the sheet's top-left corner lies in the room and
    ``rotation_deg`` rotates the sheet about that corner (counter-clockwise in
    room coordinates, where +y points "down" the floor plan as in the image).
    """
    w, h = (A4_WIDTH_CM, A4_HEIGHT_CM) if portrait else (A4_HEIGHT_CM, A4_WIDTH_CM)
    local = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)
    t = math.radians(rotation_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return local @ rot.T + np.asarray(origin_cm, dtype=float)


def a4_calibration(image_corners, origin_cm=(0.0, 0.0), rotation_deg: float = 0.0,
                   portrait: bool | None = None) -> np.ndarray:
    """Homography image(px) → room(cm) from the four image corners of an A4 sheet.

    If ``portrait`` is ``None`` it is inferred from which pair of opposite
    image edges is longer.
    """
    img = order_corners(image_corners)
    if portrait is None:
        top = np.linalg.norm(img[1] - img[0]) + np.linalg.norm(img[2] - img[3])
        side = np.linalg.norm(img[3] - img[0]) + np.linalg.norm(img[2] - img[1])
        portrait = side >= top
    world = a4_world_corners(origin_cm, rotation_deg, portrait)
    return estimate_homography(img, world)


def detect_a4_corners(image_bgr, min_area_frac: float = 0.0008):
    """Find the image corners of a white quadrilateral sheet (e.g. A4 paper).

    Pipeline: HSV → mask of bright, unsaturated pixels (white paper) →
    morphological clean-up → contours → polygon approximation → keep convex
    4-gons whose side ratio is plausibly A4 (√2, loosened for perspective) →
    refine corners to sub-pixel accuracy with ``cv2.cornerSubPix``. Falls back
    to an Otsu threshold if the white mask finds nothing. Returns ``None`` if no
    plausible sheet is found; manual corner selection is always available.
    """
    import cv2

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    white = ((hsv[..., 2] > 190) & (hsv[..., 1] < 45)).astype(np.uint8) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    img_h, img_w = image_bgr.shape[:2]
    min_area = min_area_frac * img_h * img_w
    max_area = 0.5 * img_h * img_w

    def _search(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        best, best_score = None, -1.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = order_corners(approx.reshape(4, 2))
            # The whole sheet must be in view: reject shapes touching the frame edge.
            if np.any(quad <= 2) or np.any(quad[:, 0] >= img_w - 3) or np.any(quad[:, 1] >= img_h - 3):
                continue
            sides = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
            a, b = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
            ratio = max(a, b) / max(min(a, b), 1e-6)
            ratio_err = abs(ratio - math.sqrt(2))
            if ratio > 2.2:  # far too elongated for A4 even under perspective
                continue
            fill = area / max(cv2.contourArea(approx.astype(np.float32)), 1e-6)
            score = area * fill / (1.0 + 2.0 * ratio_err)
            if score > best_score:
                best, best_score = quad, score
        return best

    quad = _search(white)
    if quad is None:
        _, otsu = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        quad = _search(otsu)
    if quad is None:
        return None
    # Sub-pixel refinement: the contour lies on the inner edge of the paper's
    # boundary; cornerSubPix converges to the intensity corner itself.
    pts = quad.reshape(-1, 1, 2).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    refined = cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), criteria).reshape(4, 2)
    if np.max(np.linalg.norm(refined - quad, axis=1)) < 6:
        quad = refined
    return order_corners(quad)
