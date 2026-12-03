"""Lightweight appearance features for object re-identification.

Generic object detectors say *what* something is ("cell phone") but not
*which* one ("my phone" vs. "my partner's phone"). We describe each detection
crop with a compact, illumination-tolerant appearance vector and compare
vectors with cosine similarity.

Feature (157-D, L2-normalised), computed on a foreground mask:

* **Foreground mask.** Boxes include background (a table top, the floor). The
  median colour of the crop's border is taken as background; each pixel is
  weighted by its colour distance from it (soft mask) times a centred
  Gaussian. This keeps the descriptor about the *object*, not where it lies.
* 2-D HSV histogram, 16 hue × 8 saturation bins (128 values), mask-weighted
  and square-rooted (Hellinger). Value (brightness) is excluded to reduce
  sensitivity to lighting.
* Radial colour layout (9 values): mean HSV of the centre disc, the middle
  ring and the outer ring of the foreground. Rotation-invariant by construction.
* 16-bin gradient-orientation histogram (16 values), circularly shifted so
  the dominant orientation comes first, which makes it rotation-invariant.
* 4 shape scalars: elongation of the foreground (from second moments, also
  rotation-invariant), fill ratio, mean and spread of brightness.

Each block is normalised separately and weighted before concatenation.

Prototype memory uses an exponential moving average so a registered object's
reference appearance adapts slowly to lighting changes::

    p ← normalise((1 − β) · p + β · f)

This is deliberately classical (no deep network) so it runs on a Raspberry Pi
and stays explainable. A learned embedding (e.g. OSNet) can replace
:func:`extract_features` without touching the rest of the system.
"""

from __future__ import annotations

import numpy as np

FEATURE_DIM = 128 + 9 + 16 + 4


def _l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _foreground_weight(crop_bgr: np.ndarray) -> np.ndarray:
    """Soft foreground mask: colour distance from the border median × centre Gaussian."""
    ch, cw = crop_bgr.shape[:2]
    lab = crop_bgr.astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    spread = np.median(np.linalg.norm(border - bg, axis=1)) + 8.0
    fg = np.clip((dist - spread) / (2.0 * spread), 0.0, 1.0)
    yy, xx = np.mgrid[0:ch, 0:cw]
    gauss = np.exp(-(((xx - cw / 2) / (cw / 2.5 + 1e-6)) ** 2 + ((yy - ch / 2) / (ch / 2.5 + 1e-6)) ** 2) / 2)
    w = fg * gauss
    if w.sum() < 0.05 * ch * cw * 0.3:  # nothing stands out: fall back to the centre weighting
        w = gauss
    return w


def extract_features(image_bgr: np.ndarray, box_xyxy) -> np.ndarray | None:
    """Appearance vector for the crop ``box_xyxy`` of ``image_bgr``."""
    import cv2

    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = image_bgr[y1:y2, x1:x2]
    if max(crop.shape[:2]) > 128:
        scale = 128 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ch, cw = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    weight = _foreground_weight(crop)
    wsum = weight.sum() + 1e-9

    # 1. Hue × saturation histogram over the foreground.
    hue = (hsv[..., 0].astype(int) * 16) // 180
    sat = (hsv[..., 1].astype(int) * 8) // 256
    hist = np.zeros(128)
    np.add.at(hist, hue.ravel() * 8 + sat.ravel(), weight.ravel())
    hist = _l2(np.sqrt(hist))

    # 2. Radial colour layout (rotation-invariant). Hue is averaged on the circle.
    yy, xx = np.mgrid[0:ch, 0:cw]
    cy = (yy * weight).sum() / wsum
    cx = (xx * weight).sum() / wsum
    r = np.hypot((yy - cy) / max(ch, 1), (xx - cx) / max(cw, 1))
    r_norm = r / (np.sqrt((r ** 2 * weight).sum() / wsum) + 1e-9)
    ang = hsv[..., 0].astype(float) / 180.0 * 2 * np.pi
    radial = []
    for lo, hi in ((0.0, 0.6), (0.6, 1.2), (1.2, 99.0)):
        m = weight * ((r_norm >= lo) & (r_norm < hi))
        ms = m.sum() + 1e-9
        hx, hy = (np.cos(ang) * m).sum() / ms, (np.sin(ang) * m).sum() / ms
        radial += [0.5 + 0.5 * hx, 0.5 + 0.5 * hy, (hsv[..., 1] * m).sum() / ms / 255.0]
    radial = _l2(np.asarray(radial))

    # 3. Gradient orientations, shifted to the dominant bin (rotation-invariant).
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(float)
    gx_ = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy_ = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx_, gy_) * np.sqrt(weight)
    ori = (np.arctan2(gy_, gx_) % np.pi) / np.pi
    grad = np.zeros(16)
    np.add.at(grad, np.minimum((ori * 16).astype(int), 15).ravel(), mag.ravel())
    grad = _l2(np.roll(grad, -int(np.argmax(grad))))

    # 4. Shape: elongation from weighted second moments, fill ratio, brightness.
    dy, dx = yy - cy, xx - cx
    cov = np.array([[(dx * dx * weight).sum(), (dx * dy * weight).sum()],
                    [(dx * dy * weight).sum(), (dy * dy * weight).sum()]]) / wsum
    ev = np.sort(np.linalg.eigvalsh(cov))
    elong = np.sqrt(ev[0] / max(ev[1], 1e-9))
    val = hsv[..., 2].astype(float) / 255.0
    vmean = (val * weight).sum() / wsum
    vstd = np.sqrt(((val - vmean) ** 2 * weight).sum() / wsum)
    shape = _l2(np.array([elong, weight.mean(), vmean, vstd]))

    return _l2(np.concatenate([hist * 1.0, radial * 0.6, grad * 0.35, shape * 0.35]))


def cosine_similarity(a, b) -> float:
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.clip(a @ b / (na * nb), -1.0, 1.0))


def cosine_similarity_matrix(A, B) -> np.ndarray:
    A = np.asarray(A, dtype=float).reshape(len(A), -1) if len(A) else np.zeros((0, FEATURE_DIM))
    B = np.asarray(B, dtype=float).reshape(len(B), -1) if len(B) else np.zeros((0, FEATURE_DIM))
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return np.clip(An @ Bn.T, -1.0, 1.0)


def update_prototype(prototype, feature, beta: float = 0.1) -> np.ndarray:
    """Exponential moving average of appearance, re-normalised."""
    if feature is None:
        return prototype
    if prototype is None:
        return _l2(np.asarray(feature, dtype=float))
    return _l2((1 - beta) * np.asarray(prototype, dtype=float) + beta * np.asarray(feature, dtype=float))
