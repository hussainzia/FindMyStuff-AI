import cv2
import numpy as np
import pytest

from findmystuff.algorithms.homography import (
    A4_HEIGHT_CM,
    A4_WIDTH_CM,
    a4_calibration,
    a4_world_corners,
    apply_homography,
    detect_a4_corners,
    estimate_homography,
    order_corners,
    reprojection_error,
)


def random_h(seed):
    rng = np.random.default_rng(seed)
    H = np.eye(3) + rng.normal(0, 0.1, (3, 3))
    H[2, :2] = rng.normal(0, 1e-3, 2)
    return H / H[2, 2]


@pytest.mark.parametrize("seed", range(5))
def test_recovers_known_homography(seed):
    H = random_h(seed)
    src = np.random.default_rng(seed + 10).uniform(0, 500, (12, 2))
    dst = apply_homography(H, src)
    H_est = estimate_homography(src, dst)
    assert np.allclose(H_est, H, atol=1e-6)
    assert reprojection_error(H_est, src, dst) < 1e-6


def test_four_points_exact_and_matches_opencv():
    src = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], float)
    dst = np.array([[10, 20], [210, 30], [190, 140], [5, 120]], float)
    H = estimate_homography(src, dst)
    assert np.allclose(apply_homography(H, src), dst, atol=1e-8)
    H_cv, _ = cv2.findHomography(src, dst)
    assert np.allclose(H, H_cv, atol=1e-6)


def test_least_squares_with_noise():
    H = random_h(3)
    rng = np.random.default_rng(4)
    src = rng.uniform(0, 500, (50, 2))
    dst = apply_homography(H, src) + rng.normal(0, 0.5, (50, 2))
    assert reprojection_error(estimate_homography(src, dst), src, dst) < 1.0


def test_degenerate_points_rejected():
    with pytest.raises(ValueError):
        estimate_homography([[0, 0], [1, 1], [2, 2], [3, 3]], [[0, 0], [1, 1], [2, 2], [3, 3]])
    with pytest.raises(ValueError):
        estimate_homography([[0, 0], [1, 0], [0, 1]], [[0, 0], [1, 0], [0, 1]])


def test_order_corners():
    pts = np.array([[10, 90], [90, 10], [10, 10], [90, 90]])
    assert order_corners(pts).tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


def test_a4_world_corners_size_and_rotation():
    c = a4_world_corners((100, 50))
    assert np.allclose(c[2] - c[0], [A4_WIDTH_CM, A4_HEIGHT_CM])
    r = a4_world_corners((0, 0), 90)
    assert np.allclose(r[1], [0, A4_WIDTH_CM], atol=1e-9)


def test_a4_calibration_maps_room_points():
    # Synthetic camera: room cm -> image px
    H_room_to_img = random_h(7) @ np.diag([2.0, 2.0, 1.0])
    H_room_to_img /= H_room_to_img[2, 2]
    origin = (120.0, 80.0)
    img_corners = apply_homography(H_room_to_img, a4_world_corners(origin))
    H = a4_calibration(img_corners, origin, portrait=True)
    room_pts = np.array([[0, 0], [300, 200], [50, 250]], float)
    est = apply_homography(H, apply_homography(H_room_to_img, room_pts))
    assert np.allclose(est, room_pts, atol=1e-6)


def test_detect_a4_on_synthetic_image():
    img = np.full((480, 640, 3), (60, 50, 45), np.uint8)
    cv2.rectangle(img, (40, 300), (200, 420), (40, 120, 200), -1)  # coloured furniture (not paper)
    quad = np.array([[300, 150], [420, 160], [430, 330], [295, 320]], np.int32)
    cv2.fillPoly(img, [quad], (245, 245, 245))
    found = detect_a4_corners(img)
    assert found is not None
    assert np.max(np.linalg.norm(found - order_corners(quad), axis=1)) < 3.0


def test_detect_a4_returns_none_without_paper():
    assert detect_a4_corners(np.full((240, 320, 3), 80, np.uint8)) is None
