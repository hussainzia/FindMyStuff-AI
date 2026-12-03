"""Core computational algorithms, implemented from first principles with NumPy."""

from .homography import (
    a4_calibration,
    apply_homography,
    detect_a4_corners,
    estimate_homography,
    order_corners,
    reprojection_error,
)
from .hungarian import hungarian, linear_assignment
from .iou import iou, iou_matrix
from .kalman import BoxKalmanFilter, KalmanFilter
from .reid import cosine_similarity, cosine_similarity_matrix, extract_features, update_prototype

__all__ = [
    "BoxKalmanFilter",
    "KalmanFilter",
    "a4_calibration",
    "apply_homography",
    "cosine_similarity",
    "cosine_similarity_matrix",
    "detect_a4_corners",
    "estimate_homography",
    "extract_features",
    "hungarian",
    "iou",
    "iou_matrix",
    "linear_assignment",
    "order_corners",
    "reprojection_error",
    "update_prototype",
]
