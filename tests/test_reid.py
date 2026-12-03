import cv2
import numpy as np
import pytest

from findmystuff.algorithms.reid import (
    FEATURE_DIM,
    cosine_similarity,
    cosine_similarity_matrix,
    extract_features,
    update_prototype,
)


def scene(color, offset=(0, 0), shape="rect"):
    img = np.full((200, 300, 3), (50, 45, 40), np.uint8)
    x, y = 100 + offset[0], 70 + offset[1]
    if shape == "rect":
        cv2.rectangle(img, (x, y), (x + 60, y + 40), color, -1)
    else:
        cv2.circle(img, (x + 30, y + 20), 20, color, 4)
    return img, [x - 5, y - 5, x + 65, y + 45]


def test_feature_shape_and_norm():
    img, box = scene((0, 0, 200))
    f = extract_features(img, box)
    assert f.shape == (FEATURE_DIM,)
    assert np.linalg.norm(f) == pytest.approx(1.0)


def test_same_object_more_similar_than_different_colour():
    a = extract_features(*scene((30, 160, 230)))
    b = extract_features(*scene((30, 160, 230), offset=(40, 20)))
    c = extract_features(*scene((200, 200, 200)))
    assert cosine_similarity(a, b) > 0.95
    assert cosine_similarity(a, b) > cosine_similarity(a, c) + 0.1


def test_robust_to_brightness_change():
    img, box = scene((30, 160, 230))
    darker = cv2.convertScaleAbs(img, alpha=0.75, beta=0)
    assert cosine_similarity(extract_features(img, box), extract_features(darker, box)) > 0.9


def test_tiny_crop_returns_none():
    img, _ = scene((0, 0, 255))
    assert extract_features(img, [10, 10, 12, 12]) is None


def test_similarity_matrix_and_prototype():
    fs = [extract_features(*scene(c)) for c in [(0, 0, 255), (0, 255, 0), (255, 0, 0)]]
    m = cosine_similarity_matrix(fs, fs)
    assert np.allclose(np.diag(m), 1.0)
    p = update_prototype(None, fs[0])
    p2 = update_prototype(p, fs[1], beta=0.5)
    assert np.linalg.norm(p2) == pytest.approx(1.0)
    assert cosine_similarity(p2, fs[0]) < 1.0
    assert cosine_similarity(None, fs[0]) == 0.0
