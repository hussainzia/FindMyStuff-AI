import numpy as np
import pytest

from findmystuff.algorithms.iou import iou, iou_matrix


def test_identical_boxes():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)


def test_disjoint_boxes():
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_half_overlap():
    # intersection 50, union 150
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)


def test_contained_box():
    assert iou([0, 0, 10, 10], [2, 2, 4, 4]) == pytest.approx(4 / 100)


def test_matrix_matches_pairwise():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 50, (5, 2))
    a = np.hstack([a, a + rng.uniform(1, 30, (5, 2))])
    b = rng.uniform(0, 50, (4, 2))
    b = np.hstack([b, b + rng.uniform(1, 30, (4, 2))])
    m = iou_matrix(a, b)
    assert m.shape == (5, 4)
    for i in range(5):
        for j in range(4):
            assert m[i, j] == pytest.approx(iou(a[i], b[j]))
    assert np.all((m >= 0) & (m <= 1))


def test_empty_inputs():
    assert iou_matrix(np.zeros((0, 4)), np.zeros((3, 4))).shape == (0, 3)


def test_degenerate_box_has_zero_iou():
    assert iou([5, 5, 5, 5], [0, 0, 10, 10]) == 0.0
