import numpy as np
import pytest

from findmystuff.algorithms.homography import estimate_homography
from findmystuff.core.spatial import SpatialMapper, Zone, distance_to_polygon, point_in_polygon, polygon_centroid

SQ = [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_point_in_polygon():
    assert point_in_polygon([5, 5], SQ)
    assert not point_in_polygon([15, 5], SQ)
    assert point_in_polygon([10, 5], SQ)  # boundary counts
    concave = [[0, 0], [10, 0], [10, 10], [5, 3], [0, 10]]
    assert not point_in_polygon([5, 8], concave)
    assert point_in_polygon([2, 2], concave)


def test_centroid_and_distance():
    assert np.allclose(polygon_centroid(SQ), [5, 5])
    assert distance_to_polygon([5, 5], SQ) == 0
    assert distance_to_polygon([13, 14], SQ) == pytest.approx(5.0)


def test_zone_of_prefers_smallest_and_snaps():
    zones = [Zone("Table", [[0, 0], [100, 0], [100, 50], [0, 50]]),
             Zone("Tray", [[10, 10], [30, 10], [30, 30], [10, 30]])]
    m = SpatialMapper((200, 200), zones, zone_snap_cm=10)
    assert m.zone_of([20, 20]) == "Tray"
    assert m.zone_of([60, 20]) == "Table"
    assert m.zone_of([105, 20]) == "Table"  # within snap distance
    assert m.zone_of([150, 150]) is None


def test_linear_and_homography_mapping():
    m = SpatialMapper((500, 400), [], image_size=(1000, 800))
    assert np.allclose(m.box_to_room([490, 390, 510, 410]), [250, 200])
    H = estimate_homography([[0, 0], [1000, 0], [1000, 800], [0, 800]], [[0, 0], [500, 0], [500, 400], [0, 400]])
    m.set_homography(H)
    assert m.mode == "homography"
    assert np.allclose(m.box_to_room([490, 390, 510, 410]), [250, 200])


def test_bottom_center_anchor():
    m = SpatialMapper((100, 100), [], image_size=(100, 100), anchor="bottom_center")
    assert np.allclose(m.anchor_point([10, 10, 30, 50]), [20, 50])
