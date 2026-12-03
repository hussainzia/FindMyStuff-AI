import pytest

from findmystuff.core.search import rank_zones

ZONES = [
    {"name": "Table", "kind": "surface", "polygon": [[0, 0], [100, 0], [100, 50], [0, 50]]},
    {"name": "Sofa", "kind": "surface", "polygon": [[0, 200], [150, 200], [150, 300], [0, 300]]},
    {"name": "Shelf", "kind": "surface", "polygon": [[300, 0], [400, 0], [400, 40], [300, 40]]},
    {"name": "Drawer", "kind": "storage", "polygon": [[110, 0], [150, 0], [150, 40], [110, 40]]},
]


def test_probabilities_sum_to_one():
    r = rank_zones(ZONES, "Table", {"Table": 10, "Sofa": 5}, [("Table", "Sofa")])
    assert sum(z["probability"] for z in r) == pytest.approx(1.0, abs=1e-3)
    assert r == sorted(r, key=lambda z: -z["probability"])


def test_last_zone_ranks_first_without_history():
    assert rank_zones(ZONES, "Shelf", {}, [])[0]["zone"] == "Shelf"


def test_habits_and_transitions_shift_ranking():
    dwell = {"Sofa": 200, "Table": 20}
    trans = [("Table", "Sofa")] * 12
    r = rank_zones(ZONES, "Table", dwell, trans)
    assert {r[0]["zone"], r[1]["zone"]} == {"Table", "Sofa"}
    assert next(z for z in r if z["zone"] == "Sofa")["probability"] > 0.3


def test_vanish_point_next_to_drawer():
    r = rank_zones(ZONES, "Table", {"Table": 5}, [], vanish_xy=[130, 20])
    assert r[0]["zone"] in ("Drawer", "Table")
    drawer = next(z for z in r if z["zone"] == "Drawer")
    assert drawer["probability"] > 0.25
    assert any("disappeared" in why for why in drawer["reasons"])


def test_no_zones():
    assert rank_zones([], None, {}, []) == []
