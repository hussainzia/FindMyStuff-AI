import numpy as np

from findmystuff.storage.db import Database


def test_object_crud_and_state():
    db = Database(":memory:")
    oid = db.add_object("Phone", "cell phone", "#111111", ["mobile"], prototype=np.ones(4))
    o = db.get_object(oid, with_prototype=True)
    assert o["aliases"] == ["mobile"] and o["status"] == "unknown"
    assert np.allclose(o["prototype"], 1.0)
    db.update_state(oid, x=10.0, y=20.0, zone="Desk", status="present", last_seen=5.0)
    assert db.find_object_by_name("phone")["zone"] == "Desk"  # case-insensitive
    db.update_object(oid, name="My phone")
    assert db.get_object(oid)["name"] == "My phone"
    db.delete_object(oid)
    assert db.list_objects() == []


def test_sightings_events_and_reset(tmp_path):
    db = Database(tmp_path / "x.db")
    oid = db.add_object("Keys", "keys")
    for i in range(3):
        db.add_sighting(oid, float(i), 1, 2, "Desk" if i < 2 else "Sofa", 0.9, 0.8, [0, 0, 1, 1], "simulation")
    db.add_event(oid, 1.0, "moved", "Desk", "Sofa", 120.0, 0.7, "simulation")
    assert db.zone_dwell(oid) == {"Desk": 2, "Sofa": 1}
    assert db.zone_transitions(oid) == [("Desk", "Sofa")]
    assert db.events(types=["moved"])[0]["object_name"] == "Keys"
    db.set_setting("calibration", {"H": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
    assert db.get_setting("calibration")["H"][0] == [1, 0, 0]
    db.reset_memory()
    assert db.counts() == {"objects": 1, "sightings": 0, "events": 0}


def test_zones_roundtrip():
    db = Database(":memory:")
    db.replace_zones([{"name": "Desk", "polygon": [[0, 0], [1, 0], [1, 1]], "kind": "surface"}])
    assert db.zones()[0]["polygon"] == [[0, 0], [1, 0], [1, 1]]
