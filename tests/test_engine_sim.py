"""End-to-end tests of the full pipeline in simulation mode."""

import time

import numpy as np
import pytest

from findmystuff.engine import Engine


@pytest.fixture
def engine(sim_cfg):
    e = Engine(sim_cfg)
    yield e
    e.close()


def run(e, seconds, t0, dt=0.1):
    events = []
    n = int(seconds / dt)
    for i in range(n):
        events += e.step(now=t0 + i * dt, dt=dt, render=False)
    return events, t0 + n * dt


def test_auto_calibration_is_accurate(engine):
    cal = engine.calibration()
    assert cal["mapping"] == "homography" and cal["method"] == "a4-auto"
    assert cal["ground_truth_error_cm"] < 8.0


def test_objects_located_in_true_zones(engine):
    run(engine, 3.0, time.time())
    truth = {o["name"]: o for o in engine.room.state()}
    located = 0
    for o in engine.db.list_objects():
        t = truth[o["name"]]
        if t["hidden"]:
            assert o["status"] == "unknown"
            continue
        assert o["zone"] == t["zone"], o["name"]
        assert np.hypot(o["x"] - t["x"], o["y"] - t["y"]) < 15
        located += 1
    assert located == 6


def test_move_produces_moved_event_and_snapshot(engine):
    _, now = run(engine, 3.0, time.time())
    engine.room.move("Wallet", zone="Sofa")
    ev, now = run(engine, 6.0, now)
    moved = [e for e in ev if e["type"] == "moved" and e["object_name"] == "Wallet"]
    assert moved and moved[-1]["to_zone"] == "Sofa"
    w = engine.db.find_object_by_name("Wallet")
    assert w["zone"] == "Sofa" and w["snapshot_path"]


def test_hidden_object_goes_missing_and_search_suggests_drawer(engine):
    _, now = run(engine, 3.0, time.time())
    engine.room.move("Wallet", zone="Drawer")
    ev, now = run(engine, 16.0, now)
    assert any(e["type"] == "missing" and e["object_name"] == "Wallet" for e in ev)
    oid = engine.db.find_object_by_name("Wallet")["id"]
    zones = [z["zone"] for z in engine.queries.lost_search(oid)[:2]]
    assert "Drawer" in zones


def test_same_class_objects_not_confused(engine):
    _, now = run(engine, 2.0, time.time())
    engine.room.move("Spare keys", zone="Coffee table", animate=False)
    engine.room.set_hidden("Spare keys", False)
    _, now = run(engine, 4.0, now)
    for t in engine.tracker.tracks:
        if t.confirmed and t.time_since_update == 0 and t.truth_id in ("Keys", "Spare keys"):
            assert t.object_name == t.truth_id


def test_query_answers_from_memory(engine):
    run(engine, 3.0, time.time())
    ans = engine.queries.answer("where are my keys?")
    assert ans["intent"] == "locate"
    assert "entrance shelf" in ans["answer"].lower()


def test_world_state_persists(sim_cfg):
    e = Engine(sim_cfg)
    e.room.move("Phone", xy=(100, 300), animate=False)
    e.close()
    e2 = Engine(sim_cfg)
    p = next(o for o in e2.room.state() if o["name"] == "Phone")
    assert (p["x"], p["y"]) == (100.0, 300.0)
    e2.close()


def test_register_track(engine):
    engine.db.delete_object(engine.db.find_object_by_name("TV remote")["id"])
    engine.memory.reload()
    run(engine, 1.0, time.time())
    remote = next(t for t in engine.tracker.tracks if t.class_name == "remote" and t.confirmed)
    obj = engine.register_track(remote.track_id, "Living room remote")
    assert obj["class_name"] == "remote"
    run(engine, 0.5, time.time() + 2)
    assert remote.object_name == "Living room remote"
