import numpy as np
import pytest

from findmystuff.core.memory import MemoryConfig, SpatialMemory, decayed_confidence
from findmystuff.core.tracker import Track
from findmystuff.core.types import Detection
from findmystuff.storage.db import Database

FA = np.eye(1, 16, 0).ravel()
FB = np.eye(1, 16, 5).ravel()


def make_track(tid, cls, xy, zone, feat=FA, conf=0.9):
    t = Track(tid, Detection(box=[0, 0, 10, 10], class_name=cls, confidence=conf, feature=feat), dt=0.1)
    t.confirmed = True
    t.room_xy = np.asarray(xy, float)
    t.zone = zone
    return t


@pytest.fixture
def mem():
    db = Database(":memory:")
    db.add_object("Keys", "keys", prototype=FA)
    db.add_object("Spare keys", "keys", prototype=FB)
    cfg = MemoryConfig(commit_after_s=1.0, min_observations=3, missing_after_s=10)
    return SpatialMemory(db, cfg)


def run(mem, tracks, t0, seconds, dt=0.1):
    events = []
    n = int(seconds / dt)
    for i in range(n):
        events += mem.process(tracks, t0 + i * dt)
    return events, t0 + n * dt


def test_first_seen_after_debounce(mem):
    t = make_track(1, "keys", [50, 50], "Table")
    ev, _ = run(mem, [t], 1000.0, 0.5)
    assert ev == []  # not yet committed
    ev, _ = run(mem, [t], 1000.5, 1.0)
    assert [e["type"] for e in ev] == ["first_seen"]
    assert ev[0]["object_name"] == "Keys" and ev[0]["to_zone"] == "Table"


def test_appearance_picks_the_right_object(mem):
    t = make_track(1, "keys", [50, 50], "Table", feat=FB)
    run(mem, [t], 1000.0, 2.0)
    assert t.object_name == "Spare keys"


def test_moved_event_and_belief(mem):
    t = make_track(1, "keys", [50, 50], "Table")
    _, now = run(mem, [t], 1000.0, 2.0)
    b1 = mem.objects[1].belief
    _, now = run(mem, [t], now, 2.0)
    assert mem.objects[1].belief > b1  # consistent evidence increases belief
    t.room_xy, t.zone = np.array([300.0, 200.0]), "Sofa"
    ev, now = run(mem, [t], now, 2.0)
    moved = [e for e in ev if e["type"] == "moved"]
    assert len(moved) == 1
    assert moved[0]["from_zone"] == "Table" and moved[0]["to_zone"] == "Sofa"
    assert moved[0]["distance_cm"] == pytest.approx(np.hypot(250, 150), rel=0.05)
    assert mem.db.get_object(1)["zone"] == "Sofa"


def test_brief_outlier_does_not_move_object(mem):
    t = make_track(1, "keys", [50, 50], "Table")
    _, now = run(mem, [t], 1000.0, 2.0)
    t.room_xy, t.zone = np.array([300.0, 200.0]), "Sofa"
    ev, now = run(mem, [t], now, 0.3)  # shorter than commit_after_s
    t.room_xy, t.zone = np.array([50.0, 50.0]), "Table"
    ev2, _ = run(mem, [t], now, 2.0)
    assert not [e for e in ev + ev2 if e["type"] == "moved"]


def test_missing_then_reappeared(mem):
    t = make_track(1, "keys", [50, 50], "Table")
    _, now = run(mem, [t], 1000.0, 2.0)
    b = mem.objects[1].belief
    ev, now = run(mem, [], now, 12.0)
    assert [e["type"] for e in ev] == ["missing"]
    assert mem.objects[1].belief == pytest.approx(b * 0.5)
    assert ev[0]["details"]["vanish_xy"] == [50.0, 50.0]
    t2 = make_track(2, "keys", [50, 50], "Table")
    ev, _ = run(mem, [t2], now, 1.0)
    assert [e["type"] for e in ev] == ["reappeared"]


def test_restart_does_not_flag_missing(mem):
    t = make_track(1, "keys", [50, 50], "Table")
    run(mem, [t], 1000.0, 2.0)
    mem2 = SpatialMemory(mem.db, mem.config)  # new process, hours later
    ev, _ = run(mem2, [], 50000.0, 5.0)
    assert ev == []


def test_rebinding_when_old_track_is_stale(mem):
    t = make_track(1, "keys", [50, 50], "Table")
    _, now = run(mem, [t], 1000.0, 2.0)
    t.time_since_update = 3  # old track lost (still alive in tracker)
    t_new = make_track(9, "keys", [400, 300], "Sofa")
    mem.process([t, t_new], now)
    assert t_new.object_name == "Keys"


def test_decay():
    assert decayed_confidence(0.8, 100.0, 100.0 + 3600, 3600) == pytest.approx(0.4)
    assert decayed_confidence(0.8, None, 0, 10) == 0.0


def test_name_only_object_cannot_steal_a_known_lookalike():
    db = Database(":memory:")
    db.add_object("Keys", "keys", prototype=FA)
    db.add_object("Spare keys", "keys")  # registered by name only, no appearance yet
    mem = SpatialMemory(db, MemoryConfig())
    # A keys track that looks like Keys but is far from where Keys was: still Keys, never Spare keys.
    t = make_track(1, "keys", [400, 300], "Sofa", feat=0.8 * FA + 0.6 * FB)
    mem.process([t], 1000.0)
    assert t.object_name == "Keys"


def test_name_only_object_claims_an_unfamiliar_track():
    db = Database(":memory:")
    db.add_object("Keys", "keys", prototype=FA)
    db.add_object("Spare keys", "keys")
    mem = SpatialMemory(db, MemoryConfig())
    t_known = make_track(1, "keys", [50, 50], "Table", feat=FA)
    t_new = make_track(2, "keys", [300, 300], "Sofa", feat=FB)
    run(mem, [t_known, t_new], 1000.0, 2.0)
    assert t_known.object_name == "Keys" and t_new.object_name == "Spare keys"
    assert mem.objects[2].prototype is not None  # appearance learned from its first match
