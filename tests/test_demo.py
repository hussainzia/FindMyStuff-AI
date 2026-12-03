import pytest

from findmystuff.core.answers import QueryEngine
from findmystuff.core.memory import MemoryConfig, SpatialMemory
from findmystuff.demo import seed_demo_history
from findmystuff.storage.db import Database


@pytest.mark.slow
def test_seed_demo_history(sim_cfg, tmp_path):
    summary = seed_demo_history(sim_cfg, hours=2, days=1, settle_s=14)
    assert summary["events"] > 10 and summary["sightings"] > 100
    db = Database(tmp_path / "simulation.db")
    q = QueryEngine(db, SpatialMemory(db, MemoryConfig()))
    wallet = db.find_object_by_name("Wallet")
    assert wallet["status"] == "missing"  # the scenario ends with the wallet in the drawer
    assert "Drawer" in [z["zone"] for z in q.lost_search(wallet["id"])[:2]]
    assert all(e["source"] == "simulation" for e in db.events(limit=500))
