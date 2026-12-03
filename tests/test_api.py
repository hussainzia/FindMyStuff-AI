import time

import pytest
from fastapi.testclient import TestClient

from findmystuff.api.app import create_app


@pytest.fixture
def client(sim_cfg):
    app = create_app(sim_cfg, start_engine=False)
    with TestClient(app) as c:
        e = app.state.engine
        now = time.time()
        for i in range(30):
            e.step(now=now + i * 0.1, dt=0.1)
        c.engine = e
        yield c


def test_health_and_status(client):
    assert client.get("/api/health").json()["ok"]
    s = client.get("/api/status").json()
    assert s["mode"] == "simulation" and s["data_source"] == "simulation"
    assert s["calibration"]["mapping"] == "homography"


def test_objects_and_query(client):
    objs = client.get("/api/objects").json()
    assert {o["name"] for o in objs} >= {"Wallet", "Keys", "Phone"}
    r = client.get("/api/query", params={"q": "where is my phone"}).json()
    assert r["intent"] == "locate" and "charging station" in r["answer"].lower()


def test_create_duplicate_delete(client):
    r = client.post("/api/objects", json={"name": "Mug", "class_name": "cup"})
    assert r.status_code == 201
    assert client.post("/api/objects", json={"name": "mug", "class_name": "cup"}).status_code == 409
    oid = r.json()["id"]
    assert client.patch(f"/api/objects/{oid}", json={"color": "#ff0000"}).json()["color"] == "#ff0000"
    assert client.delete(f"/api/objects/{oid}").status_code == 204
    assert client.get(f"/api/objects/{oid}").status_code == 404


def test_frame_tracks_history_search_snapshot(client):
    assert client.get("/api/frame.jpg").headers["content-type"] == "image/jpeg"
    assert client.get("/api/tracks").json()
    oid = next(o["id"] for o in client.get("/api/objects").json() if o["name"] == "Wallet")
    h = client.get(f"/api/objects/{oid}/history").json()
    assert h["events"][0]["type"] == "first_seen"
    assert client.get(f"/api/objects/{oid}/search").json()
    assert client.get(f"/api/objects/{oid}/snapshot").status_code == 200


def test_sim_controls(client):
    r = client.post("/api/sim/move", json={"name": "Keys", "zone": "Sofa"})
    assert r.status_code == 200 and r.json()["zone"] == "Sofa"
    assert client.post("/api/sim/move", json={"name": "Nope", "zone": "Sofa"}).status_code == 400
    assert client.post("/api/sim/hide", json={"name": "Keys", "hidden": True}).json()["hidden"]
    assert len(client.post("/api/sim/shuffle?n=2").json()) == 2
    assert len(client.get("/api/sim/state").json()["objects"]) == 7


def test_calibration_endpoints(client):
    r = client.post("/api/calibration/auto", json={})
    assert r.status_code == 200 and r.json()["ground_truth_error_cm"] < 8
    assert client.delete("/api/calibration").json()["mapping"] == "linear"
    bad = client.post("/api/calibration/manual", json={"corners": [[0, 0], [1, 1], [2, 2], [3, 3]]})
    assert bad.status_code == 400


def test_zones_and_reset(client):
    zones = client.get("/api/zones").json()
    assert client.put("/api/zones", json=zones + [zones[0]]).status_code == 400
    assert client.put("/api/zones", json=zones[:3]).status_code == 200
    assert client.post("/api/memory/reset").json()["ok"]
    assert client.get("/api/events").json() == []


def test_camera_mode_without_camera_reports_error(client):
    s = client.post("/api/mode", json={"mode": "camera"}).json()
    assert s["mode"] == "camera" and s["error"]
    assert client.get("/api/sim/state").status_code == 409
    assert client.post("/api/mode", json={"mode": "simulation"}).json()["mode"] == "simulation"
