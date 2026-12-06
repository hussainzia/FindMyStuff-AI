"""Monitoring, API key, backup/restore and load test."""

import asyncio
import importlib.util
import io
import sqlite3
import tarfile
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from findmystuff.api.app import create_app
from findmystuff.api.security import configured_key, is_loopback, session_token
from findmystuff.config import load_config
from findmystuff.storage.backup import create_backup, restore_backup

ROOT = Path(__file__).resolve().parents[1]


def _app(cfg):
    app = create_app(cfg, start_engine=False)
    return app


def _warm(app, steps=20):
    e = app.state.engine
    now = time.time()
    for i in range(steps):
        e.step(now=now + i * 0.1, dt=0.1)


# ------------------------------------------------------------------ monitoring
def test_metrics_endpoint(sim_cfg):
    app = _app(sim_cfg)
    with TestClient(app) as c:
        _warm(app)
        c.get("/api/objects")
        c.get("/api/objects/999999")
        text = c.get("/api/metrics").text
    assert 'fms_http_requests_total{method="GET",route="/api/objects",status="200"} 1' in text
    assert 'route="/api/objects/{object_id}"' in text          # labelled by pattern, not by id
    assert "fms_http_request_duration_seconds_count" in text
    assert "fms_pipeline_frame_id 20.0" in text
    assert "fms_db_objects" in text
    assert "fms_auth_failures_total 0" in text


def test_security_headers(sim_cfg):
    with TestClient(_app(sim_cfg)) as c:
        r = c.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"


# --------------------------------------------------------------------- API key
def test_configured_key_handles_yaml_coercion():
    assert configured_key({"server": {"api_key": 123456}}, environ={}) == "123456"
    assert configured_key({"server": {"api_key": ""}}, environ={}) == ""
    assert configured_key({"server": {}}, environ={}) == ""
    env = {"FMS_SERVER__API_KEY": "000123"}                  # YAML would read this as octal 83
    assert configured_key(load_config(environ=env), environ=env) == "000123"
    env = {"FMS_SERVER__API_KEY": "abc-def"}
    assert configured_key(load_config(environ=env), environ=env) == "abc-def"


def test_is_loopback():
    assert is_loopback("127.0.0.1") and is_loopback("localhost") and is_loopback("::1")
    assert not is_loopback("0.0.0.0") and not is_loopback("192.168.1.5")


@pytest.fixture
def locked(tmp_path):
    cfg = load_config(overrides={"data_dir": str(tmp_path), "mode": "simulation",
                                 "server": {"api_key": "s3cret-key"}})
    app = _app(cfg)
    with TestClient(app, follow_redirects=False) as c:
        yield c


def test_api_requires_key(locked):
    c = locked
    assert c.get("/api/health").status_code == 200                       # health stays open for probes
    for path in ["/api/status", "/api/objects", "/api/frame.jpg", "/api/stream.mjpg", "/api/metrics",
                 "/openapi.json", "/docs"]:
        assert c.get(path).status_code == 401, path
    assert c.get("/api/objects", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/api/objects", headers={"X-API-Key": "s3cret-key"}).status_code == 200
    assert c.get("/api/objects", headers={"Authorization": "Bearer s3cret-key"}).status_code == 200
    assert c.post("/api/memory/reset").status_code == 401
    m = c.get("/api/metrics", headers={"Authorization": "Bearer s3cret-key"}).text
    assert "fms_auth_failures_total 9" in m          # 7 paths + wrong key + reset


def test_dashboard_login_flow(locked):
    c = locked
    r = c.get("/")
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert "API key" in c.get("/login").text
    bad = c.post("/login", data={"key": "nope"})
    assert bad.status_code == 401 and "Wrong key" in bad.text
    ok = c.post("/login", data={"key": "s3cret-key"})
    assert ok.status_code == 303
    cookie = ok.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert "s3cret-key" not in cookie                                     # cookie holds a hash, not the key
    assert c.cookies.get("fms_session") == session_token("s3cret-key")
    assert c.get("/api/objects").status_code == 200                       # cookie now works for the API
    c.post("/api/logout")
    c.cookies.clear()
    assert c.get("/api/objects").status_code == 401


def test_oversized_login_body_rejected(locked):
    assert locked.post("/login", content=b"key=" + b"a" * 10_000,
                       headers={"Content-Type": "application/x-www-form-urlencoded"}).status_code == 413


# ------------------------------------------------------------ backup / restore
def _count(db):
    c = sqlite3.connect(db)
    try:
        return c.execute("SELECT COUNT(*) FROM objects").fetchone()[0]
    finally:
        c.close()


def test_backup_and_restore_round_trip(sim_cfg, tmp_path):
    app = _app(sim_cfg)
    with TestClient(app) as c:
        _warm(app, 40)
        n_before = len(c.get("/api/objects").json())
        data_dir = Path(sim_cfg["data_dir"])
        (data_dir / "snapshots" / "simulation").mkdir(parents=True, exist_ok=True)
        (data_dir / "snapshots" / "simulation" / "test.jpg").write_bytes(b"\xff\xd8fake")
        archive = create_backup(data_dir, tmp_path / "out" / "b.tar.gz")   # taken while the app is open
    assert archive.is_file() and n_before > 0

    target = tmp_path / "restored"
    target.mkdir()
    (target / "old.txt").write_text("previous data")
    res = restore_backup(archive, target)
    assert _count(target / "simulation.db") == n_before
    assert (target / "snapshots" / "simulation" / "test.jpg").read_bytes() == b"\xff\xd8fake"
    assert Path(res["previous_data_moved_to"], "old.txt").read_text() == "previous data"  # nothing deleted


def test_backup_rotation(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    sqlite3.connect(d / "x.db").close()
    for i in range(4):
        create_backup(d, tmp_path / "bk" / f"findmystuff-2026010{i}-000000.tar.gz", keep=2)
    assert len(list((tmp_path / "bk").glob("*.tar.gz"))) == 2


def _evil_archive(path, name):
    with tarfile.open(path, "w:gz") as tar:
        data = b"x"
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))


def test_restore_rejects_unsafe_and_damaged_archives(tmp_path):
    evil = tmp_path / "evil.tar.gz"
    _evil_archive(evil, "../escape.txt")
    with pytest.raises(ValueError, match="unsafe"):
        restore_backup(evil, tmp_path / "data")
    assert not (tmp_path / "escape.txt").exists()

    nomanifest = tmp_path / "nm.tar.gz"
    _evil_archive(nomanifest, "simulation.db")
    with pytest.raises(ValueError, match="manifest"):
        restore_backup(nomanifest, tmp_path / "data")

    d = tmp_path / "src"
    d.mkdir()
    sqlite3.connect(d / "simulation.db").execute("CREATE TABLE objects(id)").connection.commit()
    good = create_backup(d, tmp_path / "good.tar.gz")
    # Corrupt the database inside the archive.
    stage = tmp_path / "stage"
    with tarfile.open(good) as t:
        t.extractall(stage, filter="data")
    (stage / "simulation.db").write_bytes(b"SQLite format 3\x00" + b"\x00" * 200)
    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as t:
        for f in stage.iterdir():
            t.add(f, arcname=f.name)
    with pytest.raises(ValueError, match="damaged"):
        restore_backup(bad, tmp_path / "data")
    assert not (tmp_path / "data").exists()                                 # nothing touched on failure


# ------------------------------------------------------------------ load test
def test_load_test_against_app(sim_cfg):
    spec = importlib.util.spec_from_file_location("loadtest", ROOT / "scripts" / "loadtest.py")
    lt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lt)
    app = _app(sim_cfg)
    with TestClient(app):
        _warm(app, 30)

        async def go():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
                return await lt.run_load(client, users=3, seconds=1.0, max_p95_ms=2000)

        r = asyncio.run(go())
    assert r["requests"] > 20
    assert r["error_rate"] == 0
    assert r["passed"]
