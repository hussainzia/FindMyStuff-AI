"""FastAPI application: REST API, MJPEG stream and the built React dashboard."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..config import REPO_ROOT, load_config
from ..engine import Engine
from . import metrics as metrics_mod
from . import security

log = logging.getLogger("findmystuff.api")


# ----------------------------------------------------------------- schemas
class ObjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    class_name: str = Field(min_length=1, max_length=60, description="Detector class, e.g. 'cell phone'")
    color: str = "#3b82f6"
    aliases: list[str] = []


class ObjectUpdate(BaseModel):
    name: str | None = None
    class_name: str | None = None
    color: str | None = None
    aliases: list[str] | None = None


class RegisterTrack(BaseModel):
    track_id: int
    name: str = Field(min_length=1, max_length=60)
    color: str = "#3b82f6"
    aliases: list[str] = []


class ZoneModel(BaseModel):
    name: str
    polygon: list[list[float]] = Field(min_length=3)
    color: str = "#6b7280"
    kind: str = "surface"
    aliases: list[str] = []


class ManualCalibration(BaseModel):
    corners: list[list[float]] = Field(min_length=4, max_length=4, description="A4 corners in image pixels")
    origin_cm: list[float] = [0.0, 0.0]
    rotation_deg: float = 0.0
    portrait: bool | None = None


class AutoCalibration(BaseModel):
    origin_cm: list[float] = [0.0, 0.0]
    rotation_deg: float = 0.0
    portrait: bool | None = None


class SimMove(BaseModel):
    name: str
    x: float | None = None
    y: float | None = None
    zone: str | None = None
    animate: bool = True


class SimHide(BaseModel):
    name: str
    hidden: bool = True


class ModeChange(BaseModel):
    mode: str


# --------------------------------------------------------------------- app
def create_app(cfg: dict | None = None, start_engine: bool = True) -> FastAPI:
    cfg = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = Engine(cfg)
        if start_engine:
            app.state.engine.start()
        yield
        app.state.engine.close()

    app = FastAPI(title="FindMyStuff API", version=__version__, lifespan=lifespan,
                  description="AI-powered spatial memory for everyday objects.")
    app.add_middleware(CORSMiddleware, allow_origins=cfg["server"].get("cors_origins", []),
                       allow_methods=["*"], allow_headers=["*"])
    # Order matters: the API-key check is added first so the metrics middleware (added last, outermost)
    # also counts rejected requests.
    security.install(app, cfg)
    metrics_mod.install(app)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    def eng(request: Request) -> Engine:
        return request.app.state.engine

    def require_sim(e: Engine):
        if e.room is None:
            raise HTTPException(409, "simulation controls are only available in simulation mode")
        return e.room

    # ------------------------------------------------------------ status
    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__}

    @app.get("/api/status")
    def status(request: Request):
        return eng(request).status()

    @app.post("/api/mode")
    def set_mode(body: ModeChange, request: Request):
        try:
            return eng(request).set_mode(body.mode)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    # ------------------------------------------------------------ video
    @app.get("/api/frame.jpg")
    def frame(request: Request):
        jpeg = eng(request).latest_jpeg
        if not jpeg:
            raise HTTPException(503, "no frame yet")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/stream.mjpg")
    async def stream(request: Request):
        e = eng(request)

        async def gen():
            last = -1
            while not await request.is_disconnected():
                last, jpeg = await asyncio.to_thread(e.wait_frame, last, 1.0)
                if jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + \
                        str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/tracks")
    def tracks(request: Request):
        return eng(request).live_tracks()

    # ----------------------------------------------------------- objects
    @app.get("/api/objects")
    def list_objects(request: Request):
        e = eng(request)
        now = time.time()
        return [e.queries.describe_object(o, now) | {"aliases": o["aliases"], "registered_from": o["registered_from"],
                                                     "first_seen": o["first_seen"]}
                for o in e.db.list_objects()]

    @app.post("/api/objects", status_code=201)
    def create_object(body: ObjectCreate, request: Request):
        e = eng(request)
        if e.db.find_object_by_name(body.name):
            raise HTTPException(409, f"an object named {body.name!r} already exists")
        oid = e.db.add_object(body.name, body.class_name, body.color, body.aliases)
        e.memory.reload()
        return e.db.get_object(oid)

    @app.post("/api/objects/register-track", status_code=201)
    def register_track(body: RegisterTrack, request: Request):
        e = eng(request)
        if e.db.find_object_by_name(body.name):
            raise HTTPException(409, f"an object named {body.name!r} already exists")
        try:
            return e.register_track(body.track_id, body.name, body.color, body.aliases)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/objects/{object_id}")
    def get_object(object_id: int, request: Request):
        e = eng(request)
        o = e.db.get_object(object_id)
        if not o:
            raise HTTPException(404, "object not found")
        return e.queries.describe_object(o, time.time()) | {"aliases": o["aliases"]}

    @app.patch("/api/objects/{object_id}")
    def update_object(object_id: int, body: ObjectUpdate, request: Request):
        e = eng(request)
        if not e.db.get_object(object_id):
            raise HTTPException(404, "object not found")
        e.db.update_object(object_id, **body.model_dump())
        e.memory.reload()
        return e.db.get_object(object_id)

    @app.delete("/api/objects/{object_id}", status_code=204)
    def delete_object(object_id: int, request: Request):
        e = eng(request)
        e.db.delete_object(object_id)
        e.memory.reload()
        return Response(status_code=204)

    @app.get("/api/objects/{object_id}/history")
    def object_history(object_id: int, request: Request, since: float | None = None, limit: int = 300):
        e = eng(request)
        if not e.db.get_object(object_id):
            raise HTTPException(404, "object not found")
        return {"sightings": e.db.sightings(object_id, since, limit),
                "events": e.db.events(object_id=object_id, since=since, limit=limit)}

    @app.get("/api/objects/{object_id}/search")
    def lost_search(object_id: int, request: Request):
        e = eng(request)
        if not e.db.get_object(object_id):
            raise HTTPException(404, "object not found")
        return e.queries.lost_search(object_id)

    @app.get("/api/objects/{object_id}/snapshot")
    def snapshot(object_id: int, request: Request):
        e = eng(request)
        o = e.db.get_object(object_id)
        path = o and o.get("snapshot_path")
        if not path or not Path(path).exists():
            latest = e.snapshots.latest(object_id)
            if latest is None:
                raise HTTPException(404, "no snapshot yet")
            path = str(latest)
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------ memory
    @app.get("/api/events")
    def events(request: Request, limit: int = 50, since: float | None = None, object_id: int | None = None):
        return eng(request).db.events(object_id=object_id, since=since, limit=min(limit, 500))

    @app.get("/api/query")
    def query(request: Request, q: str = Query(min_length=1, max_length=300)):
        return eng(request).queries.answer(q)

    @app.post("/api/memory/reset")
    def reset_memory(request: Request):
        eng(request).reset_memory()
        return {"ok": True}

    # ------------------------------------------------------------- zones
    @app.get("/api/zones")
    def zones(request: Request):
        return eng(request).db.zones()

    @app.put("/api/zones")
    def put_zones(body: list[ZoneModel], request: Request):
        names = [z.name.lower() for z in body]
        if len(names) != len(set(names)):
            raise HTTPException(400, "zone names must be unique")
        eng(request).reload_zones([z.model_dump() for z in body])
        return eng(request).db.zones()

    # ------------------------------------------------------- calibration
    @app.get("/api/calibration")
    def calibration(request: Request):
        return eng(request).calibration()

    @app.post("/api/calibration/manual")
    def calibrate_manual(body: ManualCalibration, request: Request):
        try:
            return eng(request).calibrate_manual(body.corners, body.origin_cm, body.rotation_deg, body.portrait)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/calibration/auto")
    def calibrate_auto(body: AutoCalibration, request: Request):
        e = eng(request)
        origin = body.origin_cm
        portrait = body.portrait
        if e.room is not None and origin == [0.0, 0.0]:
            origin, portrait = e.room.a4_origin.tolist(), True  # the simulator knows where it put the sheet
        result = e.calibrate_auto(origin_cm=origin, rotation_deg=body.rotation_deg, portrait=portrait)
        if not result.get("ok"):
            raise HTTPException(422, result.get("error"))
        return result

    @app.delete("/api/calibration")
    def clear_calibration(request: Request):
        eng(request).clear_calibration()
        return {"ok": True, "mapping": "linear"}

    # -------------------------------------------------------- simulation
    @app.get("/api/sim/state")
    def sim_state(request: Request):
        room = require_sim(eng(request))
        return {"objects": room.state(), "a4_corners_cm": room.a4_corners_room().round(1).tolist()}

    @app.post("/api/sim/move")
    def sim_move(body: SimMove, request: Request):
        room = require_sim(eng(request))
        try:
            xy = None if body.x is None or body.y is None else (body.x, body.y)
            return room.move(body.name, xy=xy, zone=body.zone, animate=body.animate)
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/sim/hide")
    def sim_hide(body: SimHide, request: Request):
        room = require_sim(eng(request))
        try:
            return room.set_hidden(body.name, body.hidden)
        except KeyError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/sim/shuffle")
    def sim_shuffle(request: Request, n: int = 2):
        return require_sim(eng(request)).shuffle(max(1, min(n, 10)))

    @app.post("/api/sim/reset")
    def sim_reset(request: Request):
        room = require_sim(eng(request))
        room.reset()
        return room.state()

    # ---------------------------------------------------------- frontend
    dist = REPO_ROOT / "frontend" / "dist"
    if dist.exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            f = dist / path
            if path and f.is_file() and dist in f.resolve().parents:
                return FileResponse(f)
            return FileResponse(dist / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def root():
            return JSONResponse({"message": "FindMyStuff API is running. Build the dashboard with "
                                            "`cd frontend && npm install && npm run build`, or open /docs."})

    return app
