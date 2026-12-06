"""Prometheus metrics at ``GET /api/metrics`` with no extra dependency.

HTTP traffic is labelled by route pattern (``/api/objects/{object_id}``), not the raw URL, so the number
of series stays small. Pipeline numbers come from ``Engine.status()``.
"""

from __future__ import annotations

import threading
import time

from starlette.requests import Request
from starlette.responses import PlainTextResponse

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
STREAMING = {"/api/stream.mjpg"}  # long-lived responses would distort the latency histogram


def _esc(v) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(**kw) -> str:
    return "{" + ",".join(f'{k}="{_esc(v)}"' for k, v in kw.items()) + "}"


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple, int] = {}
        self.hist: dict[tuple, list] = {}  # (method, route) -> [bucket counts..., sum, count]
        self.auth_failures = 0
        self.started = time.time()

    def observe(self, method: str, route: str, status: int, seconds: float) -> None:
        with self._lock:
            k = (method, route, status)
            self.requests[k] = self.requests.get(k, 0) + 1
            if route in STREAMING:
                return
            h = self.hist.setdefault((method, route), [0] * len(BUCKETS) + [0.0, 0])
            for i, b in enumerate(BUCKETS):
                if seconds <= b:
                    h[i] += 1
            h[-2] += seconds
            h[-1] += 1

    def render(self, status: dict | None) -> str:
        out = ["# HELP fms_http_requests_total HTTP requests by method, route and status.",
               "# TYPE fms_http_requests_total counter"]
        with self._lock:
            for (m, r, s), v in sorted(self.requests.items()):
                out.append(f"fms_http_requests_total{_labels(method=m, route=r, status=s)} {v}")
            out += ["# HELP fms_http_request_duration_seconds HTTP request latency (streams excluded).",
                    "# TYPE fms_http_request_duration_seconds histogram"]
            for (m, r), h in sorted(self.hist.items()):
                for i, b in enumerate(BUCKETS):
                    out.append(f"fms_http_request_duration_seconds_bucket{_labels(method=m, route=r, le=b)} {h[i]}")
                out.append(f"fms_http_request_duration_seconds_bucket{_labels(method=m, route=r, le='+Inf')} {h[-1]}")
                out.append(f"fms_http_request_duration_seconds_sum{_labels(method=m, route=r)} {h[-2]}")
                out.append(f"fms_http_request_duration_seconds_count{_labels(method=m, route=r)} {h[-1]}")
            auth_failures = self.auth_failures

        def gauge(name: str, help_: str, value) -> None:
            out.extend([f"# HELP {name} {help_}", f"# TYPE {name} gauge", f"{name} {float(value or 0)}"])

        out += ["# HELP fms_auth_failures_total Requests rejected for a missing or wrong API key.",
                "# TYPE fms_auth_failures_total counter", f"fms_auth_failures_total {auth_failures}"]
        gauge("fms_process_uptime_seconds", "Seconds since the API started.", time.time() - self.started)
        if status:
            gauge("fms_pipeline_running", "1 if the vision pipeline thread is running.", status.get("running"))
            gauge("fms_pipeline_error", "1 if the pipeline reported an error.", bool(status.get("error")))
            gauge("fms_pipeline_fps", "Frames processed per second.", status.get("fps"))
            gauge("fms_pipeline_target_fps", "Configured target frame rate.", status.get("target_fps"))
            gauge("fms_pipeline_latency_ms", "Total per-frame processing time.", status.get("total_latency_ms"))
            gauge("fms_pipeline_frame_id", "Frames processed since start.", status.get("frame_id"))
            gauge("fms_tracks_active", "Objects tracked in the current frame.", status.get("active_tracks"))
            for k, v in (status.get("db") or {}).items():
                gauge(f"fms_db_{k}", f"Rows in the {k} table.", v)
        return "\n".join(out) + "\n"


def install(app) -> Metrics:
    m = Metrics()
    app.state.metrics = m

    @app.middleware("http")
    async def measure(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", None) or "unmatched"
        if path == "/{path:path}":
            path = "dashboard"
        m.observe(request.method, path, response.status_code, time.perf_counter() - t0)
        return response

    @app.get("/api/metrics", include_in_schema=False)
    def metrics(request: Request):
        engine = getattr(request.app.state, "engine", None)
        try:
            status = engine.status() if engine else None
        except Exception:  # noqa: BLE001 - metrics must never fail because the pipeline is unhealthy
            status = {"error": "status unavailable"}
        return PlainTextResponse(m.render(status), media_type="text/plain; version=0.0.4")

    return m
