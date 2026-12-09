"""Optional API key for the dashboard and API.

FindMyStuff shows a live camera view and where your things are, so anything reachable from other
machines must be protected. Set a key with ``FMS_SERVER__API_KEY=<long random string>`` (or
``server.api_key`` in YAML) and then:

* scripts and Prometheus send ``X-API-Key: <key>`` or ``Authorization: Bearer <key>``;
* people open the dashboard once and type the key into the sign-in page, which sets an HttpOnly cookie
  (holding a hash of the key, never the key itself), so the camera stream and snapshots load as normal.

Without a key everything stays open, which is fine on the default ``127.0.0.1`` host.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import os
import secrets
from urllib.parse import parse_qs

from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

log = logging.getLogger("findmystuff.security")

COOKIE = "fms_session"
OPEN_PATHS = {"/api/health", "/login", "/favicon.svg"}
MAX_FORM_BYTES = 4096


def configured_key(cfg: dict, environ=None) -> str:
    """The API key. The env var is read raw: the generic FMS_* override parses values as YAML, which would
    turn a key like ``000123`` into the number 83."""
    environ = os.environ if environ is None else environ
    raw = environ.get("FMS_SERVER__API_KEY")
    if raw is not None:
        return raw.strip()
    v = (cfg.get("server") or {}).get("api_key")
    if v is None or v is False or v == "":
        return ""
    return str(v)


def session_token(key: str) -> str:
    return hashlib.sha256(b"findmystuff-session:" + key.encode()).hexdigest()


def _eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def is_loopback(host: str) -> bool:
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def warn_if_exposed(host: str, key: str) -> None:
    if not key and not is_loopback(host):
        log.warning("Listening on %s with NO API key: anyone on your network can see the camera and "
                    "your object history. Set FMS_SERVER__API_KEY to a long random string.", host)


LOGIN_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>FindMyStuff · sign in</title>
<style>body{font-family:system-ui,sans-serif;display:grid;place-items:center;min-height:100vh;margin:0;background:#0f172a;color:#e2e8f0}
form{background:#1e293b;padding:2rem;border-radius:12px;width:min(320px,90vw)}
input,button{width:100%;box-sizing:border-box;padding:.6rem;margin-top:.6rem;border-radius:8px;
border:1px solid #334155;font-size:1rem}
button{background:#3b82f6;color:#fff;border:0}
p.err{color:#fca5a5}</style></head><body><form method="post" action="/login">
<h2>FindMyStuff</h2><label for="key">API key</label>
<input id="key" name="key" type="password" autocomplete="current-password" required autofocus>
<button type="submit">Sign in</button>{error}</form></body></html>"""


def install(app, cfg: dict) -> None:
    key = configured_key(cfg)
    app.state.api_key_enabled = bool(key)
    if not key:
        return
    token = session_token(key)
    secure_cookie = bool((cfg.get("server") or {}).get("secure_cookie", False))

    def authorised(request: Request) -> bool:
        given = request.headers.get("x-api-key") or ""
        auth = request.headers.get("authorization") or ""
        if not given and auth.lower().startswith("bearer "):
            given = auth[7:].strip()
        if given:
            return _eq(given, key)
        cookie = request.cookies.get(COOKIE) or ""
        return bool(cookie) and _eq(cookie, token)

    @app.middleware("http")
    async def require_key(request: Request, call_next):
        path = request.url.path
        if request.method == "OPTIONS":          # CORS preflight carries no credentials
            return await call_next(request)
        if path == "/login":
            if request.method == "POST":
                body = await request.body()
                if len(body) > MAX_FORM_BYTES:
                    return Response(status_code=413)
                given = (parse_qs(body.decode(errors="ignore")).get("key") or [""])[0]
                if given and _eq(given, key):
                    resp = RedirectResponse("/", status_code=303)
                    resp.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=secure_cookie,
                                    max_age=30 * 24 * 3600)
                    return resp
                app.state.metrics.auth_failures += 1
                return HTMLResponse(LOGIN_PAGE.replace("{error}", '<p class="err">Wrong key.</p>'), status_code=401)
            return HTMLResponse(LOGIN_PAGE.replace("{error}", ""))
        if path in OPEN_PATHS or authorised(request):
            return await call_next(request)
        app.state.metrics.auth_failures += 1
        if path.startswith("/api/") or path.startswith("/docs") or path == "/openapi.json":
            return JSONResponse({"detail": "missing or wrong API key"}, status_code=401)
        return RedirectResponse("/login", status_code=303)

    @app.post("/api/logout", include_in_schema=False)
    def logout():
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE)
        return resp


def generate_key() -> str:
    return secrets.token_urlsafe(24)
