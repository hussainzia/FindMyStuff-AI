"""Load test the API while the vision pipeline is running.

    findmystuff serve                                   # terminal 1
    python scripts/loadtest.py --users 20 --seconds 30  # terminal 2
    python scripts/loadtest.py --url http://pi.local:8000 --key "$FMS_SERVER__API_KEY"

Simulated users poll status, list objects, ask questions and read history, the way the dashboard does.
Exits 1 if more than 1% of requests fail or the 95th-percentile latency is over --max-p95-ms, so it
can run in CI.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
import time

import httpx

QUESTIONS = ["where are my keys", "where is my wallet", "when did I last see my phone", "what moved today"]


async def run_load(client: httpx.AsyncClient, users: int = 10, seconds: float = 10,
                   max_error_rate: float = 0.01, max_p95_ms: float = 300) -> dict:
    lat: list[float] = []
    ok = errors = 0
    stop = time.perf_counter() + seconds

    async def call(method: str, path: str) -> httpx.Response | None:
        nonlocal ok, errors
        t0 = time.perf_counter()
        try:
            r = await client.request(method, path)
            ok, errors = (ok + 1, errors) if r.status_code < 400 else (ok, errors + 1)
            return r
        except httpx.HTTPError:
            errors += 1
            return None
        finally:
            lat.append((time.perf_counter() - t0) * 1000)

    async def user(i: int) -> None:
        rnd = random.Random(i)
        ids: list[int] = []
        while time.perf_counter() < stop:
            await call("GET", "/api/status")
            r = await call("GET", "/api/objects")
            if r is not None and r.status_code == 200 and not ids:
                ids = [o["id"] for o in r.json()]
            await call("GET", "/api/events?limit=30")
            await call("GET", f"/api/query?q={rnd.choice(QUESTIONS).replace(' ', '+')}")
            if ids:
                await call("GET", f"/api/objects/{rnd.choice(ids)}/history?limit=200")

    t0 = time.perf_counter()
    await asyncio.gather(*(user(i) for i in range(users)))
    elapsed = time.perf_counter() - t0

    lat.sort()

    def pct(p: float) -> float:
        return lat[min(len(lat) - 1, int(p / 100 * len(lat)))] if lat else 0.0

    total = ok + errors
    res = {"requests": total, "rps": round(total / elapsed, 1), "error_rate": errors / total if total else 1.0,
           "p50_ms": round(pct(50), 1), "p95_ms": round(pct(95), 1), "p99_ms": round(pct(99), 1)}
    res["passed"] = total > 0 and res["error_rate"] <= max_error_rate and res["p95_ms"] <= max_p95_ms
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key", default="", help="API key, if the server has one")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--max-error-rate", type=float, default=0.01)
    ap.add_argument("--max-p95-ms", type=float, default=300)
    a = ap.parse_args()
    headers = {"X-API-Key": a.key} if a.key else {}

    async def go():
        limits = httpx.Limits(max_connections=a.users * 2)
        async with httpx.AsyncClient(base_url=a.url, headers=headers, timeout=10, limits=limits) as c:
            return await run_load(c, a.users, a.seconds, a.max_error_rate, a.max_p95_ms)

    r = asyncio.run(go())
    print(f"requests {r['requests']} · {r['rps']} req/s · errors {r['error_rate'] * 100:.2f}%")
    print(f"latency  p50 {r['p50_ms']} ms · p95 {r['p95_ms']} ms · p99 {r['p99_ms']} ms")
    print("PASS" if r["passed"] else f"FAIL (limits: errors <= {a.max_error_rate * 100}%, p95 <= {a.max_p95_ms} ms)")
    sys.exit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
