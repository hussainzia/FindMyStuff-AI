"""Command-line interface: ``findmystuff serve | seed-demo | query | calibrate | benchmark``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time


def _cfg(args, **overrides):
    from .config import load_config

    o = {k: v for k, v in overrides.items() if v is not None}
    return load_config(getattr(args, "config", None), overrides=o)


def cmd_serve(args) -> None:
    import uvicorn

    from .api.app import create_app

    cfg = _cfg(args, mode=args.mode, data_dir=args.data_dir)
    if args.source is not None:
        cfg["camera"]["source"] = args.source
    host = args.host or cfg["server"]["host"]
    port = args.port or cfg["server"]["port"]
    print(f"FindMyStuff ({cfg['mode']} mode) → http://{host}:{port}")
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="info")


def cmd_seed(args) -> None:
    from .demo import seed_demo_history

    cfg = _cfg(args, mode="simulation", data_dir=args.data_dir)
    summary = seed_demo_history(cfg, hours=args.hours, scenario_path=args.scenario, reset=not args.keep,
                                days=args.days)
    print(json.dumps(summary, indent=2))


def cmd_query(args) -> None:
    """Answer a question from the stored memory without starting the camera or simulator."""
    from pathlib import Path

    from .core.answers import QueryEngine
    from .core.memory import MemoryConfig, SpatialMemory
    from .storage.db import Database

    cfg = _cfg(args, mode=args.mode, data_dir=args.data_dir)
    db = Database(Path(cfg["data_dir"]) / f"{cfg['mode']}.db")
    res = QueryEngine(db, SpatialMemory(db, MemoryConfig())).answer(" ".join(args.text))
    print(res["answer"])
    if args.json:
        print(json.dumps(res, indent=2, default=str))


def cmd_benchmark(args) -> None:
    """Measure per-stage latency of the simulation pipeline on this machine (no fabricated numbers)."""
    import tempfile

    from .engine import Engine

    cfg = _cfg(args, mode="simulation", data_dir=tempfile.mkdtemp(prefix="fms-bench-"))
    e = Engine(cfg)
    now = time.time()
    t0 = time.perf_counter()
    for i in range(args.frames):
        e.step(now=now + i * 0.1, dt=0.1)
    wall = time.perf_counter() - t0
    st = e.status()
    print(json.dumps({"frames": args.frames, "wall_s": round(wall, 2), "fps": round(args.frames / wall, 1),
                      "mean_stage_ms_ema": st["latency_ms"]}, indent=2))
    e.close()


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="findmystuff", description="AI-powered spatial memory for everyday objects")
    p.add_argument("--config", help="YAML config overriding config/default.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the API + dashboard")
    s.add_argument("--mode", choices=["simulation", "camera"])
    s.add_argument("--source", help="camera index, video file or stream URL")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--data-dir")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("seed-demo", help="generate synthetic history by running the simulator on a virtual clock")
    s.add_argument("--hours", type=float, default=24)
    s.add_argument("--scenario", help="scenario YAML (default: data/demo/scenario.yaml)")
    s.add_argument("--days", type=int, help="repetitions of the daily routine (default from scenario)")
    s.add_argument("--keep", action="store_true", help="keep existing simulation memory")
    s.add_argument("--data-dir")
    s.set_defaults(func=cmd_seed)

    s = sub.add_parser("query", help="ask a question, e.g. findmystuff query where are my keys")
    s.add_argument("text", nargs="+")
    s.add_argument("--mode", choices=["simulation", "camera"])
    s.add_argument("--data-dir")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_query)

    s = sub.add_parser("benchmark", help="measure pipeline latency in simulation")
    s.add_argument("--frames", type=int, default=300)
    s.set_defaults(func=cmd_benchmark)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
