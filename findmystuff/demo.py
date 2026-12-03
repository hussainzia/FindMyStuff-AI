"""Synthetic demo history: replay a scenario through the real pipeline on a virtual clock.

Nothing is written to the database directly — every sighting and event comes
from the same detector → tracker → memory path the live system uses. Time is
simulated: dense frames (10 fps) for ``settle_s`` seconds after each action, sparse frames
(one per minute) while the room is idle, and dense again for 2 s before each action. Simulation mode only.
"""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from .config import REPO_ROOT
from .engine import Engine

DEFAULT_SCENARIO = REPO_ROOT / "data" / "demo" / "scenario.yaml"


def _final_surprise(days: int, period_h: float) -> list[dict]:
    """End the history with a realistic 'where did I put it?' situation."""
    end = days * period_h
    return [
        {"t": end - 0.30, "action": "move", "object": "Keys", "to": "Coffee table"},
        {"t": end - 0.20, "action": "move", "object": "Wallet", "to": "Drawer"},  # drawer → hidden → missing
        {"t": end - 0.10, "action": "move", "object": "Glasses", "to": "Sofa"},
    ]


def seed_demo_history(cfg: dict, hours: float = 24.0, scenario_path: str | None = None, reset: bool = True,
                      idle_step_s: float = 60.0, end_time: float | None = None, days: int | None = None,
                      settle_s: float = 16.0) -> dict:
    if cfg["mode"] != "simulation":
        raise ValueError("demo history can only be generated in simulation mode")
    scenario = yaml.safe_load(Path(scenario_path or DEFAULT_SCENARIO).read_text(encoding="utf-8"))
    days = int(days or scenario.get("days", 1))
    base = scenario["actions"]
    period_h = max(a["t"] for a in base) + 0.5

    actions = []
    for d in range(days):
        actions += [{**a, "t": a["t"] + d * period_h} for a in base]
    actions += _final_surprise(days, period_h)
    total_h = days * period_h
    scale = hours / total_h
    for a in actions:
        a["ts"] = a["t"] * scale * 3600.0

    engine = Engine(cfg)
    t_wall = time.perf_counter()
    if reset:
        engine.reset_memory()
        engine.room.reset()
    end = time.time() if end_time is None else end_time
    start = end - hours * 3600.0
    t, frames, ai = 0.0, 0, 0
    dense_until = settle_s  # settle at the start
    total = hours * 3600.0
    while t <= total:
        while ai < len(actions) and actions[ai]["ts"] <= t:
            a = actions[ai]
            room = engine.room
            if a["action"] == "move":
                if "to" in a:
                    room.move(a["object"], zone=a["to"])
                else:
                    room.move(a["object"], xy=(a["x"], a["y"]))
            elif a["action"] == "hide":
                room.set_hidden(a["object"], True)
            elif a["action"] == "show":
                room.set_hidden(a["object"], False)
            dense_until = t + settle_s
            ai += 1
        # Dense frames after an action and for 2 s before the next one, so the
        # memory has fresh observations when an object is picked up (as it would
        # with a real camera running continuously); sparse frames otherwise.
        next_ts = actions[ai]["ts"] if ai < len(actions) else float("inf")
        if t < dense_until or t >= next_ts - 2.0:
            dt = 0.1
        else:
            dt = min(idle_step_s, max(0.1, next_ts - 2.0 - t))
        engine.step(now=start + t, dt=dt, render=False)
        frames += 1
        t += dt
    # A few rendered frames at the end so the live view has an image.
    engine.step(now=end, dt=0.1)
    engine.memory.flush()
    engine.save_world()
    counts = engine.db.counts()
    engine.close()
    return {"hours": hours, "days_in_scenario": days, "actions": len(actions), "frames_processed": frames,
            "wall_time_s": round(time.perf_counter() - t_wall, 1), **counts}
