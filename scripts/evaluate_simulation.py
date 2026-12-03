"""Measure FindMyStuff's accuracy against simulator ground truth.

Runs the full pipeline on the simulated room while randomly moving objects,
and compares what the system believes with what is actually true:

* identity accuracy  — share of confirmed, visible tracks bound to the right object
* unbound rate       — share of confirmed, visible tracks not bound to any object
* location error     — distance between remembered and true position (cm), for
                       objects at rest and currently visible
* zone accuracy      — remembered zone == true zone, same population
* calibration error  — mean floor-plane error of the auto A4 homography (cm)

These are SIMULATION numbers. They say the algorithms are wired correctly and
behave sensibly under the simulator's noise model; they say nothing about
accuracy with a real camera, real lighting or real detectors.

Usage:  python scripts/evaluate_simulation.py [--minutes 20] [--seed 1] [--profile hard]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from findmystuff.config import load_config  # noqa: E402
from findmystuff.engine import Engine  # noqa: E402

PROFILES = {
    "default": {},
    "hard": {"miss_rate": 0.25, "position_noise_px": 5.0, "false_positive_rate": 0.1,
             "confidence_range": [0.4, 0.9]},
}


def evaluate(minutes: float = 20.0, seed: int = 1, move_every_s: float = 20.0, fps: float = 10.0,
             profile: str = "default") -> dict:
    cfg = load_config(overrides={"data_dir": tempfile.mkdtemp(prefix="fms-eval-"),
                                 "simulation": {"seed": seed, **PROFILES[profile]}})
    e = Engine(cfg)
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    now = time.time()
    n_frames = int(minutes * 60 * fps)
    id_ok = id_bad = unbound = 0
    loc_err, zone_ok, zone_n = [], 0, 0
    surfaces = [z.name for z in e.zones if z.kind != "storage"]
    names = list(e.room.objects)
    next_move = 10.0
    moves = 0
    for i in range(n_frames):
        t = i * dt
        if t >= next_move:
            name = names[int(rng.integers(len(names)))]
            to = "Drawer" if rng.random() < 0.1 else surfaces[int(rng.integers(len(surfaces)))]
            e.room.objects[name].hidden = False
            e.room.move(name, zone=to)
            moves += 1
            next_move = t + move_every_s * rng.uniform(0.5, 1.5)
        e.step(now=now + t, dt=dt, render=False)

        for tr in e.tracker.tracks:
            if not tr.confirmed or tr.time_since_update or tr.truth_id is None:
                continue
            if tr.object_name is None:
                unbound += 1
            elif tr.object_name == tr.truth_id:
                id_ok += 1
            else:
                id_bad += 1

        if i % int(fps) == 0 and t > 15:
            truth = {o.name: o for o in e.room.objects.values()}
            for rt in e.memory.objects.values():
                o = truth.get(rt.name)
                if o is None or o.hidden or o.target is not None or rt.xy is None or rt.pending is not None:
                    continue
                if rt.status != "present":
                    continue
                loc_err.append(float(np.linalg.norm(rt.xy - o.xy)))
                zone_n += 1
                zone_ok += int(rt.zone == e.room.zone_at(o.xy))

    total = id_ok + id_bad + unbound
    calib = e.calibration()
    res = {
        "profile": profile,
        "simulated_minutes": minutes,
        "frames": n_frames,
        "random_moves": moves,
        "identity_accuracy": round(id_ok / max(id_ok + id_bad, 1), 4),
        "unbound_rate": round(unbound / max(total, 1), 4),
        "location_error_cm": {"median": round(float(np.median(loc_err)), 2),
                              "p90": round(float(np.percentile(loc_err, 90)), 2)} if loc_err else None,
        "zone_accuracy": round(zone_ok / max(zone_n, 1), 4),
        "calibration_ground_truth_error_cm": calib.get("ground_truth_error_cm"),
        "events": e.db.counts()["events"],
        "note": "Simulation only; not a measure of real-world accuracy.",
    }
    e.close()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="default",
                    help="hard = 25%% missed detections, 5 px jitter, false positives")
    args = ap.parse_args()
    print(json.dumps(evaluate(args.minutes, args.seed, profile=args.profile), indent=2))
