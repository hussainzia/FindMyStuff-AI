"""Intelligent lost-object search: where is a missing object most likely to be?

When an object is missing (or its belief has decayed), we rank every zone by
a mixture of four probability distributions over zones::

    P(z) = α·P_last(z) + β·P_habit(z) + γ·P_trans(z | z_last) + δ·P_hidden(z) + ε·P_vanish(z)

* ``P_last``   — the last committed zone. Objects are often still there but
  occluded (under a paper, behind a laptop).
* ``P_habit``  — where this object has historically been seen, from recorded
  sightings with Laplace smoothing: ``(n_z + 1) / (N + K)``.
* ``P_trans``  — a first-order Markov model of where this object goes *next*
  when it leaves ``z_last``, estimated from past ``moved`` events with Laplace
  smoothing: ``(n(z_last → z) + 1) / (n(z_last → ·) + K)``.
* ``P_hidden`` — a prior favouring storage zones the camera cannot see inside
  (drawers, bags), since an object that vanished from view is likely there.
* ``P_vanish`` — proximity to the point where the object was last *glimpsed*
  (even if that position was never committed): ``∝ k_z · exp(−d(z, x_v) / 50 cm)``
  with ``k_z = 3`` for storage zones. An object that disappears right next
  to a drawer probably went into it.

Weights shift with evidence: with little history, ``P_last`` and ``P_hidden``
dominate; with a long history, habits and transitions count more.
"""

from __future__ import annotations

import math
from collections import Counter

from .spatial import distance_to_polygon


def rank_zones(zones: list[dict], last_zone: str | None, dwell: dict[str, int],
               transitions: list[tuple[str, str]], status: str = "missing", vanish_xy=None) -> list[dict]:
    names = [z["name"] for z in zones]
    if not names:
        return []
    K = len(names)
    kinds = {z["name"]: z.get("kind", "surface") for z in zones}

    n_hist = sum(dwell.get(n, 0) for n in names)
    p_habit = {n: (dwell.get(n, 0) + 1) / (n_hist + K) for n in names}

    out_counts = Counter(b for a, b in transitions if a == last_zone and b in names)
    n_out = sum(out_counts.values())
    p_trans = {n: (out_counts.get(n, 0) + 1) / (n_out + K) for n in names}

    p_last = {n: (1.0 if n == last_zone else 0.0) for n in names}
    hidden_w = {n: (3.0 if kinds[n] == "storage" else 1.0) for n in names}
    hs = sum(hidden_w.values())
    p_hidden = {n: hidden_w[n] / hs for n in names}

    polys = {z["name"]: z["polygon"] for z in zones}
    if vanish_xy is not None:
        raw = {n: (3.0 if kinds[n] == "storage" else 1.0) * math.exp(-distance_to_polygon(vanish_xy, polys[n]) / 50.0)
               for n in names}
        rs = sum(raw.values()) or 1.0
        p_vanish = {n: raw[n] / rs for n in names}
    else:
        p_vanish = {n: 0.0 for n in names}

    # Evidence-dependent weights (sum to 1).
    hist_strength = min(1.0, n_hist / 50.0)
    trans_strength = min(1.0, n_out / 10.0)
    alpha = 0.45 if last_zone else 0.0
    if status == "missing":
        alpha *= 0.7  # the camera looked there and didn't see it
    beta = 0.10 + 0.25 * hist_strength
    gamma = 0.05 + 0.25 * trans_strength
    delta = 0.15
    eps = 0.5 if vanish_xy is not None else 0.0
    total = alpha + beta + gamma + delta + eps
    alpha, beta, gamma, delta, eps = (w / total for w in (alpha, beta, gamma, delta, eps))

    ranked = []
    for n in names:
        parts = {
            "last_seen": alpha * p_last[n],
            "habit": beta * p_habit[n],
            "transition": gamma * p_trans[n],
            "hidden_prior": delta * p_hidden[n],
            "vanish_point": eps * p_vanish[n],
        }
        p = sum(parts.values())
        reasons = []
        if p_last[n]:
            reasons.append("last place it was seen")
        if dwell.get(n, 0) and dwell.get(n, 0) >= max(1, 0.2 * n_hist):
            reasons.append(f"usually kept here ({dwell[n]} sightings)")
        if out_counts.get(n):
            reasons.append(f"moved here from {last_zone} {out_counts[n]}× before")
        if vanish_xy is not None and distance_to_polygon(vanish_xy, polys[n]) < 30:
            reasons.append("it disappeared from view right here")
        if kinds[n] == "storage":
            reasons.append("camera can't see inside")
        ranked.append({"zone": n, "probability": p, "components": parts, "reasons": reasons})

    z = sum(r["probability"] for r in ranked)
    for r in ranked:
        r["probability"] = round(r["probability"] / z, 4)
        r["components"] = {k: round(v / z, 4) for k, v in r["components"].items()}
    ranked.sort(key=lambda r: r["probability"], reverse=True)
    return ranked
