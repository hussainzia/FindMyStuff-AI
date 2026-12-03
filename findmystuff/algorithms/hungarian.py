"""Hungarian (Kuhn–Munkres) assignment algorithm.

Given a cost matrix ``C`` of shape ``(n, m)``, find a one-to-one assignment of
rows to columns that minimises the total cost::

    min  Σ_i C[i, σ(i)]   over injective maps σ: rows → columns

This is the classic O(n³) shortest-augmenting-path formulation with dual
potentials ``u`` (rows) and ``v`` (columns). Invariants maintained:

* ``u[i] + v[j] <= C[i, j]`` for all ``i, j`` (dual feasibility)
* ``u[i] + v[j] == C[i, j]`` for every assigned pair (complementary slackness)

When every row is assigned while both hold, the assignment is optimal by
linear-programming duality. Rectangular matrices are handled by padding the
smaller dimension with zeros (dummy rows/columns) and dropping dummy matches.

The tracker calls :func:`linear_assignment` with a gating threshold so that
pairs whose cost is too high are reported as unmatched instead of forced.
"""

from __future__ import annotations

import numpy as np


def hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    """Return optimal ``(row, col)`` pairs for a (possibly rectangular) cost matrix."""
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError("cost matrix must be 2-D")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return []
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost matrix must be finite; use a large constant for forbidden pairs")

    transposed = n_rows > n_cols
    c = cost.T if transposed else cost
    n, m = c.shape  # n <= m

    # 1-indexed arrays; index 0 is a virtual column used as the augmenting root.
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)    # p[j] = row assigned to column j (0 = free)
    way = np.zeros(m + 1, dtype=int)  # predecessor column on the alternating path

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            # Reduced costs from row i0 to every unused column.
            cur = c[i0 - 1, :] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            # Pick the unused column with the smallest slack.
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            # Update potentials so the new tight edge appears.
            used_idx = np.nonzero(used)[0]
            u[p[used_idx]] += delta
            v[used_idx] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        # Augment along the alternating path.
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs = [(int(p[j]) - 1, j - 1) for j in range(1, m + 1) if p[j] != 0]
    if transposed:
        pairs = [(col, row) for row, col in pairs]
    return sorted(pairs)


def linear_assignment(
    cost: np.ndarray, max_cost: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal assignment with gating.

    Returns ``(matches, unmatched_rows, unmatched_cols)``. Pairs whose cost is
    above ``max_cost`` are rejected after the optimal assignment is computed.
    Forbidden pairs should be given a large finite cost (e.g. ``1e6``).
    """
    cost = np.asarray(cost, dtype=float)
    n_rows, n_cols = cost.shape if cost.ndim == 2 else (0, 0)
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    matches = [(r, c) for r, c in hungarian(cost) if cost[r, c] <= max_cost]
    matched_r = {r for r, _ in matches}
    matched_c = {c for _, c in matches}
    return (
        matches,
        [r for r in range(n_rows) if r not in matched_r],
        [c for c in range(n_cols) if c not in matched_c],
    )
