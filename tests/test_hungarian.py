import itertools

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from findmystuff.algorithms.hungarian import hungarian, linear_assignment


def total(cost, pairs):
    return sum(cost[r, c] for r, c in pairs)


@pytest.mark.parametrize("shape", [(1, 1), (3, 3), (5, 5), (4, 7), (7, 4), (12, 12), (2, 9)])
@pytest.mark.parametrize("seed", range(5))
def test_matches_scipy(shape, seed):
    cost = np.random.default_rng(seed).uniform(0, 10, shape)
    pairs = hungarian(cost)
    r, c = linear_sum_assignment(cost)
    assert len(pairs) == min(shape)
    assert total(cost, pairs) == pytest.approx(cost[r, c].sum())
    assert len({p[0] for p in pairs}) == len(pairs) and len({p[1] for p in pairs}) == len(pairs)


def test_matches_brute_force():
    cost = np.random.default_rng(42).integers(0, 20, (5, 5)).astype(float)
    best = min(sum(cost[i, p[i]] for i in range(5)) for p in itertools.permutations(range(5)))
    assert total(cost, hungarian(cost)) == pytest.approx(best)


def test_classic_example():
    cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]], dtype=float)
    assert total(cost, hungarian(cost)) == pytest.approx(5)


def test_gating_rejects_expensive_pairs():
    cost = np.array([[0.1, 0.9], [0.95, 0.99]])
    matches, ur, uc = linear_assignment(cost, max_cost=0.5)
    assert matches == [(0, 0)]
    assert ur == [1] and uc == [1]


def test_empty():
    assert linear_assignment(np.zeros((0, 3)), 1.0) == ([], [], [0, 1, 2])


def test_rejects_non_finite():
    with pytest.raises(ValueError):
        hungarian(np.array([[np.inf, 1.0]]))
