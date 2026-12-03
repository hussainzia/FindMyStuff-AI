import numpy as np
import pytest

from findmystuff.algorithms.kalman import BoxKalmanFilter, KalmanFilter


def test_tracks_constant_velocity():
    kf = BoxKalmanFilter([100, 100, 140, 130], dt=0.1)
    rng = np.random.default_rng(0)
    for k in range(1, 60):
        x = 100 + 30 * k * 0.1  # 30 px/s
        kf.predict(0.1)
        kf.update(np.array([x, 100, x + 40, 130]) + rng.normal(0, 0.5, 4))
    assert kf.velocity[0] == pytest.approx(30, abs=3)
    assert kf.velocity[1] == pytest.approx(0, abs=3)
    pred = kf.predict(0.1)
    assert (pred[0] + pred[2]) / 2 == pytest.approx(100 + 30 * 6.0 + 20, abs=3)


def test_prediction_without_updates_extrapolates():
    kf = BoxKalmanFilter([0, 0, 10, 10], dt=1.0)
    for k in range(1, 10):
        kf.predict(1.0)
        kf.update([k * 5, 0, k * 5 + 10, 10])
    before = kf.box.copy()
    kf.predict(1.0)
    assert kf.box[0] > before[0]


def test_uncertainty_grows_when_predicting_and_shrinks_on_update():
    kf = BoxKalmanFilter([0, 0, 20, 20])
    p0 = np.trace(kf.kf.P)
    kf.predict(1.0)
    p1 = np.trace(kf.kf.P)
    kf.update([0, 0, 20, 20])
    p2 = np.trace(kf.kf.P)
    assert p1 > p0 and p2 < p1


def test_mahalanobis_small_for_expected_measurement():
    kf = BoxKalmanFilter([100, 100, 120, 120])
    kf.predict(0.1)
    near = kf.gating_distance([100, 100, 120, 120])
    far = kf.gating_distance([400, 400, 420, 420])
    assert near < 13.277 < far


def test_generic_filter_scalar():
    kf = KalmanFilter(F=[[1]], H=[[1]], Q=[[1e-5]], R=[[0.1]], x0=[0], P0=[[1]])
    rng = np.random.default_rng(1)
    for _ in range(200):
        kf.predict()
        kf.update([5 + rng.normal(0, 0.3)])
    assert kf.x[0] == pytest.approx(5, abs=0.15)
    assert np.allclose(kf.P, kf.P.T)
