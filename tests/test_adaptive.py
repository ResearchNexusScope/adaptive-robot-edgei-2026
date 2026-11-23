"""Runtime evidence for D-020 (bounded online RLS terrain adapter)."""

import math

import numpy as np

from adaptive_robot.config import ModelConfig, SimConfig
from adaptive_robot.core.model import NumpyLTCNet
from adaptive_robot.sim.adaptive import OnlineTerrainAdapter, speed_bias_target
from adaptive_robot.sim.protocol import TerrainCondition


def _sample_conditions(rng: np.random.Generator, count: int):
    """Bounded conditions in TerrainCondition.as_vector() ranges."""

    conditions = []
    for _ in range(count):
        v = rng.random(6)
        conditions.append(
            TerrainCondition(
                roughness=float(v[0]),
                slip=float(v[1]),
                tilt_variance=float(v[2]),
                odom_error=float(v[3]),
                slope_est=float(v[4]) * (math.pi / 2.0),
                contact_uncertainty=float(v[5]),
            )
        )
    return conditions


def test_bias_finite_bounded_and_zero_condition():
    adapter = OnlineTerrainAdapter(SimConfig())
    extreme = TerrainCondition(
        roughness=1e6,
        slip=-1e6,
        tilt_variance=float("inf"),
        odom_error=float("nan"),
        slope_est=1e9,
        contact_uncertainty=-1e9,
    )
    typical = TerrainCondition(
        roughness=0.8, slip=0.6, tilt_variance=0.2,
        odom_error=0.3, slope_est=1.0, contact_uncertainty=0.4,
    )
    for condition in (TerrainCondition(), extreme, typical):
        b = adapter.bias(condition)
        assert math.isfinite(b)
        assert -adapter.max_bias <= b <= adapter.max_bias
    assert adapter.bias(TerrainCondition()) == 0.0


def test_theta_is_read_only_copy():
    adapter = OnlineTerrainAdapter(SimConfig())
    view = adapter.theta
    view[0] = 99.0
    assert adapter.theta[0] == 0.0


def test_identical_update_sequences_are_deterministic_and_reset_restores_state():
    cfg = SimConfig()
    a = OnlineTerrainAdapter(cfg)
    b = OnlineTerrainAdapter(cfg)

    # Capture the true constructor state BEFORE any updates. reset() restores
    # this initial state (zero theta, P0 = I/ridge), not the learned state held
    # after the determinism sequence below.
    initial_theta = a.theta.copy()
    initial_cov = a.covariance.copy()
    np.testing.assert_array_equal(initial_theta, np.zeros(6))
    np.testing.assert_allclose(initial_cov, np.eye(6) / 1e-2)

    sequence = [
        (TerrainCondition(roughness=0.7, slip=0.4, slope_est=0.5), 0.25),
        (TerrainCondition(roughness=0.2, slip=0.9, contact_uncertainty=0.3), -0.10),
        (TerrainCondition(tilt_variance=0.6, odom_error=0.5), 0.40),
    ]
    for condition, residual in sequence:
        assert a.update(condition, residual) == b.update(condition, residual)
    np.testing.assert_allclose(a.theta, b.theta)
    np.testing.assert_allclose(a.covariance, b.covariance)

    learned_theta = a.theta.copy()
    a.update(sequence[0][0], 0.9)
    assert not np.allclose(a.theta, learned_theta)

    a.reset()
    np.testing.assert_allclose(a.theta, initial_theta)
    np.testing.assert_allclose(a.covariance, initial_cov)
    assert a.bias(TerrainCondition()) == 0.0


def test_non_finite_residual_and_condition_are_ignored():
    adapter = OnlineTerrainAdapter(SimConfig())
    condition = TerrainCondition(roughness=0.7, slip=0.4, slope_est=0.5)
    adapter.update(condition, 0.25)
    theta_before = adapter.theta.copy()
    cov_before = adapter.covariance.copy()

    for bad in (float("nan"), float("inf"), float("-inf")):
        result = adapter.update(condition, bad)
        assert math.isfinite(result)
        np.testing.assert_allclose(adapter.theta, theta_before)
        np.testing.assert_allclose(adapter.covariance, cov_before)

    bad_condition = TerrainCondition(
        roughness=float("nan"), slip=float("inf"),
        tilt_variance=0.2, odom_error=float("nan"),
        slope_est=float("nan"), contact_uncertainty=0.1,
    )
    result = adapter.update(bad_condition, 0.5)
    assert math.isfinite(result)
    np.testing.assert_allclose(adapter.theta, theta_before)
    np.testing.assert_allclose(adapter.covariance, cov_before)


def test_speed_bias_target_is_bounded_and_increases_with_risk():
    flat = TerrainCondition()
    mild = TerrainCondition(roughness=0.2, slip=0.1, slope_est=0.1)
    severe = TerrainCondition(
        roughness=0.9, slip=0.8, slope_est=1.4, contact_uncertainty=0.7
    )
    assert speed_bias_target(flat) == 0.0
    assert 0.0 < speed_bias_target(mild) < speed_bias_target(severe) <= 1.0


def test_update_from_target_drives_bias_toward_terrain_safe_target():
    adapter = OnlineTerrainAdapter(SimConfig())
    hard = TerrainCondition(roughness=0.9, slip=0.8, slope_est=1.2)
    target = speed_bias_target(hard)
    for _ in range(200):
        adapter.update_from_target(hard)
    assert abs(adapter.bias(hard) - target) < 0.05


def test_adaptation_beats_no_adaptation_on_explicit_synthetic_mapping():
    """Synthetic surrogate evidence, NOT experimental or paper data.

    Explicit mapping under test: target(c) = clip(W . c.as_vector(), 0, 1) with
    W = [0.35, 0.30, 0.05, 0.05, 0.20, 0.05] in as_vector() order. This linear
    surrogate of the physically motivated slow-down target is chosen so a
    linear RLS model can represent it exactly. The 'residual' fed to update is
    the innovation target(c) - bias(c), i.e. a synthetic stand-in for a measured
    slip/heading error. The baseline is an untouched adapter (theta = 0).
    """

    weights = np.array([0.35, 0.30, 0.05, 0.05, 0.20, 0.05], dtype=float)

    def synthetic_target(condition: TerrainCondition) -> float:
        return float(np.clip(np.dot(weights, condition.as_vector()), 0.0, 1.0))

    rng = np.random.default_rng(12345)
    train = _sample_conditions(rng, 400)
    evaluate = _sample_conditions(rng, 100)

    adapted = OnlineTerrainAdapter(SimConfig())
    baseline = OnlineTerrainAdapter(SimConfig())
    for condition in train:
        innovation = synthetic_target(condition) - adapted.bias(condition)
        adapted.update(condition, innovation)

    mse_adapted = float(
        np.mean([(adapted.bias(c) - synthetic_target(c)) ** 2 for c in evaluate])
    )
    mse_baseline = float(
        np.mean([(baseline.bias(c) - synthetic_target(c)) ** 2 for c in evaluate])
    )

    assert mse_adapted < mse_baseline
    assert mse_adapted < 0.25 * mse_baseline
    assert mse_adapted < 1e-2


def test_legacy_predict_unchanged_and_adapter_bias_added_before_mapping():
    cfg = ModelConfig(ltc_units=8, dense1=6, dense2=4)
    model = NumpyLTCNet(cfg, seed=7)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, cfg.seq_len, cfg.n_features))

    legacy = model.predict(x)
    np.testing.assert_array_equal(model.predict(x, None, None), legacy)
    np.testing.assert_array_equal(model.predict(x, TerrainCondition(), None), legacy)
    np.testing.assert_array_equal(model.predict(x, None, OnlineTerrainAdapter(SimConfig())), legacy)
    np.testing.assert_array_equal(model.predict(x), legacy)

    adapter = OnlineTerrainAdapter(SimConfig())
    condition = TerrainCondition(roughness=0.5, slip=0.3, slope_est=0.6)
    for _ in range(50):
        adapter.update(condition, 0.4)
    bias_value = adapter.bias(condition)
    assert bias_value != 0.0

    np.testing.assert_allclose(
        model.predict(x, condition, adapter), legacy + bias_value
    )
    single = x[0]
    np.testing.assert_allclose(
        model.predict(single, condition, adapter),
        model.predict(single) + bias_value,
    )
