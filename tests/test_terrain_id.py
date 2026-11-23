"""Contract tests for the self-supervised TerrainIdentifier (D-013 carry-over).

Every condition is produced by the real TerrainIdentifier.update() path. The
tests stress mixed and degenerate observation windows and verify the producer
bounds declared in protocol.py, determinism and clean reset behaviour.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from adaptive_robot.config import SimConfig
from adaptive_robot.sim.protocol import InteractionObservation, TerrainCondition
from adaptive_robot.sim.terrain_id import TerrainIdentifier

_BOUNDS = {
    "roughness": (0.0, 1.0),
    "slip": (0.0, 1.0),
    "tilt_variance": (0.0, 1.0),
    "odom_error": (0.0, 1.0),
    "slope_est": (0.0, math.pi / 2.0),
    "contact_uncertainty": (0.0, 1.0),
}


def _config() -> SimConfig:
    return SimConfig(condition_window=8)


def _obs(**overrides: object) -> InteractionObservation:
    values = dict(
        commanded_speed=0.4,
        actual_speed=0.35,
        commanded_yaw_rate=0.10,
        actual_yaw_rate=0.08,
        roll=0.12,
        pitch=-0.09,
        odom_residual=0.05,
        local_slope=0.30,
        local_roughness=0.45,
        energy_j=6.0,
        dt=0.1,
    )
    values.update(overrides)
    return InteractionObservation(**values)  # type: ignore[arg-type]


def _assert_bounded(condition: TerrainCondition) -> None:
    fields = condition.asdict() if hasattr(condition, "asdict") else {
        name: getattr(condition, name) for name in _BOUNDS
    }
    assert set(fields) == set(_BOUNDS)
    for name, (low, high) in _BOUNDS.items():
        value = fields[name]
        assert isinstance(value, float)
        assert math.isfinite(value), name
        assert low <= value <= high, "%s = %r outside [%r, %r]" % (
            name, value, low, high
        )
    vector = condition.as_vector()
    assert vector.shape == (6,)
    assert np.isfinite(vector).all()
    assert (vector >= 0.0).all() and (vector <= 1.0).all()


def test_fresh_identifier_and_reset_give_all_zero_condition():
    identifier = TerrainIdentifier(_config())
    _assert_bounded(identifier.condition)
    assert identifier.condition == TerrainCondition()

    identifier.update(_obs())
    assert identifier.condition != TerrainCondition()

    identifier.reset()
    assert identifier.condition == TerrainCondition()
    _assert_bounded(identifier.condition)


def test_identical_sequences_give_identical_output():
    left = TerrainIdentifier(_config())
    right = TerrainIdentifier(_config())
    sequence = [
        _obs(commanded_speed=0.4, actual_speed=0.3, dt=0.1),
        _obs(commanded_speed=0.0, actual_speed=0.0, commanded_yaw_rate=0.0,
             actual_yaw_rate=0.0, dt=0.1),
        _obs(roll=0.5, pitch=-0.4, local_slope=0.9, local_roughness=0.8, dt=0.1),
        _obs(commanded_speed=0.55, actual_speed=0.10, energy_j=-3.0, dt=-1.0),
    ]
    for observation in sequence:
        left.update(observation)
        right.update(observation)

    assert left.condition == right.condition
    assert np.array_equal(left.condition.as_vector(), right.condition.as_vector())
    _assert_bounded(left.condition)


def test_fields_stay_bounded_over_mixed_and_extreme_windows():
    identifier = TerrainIdentifier(_config())
    moderate = _obs()
    extreme = _obs(
        commanded_speed=1e9,
        actual_speed=-1e9,
        commanded_yaw_rate=1e9,
        actual_yaw_rate=-1e9,
        roll=1e6,
        pitch=-1e6,
        odom_residual=1e9,
        local_slope=1e9,
        local_roughness=1e9,
        energy_j=1e9,
        dt=1e6,
    )
    long_slope = _obs(local_slope=1e5, local_roughness=-1e5, dt=0.1)
    zero_motion = _obs(commanded_speed=0.0, actual_speed=0.0,
                       commanded_yaw_rate=0.0, actual_yaw_rate=0.0, dt=0.1)
    negative = _obs(energy_j=-1e6, local_slope=-1e6, odom_residual=-1e6, dt=-5.0)

    window = [moderate, extreme, zero_motion, long_slope, negative, moderate]
    for _ in range(20):
        for observation in window:
            _assert_bounded(identifier.update(observation))


def test_degenerate_inputs_produce_finite_bounded_output():
    identifier = TerrainIdentifier(_config())
    degenerate = [
        _obs(commanded_speed=0.0, actual_speed=0.0, commanded_yaw_rate=0.0,
             actual_yaw_rate=0.0, roll=0.0, pitch=0.0, odom_residual=0.0,
             local_slope=0.0, local_roughness=0.0, energy_j=0.0, dt=0.0),
        _obs(commanded_speed=float("nan"), actual_speed=float("inf"),
             commanded_yaw_rate=float("nan"), actual_yaw_rate=float("-inf"),
             roll=float("nan"), pitch=float("inf"),
             odom_residual=float("nan"), local_slope=float("inf"),
             local_roughness=float("nan"), energy_j=float("inf"), dt=-1.0),
        _obs(commanded_speed=0.0, actual_speed=0.0, commanded_yaw_rate=0.0,
             actual_yaw_rate=0.0, roll=0.0, pitch=0.0, odom_residual=0.0,
             local_slope=0.0, local_roughness=0.0,
             energy_j=-50.0, dt=float("nan")),
    ]
    for observation in degenerate:
        _assert_bounded(identifier.update(observation))

    # Every observation in this window has zero motion, zero local sensing
    # evidence (NaN/inf sanitise to zero) and invalid energy/dt. With no
    # evidence to aggregate, the published condition must be exactly zero;
    # leaked fixture defaults would be real evidence and must fail here.
    assert identifier.condition == TerrainCondition()


def test_slope_est_is_normalised_in_the_condition_vector():
    identifier = TerrainIdentifier(_config())
    identifier.update(_obs(local_slope=math.pi / 4.0, local_roughness=0.5))
    condition = identifier.condition
    assert condition.slope_est == pytest.approx(math.pi / 4.0)
    assert condition.as_vector()[4] == pytest.approx(
        condition.slope_est / (math.pi / 2.0)
    )
