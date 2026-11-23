"""Runtime evidence for D-021 (terrain-conditioned wheel commands).

These are real controller/adapter executions, not synthetic plots or paper
numbers. The golden values in ``test_legacy_path_is_bit_identical`` were taken
from the pre-D-021 controller on fixed inputs and are regression anchors, not
invented data.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from adaptive_robot.config import SimConfig
from adaptive_robot.sim import adaptive as adaptive_module
from adaptive_robot.sim.adaptive import OnlineTerrainAdapter, speed_bias_target
from adaptive_robot.sim.controller import DriveController, WheelCommands
from adaptive_robot.sim.protocol import TerrainCondition


def _inputs(**overrides: object) -> dict:
    """Fixed controller inputs; only terrain conditioning varies per test."""

    values = dict(
        heading_error=0.1,
        path_error=0.05,
        roughness=0.6,
        slip=0.2,
        tilt=0.1,
        tilt_rate=0.0,
        y_pred=0.55,
    )
    values.update(overrides)
    return values


def _risky() -> TerrainCondition:
    """High traction/slope risk: target weight sum 0.35 + 0.30 + 0.20 = 0.85."""

    return TerrainCondition(
        roughness=1.0,
        slip=1.0,
        tilt_variance=0.0,
        odom_error=0.0,
        slope_est=math.pi / 2.0,  # as_vector normalises to 1.0
        contact_uncertainty=0.0,
    )


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, (54.68319999999999, 87.83680000000001, 0.1800000000000001,
              "balance", "forward")),
        ({"adaptive": False}, (66.08, 73.92, 0.07999999999999999,
                               "balance", "forward")),
        ({"front_min": 0.3, "left_min": 0.4, "right_min": 2.0},
         (58.410098, 28.527102000000003, -0.43, "balance", "forward")),
        ({"adaptive": False, "front_min": 0.3, "left_min": 0.4, "right_min": 2.0},
         (66.08, 73.92, 0.03624999999999999, "balance", "forward")),
    ],
)
def test_legacy_path_is_bit_identical(overrides: dict, expected: tuple) -> None:
    """(a) No condition/adapter means the exact pre-D-021 command."""

    controller = DriveController()
    inputs = _inputs(**overrides)
    legacy = controller.compute(**inputs)
    left, right, correction, mode, command = expected
    assert legacy == WheelCommands(
        left_rpm=left, right_rpm=right, correction=correction,
        mode=mode, command=command,
    )

    # Explicit None arguments are the same legacy path.
    assert controller.compute(**inputs, condition=None, adapter=None) == legacy

    # Supplying only one of the two arguments must also stay legacy and must
    # not mutate the adapter (the conditioning branch needs BOTH arguments).
    adapter = OnlineTerrainAdapter(SimConfig())
    theta_before = adapter.theta.copy()
    condition = _risky()
    assert controller.compute(**inputs, condition=condition, adapter=None) == legacy
    assert controller.compute(**inputs, condition=None, adapter=adapter) == legacy
    np.testing.assert_array_equal(adapter.theta, theta_before)


def test_high_risk_terrain_lowers_wheel_rpm() -> None:
    """(b) Positive adapter bias is applied with a negative sign to speed."""

    controller = DriveController()
    inputs = _inputs()
    flat = controller.compute(
        **inputs,
        condition=TerrainCondition(),
        adapter=OnlineTerrainAdapter(SimConfig()),
    )

    risky_condition = _risky()
    risky_adapter = OnlineTerrainAdapter(SimConfig())
    risky_adapter.update_from_target(risky_condition)
    assert risky_adapter.bias(risky_condition) > 0.5  # real learned demand

    risky = controller.compute(
        **inputs, condition=risky_condition, adapter=risky_adapter
    )
    assert risky.left_rpm < flat.left_rpm
    assert risky.right_rpm < flat.right_rpm
    # A naive positive pass-through would raise RPM; assert the opposite.
    assert risky.left_rpm < controller.compute(**inputs).left_rpm
    assert risky.right_rpm < controller.compute(**inputs).right_rpm


@pytest.mark.parametrize(
    "condition",
    [
        _risky(),
        TerrainCondition(
            roughness=1e6, slip=-1e6, tilt_variance=float("inf"),
            odom_error=float("nan"), slope_est=1e9,
            contact_uncertainty=-1e9,
        ),
        TerrainCondition(
            roughness=1.0, slip=1.0, tilt_variance=1.0,
            odom_error=1.0, slope_est=1e9, contact_uncertainty=1.0,
        ),
    ],
)
def test_extreme_conditions_stay_finite_and_within_motor_bounds(
    condition: TerrainCondition,
) -> None:
    """(c) Neutral inputs isolate base RPM, which the controller clips to [18, 140]."""

    controller = DriveController()
    adapter = OnlineTerrainAdapter(SimConfig())
    inputs = _inputs(
        heading_error=0.0, path_error=0.0, roughness=0.5, slip=0.0,
        tilt=0.0, tilt_rate=0.0, y_pred=0.5,
    )
    for _ in range(20):
        wheels = controller.compute(**inputs, condition=condition, adapter=adapter)
        assert math.isfinite(wheels.left_rpm)
        assert math.isfinite(wheels.right_rpm)
        assert math.isfinite(wheels.correction)
        assert wheels.left_rpm == pytest.approx(wheels.right_rpm)
        assert 18.0 <= wheels.left_rpm <= 140.0
        assert 18.0 <= wheels.right_rpm <= 140.0


def test_compute_updates_adapter_and_exercises_speed_bias_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(d) Production compute calls update_from_target -> speed_bias_target."""

    calls: list[TerrainCondition] = []
    real_target = adaptive_module.speed_bias_target

    def counted(condition: TerrainCondition) -> float:
        calls.append(condition)
        return real_target(condition)

    monkeypatch.setattr(adaptive_module, "speed_bias_target", counted)

    condition = _risky()
    controller = DriveController()
    adapter = OnlineTerrainAdapter(SimConfig())
    assert real_target(condition) > 0.0  # genuine, risk-dependent target

    before = adapter.theta.copy()
    biases = []
    for _ in range(5):
        wheels = controller.compute(**_inputs(), condition=condition, adapter=adapter)
        assert math.isfinite(wheels.left_rpm) and math.isfinite(wheels.right_rpm)
        biases.append(adapter.bias(condition))

    after = adapter.theta.copy()
    assert len(calls) == 5
    assert all(call is condition for call in calls)
    assert not np.array_equal(before, after), "adapter state must change with observations"
    assert biases[0] > 0.0
    assert biases[-1] >= biases[0]
    assert all(0.0 <= value <= adapter.max_bias for value in biases)


def test_low_risk_condition_causes_little_slowdown() -> None:
    """(e) Zero risk is a no-op; mild risk is a small, bounded reduction."""

    controller = DriveController()
    inputs = _inputs()
    legacy = controller.compute(**inputs)
    flat = controller.compute(
        **inputs,
        condition=TerrainCondition(),
        adapter=OnlineTerrainAdapter(SimConfig()),
    )
    assert flat == legacy

    mild = TerrainCondition(roughness=0.02, slip=0.01, slope_est=0.02)
    mild_adapter = OnlineTerrainAdapter(SimConfig())
    assert 0.0 < speed_bias_target(mild) < 0.05
    mild_wheels = controller.compute(**inputs, condition=mild, adapter=mild_adapter)
    assert mild_wheels.left_rpm < legacy.left_rpm
    assert mild_wheels.right_rpm < legacy.right_rpm
    assert mild_wheels.left_rpm >= 0.97 * legacy.left_rpm
    assert mild_wheels.right_rpm >= 0.97 * legacy.right_rpm


def test_gym_holds_one_adapter_per_episode_and_reports_its_bias() -> None:
    """Integration: TerrainGym exposes a real, bounded adapter bias scalar."""

    from adaptive_robot.sim.gym import TerrainGym

    cfg = SimConfig(
        seed=5, grid_size=12.0, resolution=0.20, lidar_rays=8,
        max_steps=8, slam_update_every=2, terrain_amplitude=0.8,
        terrain_seed=3, rollover_tilt=1.5,
    )
    gym = TerrainGym(cfg, "hills")
    observation = gym.reset(seed=7, family="hills")
    assert observation.shape == (gym.observation_size,)
    adapter = gym._adapter  # type: ignore[attr-defined]
    assert isinstance(adapter, OnlineTerrainAdapter)

    for _ in range(3):
        _obs, _reward, _terminated, _truncated, info = gym.step()
        assert "adapter_bias" in info
        assert math.isfinite(info["adapter_bias"])
        assert -adapter.max_bias <= info["adapter_bias"] <= adapter.max_bias
    assert gym._adapter is adapter  # type: ignore[attr-defined]

    gym.reset(seed=7, family="hills")
    assert gym._adapter is not adapter  # type: ignore[attr-defined]
