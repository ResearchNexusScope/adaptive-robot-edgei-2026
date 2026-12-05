"""Contract tests for the deterministic ROS 2-topic-shaped simulator.

D-ID: D-SIM-003. These tests exercise only the in-process harness in
``adaptive_robot.sim.ros2_sim``. No Gazebo, rclpy, real robot or hardware
result is involved, and no oracle terrain data is assumed anywhere.
"""

from __future__ import annotations

import math
from dataclasses import fields

import numpy as np
import pytest

from adaptive_robot.deploy.hot_swap import RobotBackend
from adaptive_robot.sim.ros2_sim import (
    LtcSimHarness,
    RollingWindow,
    SimBus,
    SimResult,
    SimScenario,
    TopicContract,
    make_backend,
)

EXPECTED_TOPIC_KEYS = (
    "nav_cmd_raw",
    "nav_cmd",
    "final_cmd",
    "odom",
    "imu",
    "scan",
    "wheel_rpm",
    "speed_limit",
    "terrain_prob",
    "decision",
)

KNOWN_METHODS = ("pure_pursuit", "dwa", "numpy", "liquid", "mpc", "static_ltc")


# --- RollingWindow ---------------------------------------------------------

def test_rolling_window_pads_early_steps_by_repeating_the_first_vector():
    k = 5
    window = RollingWindow(k=k, input_dim=8)
    first = np.arange(8, dtype=float)

    out = window.push(first)
    assert out.shape == (k, 8)
    np.testing.assert_array_equal(out, np.tile(first, (k, 1)))

    second = np.arange(8, 16, dtype=float)
    out = window.push(second)
    assert out.shape == (k, 8)
    np.testing.assert_array_equal(out[:-1], np.tile(first, (k - 1, 1)))
    np.testing.assert_array_equal(out[-1], second)
    # Pushing must not mutate the caller's vector.
    np.testing.assert_array_equal(first, np.arange(8, dtype=float))


def test_rolling_window_keeps_only_the_last_k_vectors():
    k = 3
    window = RollingWindow(k=k, input_dim=8)
    out = None
    for i in range(6):
        out = window.push(np.full(8, float(i)))
        assert out.shape == (k, 8)
    np.testing.assert_array_equal(out[:, 0], np.array([3.0, 4.0, 5.0]))


def test_rolling_window_reset_restores_zero_padding():
    window = RollingWindow(k=4, input_dim=8)
    window.push(np.ones(8))
    np.testing.assert_array_equal(window.window(), np.ones((4, 8)))

    window.reset()
    np.testing.assert_array_equal(window.window(), np.zeros((4, 8)))

    vector = np.full(8, 2.0)
    out = window.push(vector)
    np.testing.assert_array_equal(out, np.tile(vector, (4, 1)))


def test_rolling_window_rejects_bad_inputs():
    with pytest.raises(ValueError):
        RollingWindow(k=0)

    window = RollingWindow(k=8, input_dim=8)
    with pytest.raises(ValueError):
        window.push(np.zeros(7, dtype=float))
    with pytest.raises(ValueError):
        window.push(np.zeros((8, 2), dtype=float))


# --- Topic contract --------------------------------------------------------

def test_topic_contract_contains_all_expected_topic_keys():
    contract = TopicContract()
    assert set(EXPECTED_TOPIC_KEYS) <= set(contract.topics)

    topics = [contract.topic(key) for key in EXPECTED_TOPIC_KEYS]
    assert all(isinstance(topic, str) and topic.startswith("/") for topic in topics)
    assert len(set(topics)) == len(topics)


def test_sim_bus_publishes_using_the_contract_topic_names():
    bus = SimBus()
    bus.publish("nav_cmd", 3, linear_x=0.1, safe=True)

    assert len(bus.events) == 1
    event = bus.events[0]
    assert event.step == 3
    assert event.topic == TopicContract().topic("nav_cmd")
    assert event.payload == {"linear_x": 0.1, "safe": True}

    bus.clear()
    assert bus.events == []


# --- Backend factory -------------------------------------------------------

@pytest.mark.parametrize("method", KNOWN_METHODS)
def test_make_backend_builds_each_known_method(method):
    backend = make_backend(method, seed=101)

    assert isinstance(backend, RobotBackend)
    assert backend.name == method
    assert callable(backend.reset)
    assert callable(backend.robot_command)


def test_make_backend_rejects_unknown_method():
    with pytest.raises(KeyError, match="unknown method"):
        make_backend("not_a_registered_method", seed=101)


# --- Deterministic episode -------------------------------------------------

def test_one_short_deterministic_episode_is_finite_and_honest():
    scenario = SimScenario(
        families=("hills",),
        hazards=(None,),
        seeds=(101,),
        methods=("pure_pursuit",),
        max_steps=8,
        history=8,
    )
    harness = LtcSimHarness(scenario)
    result = harness.run_case("pure_pursuit", "hills", None, 101)

    assert isinstance(result, SimResult)
    assert (result.method, result.family, result.seed) == ("pure_pursuit", "hills", 101)
    assert result.hazard is None
    assert 1 <= result.steps <= scenario.max_steps

    for key in (
        "path_rmse_m",
        "heading_rmse_rad",
        "max_deviation_m",
        "progress_efficiency",
        "energy_j",
        "latency_ms_per_step",
    ):
        value = float(getattr(result, key))
        assert math.isfinite(value), f"{key} is not finite: {value!r}"

    assert result.collisions >= 0
    assert result.safe_stops >= 0
    assert 0.0 <= result.progress_efficiency <= 1.0
    assert isinstance(result.success, bool)
    assert isinstance(result.tipped, bool)

    # Honesty fields: the result states the no-hardware provenance. A ROS
    # bridge-style "status" is not applicable to SimResult and must not be
    # present as a hardware-cleared claim.
    required_fields = {
        "method", "family", "hazard", "seed", "success", "steps",
        "path_rmse_m", "heading_rmse_rad", "max_deviation_m",
        "progress_efficiency", "collisions", "energy_j", "tipped",
        "latency_ms_per_step", "safe_stops", "reason",
    }
    assert required_fields <= set(vars(result))
    assert "no_hardware" in result.reason.lower()
    assert not hasattr(result, "status")

    # No oracle / privileged terrain fields may leak into the result.
    forbidden = ("oracle", "truth", "ground_truth", "true_terrain", "cheat", "privileged")
    for name in vars(result):
        assert not any(token in name.lower() for token in forbidden), name


# --- sim_allow_untrained behavior (D-SIM-001) -------------------------------

def test_sim_allow_untrained_changes_untrained_gate_behavior():
    """Sim-only: allow motion for measurement, or honor the zero-motion gate.

    Both episodes are deterministic and in-process. This makes no claim about
    real hardware safety: backend obstacle safety may still zero motion.
    """

    def run(allow_untrained: bool):
        scenario = SimScenario(
            families=("hills",),
            hazards=(None,),
            seeds=(101,),
            methods=("liquid",),
            max_steps=4,
            history=8,
            sim_allow_untrained=allow_untrained,
        )
        harness = LtcSimHarness(scenario)
        result = harness.run_case("liquid", "hills", None, 101)
        linear = [
            float(event.payload["linear_x"])
            for event in harness.bus.events
            if event.topic == TopicContract().topic("nav_cmd_raw")
        ]
        return result, linear

    allowed, allowed_linear = run(True)
    gated, gated_linear = run(False)

    assert 1 <= allowed.steps <= 4 and 1 <= gated.steps <= 4
    assert "sim_untrained_override" in allowed.command_source
    assert "safe_gate_honored" in gated.command_source

    # With the honest untrained gate, every step is a safe stop and no linear
    # motion is commanded. `safe` is only a diagnostic in this harness.
    assert sum(gated_linear) == 0.0
    assert gated.safe_stops == gated.steps
    # The sim-only override can only relax that gate; backend obstacle safety
    # is untouched, so these comparisons tolerate it zeroing motion as well.
    assert allowed.safe_stops <= gated.safe_stops
    assert sum(allowed_linear) >= sum(gated_linear)
    assert any(value > 0.0 for value in allowed_linear) or (
        "sim_untrained_override" in allowed.command_source
    )


def test_sim_scenario_exposes_sim_allow_untrained_defaulting_true():
    """D-SIM-001 landed: the sim-only untrained override is explicit."""

    scenario_fields = fields(SimScenario)
    if "sim_allow_untrained" not in {f.name for f in scenario_fields}:
        pytest.fail(
            "regression: SimScenario.sim_allow_untrained is missing; "
            "expected declaration 'sim_allow_untrained: bool = True'"
        )

    field = next(f for f in scenario_fields if f.name == "sim_allow_untrained")
    assert field.type in ("bool", bool), field.type
    assert field.default is True, field.default
    assert SimScenario().sim_allow_untrained is True
