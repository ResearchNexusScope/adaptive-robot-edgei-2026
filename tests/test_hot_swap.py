"""Hot-swappable model programs: one RobotCommand contract, swap by name.

ROS does not 'understand' a number; this defines the contract in code. No
training-superiority, no hardware, no claim Govind's branch is merged.
"""

from __future__ import annotations

import numpy as np

from adaptive_robot.config import ModelConfig
from adaptive_robot.core.model import NumpyLTCNet
from adaptive_robot.deploy import BackendContext, RobotCommand, default_registry
from adaptive_robot.deploy.hot_swap import (
    CallableBackend,
    DWABackend,
    GovindLTCBackend,
    LiquidBackend,
    NumpyLTCBackend,
)


def _seq(T=8, d=8, seed=0):
    return np.random.default_rng(seed).normal(size=(T, d))


def test_registry_lists_builtins_and_swaps_by_name():
    reg = default_registry()
    assert set(reg.names()) >= {"liquid", "numpy", "govind", "dwa", "callable"}
    b = reg.swap("liquid", seed=0, trained=False)
    assert isinstance(b, LiquidBackend)
    assert isinstance(reg.create("dwa"), DWABackend)


def test_unknown_backend_raises():
    try:
        default_registry().create("nope")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError")


def test_all_scalar_backends_same_robotcommand_contract():
    ctx = BackendContext(sequence=_seq(), obstacle_distance=10.0, goal_active=True)
    backends = [
        LiquidBackend.build(seed=0, trained=True),
        NumpyLTCBackend(model=NumpyLTCNet(ModelConfig()), trained=True),
        GovindLTCBackend(model=NumpyLTCNet(ModelConfig()), trained=True, name="govind"),
        CallableBackend(fn=lambda s: 0.5, trained=True, name="mine"),
    ]
    for b in backends:
        rc = b.robot_command(ctx)
        assert isinstance(rc, RobotCommand)
        assert rc.command in {"left", "forward", "right"}
        assert -1.0 <= rc.steering <= 1.0
        assert 0.0 <= (rc.y_unit or 0.0) <= 1.0
        assert isinstance(rc.safe, bool) and isinstance(rc.trained, bool)
        assert np.isfinite(rc.linear_x) and np.isfinite(rc.angular_z)


def test_govind_backend_is_honest_not_merged_not_genuine_liquid():
    b = GovindLTCBackend(model=NumpyLTCNet(ModelConfig()), name="govind")
    assert b.name == "govind"
    assert "NOT_genuine_liquid" in b.kind
    assert b.source == "feature/ltc-performance-improvement@a13e8e2"
    assert b.trained is False


def test_dwa_backend_classical_emits_speed_steering_not_scalar():
    d = DWABackend()
    assert d.name == "dwa" and d.trained is False
    assert "Fox" in d.citation and d.baseline.name == "dwa_dynamic_window"
    obs = np.zeros(19, dtype=float)
    obs[4] = 5.0  # min_lidar-ish; harmless
    rc = d.robot_command(BackendContext(obs=obs, info={}, obstacle_distance=10.0, goal_active=True))
    assert isinstance(rc, RobotCommand)
    assert rc.y_unit is None and rc.y_raw is None      # DWA isn't a [0,1] scalar model
    assert rc.command in {"left", "forward", "right"}
    assert -1.0 <= rc.steering <= 1.0
    assert np.isfinite(rc.linear_x) and np.isfinite(rc.angular_z)


def test_safety_independent_of_backend_and_model():
    d = DWABackend()
    obs = np.zeros(19, dtype=float)
    # obstacle too close / no goal / extra_safe False -> forced safe stop
    rc = d.robot_command(BackendContext(obs=obs, info={}, obstacle_distance=0.01,
                                        safety_distance=0.35, goal_active=True))
    assert rc.safe is False and rc.linear_x == 0.0 and rc.angular_z == 0.0
    rc2 = d.robot_command(BackendContext(obs=obs, info={}, obstacle_distance=10.0,
                                         goal_active=False))
    assert rc2.safe is False and rc2.linear_x == 0.0


def test_hot_swap_register_custom_program():
    reg = default_registry()
    reg.register("mine", lambda **kw: CallableBackend(fn=lambda s: 0.9, name="mine", **kw))
    b = reg.create("mine", trained=True)
    rc = b.robot_command(BackendContext(sequence=_seq(), obstacle_distance=10.0, goal_active=True))
    assert rc.y_raw == 0.9 and rc.y_unit == 0.9 and rc.command == "right"
