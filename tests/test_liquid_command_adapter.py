"""Tests for LiquidCommandAdapter: raw LTC float -> explicit robot semantics.

ROS 2 does not understand numbers; this adapter DEFINES the semantics in code.
No hardware, no training-superiority, no safety certification is implied.
"""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_robot.core.liquid import make_liquid_ltc
from adaptive_robot.deploy import CommandMapper, LiquidCommandAdapter, RobotCommand


def _seq(T=6, d=8, seed=0):
    return np.random.default_rng(seed).normal(size=(T, d))


def _adapter(**kw):
    net = make_liquid_ltc(input_dim=8, units=8, output_dim=1, seed=0, output_mode=kw.pop("output_mode", "tanh"))
    return LiquidCommandAdapter(net, **kw)


def test_raw_is_single_finite_float_last_step():
    a = _adapter()
    raw = a.raw(_seq())
    assert isinstance(raw, float) and np.isfinite(raw)
    # matches last-step model output
    out = a.model.forward(_seq(), reset=True)
    assert raw == pytest.approx(float(out[-1, 0]))


def test_raw_rejects_bad_shape_and_empty():
    a = _adapter()
    with pytest.raises(ValueError):
        a.raw(np.zeros((5, 3)))
    with pytest.raises(ValueError):
        a.raw(np.zeros((0, 8)))


def test_output_index_validated():
    net = make_liquid_ltc(input_dim=8, units=4, output_dim=2, seed=0)
    with pytest.raises(ValueError):
        LiquidCommandAdapter(net, output_index=5)


# --- explicit raw -> [0,1] semantics --------------------------------------

def test_to_unit_interval_tanh01():
    a = _adapter(output_mode="tanh", unit_mode="tanh01")
    assert a.to_unit_interval(-1.0) == pytest.approx(0.0)
    assert a.to_unit_interval(0.0) == pytest.approx(0.5)
    assert a.to_unit_interval(1.0) == pytest.approx(1.0)
    assert a.to_unit_interval(99.0) == pytest.approx(1.0)   # clamped
    assert a.to_unit_interval(-99.0) == pytest.approx(0.0)


def test_to_unit_interval_clip01_and_sigmoid():
    a = _adapter(output_mode="linear", unit_mode="clip01")
    assert a.to_unit_interval(0.7) == pytest.approx(0.7)
    assert a.to_unit_interval(2.0) == pytest.approx(1.0)
    assert a.to_unit_interval(-2.0) == pytest.approx(0.0)
    s = _adapter(output_mode="linear", unit_mode="sigmoid")
    assert s.to_unit_interval(0.0) == pytest.approx(0.5)
    assert s.to_unit_interval(100.0) == pytest.approx(1.0, abs=1e-6)


def test_auto_mode_matches_model_output_mode():
    tanh_ad = _adapter(output_mode="tanh", unit_mode="auto")
    assert tanh_ad.to_unit_interval(1.0) == pytest.approx(1.0)
    lin_ad = _adapter(output_mode="linear", unit_mode="auto")
    assert lin_ad.to_unit_interval(0.3) == pytest.approx(0.3)


def test_y_unit_in_range():
    a = _adapter()
    y = a.y_unit(_seq())
    assert 0.0 <= y <= 1.0


# --- CommandMapper paper Eq.18 --------------------------------------------

def test_command_thresholds_default_alpha_beta():
    a = _adapter(output_mode="linear", unit_mode="clip01")
    assert isinstance(a.mapper, CommandMapper)
    assert (a.mapper.alpha, a.mapper.beta) == (0.40, 0.60)
    # construct deterministic outputs by checking mapper directly on y_unit
    assert a.mapper.map(0.39) == "left"
    assert a.mapper.map(0.50) == "forward"
    assert a.mapper.map(0.61) == "right"
    assert a.mapper.steering(0.50) == pytest.approx(0.0)


def test_command_and_steering_methods():
    a = _adapter()
    seq = _seq()
    assert a.command(seq) in {"left", "forward", "right"}
    assert -1.0 <= a.steering(seq) <= 1.0
    assert a.command(seq) == a.mapper.map(a.y_unit(seq))


# --- full RobotCommand with independent safety ----------------------------

def test_robot_command_shape_and_honest_trained_default():
    a = _adapter()
    rc = a.robot_command(_seq(), obstacle_distance=10.0, goal_active=True)
    assert isinstance(rc, RobotCommand)
    assert rc.command in {"left", "forward", "right"}
    assert 0.0 <= rc.y_unit <= 1.0 and np.isfinite(rc.y_raw)
    assert rc.trained is False                 # honest default
    assert rc.safe is False                    # safe requires trained=True
    assert rc.linear_x == 0.0 and rc.angular_z == 0.0   # safe stop
    assert "Eq.18" in rc.semantic


def test_model_number_cannot_set_safe():
    a = _adapter(trained=True)
    # even a 'perfect' output cannot override safety inputs
    rc = a.robot_command(_seq(), obstacle_distance=0.01, safety_distance=0.35,
                         goal_active=True, extra_safe=True)
    assert rc.safe is False and rc.linear_x == 0.0 and rc.angular_z == 0.0
    assert rc.speed_scale <= 0.25


def test_safe_requires_goal_obstacle_clear_trained_and_extra_safe():
    a = _adapter(trained=True)
    good = a.robot_command(_seq(), obstacle_distance=10.0, safety_distance=0.35, goal_active=True)
    assert good.safe is True and good.linear_x >= 0.0
    assert a.robot_command(_seq(), obstacle_distance=10.0, goal_active=False).safe is False
    assert a.robot_command(_seq(), obstacle_distance=0.1, safety_distance=0.35, goal_active=True).safe is False
    assert a.robot_command(_seq(), obstacle_distance=10.0, goal_active=True, extra_safe=False).safe is False


def test_angular_uses_heading_correction_plus_steering_clip():
    a = _adapter(trained=True)
    rc = a.robot_command(_seq(), obstacle_distance=10.0, goal_active=True, heading_correction=5.0)
    # 5.0 + 0.4*steer clipped to +/-1.2
    assert rc.angular_z <= 1.2 + 1e-9


def test_fit_readout_to_unit_interval_target():
    # train readout toward a real [0,1] semantic target; honest readout-only
    rng = np.random.default_rng(0)
    net = make_liquid_ltc(8, 16, 1, seed=0, output_mode="linear", reversal=0.0)
    seqs = [rng.normal(size=(10, 8)) for _ in range(8)]
    tgts = [np.full((10, 1), 0.8) for _ in range(8)]
    net.fit_readout(seqs, tgts, ridge=1e-3)
    a = LiquidCommandAdapter(net, unit_mode="clip01", trained=True)
    assert 0.0 <= a.y_unit(seqs[0]) <= 1.0
