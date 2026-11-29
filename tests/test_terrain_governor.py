"""Terrain-aware speed AND direction governor. No ROS, no hardware, no ML deps."""

from __future__ import annotations

import numpy as np

from adaptive_robot.deploy import (
    GovernorConfig,
    HysteresisLimiter,
    MotionResidual,
    TerrainPerception,
    combine_limits,
    compute_motion_residual,
    limit_twist,
    speed_limit_for_nav2,
)

LABELS = ["tiles", "grass", "gravel", "rough"]


def test_conservative_terrain_table():
    cfg = GovernorConfig()
    assert cfg.ceiling_for("tiles")[0] > cfg.ceiling_for("grass")[0] > cfg.ceiling_for("gravel")[0]
    assert cfg.ceiling_for("unknown") == (0.10, 0.50)
    # direction ceiling also changes by terrain
    assert cfg.ceiling_for("tiles")[1] > cfg.ceiling_for("gravel")[1]


def test_perception_confidence_and_stale():
    cfg = GovernorConfig()
    p = TerrainPerception.from_array(LABELS, [0.9, 0.05, 0.03, 0.02], config=cfg)
    assert p.label == "tiles" and p.confidence > 0.8
    low = TerrainPerception.from_array(LABELS, [0.3, 0.25, 0.25, 0.2], config=cfg)
    assert low.label == "unknown"
    stale = TerrainPerception.from_array(LABELS, [0.9, 0.05, 0.03, 0.02], stale=True, config=cfg)
    assert stale.label == "unknown" and stale.stale is True
    assert TerrainPerception.from_array([], []).label == "unknown"


def test_motion_residual_missing_not_invented():
    r = compute_motion_residual(commanded_v=0.3, commanded_w=0.5,
                                measured_v=0.1, measured_w=None)
    assert r.valid and np.isclose(r.speed_residual, -0.2) and r.omega_residual is None
    assert np.isclose(r.disturbance, 0.2)
    none = compute_motion_residual(commanded_v=0.3, commanded_w=0.5,
                                   measured_v=float("nan"), measured_w=None)
    assert none.valid is False and none.disturbance == 0.0


def test_combine_limits_reduces_both_speed_and_direction():
    cfg = GovernorConfig()
    p = TerrainPerception.from_array(LABELS, [0.9, 0.05, 0.03, 0.02], config=cfg)
    clean = MotionResidual(valid=False)
    slip = MotionResidual(speed_residual=0.15, omega_residual=0.35, valid=True)
    base = combine_limits(p, clean, cfg)
    disturbed = combine_limits(p, slip, cfg)
    assert disturbed.disturbance > 0.5
    assert disturbed.speed_ceiling < base.speed_ceiling
    assert disturbed.omega_ceiling < base.omega_ceiling   # direction also adapted
    assert "label=tiles" in base.reason


def test_unsafe_forces_stop_not_speed_zero_message():
    cfg = GovernorConfig()
    p = TerrainPerception.from_array(LABELS, [0.9, 0.05, 0.03, 0.02], config=cfg)
    res = combine_limits(p, MotionResidual(valid=False), cfg, obstacle_clear=False)
    assert res.safe_stop and res.speed_ceiling == 0.0 and res.omega_ceiling == 0.0


def test_hysteresis_reduce_fast_increase_slow():
    cfg = GovernorConfig()
    h = HysteresisLimiter(cfg)
    v0, w0 = h.v_cap, h.w_cap
    # big reduction in one 0.05s tick
    h.update(type("L", (), {"speed_ceiling": 0.05, "omega_ceiling": 0.1})(), dt=0.05)
    assert h.v_cap < v0 and h.w_cap < w0
    low_v, low_w = h.v_cap, h.w_cap
    # increase is slow/rate-limited
    h.update(type("L", (), {"speed_ceiling": 0.3, "omega_ceiling": 1.2})(), dt=0.05)
    assert h.v_cap - low_v <= cfg.max_linear_accel * 0.05 + 1e-9
    assert h.w_cap - low_w <= cfg.max_angular_accel * 0.05 + 1e-9
    assert h.v_cap < 0.3


def test_limit_twist_caps_speed_and_direction():
    cfg = GovernorConfig()
    c = limit_twist(0.4, 1.5, v_cap=0.18, w_cap=0.5, dt=1.0, config=cfg)
    assert c.linear_x <= 0.18 and abs(c.angular_z) <= 0.5
    assert c.speed_limit_msg >= cfg.min_publishable_speed_limit
    assert c.safe_stop is False


def test_limit_twist_safe_stop_zero_but_speed_limit_nonzero():
    cfg = GovernorConfig()
    c = limit_twist(0.3, 0.4, v_cap=0.0, w_cap=0.0, safe_stop=True, config=cfg)
    assert c.linear_x == 0.0 and c.angular_z == 0.0 and c.safe_stop is True
    assert c.speed_limit_msg > 0.0     # Nav2 0.0 would mean NO restriction


def test_nav2_speed_limit_never_zero():
    assert speed_limit_for_nav2(0.0) > 0.0
    assert speed_limit_for_nav2(0.25) >= 0.25


def test_terrain_vision_missing_artifacts_reports_honestly():
    from adaptive_robot.deploy.terrain_vision import TerrainClassifier, DEFAULT_MODEL_ID, DEFAULT_EMBED_DIM
    assert DEFAULT_MODEL_ID == "facebook/dinov2-small" and DEFAULT_EMBED_DIM == 384
    try:
        TerrainClassifier("/nonexistent_terrain_artifacts")
    except FileNotFoundError as exc:
        assert "classifier.joblib" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")
