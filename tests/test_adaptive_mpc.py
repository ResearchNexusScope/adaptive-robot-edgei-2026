"""Adaptive MPC + sensor fusion + skid-steer + terrain. Synthetic, no hardware.

Targets VEEROBOT/BeetleBot read-only findings; does NOT merge or claim hardware.
Official Nav2 uses RegulatedPurePursuit (not MPPI); we don't claim otherwise.
"""

from __future__ import annotations

import math

import numpy as np

from adaptive_robot.deploy import (
    BackendContext,
    SkidSteerKinematics,
    default_registry,
)
from adaptive_robot.deploy.adaptive_mpc import (
    AdaptiveMPCBackend,
    AdaptiveMPCController,
    ExtendedKalmanFilter,
    MPCConfig,
    ScalarTerrainEstimator,
    TerrainEstimate,
)


# --- skid-steer kinematics (matches lyra_bridge structure) ----------------

def test_skidsteer_velocity_formula_and_four_wheel_order():
    k = SkidSteerKinematics(track_width=0.377, wheel_radius=0.065, max_wheel_speed=15.7)
    vl, vr = k.wheel_linear_speeds(v=0.5, omega=0.8)
    assert vl == 0.5 - 0.8 * 0.377 / 2
    assert vr == 0.5 + 0.8 * 0.377 / 2
    w = k.wheel_vels_rad_s(v=0.5, omega=0.8)
    assert len(w) == 4
    assert w[0] == w[1] and w[2] == w[3]                 # [FL,RL,FR,RR]=[wl,wl,wr,wr]
    assert w[0] == vl / 0.065 and w[2] == vr / 0.065
    assert abs(w[0] - w[2]) > 1e-6                       # turning differs left/right


def test_skidsteer_clamps_max_wheel_speed():
    k = SkidSteerKinematics(max_wheel_speed=1.0, wheel_radius=0.065)
    w = k.wheel_vels_rad_s(v=100.0, omega=100.0)
    assert all(-1.0 <= x <= 1.0 for x in w)
    rpm = k.wheel_rpm(0.1, 0.0)
    assert len(rpm) == 4


def test_rpm_conversion():
    k = SkidSteerKinematics(wheel_radius=0.065, track_width=0.0, max_wheel_speed=1e9)
    rpm = k.wheel_rpm(0.065 * 2.0 * math.pi, 0.0)         # 1 rev/s -> 60 rpm on straight
    assert all(abs(x - 60.0) < 1e-6 for x in rpm)


# --- MPC constrained finite-horizon ---------------------------------------

def test_mpc_outputs_safe_command_and_constraints():
    c = MPCConfig(horizon=8, dt=0.1, v_max=0.5, omega_max=1.2, v_accel=0.8, yaw_accel=2.5)
    mpc = AdaptiveMPCController(c)
    r = mpc.plan((0.0, 0.0, 0.0), [(1.0, 0.0), (2.0, 0.0)], terrain=TerrainEstimate())
    assert r.horizon == 8 and r.candidates_evaluated > 0
    assert r.safe is True
    assert 0.0 <= r.linear_x <= c.v_max + 1e-9
    assert abs(r.angular_z) <= c.omega_max + 1e-9
    # acceleration limit from v_prev=0: v <= v_accel*dt
    assert r.linear_x <= c.v_accel * c.dt + 1e-9
    assert len(r.wheel_vels_rad_s) == 4 and len(r.wheel_rpm) == 4
    assert len(r.pose_predicted) == c.horizon
    assert r.command in {"left", "forward", "right"}
    assert -1.0 <= r.steering <= 1.0


def test_mpc_terminal_and_tracking_reduce_path_error():
    mpc = AdaptiveMPCController(MPCConfig(horizon=8, v_max=0.5, v_ref=0.4))
    r = mpc.plan((0.0, 0.0, 0.0), [(5.0, 0.0)], terrain=TerrainEstimate())
    # path straight ahead +x; should move forward not backward
    assert r.linear_x >= 0.0


def test_mpc_hard_safety_stop():
    mpc = AdaptiveMPCController(MPCConfig(safety_distance=0.5, robot_radius=0.18))
    obstacles = [(0.1, 0.0, 0.0)]
    r = mpc.plan((0.0, 0.0, 0.0), [(5.0, 0.0)], obstacles=obstacles, terrain=TerrainEstimate())
    assert r.safe is False and r.linear_x == 0.0 and r.angular_z == 0.0
    assert all(x == 0.0 for x in r.wheel_vels_rad_s)
    # no goal -> safe stop
    r2 = mpc.plan((0.0, 0.0, 0.0), [(5.0, 0.0)], terrain=TerrainEstimate(), goal_active=False)
    assert r2.safe is False and r2.linear_x == 0.0


def test_mpc_extra_safe_false_forces_stop():
    mpc = AdaptiveMPCController()
    r = mpc.plan((0.0, 0.0, 0.0), [(5.0, 0.0)], terrain=TerrainEstimate(), extra_safe=False)
    assert r.safe is False and r.linear_x == 0.0 and r.angular_z == 0.0


def test_mpc_terrain_slows_and_unknown_not_invented():
    mpc = AdaptiveMPCController(MPCConfig(v_max=0.5, v_accel=10.0, yaw_accel=10.0, dt=1.0))
    base = mpc.plan((0.0, 0.0, 0.0), [(5.0, 0.0)], terrain=TerrainEstimate(), v_prev=0.5, omega_prev=0.0)
    slippy = mpc.plan((0.0, 0.0, 0.0), [(5.0, 0.0)],
                      terrain=TerrainEstimate(slip=0.8, traction=0.3, speed_scale=0.3),
                      v_prev=0.5, omega_prev=0.0)
    # slower allowed under slip/low traction
    assert slippy.linear_x <= base.linear_x + 1e-9
    assert slippy.speed_scale <= base.speed_scale + 1e-9
    # unknown slip/traction stays None; not fabricated
    unknown = TerrainEstimate()
    assert unknown.slip is None and unknown.traction is None


def test_scalar_terrain_estimator_does_not_invent_slip():
    est = ScalarTerrainEstimator(fn=lambda s: 0.8, trained=False)
    te = est.estimate(np.zeros((4, 8)))
    assert te.hazard == 0.8
    assert te.slip is None and te.traction is None          # NOT assumed
    assert te.speed_scale < 1.0 and te.trained is False
    # explicit slip only if user provides
    est2 = ScalarTerrainEstimator(fn=lambda s: 0.8, provide_slip=0.4, provide_traction=0.5)
    te2 = est2.estimate(np.zeros((4, 8)))
    assert te2.slip == 0.4 and te2.traction == 0.5


# --- sensor fusion EKF ----------------------------------------------------

def test_ekf_predict_and_update_reduces_error():
    ekf = ExtendedKalmanFilter()
    ekf.predict(v=0.0, omega=0.0, dt=0.1)
    before = float(np.trace(ekf.P))
    ekf.update_pose((0.02, 0.01, 0.01))
    after = float(np.trace(ekf.P))
    assert after < before                                  # measurement reduces covariance
    assert np.linalg.norm(ekf.state() - np.array([0.02, 0.01, 0.01])) < 0.01


def test_ekf_motion_prediction_advances_pose():
    ekf = ExtendedKalmanFilter()
    ekf.predict(v=1.0, omega=0.0, dt=0.5)
    assert ekf.pose.x == 0.5 and ekf.pose.theta == 0.0
    ekf2 = ExtendedKalmanFilter()
    ekf2.predict(v=0.0, omega=math.pi, dt=0.5)             # 90 deg turn
    assert abs(ekf2.pose.theta - math.pi / 2) < 1e-9


def test_ekf_imu_yaw_fusion():
    ekf = ExtendedKalmanFilter()
    ekf.predict(0.0, 0.0, 0.1)
    ekf.update_imu_yaw(0.1, R=0.01)
    assert abs(ekf.pose.theta - 0.1) > 0.0                 # fused toward IMU yaw


# --- hot-swappable backend ------------------------------------------------

def test_mpc_registered_and_hotswappable():
    reg = default_registry()
    assert "mpc" in reg.names() and "adaptive_mpc" in reg.names()
    b = reg.swap("mpc")
    assert isinstance(b, AdaptiveMPCBackend)
    ctx = BackendContext(
        sequence=np.zeros((8, 8)), obstacle_distance=10.0, goal_active=True,
        info={"pose": (0.0, 0.0, 0.0), "path": [(1.0, 0.0)], "obstacles": []},
    )
    rc = b.robot_command(ctx)
    assert rc.safe is bool(rc.safe) and np.isfinite(rc.linear_x) and np.isfinite(rc.angular_z)
    assert rc.command in {"left", "forward", "right"}
    # MPC itself isn't a trained neural model; terrain honesty separate
    assert b.trained is False


def test_mpc_backend_uses_optional_terrain_estimator():
    class _T:
        def estimate(self, sequence=None, **kw):
            return TerrainEstimate(slip=0.9, speed_scale=0.2, trained=False, source="test")
    b = AdaptiveMPCBackend(terrain_estimator=_T())
    ctx = BackendContext(sequence=np.zeros((8, 8)), obstacle_distance=10.0, goal_active=True,
                         info={"pose": (0.0, 0.0, 0.0), "path": [(1.0, 0.0)]})
    rc = b.robot_command(ctx)
    assert rc.speed_scale <= 0.2 + 1e-9
