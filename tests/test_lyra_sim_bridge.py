"""Pure-helper tests for the synthetic lyra_sim_bridge plant (D-SIM-004).

The module is imported with the package directory inserted on sys.path, so no
ROS/rclpy installation is needed (its rclpy imports are try/except-wrapped).
These tests exercise ROS-free math only:

  * skid-steer (vx, wz) -> [FL, RL, FR, RR] wheel speeds and per-wheel clamp
  * body-velocity reconstruction from wheel speeds
  * scalar clamping and angle wrapping
  * ray-cast arena walls / circular obstacles and LaserScan range finiteness

No Gazebo, no rclpy, no real robot, no hardware actuation, no fabricated
measurement and no runtime ROS claim is involved.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_PACKAGE_DIR = (
    Path(__file__).resolve().parents[1]
    / "ros2"
    / "lyra_sim_bridge"
    / "lyra_sim_bridge"
)
if str(_PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_DIR))

import lyra_sim_bridge_node as sim  # noqa: E402

TRACK = 0.377
RADIUS = 0.065
MAX_SPEED = 15.7
ARENA = (-5.0, 5.0, -5.0, 5.0)


# --- scalar helpers ---------------------------------------------------------

def test_clamp_bounds_and_passthrough():
    assert sim.clamp(5.0, -1.0, 1.0) == 1.0
    assert sim.clamp(-5.0, -1.0, 1.0) == -1.0
    assert sim.clamp(0.25, -1.0, 1.0) == 0.25
    assert sim.clamp(0.0, 0.0, 0.0) == 0.0


@pytest.mark.parametrize(
    "angle, expected",
    [
        (0.0, 0.0),
        (math.pi + 0.1, -math.pi + 0.1),
        (-math.pi - 0.1, math.pi - 0.1),
    ],
)
def test_wrap_angle(angle, expected):
    assert sim.wrap_angle(angle) == pytest.approx(expected)


def test_wrap_angle_stays_in_half_open_interval():
    for angle in (-10.0, -math.pi, -0.1, 0.1, math.pi, 10.0, 100.0):
        wrapped = sim.wrap_angle(angle)
        assert -math.pi <= wrapped < math.pi


def test_yaw_to_quaternion_is_z_only_unit():
    for yaw in (0.0, 0.4, -1.2, math.pi):
        qx, qy, qz, qw = sim.yaw_to_quaternion(yaw)
        assert qx == 0.0
        assert qy == 0.0
        assert qz * qz + qw * qw == pytest.approx(1.0)


# --- skid-steer plant -------------------------------------------------------

def test_skid_steer_formula_and_wheel_order():
    vx, wz = 0.4, 0.5
    wheels = sim.skid_steer_wheel_rad_s(vx, wz, TRACK, RADIUS, MAX_SPEED)
    v_left = vx - 0.5 * wz * TRACK
    v_right = vx + 0.5 * wz * TRACK

    assert len(wheels) == 4
    # [FL, RL, FR, RR]: first two share the left speed, last two the right.
    assert wheels[0] == pytest.approx(v_left / RADIUS)
    assert wheels[1] == pytest.approx(v_left / RADIUS)
    assert wheels[2] == pytest.approx(v_right / RADIUS)
    assert wheels[3] == pytest.approx(v_right / RADIUS)
    assert wheels[0] < wheels[2]  # positive wz -> right wheels faster


def test_straight_command_gives_four_equal_wheels():
    wheels = sim.skid_steer_wheel_rad_s(0.2, 0.0, TRACK, RADIUS, MAX_SPEED)
    assert wheels[0] == wheels[1] == wheels[2] == wheels[3]
    assert wheels[0] == pytest.approx(0.2 / RADIUS)


def test_rotation_in_place_reverses_left_wheels():
    wheels = sim.skid_steer_wheel_rad_s(0.0, 1.0, TRACK, RADIUS, MAX_SPEED)
    assert wheels[0] < 0.0 < wheels[2]
    assert wheels[0] == pytest.approx(-0.5 * TRACK / RADIUS)
    assert wheels[2] == pytest.approx(0.5 * TRACK / RADIUS)


@pytest.mark.parametrize("vx, sign", [(100.0, 1.0), (-100.0, -1.0)])
def test_skid_steer_clamps_each_wheel(vx, sign):
    wheels = sim.skid_steer_wheel_rad_s(vx, 0.0, TRACK, RADIUS, MAX_SPEED)
    assert all(abs(w) <= MAX_SPEED for w in wheels)
    assert all(w == pytest.approx(sign * MAX_SPEED) for w in wheels)


def test_skid_steer_clamps_opposite_wheels_on_spin():
    wheels = sim.skid_steer_wheel_rad_s(0.0, 100.0, TRACK, RADIUS, MAX_SPEED)
    assert wheels[0] == pytest.approx(-MAX_SPEED)
    assert wheels[2] == pytest.approx(MAX_SPEED)


# --- wheel -> body reconstruction ------------------------------------------

def test_wheel_speeds_to_body_round_trip():
    vx, wz = 0.3, -0.8
    wheels = sim.skid_steer_wheel_rad_s(vx, wz, TRACK, RADIUS, MAX_SPEED)
    back_vx, back_wz = sim.wheel_speeds_to_body(wheels, TRACK, RADIUS)
    assert back_vx == pytest.approx(vx)
    assert back_wz == pytest.approx(wz)


def test_wheel_speeds_to_body_after_clamp():
    wheels = sim.skid_steer_wheel_rad_s(5.0, 0.0, TRACK, RADIUS, MAX_SPEED)
    vx, wz = sim.wheel_speeds_to_body(wheels, TRACK, RADIUS)
    assert vx == pytest.approx(MAX_SPEED * RADIUS)
    assert vx < 5.0
    assert wz == pytest.approx(0.0)


def test_zero_wheels_give_zero_body_velocity():
    assert sim.wheel_speeds_to_body((0.0, 0.0, 0.0, 0.0), TRACK, RADIUS) == (
        0.0,
        0.0,
    )


# --- geometric ray casting / synthetic scan --------------------------------

def test_ray_wall_hits_nearest_arena_boundary():
    assert sim.ray_wall(0.0, 0.0, 1.0, 0.0, *ARENA) == pytest.approx(5.0)
    assert sim.ray_wall(0.0, 0.0, 0.0, -1.0, *ARENA) == pytest.approx(5.0)
    assert sim.ray_wall(4.0, 0.0, 1.0, 0.0, *ARENA) == pytest.approx(1.0)


def test_ray_wall_diagonal_travels_farther_than_axis():
    d = math.sqrt(0.5)
    assert sim.ray_wall(0.0, 0.0, d, d, *ARENA) == pytest.approx(5.0 / d)


def test_ray_circle_hits_and_misses():
    assert sim.ray_circle(0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.4) == pytest.approx(1.6)
    assert sim.ray_circle(0.0, 0.0, -1.0, 0.0, 2.0, 0.0, 0.4) == math.inf
    assert sim.ray_circle(0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.4) == math.inf


def test_ray_circle_from_inside_returns_exit_distance():
    assert sim.ray_circle(0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 2.5) == pytest.approx(4.5)


def test_scan_ranges_prefer_obstacle_over_wall():
    ranges = sim.scan_ranges(
        0.0, 0.0, 0.0, ARENA, ((2.0, 0.0, 0.4),), 0.0, 0.0, 1, 0.05, 10.0
    )
    assert len(ranges) == 1
    assert ranges[0] == pytest.approx(1.6)

    bare = sim.scan_ranges(0.0, 0.0, 0.0, ARENA, (), 0.0, 0.0, 1, 0.05, 10.0)
    assert bare[0] == pytest.approx(5.0)


def test_scan_full_sweep_is_finite_and_bounded():
    count = 361
    increment = 2.0 * math.pi / (count - 1)
    ranges = sim.scan_ranges(
        0.0,
        0.0,
        0.0,
        ARENA,
        ((2.0, 0.0, 0.4), (-1.5, 2.0, 0.5)),
        -math.pi,
        increment,
        count,
        0.05,
        10.0,
    )
    assert len(ranges) == count
    assert all(math.isfinite(r) for r in ranges)
    assert all(0.05 <= r <= 10.0 for r in ranges)
    # With angle_min=-pi and this increment, beam 180 points along +x.
    assert ranges[180] == pytest.approx(1.6)


def test_scan_ranges_clamp_to_range_min():
    ranges = sim.scan_ranges(
        0.0, 0.0, 0.0, ARENA, ((0.0, 0.0, 0.01),), 0.0, 0.0, 1, 0.05, 10.0
    )
    assert ranges[0] == pytest.approx(0.05)
