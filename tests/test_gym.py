"""Integration tests for the TerrainGym episode wrapper (D-013).

Runs are short on purpose: the wrapper must drive the real terrain/sensor/robot
pipeline, not a stub. The unknown-terrain contract is checked by inspecting the
exact keys and value types of observation and info.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from adaptive_robot.config import SimConfig
from adaptive_robot.sim.gym import TerrainGym
from adaptive_robot.sim.terrains import TERRAIN_FAMILIES
from adaptive_robot.sim.world import Pose

_EXPECTED_INFO_KEYS = {
    "energy_j", "step_energy_j", "slope", "roll", "pitch", "tilt",
    "collisions", "tipped", "terrain_sample_failed", "steps",
    "goal_distance", "reached_goal", "command", "condition", "adapter_bias",
    # D-043: public occupancy-grid A* pose/target as finite scalars.
    "pose_x", "pose_y", "path_target_x", "path_target_y",
}

_PATH_TARGET_KEYS = ("pose_x", "pose_y", "path_target_x", "path_target_y")

_FORBIDDEN_KEY_TOKENS = (
    "seed", "height", "soil", "gap", "array", "amplitude", "patch",
    "resolution", "grid", "param", "family", "terrain_seed", "generation",
)


def _config(**overrides: object) -> SimConfig:
    values = dict(
        grid_size=12.0,
        resolution=0.20,
        lidar_rays=8,
        max_steps=4,
        slam_update_every=2,
        terrain_amplitude=0.8,
        terrain_patch_size=1.0,
        terrain_seed=3,
        rollover_tilt=1.5,  # no accidental tipping in the generic tests
    )
    values.update(overrides)
    return SimConfig(**values)


def _info_scalars(info):
    """Yield only numeric info entries (the command label is not a number)."""

    for key, value in info.items():
        if key == "condition":
            for name, number in value.items():
                yield "%s.%s" % (key, name), number
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            yield key, value


def test_reset_and_step_are_deterministic_for_a_fixed_seed():
    actions = [(0.20, 0.0), (0.20, 0.1), (0.15, -0.1)]
    left = TerrainGym(_config(), "hills")
    right = TerrainGym(_config(), "hills")

    first = left.reset(seed=123, family="hills")
    second = right.reset(seed=123, family="hills")
    assert np.array_equal(first, second)

    for action in actions:
        a_obs, a_reward, a_term, a_trunc, a_info = left.step(action)
        b_obs, b_reward, b_term, b_trunc, b_info = right.step(action)
        assert np.array_equal(a_obs, b_obs)
        assert a_reward == b_reward
        assert (a_term, a_trunc) == (b_term, b_trunc)
        assert a_info == b_info
        assert (left.bot.pose.x, left.bot.pose.y, left.bot.pose.theta) == (
            right.bot.pose.x, right.bot.pose.y, right.bot.pose.theta
        )


def test_different_seeds_produce_different_trajectories():
    left = TerrainGym(_config(), "hills")
    right = TerrainGym(_config(), "hills")
    left.reset(seed=1)
    right.reset(seed=2)
    last_left = last_right = None
    for _ in range(2):
        last_left = left.step((0.2, 0.0))[0]
        last_right = right.step((0.2, 0.0))[0]
    assert not np.array_equal(last_left, last_right)


@pytest.mark.parametrize("family", list(TERRAIN_FAMILIES))
def test_all_families_run_a_few_steps_without_nan(family):
    gym = TerrainGym(_config(max_steps=8), family)
    observation = gym.reset(seed=7, family=family)
    assert observation.shape == (gym.observation_size,)
    assert np.isfinite(observation).all()

    for _ in range(3):
        observation, reward, _terminated, _truncated, info = gym.step((0.25, 0.0))
        assert observation.shape == (gym.observation_size,)
        assert np.isfinite(observation).all()
        assert math.isfinite(reward)
        for _name, value in _info_scalars(info):
            assert math.isfinite(value)


def test_observation_and_info_shapes_and_bounds():
    gym = TerrainGym(_config(rollover_tilt=10.0), "mixed")
    gym.reset(seed=21)

    observation = gym.step((0.2, 0.0))[0]
    assert observation.shape == (19,)
    assert np.isfinite(observation).all()

    condition = observation[8:14]
    assert np.all(condition >= 0.0) and np.all(condition <= 1.0)
    assert 0.0 <= observation[14] <= 1.0
    assert -1.0 <= observation[15] <= 1.0
    assert 0.0 <= observation[16] <= 1.0
    assert observation[17] in (0.0, 1.0)
    assert observation[18] in (0.0, 1.0)

    info = gym.step((0.2, 0.0))[4]
    assert set(info) == _EXPECTED_INFO_KEYS
    assert info["energy_j"] >= 0.0
    assert info["step_energy_j"] >= 0.0
    assert 0.0 <= info["slope"] <= math.pi / 2.0
    assert isinstance(info["collisions"], int) and info["collisions"] >= 0
    assert isinstance(info["steps"], int) and info["steps"] >= 1
    assert isinstance(info["tipped"], bool)
    assert isinstance(info["terrain_sample_failed"], bool)
    assert set(info["condition"]) == {
        "roughness", "slip", "tilt_variance", "odom_error",
        "slope_est", "contact_uncertainty",
    }


def test_unknown_terrain_contract_does_not_leak_global_data():
    gym = TerrainGym(_config(), "gate")
    gym.reset(seed=33, family="gate")
    observation, _reward, _terminated, _truncated, info = gym.step((0.2, 0.0))

    assert isinstance(observation, np.ndarray)
    assert observation.ndim == 1
    assert observation.size == gym.observation_size

    for key in info:
        lowered = key.lower()
        for token in _FORBIDDEN_KEY_TOKENS:
            assert token not in lowered, "info leaks %r through key %r" % (token, key)
    assert set(info) == _EXPECTED_INFO_KEYS

    # Every info value is a bounded scalar record, never a field/grid/array.
    for _name, value in _info_scalars(info):
        assert not isinstance(value, (np.ndarray, list, tuple, dict))

    # Only start/goal endpoints are exposed as public world views.
    assert len(gym.start) == 2 and len(gym.goal) == 2
    assert all(math.isfinite(v) for v in (*gym.start, *gym.goal))
    assert not hasattr(gym, "terrain")
    assert not hasattr(gym, "world")


def test_rollover_terminates_and_is_reported():
    cfg = _config(terrain_amplitude=2.0, rollover_tilt=0.05)
    gym = TerrainGym(cfg, "hills")
    gym.reset(seed=11, family="hills")

    # Locate a tip-prone point using only the terrain's public height query.
    # Access to the private field here is test setup, never part of obs/info.
    terrain = gym._terrain  # type: ignore[attr-defined]
    h = 0.05
    best = None
    for x in np.linspace(1.0, cfg.grid_size - 1.0, 21):
        for y in np.linspace(1.0, cfg.grid_size - 1.0, 21):
            if math.hypot(float(x) - gym.goal[0], float(y) - gym.goal[1]) < 2.0:
                continue
            gx = (terrain.height(float(x) + h, float(y))
                  - terrain.height(float(x) - h, float(y))) / (2.0 * h)
            gy = (terrain.height(float(x), float(y) + h)
                  - terrain.height(float(x), float(y) - h)) / (2.0 * h)
            tilt = math.hypot(math.atan(gx), math.atan(gy))
            if best is None or tilt > best[2]:
                best = (float(x), float(y), tilt)
    assert best is not None and best[2] > cfg.rollover_tilt

    gym.bot.pose = Pose(best[0], best[1], 0.0)
    observation, reward, terminated, truncated, info = gym.step((0.0, 0.0))

    assert terminated is True
    assert truncated is False
    assert info["tipped"] is True
    assert info["reached_goal"] is False
    assert observation[17] == 1.0
    assert observation[18] == 0.0
    assert math.isfinite(reward)

    # A terminal episode is inert on further step calls.
    again = gym.step((0.3, 0.0))
    assert again[1] == 0.0
    assert again[2] is True


def test_energy_integrates_from_real_motion():
    cfg = _config(terrain_amplitude=1.2, max_steps=10)
    gym = TerrainGym(cfg, "hills")
    gym.reset(seed=5)

    total = 0.0
    for _ in range(3):
        observation, _reward, _terminated, _truncated, info = gym.step((0.30, 0.0))
        total += info["step_energy_j"]
        assert info["energy_j"] == pytest.approx(total, abs=1e-9)
        assert info["energy_j"] == pytest.approx(gym.bot.energy_j, abs=1e-9)
        assert np.isfinite(observation).all()

    assert total > 0.0
    assert info["energy_j"] > 0.0


def test_truncation_at_max_steps_and_goal_termination():
    limited = TerrainGym(_config(max_steps=2), "flat")
    limited.reset(seed=41, family="flat")
    observation, reward, terminated, truncated, info = limited.step((0.2, 0.0))
    assert (terminated, truncated) == (False, False)
    assert observation[17] == 0.0 and observation[18] == 0.0
    assert math.isfinite(reward)
    assert info["steps"] == 1

    observation, reward, terminated, truncated, info = limited.step((0.2, 0.0))
    assert truncated is True
    assert terminated is False
    assert observation[18] == 1.0
    assert info["steps"] == 2

    goal_gym = TerrainGym(_config(max_steps=10), "flat")
    goal_gym.reset(seed=42, family="flat")
    goal_gym.bot.pose = Pose(goal_gym.goal[0] - 0.1, goal_gym.goal[1], 0.0)
    observation, reward, terminated, truncated, info = goal_gym.step((0.0, 0.0))
    assert terminated is True
    assert truncated is False
    assert info["reached_goal"] is True
    assert observation[17] == 1.0
    assert math.isfinite(reward)


# ---------------------------------------------------------------------------
# D-043: comparators share the safety layer; info carries public path targets.
# ---------------------------------------------------------------------------
def test_action_override_near_obstacle_avoids_instead_of_pinning():
    """(c) An action-driven comparator steers away from a wall and stays clear."""

    cfg = _config(max_steps=10)
    gym = TerrainGym(cfg, "flat")
    gym.reset(seed=7, family="flat")

    # Test setup only: put the rover on a clear lane facing the perimeter wall.
    # The world occupancy grid is private at runtime; reaching in here is no
    # different from the existing rollover test's Pose injection.
    wall_facing_x = cfg.grid_size - 0.55
    gym.bot.pose = Pose(wall_facing_x, gym.start[1], 0.0)
    theta_start = gym.bot.pose.theta
    front_minima = []
    steps_taken = 0

    # Anti-pinning rule: collisions must stay strictly BELOW the number of
    # steps taken, so at least one step was collision-free. The shared safety
    # layer turns the rover after a few wall contacts and the count plateaus
    # (measured 0,0,1,2,3,4,5,5 over the 8 steps) instead of rising on every
    # step as it did on the pre-remediation manual action path.
    for step_number in range(1, 9):
        _obs, _reward, terminated, truncated, info = gym.step((0.35, 0.0))
        steps_taken += 1
        assert gym.bot.last_reading is not None
        front_minima.append(gym.bot.last_reading.front_min)
        assert info["collisions"] < step_number
        if terminated or truncated:
            break

    # The LiDAR safety branch actually fired, and the action-driven episode
    # changed heading rather than grinding straight into the wall.
    assert min(front_minima) < cfg.safety_distance
    assert abs(gym.bot.pose.theta - theta_start) > 0.1
    assert gym.bot.collisions < steps_taken


def test_info_exposes_public_astar_targets_as_finite_scalars():
    """(d) Pose/target come from the occupancy-grid A* path, not the terrain."""

    cfg = _config()
    gym = TerrainGym(cfg, "gate")
    gym.reset(seed=33, family="gate")
    path = gym._path  # type: ignore[attr-defined]
    assert len(path) >= 2

    for _ in range(3):
        _obs, _reward, terminated, truncated, info = gym.step((0.2, 0.0))
        for key in _PATH_TARGET_KEYS:
            assert key in info
            assert isinstance(info[key], float) and not isinstance(info[key], bool)
            assert math.isfinite(info[key])

        assert (info["pose_x"], info["pose_y"]) == pytest.approx(
            (gym.bot.pose.x, gym.bot.pose.y)
        )
        index = min(gym.bot.path_index + cfg.lookahead, len(path) - 1)
        target = path[index]
        assert (info["path_target_x"], info["path_target_y"]) == pytest.approx(target)
        # Exact membership proves the value is an A* waypoint from plan_path(),
        # not a hidden height/soil sample or a fabricated generation parameter.
        assert (info["path_target_x"], info["path_target_y"]) in path
        assert not hasattr(gym, "terrain")
        if terminated or truncated:
            break
