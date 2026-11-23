"""Runtime coverage for the optional terrain path of the Beetlebot (D-012).

Every test uses the real TerrainField / TerrainIdentifier implementations and
drives Beetlebot.step with explicit terrain= / terrain_id= arguments. Small
arenas and a handful of steps keep the suite fast. No existing test is touched.
"""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_robot.config import FEATURE_NAMES, SimConfig
from adaptive_robot.deploy.command_mapper import CommandMapper
from adaptive_robot.sim.controller import DriveController
from adaptive_robot.sim.protocol import InteractionObservation, TerrainCondition
from adaptive_robot.sim.robot import Beetlebot
from adaptive_robot.sim.sensors import SensorSuite
from adaptive_robot.sim.terrain import TerrainField
from adaptive_robot.sim.terrain_id import TerrainIdentifier
from adaptive_robot.sim.terrains import make_terrain
from adaptive_robot.sim.world import GridWorld, Pose

_SIZE = 8.0
_GRAD_H = 0.05

_STANDARD_KEYS = {
    "step", "x", "y", "theta", "y_pred", "command", "mode",
    "on_path", "path_error", "min_lidar", "collisions", "done",
}


class _FlatModel:
    """Deterministic test double producing the neutral network output."""

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(len(features), 0.5, dtype=float)


class _RecordingIdentifier(TerrainIdentifier):
    """Real identifier that records which observations it was actually fed."""

    def __init__(self, config: SimConfig) -> None:
        super().__init__(config)
        self.seen: list[InteractionObservation] = []
        self.published: list[TerrainCondition] = []

    def update(self, obs: InteractionObservation) -> TerrainCondition:
        self.seen.append(obs)
        condition = super().update(obs)
        self.published.append(condition)
        return condition


def _config(**overrides: object) -> SimConfig:
    values = dict(
        grid_size=_SIZE,
        resolution=0.10,
        lidar_rays=8,
        max_steps=40,
        terrain_amplitude=0.8,
        terrain_patch_size=1.2,
        terrain_seed=3,
        rollover_tilt=2.0,  # disable tipping for the dynamics-only tests
    )
    values.update(overrides)
    return SimConfig(**values)


def _rig(config: SimConfig, pose: Pose | None = None):
    world = GridWorld.empty(config)
    # Goal is parked outside the arena so a short run cannot terminate early.
    world.goal = (config.grid_size + 10.0, config.grid_size + 10.0)
    path = [(1.0, 1.0), (3.0, 1.0), (5.0, 1.0), (6.5, 1.0)]
    start = pose or Pose(world.start[0], world.start[1], 0.0)
    bot = Beetlebot(config=config, pose=start)
    sensors = SensorSuite(config)
    controller = DriveController(config, CommandMapper(config.alpha, config.beta))
    rng = np.random.default_rng(11)
    model = _FlatModel()
    return bot, world, path, sensors, controller, rng, model


def _drive(bot, world, path, sensors, controller, rng, model, terrain, terrain_id=None):
    return bot.step(
        world, path, model=model, sensors=sensors, controller=controller,
        rng=rng, terrain=terrain, terrain_id=terrain_id,
    )


def _gradient(terrain: TerrainField, x: float, y: float) -> tuple[float, float]:
    """Mirror the bot's central difference using the real height query."""

    h = _GRAD_H
    gx = (terrain.height(x + h, y) - terrain.height(x - h, y)) / (2.0 * h)
    gy = (terrain.height(x, y + h) - terrain.height(x, y - h)) / (2.0 * h)
    return gx, gy


def _moderate_slope_point(terrain: TerrainField, ceiling: float = 0.5):
    """Steepest scannable point that is still below the rollover threshold."""

    best = None
    for x in np.linspace(1.0, _SIZE - 1.0, 25):
        for y in np.linspace(1.0, _SIZE - 1.0, 25):
            slope = terrain.slope(float(x), float(y))
            if 0.01 < slope < ceiling and (best is None or slope > best[2]):
                best = (float(x), float(y), slope)
    assert best is not None, "no moderately sloped point in generated hills"
    return best[0], best[1]


def _steep_point(terrain: TerrainField, threshold: float):
    """Point whose local body tilt exceeds the rollover threshold."""

    best = None
    for x in np.linspace(0.5, _SIZE - 0.5, 41):
        for y in np.linspace(0.5, _SIZE - 0.5, 41):
            gx, gy = _gradient(terrain, float(x), float(y))
            tilt = float(np.hypot(np.arctan(gx), np.arctan(gy)))
            if best is None or tilt > best[2]:
                best = (float(x), float(y), tilt)
    assert best is not None and best[2] > threshold, "no tip-prone point found"
    return best[0], best[1]


def test_slope_induced_slip_reduces_actual_forward_speed():
    cfg = _config()
    terrain = make_terrain("hills", cfg, size=_SIZE)
    x, y = _moderate_slope_point(terrain)
    sample = terrain.sample(x, y)
    bot, world, path, sensors, controller, rng, model = _rig(cfg, Pose(x, y, 0.0))

    record = _drive(bot, world, path, sensors, controller, rng, model, terrain)

    expected_terrain_slip = float(np.clip(
        cfg.slip_gain * sample.slope * (1.0 - sample.friction), 0.0, 1.0
    ))
    expected_base_slip = float(np.clip(0.25 * sample.roughness, 0.0, 1.0))
    assert bot.terrain_sample_failed is False
    assert record["terrain_slip"] == pytest.approx(expected_terrain_slip)

    obs = bot.last_interaction
    assert obs is not None
    assert obs.commanded_speed > 0.0
    expected_travel = (
        obs.commanded_speed
        * (1.0 - 0.45 * expected_base_slip)
        * (1.0 - expected_terrain_slip)
        * cfg.dt
    )
    assert obs.actual_speed * cfg.dt == pytest.approx(expected_travel, abs=1e-9)
    assert bot.distance_travelled == pytest.approx(expected_travel, abs=1e-9)

    flat = make_terrain("flat", cfg, size=_SIZE)
    flat_bot, fw, fp, fs, fc, fr, fm = _rig(cfg)
    _drive(flat_bot, fw, fp, fs, fc, fr, fm, flat)
    assert flat_bot.last_interaction is not None
    assert flat_bot.last_interaction.local_slope == pytest.approx(0.0)


def test_roll_and_pitch_come_from_the_local_height_gradient():
    cfg = _config()
    terrain = make_terrain("hills", cfg, size=_SIZE)
    x, y = _moderate_slope_point(terrain)
    bot, world, path, sensors, controller, rng, model = _rig(cfg, Pose(x, y, 0.0))

    record = _drive(bot, world, path, sensors, controller, rng, model, terrain)

    gx, gy = _gradient(terrain, x, y)
    expected_pitch = float(np.arctan(gx))
    expected_roll = float(np.arctan(-gy))
    assert record["pitch"] == pytest.approx(expected_pitch, abs=1e-9)
    assert record["roll"] == pytest.approx(expected_roll, abs=1e-9)
    assert bot.pitch == pytest.approx(expected_pitch, abs=1e-9)
    assert bot.roll == pytest.approx(expected_roll, abs=1e-9)
    assert abs(record["roll"]) + abs(record["pitch"]) > 1e-4


def test_rollover_sets_tipped_and_a_uniform_terminal_record():
    cfg = _config(rollover_tilt=0.35)
    terrain = make_terrain("gate", cfg, size=_SIZE)
    x, y = _steep_point(terrain, cfg.rollover_tilt)
    bot, world, path, sensors, controller, rng, model = _rig(cfg, Pose(x, y, 0.0))

    record = _drive(bot, world, path, sensors, controller, rng, model, terrain)

    assert bot.tipped is True
    assert record["done"] is True
    assert record["tipped"] is True
    assert bot.steps == 1
    assert len(bot.history) == 1
    assert bot.pose == Pose(x, y, 0.0)
    assert _STANDARD_KEYS.issubset(record)
    for key in ("tipped", "roll", "pitch", "slope", "terrain_slip",
                "energy_j", "step_energy_j", "terrain_sample_failed"):
        assert key in record

    normal_cfg = _config()
    normal_terrain = make_terrain("flat", normal_cfg, size=_SIZE)
    nb, nw, np_, ns, nc, nr, nm = _rig(normal_cfg)
    normal_record = _drive(nb, nw, np_, ns, nc, nr, nm, normal_terrain)
    assert set(record) == set(normal_record)

    again = _drive(bot, world, path, sensors, controller, rng, model, terrain)
    assert again["done"] is True
    assert bot.steps == 1


def test_energy_accumulates_from_real_motion_on_non_flat_ground():
    cfg = _config()
    terrain = make_terrain("hills", cfg, size=_SIZE)
    x, y = _moderate_slope_point(terrain)
    bot, world, path, sensors, controller, rng, model = _rig(cfg, Pose(x, y, 0.0))

    total = 0.0
    for _ in range(3):
        old_x, old_y = bot.pose.x, bot.pose.y
        sample = terrain.sample(old_x, old_y)
        record = _drive(bot, world, path, sensors, controller, rng, model, terrain)
        travelled = float(np.hypot(bot.pose.x - old_x, bot.pose.y - old_y))
        expected = (
            cfg.energy_scale * cfg.robot_mass * cfg.gravity
            * (travelled * sample.slope
               + travelled * (0.05 * sample.roughness + 0.02))
        )
        assert record["step_energy_j"] == pytest.approx(expected, abs=1e-9)
        total += expected
        assert record["energy_j"] == pytest.approx(total, abs=1e-9)

    assert bot.energy_j > 0.0
    assert bot.energy_j == pytest.approx(total, abs=1e-9)


def test_last_interaction_carries_real_wheel_and_pose_telemetry():
    cfg = _config()
    terrain = make_terrain("hills", cfg, size=_SIZE)
    x, y = _moderate_slope_point(terrain)
    sample = terrain.sample(x, y)
    bot, world, path, sensors, controller, rng, model = _rig(cfg, Pose(x, y, 0.0))

    record = _drive(bot, world, path, sensors, controller, rng, model, terrain)

    obs = bot.last_interaction
    assert isinstance(obs, InteractionObservation)
    assert obs.dt == pytest.approx(cfg.dt)
    assert obs.local_slope == pytest.approx(sample.slope)
    assert obs.local_roughness == pytest.approx(sample.roughness)
    assert obs.roll == pytest.approx(record["roll"])
    assert obs.pitch == pytest.approx(record["pitch"])
    assert obs.commanded_speed > 0.0
    assert 0.0 < obs.actual_speed < obs.commanded_speed
    assert obs.actual_speed * cfg.dt == pytest.approx(
        float(np.hypot(bot.pose.x - x, bot.pose.y - y)), abs=1e-9
    )
    assert obs.odom_residual >= 0.0
    assert obs.energy_j == pytest.approx(record["step_energy_j"])
    assert np.isfinite(obs.commanded_yaw_rate)
    assert np.isfinite(obs.actual_yaw_rate)


def test_condition_is_real_lags_one_step_and_stays_out_of_features():
    cfg = _config()
    terrain = make_terrain("hills", cfg, size=_SIZE)
    x, y = _moderate_slope_point(terrain)
    bot, world, path, sensors, controller, rng, model = _rig(cfg, Pose(x, y, 0.0))
    identifier = _RecordingIdentifier(cfg)

    _drive(bot, world, path, sensors, controller, rng, model, terrain, identifier)
    obs1 = bot.last_interaction
    assert isinstance(obs1, InteractionObservation)
    assert len(identifier.seen) == 1
    assert identifier.seen[0].commanded_speed == 0.0  # at-rest seed observation
    condition1 = bot.last_reading.condition
    assert isinstance(condition1, TerrainCondition)
    assert condition1 == identifier.published[0]
    assert condition1 == identifier.condition
    assert condition1.slip == pytest.approx(0.0)

    _drive(bot, world, path, sensors, controller, rng, model, terrain, identifier)
    assert len(identifier.seen) == 2
    assert identifier.seen[1] is obs1
    condition2 = bot.last_reading.condition
    assert isinstance(condition2, TerrainCondition)
    assert condition2 == identifier.published[1]
    assert condition2 == identifier.condition
    assert condition2.slip > condition1.slip

    reading = bot.last_reading
    assert reading.features.shape == (8,)
    assert len(FEATURE_NAMES) == 8
    assert list(reading.as_dict()) == list(FEATURE_NAMES)

    other_a = TerrainCondition(slip=0.0, roughness=0.0)
    other_b = TerrainCondition(slip=0.9, roughness=0.9, slope_est=1.0)
    pose = Pose(2.0, 2.0, 0.0)
    kwargs = dict(roughness=0.2, slip=0.1, tilt=0.0, rpm_delta=0.0)
    r_a = sensors.read(world, pose, path, 0, rng=np.random.default_rng(7),
                       condition=other_a, **kwargs)
    r_b = sensors.read(world, pose, path, 0, rng=np.random.default_rng(7),
                       condition=other_b, **kwargs)
    assert np.array_equal(r_a.features, r_b.features)
    assert r_a.condition == other_a
    assert r_b.condition == other_b
