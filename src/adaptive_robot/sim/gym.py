"""Gymnasium-style episode wrapper for the terrain-adaptive Beetlebot task.

The wrapper wires the real simulator pieces together: a ``paper_scenario``
occupancy world (obstacles plus the 0.6 m gate), a hidden procedural terrain
field, :class:`~sim.robot.Beetlebot`, :class:`~sim.sensors.SensorSuite`,
:class:`~sim.controller.DriveController`, :class:`~sim.terrain_id.TerrainIdentifier`
and :class:`~sim.slam.SLAMMapper`. Every control step is driven through
``Beetlebot.step(..., terrain=..., terrain_id=...)`` so the terrain path is
always exercised.

Unknown-terrain contract
------------------------
The planner only ever sees the occupancy world's start and goal (the path is
computed from those). The terrain field is held privately and exposed only as
local point samples through the robot's sensors. Neither the observation nor
the info dict contains the global height/soil arrays, seeds, gap position or
any generation parameter. The public ``start``/``goal`` properties reveal only
the two endpoints the caller already supplied.

Observation layout (flat float vector, length 19)
--------------------------------------------------
    [0:8]   legacy eight FEATURE_NAMES features, unchanged order
    [8:14]  TerrainCondition.as_vector() (6 bounded floats)
    [14]    goal distance / (world diagonal), clipped to [0, 1]
    [15]    heading error to goal / pi, clipped to [-1, 1]
    [16]    steps / max_steps, clipped to [0, 1]
    [17]    terminated flag (0 or 1)
    [18]    truncated flag (0 or 1)

The TerrainCondition is carried in the observation and info AND fed into the
controller (D-021). The gym holds one bounded OnlineTerrainAdapter per episode;
on every ``action=None`` control step the current condition and that adapter are
injected into DriveController.compute via the action-controller wrapper. The
adapter's positive slow-down demand is applied there with a negative sign to
speed, so riskier terrain lowers commanded wheel RPM. External-action steps
(D-043) use the same controller and safety layer but pass no condition/adapter,
so comparators receive no learned terrain bias. The observation layout is
unchanged.

Reward formula (per control step)
---------------------------------
    progress       = previous_goal_distance - goal_distance   # metres closer
    reward         = 10.0 * progress
                   - 0.005 * step_energy_j
                   - 0.5 * hypot(roll, pitch)
                   - 2.0 * (collisions - previous_collisions)
                   - 0.01                                    # small time cost

Progress rewards goal approach, the remaining terms penalise energy, body tilt
and fresh collisions. Termination (goal/rollover) and truncation (step limit)
are reported separately and do not add hidden bonuses.

Action semantics
----------------
``step(action=None)`` drives with the same NumpyLTCNet + DriveController
pipeline used by ``runner.SimulationRunner``. A supplied
``action = (target_speed, steering)`` is an override of that pipeline's HIGH-LEVEL
speed/steering only. Since D-043 it is routed through the very same
DriveController (with the adaptive flag on and condition/adapter disabled), so
every external-action comparator gets the identical LiDAR obstacle-avoidance
layer, balance mode and motor clipping as the proposed method. No wheel RPMs
are computed in the wrapper.

The info dict exposes the current pose plus the lookahead target on the
occupancy-grid A* path as four finite scalars (``pose_x``, ``pose_y``,
``path_target_x``, ``path_target_y``). That path is planned from the public
world occupancy grid only; it contains no hidden terrain height/soil samples,
seed or gap parameter.

Hazard prior (D-053)
--------------------
An optional ``hazard`` severity in [0, 1] may be supplied at construction or at
``reset``. It comes from aggregated real PEND-GDIS events and scales terrain
amplitude, patch granularity and roughness (see :mod:`sim.terrains`); it is a
scalar severity prior, not a geographic map of this arena. When supplied, info
carries one extra bounded float, ``hazard_prior``.
For a gym with no hazard the info key set is exactly the legacy whitelist, so
existing comparator tests are unchanged.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..config import ModelConfig, SimConfig, with_overrides
from ..core.model import NumpyLTCNet
from ..deploy.command_mapper import CommandMapper
from .adaptive import OnlineTerrainAdapter
from .controller import DriveController, WheelCommands
from .planner import plan_path
from .protocol import TerrainCondition
from .robot import Beetlebot
from .sensors import SensorSuite
from .slam import SLAMMapper
from .terrain import TerrainField
from .terrain_id import TerrainIdentifier
from .terrains import clamp_hazard, make_terrain, terrain_config_for_hazard
from .world import paper_scenario

Action = Tuple[float, float]
Info = Dict[str, Any]

_PROGRESS_WEIGHT = 10.0
_ENERGY_WEIGHT = 0.005
_TILT_WEIGHT = 0.5
_COLLISION_WEIGHT = 2.0
_TIME_COST = 0.01


def _stream(seed: int, tag: int) -> np.random.Generator:
    """One independent, reproducible RNG stream per component."""

    return np.random.default_rng((int(seed) & 0x7FFFFFFF, int(tag)))


class _ActionController:
    """Controller wrapper that honours an optional (speed, steering) override.

    With no action it delegates verbatim to the real DriveController, injecting
    the current TerrainCondition and this episode's adapter (D-021). Since
    D-043, an action also delegates to the real DriveController: it supplies
    the two scalar overrides with ``adaptive=True`` and ``condition=None`` /
    ``adapter=None``. The comparator therefore receives the full safety layer
    but no online-learned terrain bias. The wrapper never computes wheel RPMs
    itself and never fabricates a command label.
    """

    def __init__(
        self,
        config: SimConfig,
        delegate: DriveController,
        condition_provider: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.delegate = delegate
        self.action: Optional[Action] = None
        # D-021: the gym supplies the current terrain condition through a
        # provider read at compute time (the identifier is updated inside
        # Beetlebot.step just before compute is called), plus one adapter per
        # episode. Both are injected only when the real delegate is used.
        self.condition_provider = condition_provider
        self.adapter: Optional[OnlineTerrainAdapter] = None

    def compute(self, **kwargs: Any) -> WheelCommands:
        if self.action is None:
            condition = (
                self.condition_provider() if self.condition_provider is not None else None
            )
            if condition is not None and self.adapter is not None:
                kwargs = dict(kwargs)
                kwargs["condition"] = condition
                kwargs["adapter"] = self.adapter
            return self.delegate.compute(**kwargs)

        speed, steering = self.action
        # The delegate owns every control decision, including motor limits and
        # LiDAR avoidance. Drop any pre-existing override/adapter keys so the
        # explicit D-043 arguments below are unambiguous and cannot collide.
        kwargs = dict(kwargs)
        for key in ("adaptive", "condition", "adapter", "speed_override", "steering_override"):
            kwargs.pop(key, None)
        return self.delegate.compute(
            **kwargs,
            speed_override=float(speed),
            steering_override=float(steering),
            adaptive=True,
            condition=None,
            adapter=None,
        )


class TerrainGym:
    """Deterministic 5-tuple episode wrapper around the terrain simulator."""

    OBSERVATION_SIZE = 19
    OBSERVATION_LAYOUT = {
        "features": slice(0, 8),
        "condition": slice(8, 14),
        "pose_goal": slice(14, 17),
        "terminal": slice(17, 19),
    }

    def __init__(
        self,
        config: SimConfig,
        family: str = "hills",
        model: Optional[Any] = None,
        hazard: Optional[float] = None,
    ) -> None:
        self.config = config
        self.family = str(family)
        self.model_factory = model
        # Optional real-event severity prior. None means the legacy terrain
        # recipe and the exact legacy info whitelist.
        self._hazard: Optional[float] = None
        if hazard is not None:
            self._hazard = clamp_hazard(hazard)
        self._seed = int(config.seed)
        self._terminated = False
        self._truncated = False
        self._prev_goal_distance = 0.0
        self._prev_collisions = 0
        self._action_controller: Optional[_ActionController] = None
        self._initial_reading: Any = None
        self._cfg: SimConfig = config
        # One bounded online adapter per episode (created/reset in reset()).
        self._adapter: Optional[OnlineTerrainAdapter] = None

        # Private components. None of these are exposed through obs/info.
        self._world: Any = None
        self._path: Any = None
        self._terrain: Optional[TerrainField] = None
        self._bot: Optional[Beetlebot] = None
        self._sensors: Optional[SensorSuite] = None
        self._model: Any = None
        self._rng: Optional[np.random.Generator] = None
        self._slam_rng: Optional[np.random.Generator] = None
        self._reset_rng: Optional[np.random.Generator] = None

        # SLAM is wired and deterministic; its occupancy map is not terrain
        # data, but it stays a component and is never placed in obs/info.
        self.slam: Optional[SLAMMapper] = None
        self.terrain_id: Optional[TerrainIdentifier] = None

    # ------------------------------------------------------------ public views
    @property
    def start(self) -> Tuple[float, float]:
        """Start point only; the occupancy grid is never returned."""

        return self._world.start

    @property
    def goal(self) -> Tuple[float, float]:
        """Goal point only; the occupancy grid is never returned."""

        return self._world.goal

    @property
    def bot(self) -> Beetlebot:
        assert self._bot is not None, "call reset() first"
        return self._bot

    @property
    def observation_size(self) -> int:
        return self.OBSERVATION_SIZE

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        seed: Optional[int] = None,
        family: Optional[str] = None,
        hazard: Optional[float] = None,
    ) -> np.ndarray:
        """Start a fresh, fully seeded episode and return its observation.

        ``hazard`` overrides any severity supplied at construction; when
        omitted the current value (possibly None) is reused.
        """

        if seed is not None:
            self._seed = int(seed)
        if family is not None:
            self.family = str(family)
        if hazard is not None:
            self._hazard = clamp_hazard(hazard)

        cfg = with_overrides(
            self.config,
            seed=self._seed,
            terrain_family=self.family,
        )
        self._cfg = cfg

        # Independent streams: robot/sensors, SLAM, reset observation.
        # The model is seeded directly from the episode seed below.
        self._rng = _stream(self._seed, 1)
        self._slam_rng = _stream(self._seed, 2)
        self._reset_rng = _stream(self._seed, 3)

        # Only the terrain recipe is hazard-scaled. Robot, sensors, controller
        # and planner keep cfg unchanged; the field itself stays private and
        # reaches the rover solely through local point samples.
        terrain_cfg = (
            terrain_config_for_hazard(cfg, self._hazard)
            if self._hazard is not None
            else cfg
        )
        self._terrain = make_terrain(self.family, terrain_cfg)
        self._world = paper_scenario(cfg, self._seed % 100000)
        self._path = plan_path(self._world)
        if len(self._path) < 2:
            raise RuntimeError("paper_scenario: no path from start to goal")

        self._bot = Beetlebot.spawn(self._world, cfg)
        self._sensors = SensorSuite(cfg)
        # Fresh adapter each episode: no cross-episode state, fully deterministic
        # for a fixed seed, and exactly one adapter is active per episode.
        self._adapter = OnlineTerrainAdapter(cfg)
        controller = DriveController(cfg, CommandMapper(cfg.alpha, cfg.beta))
        self._action_controller = _ActionController(
            cfg,
            controller,
            condition_provider=lambda: (
                self.terrain_id.condition if self.terrain_id is not None else None
            ),
        )
        self._action_controller.adapter = self._adapter
        self.terrain_id = TerrainIdentifier(cfg)
        self.slam = SLAMMapper(cfg)

        if self.model_factory is None:
            self._model = NumpyLTCNet(ModelConfig(), seed=int(self._seed))
        elif hasattr(self.model_factory, "predict"):
            self._model = self.model_factory
        else:
            self._model = self.model_factory(ModelConfig(), seed=int(self._seed))

        self._terminated = False
        self._truncated = False
        self._prev_collisions = 0
        self._prev_goal_distance = self._goal_distance()

        # A real local sensor read at the spawn pose gives the reset
        # observation's eight features. A dedicated RNG keeps the control
        # stream in the exact state runner.py would have at step zero.
        pose = self._bot.pose
        self._initial_reading = self._sensors.read(
            self._world,
            pose,
            self._path,
            0,
            roughness=self._world.roughness_at(pose.x, pose.y),
            slip=0.0,
            tilt=0.0,
            rpm_delta=0.0,
            rng=self._reset_rng,
            condition=self.terrain_id.condition,
        )
        return self._build_observation()

    # ------------------------------------------------------------------- step
    def step(
        self,
        action: Optional[Action] = None,
    ) -> Tuple[np.ndarray, float, bool, bool, Info]:
        """Advance one control period and return the Gymnasium 5-tuple."""

        assert self._bot is not None and self._terrain is not None, "call reset() first"

        if self._terminated or self._truncated:
            return self._build_observation(), 0.0, self._terminated, self._truncated, {}

        if action is not None:
            pair = tuple(float(v) for v in action)
            if len(pair) != 2 or not all(math.isfinite(v) for v in pair):
                raise ValueError("action must be a finite (target_speed, steering) pair")
            assert self._action_controller is not None
            self._action_controller.action = (pair[0], pair[1])
        else:
            assert self._action_controller is not None
            self._action_controller.action = None

        # Beetlebot.step updates terrain_id from the current observation and
        # then calls controller.compute. The action controller reads that fresh
        # condition through its provider and injects it with this episode's
        # adapter, so TerrainCondition actually changes the wheel commands.
        record = self._bot.step(
            self._world,
            self._path,
            model=self._model,
            sensors=self._sensors,
            controller=self._action_controller,
            rng=self._rng,
            adaptive=True,
            terrain=self._terrain,
            terrain_id=self.terrain_id,
        )

        if action is not None:
            # D-043: the action path calls DriveController.compute with
            # condition=None/adapter=None, so the adapter is not updated there.
            # Advance it here for TELEMETRY ONLY so info["adapter_bias"] stays
            # current. It never feeds back into the comparator's wheel commands.
            # On the default LTC path DriveController.compute did the update.
            if self.terrain_id is not None and self._adapter is not None:
                self._adapter.update_from_target(self.terrain_id.condition)

        # SLAM runs at half the control rate, with every second LiDAR ray,
        # exactly as in runner.SimulationRunner._run_one.
        if (
            self._bot.last_reading is not None
            and self._bot.steps % self._cfg.slam_update_every == 0
        ):
            self.slam.update(
                self._world,
                self._bot.pose,
                self._bot.last_reading.lidar_ranges[::2],
                self._bot.last_reading.angles[::2],
                self._slam_rng,
            )

        goal_distance = self._goal_distance()
        collisions = int(self._bot.collisions)
        step_energy = float(record.get("step_energy_j", 0.0))
        roll = float(record.get("roll", self._bot.roll))
        pitch = float(record.get("pitch", self._bot.pitch))

        progress = self._prev_goal_distance - goal_distance
        reward = float(
            _PROGRESS_WEIGHT * progress
            - _ENERGY_WEIGHT * step_energy
            - _TILT_WEIGHT * math.hypot(roll, pitch)
            - _COLLISION_WEIGHT * (collisions - self._prev_collisions)
            - _TIME_COST
        )

        self._prev_goal_distance = goal_distance
        self._prev_collisions = collisions
        self._terminated = bool(self._bot.reached_goal or self._bot.tipped)
        self._truncated = bool(
            not self._terminated and self._bot.steps >= self._cfg.max_steps
        )

        info = self._build_info(record, goal_distance, step_energy, roll, pitch)
        return self._build_observation(), reward, self._terminated, self._truncated, info

    # --------------------------------------------------------------- internals
    def _goal_distance(self) -> float:
        return float(
            math.hypot(
                self._bot.pose.x - self._world.goal[0],
                self._bot.pose.y - self._world.goal[1],
            )
        )

    def _build_observation(self) -> np.ndarray:
        assert self._bot is not None and self._terrain is not None
        reading = self._bot.last_reading or self._initial_reading
        if reading is not None:
            features = np.asarray(reading.features, dtype=float).reshape(-1)[:8]
        else:
            features = np.zeros(8, dtype=float)
        if features.size != 8:
            features = np.resize(features, 8)

        condition = np.zeros(6, dtype=float)
        if self.terrain_id is not None:
            condition = np.asarray(
                self.terrain_id.condition.as_vector(), dtype=float
            ).reshape(-1)[:6]

        diagonal = max(1e-9, self._world.size * math.sqrt(2.0))
        goal_distance_norm = float(np.clip(self._goal_distance() / diagonal, 0.0, 1.0))

        goal_dx = self._world.goal[0] - self._bot.pose.x
        goal_dy = self._world.goal[1] - self._bot.pose.y
        desired = math.atan2(goal_dy, goal_dx)
        delta = math.atan2(
            math.sin(desired - self._bot.pose.theta),
            math.cos(desired - self._bot.pose.theta),
        )
        heading_norm = float(np.clip(delta / math.pi, -1.0, 1.0))
        steps_norm = float(
            np.clip(self._bot.steps / max(1, self._cfg.max_steps), 0.0, 1.0)
        )

        observation = np.concatenate(
            [
                features,
                condition,
                np.array(
                    [goal_distance_norm, heading_norm, steps_norm,
                     float(self._terminated), float(self._truncated)],
                    dtype=float,
                ),
            ]
        ).astype(float)
        assert observation.shape == (self.OBSERVATION_SIZE,)
        return observation

    def _build_info(
        self,
        record: Dict[str, Any],
        goal_distance: float,
        step_energy: float,
        roll: float,
        pitch: float,
    ) -> Info:
        assert self._bot is not None
        assert self._path is not None and len(self._path) > 0, "call reset() first"
        # D-043: these four scalars are derived from the occupancy-grid A* path
        # planned by plan_path(world) and the robot's own pose. They are NOT
        # sampled from the hidden TerrainField: no height/soil arrays, seeds or
        # generation parameters cross this boundary.
        target_index = min(self._bot.path_index + self._cfg.lookahead, len(self._path) - 1)
        target_x, target_y = self._path[target_index]
        condition: TerrainCondition | None = (
            self.terrain_id.condition if self.terrain_id is not None else None
        )
        info: Info = {
            "energy_j": float(self._bot.energy_j),
            "step_energy_j": float(step_energy),
            "slope": float(record.get("slope", 0.0)),
            "roll": float(roll),
            "pitch": float(pitch),
            "tilt": float(self._bot.tilt),
            "collisions": int(self._bot.collisions),
            "tipped": bool(self._bot.tipped),
            "terrain_sample_failed": bool(self._bot.terrain_sample_failed),
            "steps": int(self._bot.steps),
            "goal_distance": float(goal_distance),
            "reached_goal": bool(self._bot.reached_goal),
            "command": str(record.get("command", "hold")),
            "pose_x": float(self._bot.pose.x),
            "pose_y": float(self._bot.pose.y),
            "path_target_x": float(target_x),
            "path_target_y": float(target_y),
            "condition": asdict(condition) if condition is not None else {},
            # D-021: current (post-update) slow-down demand as a bounded scalar.
            "adapter_bias": self._adapter.bias(condition) if (
                self._adapter is not None and condition is not None
            ) else 0.0,
        }
        # D-053: the real-event severity prior is public only for hazard runs;
        # a default gym keeps the exact legacy info whitelist. It is one
        # bounded float, never a grid, seed, array or event location.
        if self._hazard is not None:
            info["hazard_prior"] = float(self._hazard)
        return info


__all__ = ["TerrainGym", "Action", "Info"]
