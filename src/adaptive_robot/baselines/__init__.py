"""Competent, observation-only baselines for the terrain-adaptive benchmark (D-030).

Every controller in this package drives the *same* :class:`~adaptive_robot.sim.gym.TerrainGym`
with the *same* 19-float observation and the same whitelisted info dict as the
proposed method. None of them receives the TerrainField, the height/soil arrays,
the seed, the terrain family parameters or the gap position.
The single exception is :class:`~adaptive_robot.baselines.terrain.OracleBaseline`,
which is explicitly bound to a gym and reads local samples from its private
field as an upper bound (for SPEED only since D-044). It is marked
``privileged = True`` everywhere.

Path following since D-044
--------------------------
All baselines now steer toward the gym's lookahead waypoint on the occupancy-grid
A* path. The steering signal is the heading error in observation[1] (the sensor's
bearing error to that same waypoint); the four exposed info scalars ``pose_x``,
``pose_y``, ``path_target_x`` and ``path_target_y`` supply lookahead distance and
pose telemetry only. That path is planned by ``sim.planner.plan_path`` from the
PUBLIC occupancy grid (start and goal only); it is NOT hidden terrain data: no
height/soil array sample, seed, gap parameter or family parameter crosses this
boundary, and every method (including the oracle and the proposed method) sees
the same waypoint. Driving straight at the goal used to pin the comparators
against the 0.6 m gate; following the A* path lets them traverse the corridor.

A baseline is intentionally small: ``reset(seed, family)`` starts an episode and
``act(observation, info)`` returns ``(target_speed, steering)`` in exactly the
form ``TerrainGym.step(action=...)`` accepts. Steering is normalised to
[-1, 1] (the gym maps it to +/- max_yaw_rate), and speed is in m/s clipped to
[-max_speed, max_speed]. Since D-043 the gym routes each override through the
SAME DriveController safety layer as the proposed method.

This module owns the shared interface and the decoding/sanitising helpers. The
concrete controllers live in :mod:`classical`, :mod:`terrain` and
:mod:`static_ltc`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, Mapping, Optional, Protocol, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Observation contract (mirrors TerrainGym.OBSERVATION_LAYOUT exactly).
#   [0:8]   legacy eight sensor features, each divided by a fixed scale
#   [8:14]  TerrainCondition.as_vector() (bounded, slope normalised by pi/2)
#   [14]    goal distance / world diagonal
#   [15]    heading error to goal / pi
#   [16]    steps / max_steps
#   [17]    terminated flag
#   [18]    truncated flag
# ---------------------------------------------------------------------------
OBS_FEATURES = slice(0, 8)
OBS_CONDITION = slice(8, 14)
OBS_GOAL_DISTANCE = 14
OBS_HEADING_TO_GOAL = 15
OBS_STEPS = 16
OBS_TERMINATED = 17
OBS_TRUNCATED = 18
OBSERVATION_SIZE = 19

# Denominators used by sensors.SensorSuite.read when it builds features[0:8].
FEATURE_SCALES: Tuple[float, ...] = (1.5, 1.5, 1.0, 1.0, 2.5, 0.6, 0.3, 2.0)

# The exact info keys the gym publishes. Baselines may read only these.
# D-043 added the four public A* path scalars; D-044 admits them here so every
# baseline can steer toward the same waypoint. They are derived from the public
# occupancy grid only and contain no hidden terrain samples.
PATH_TARGET_INFO_KEYS: Tuple[str, ...] = (
    "pose_x", "pose_y", "path_target_x", "path_target_y",
)
ALLOWED_INFO_KEYS = frozenset(
    {
        "energy_j", "step_energy_j", "slope", "roll", "pitch", "tilt",
        "collisions", "tipped", "terrain_sample_failed", "steps",
        "goal_distance", "reached_goal", "command", "condition",
        "adapter_bias",
        *PATH_TARGET_INFO_KEYS,
    }
)

# Tokens that would indicate a leak of hidden generation state.
# D-044: "path" and "waypoint" are deliberately NOT forbidden any more -- the
# public A* path scalars are shared equally with every method. Genuine hidden
# terrain/generation tokens remain forbidden (seed, height, soil, gap, array,
# grid, param, and friends).
FORBIDDEN_INFO_TOKENS: Tuple[str, ...] = (
    "seed", "height", "soil", "gap", "array", "amplitude", "patch",
    "resolution", "grid", "param", "family", "terrain_seed", "generation",
    "field", "occupancy", "raw_terrain",
)

# Defaults mirrored from SimConfig so a baseline needs no config object.
DEFAULT_MAX_SPEED = 0.55
DEFAULT_WHEEL_BASE = 0.32
DEFAULT_OMEGA_MAX = 2.0 * DEFAULT_MAX_SPEED / DEFAULT_WHEEL_BASE
DEFAULT_SAFETY_DISTANCE = 0.50
DEFAULT_LIDAR_RANGE = 4.0


def _finite(value: Any, default: float = 0.0) -> float:
    """Cast to a finite float, substituting ``default`` for bad input."""

    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def decode_observation(observation: Any) -> Dict[str, float]:
    """Convert the 19-float observation into named, physically scaled values.

    Only the public observation is read. The feature scales are the ones used
    by ``sim.sensors.SensorSuite``; undoing them yields metres/radians so the
    geometric controllers work in real units.
    """

    obs = np.asarray(observation, dtype=float).reshape(-1)
    if obs.size != OBSERVATION_SIZE:
        raise ValueError("observation must have 19 floats, got %d" % obs.size)
    if not np.all(np.isfinite(obs)):
        raise ValueError("observation contains non-finite values")

    raw = obs[OBS_FEATURES] * np.asarray(FEATURE_SCALES, dtype=float)
    cond = obs[OBS_CONDITION]
    return {
        "path_error": float(raw[0]),
        "heading_error_path": float(raw[1]),
        "roughness": 0.5 * (float(raw[2]) + float(cond[0])),
        "slip": 0.5 * (float(raw[3]) + float(cond[1])),
        "min_lidar": float(raw[4]),
        "ultrasonic": float(raw[5]),
        "imu_tilt": float(raw[6]),
        "rpm_delta": float(raw[7]),
        "condition_roughness": float(cond[0]),
        "condition_slip": float(cond[1]),
        "tilt_variance": float(cond[2]),
        "odom_error": float(cond[3]),
        "slope_norm": float(cond[4]),
        "contact_uncertainty": float(cond[5]),
        "goal_distance_norm": float(obs[OBS_GOAL_DISTANCE]),
        "heading_to_goal": math.pi * float(obs[OBS_HEADING_TO_GOAL]),
        "steps_norm": float(obs[OBS_STEPS]),
        "terminated": float(obs[OBS_TERMINATED]),
        "truncated": float(obs[OBS_TRUNCATED]),
    }


def public_info(info: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return a copy containing only the gym's whitelisted info keys.

    Nothing else is forwarded to a baseline. Complex values are reduced to
    bounded scalars (the ``condition`` dict keeps its six named floats).
    """

    if not info:
        return {}
    source: Mapping[str, Any] = info
    out: Dict[str, Any] = {}
    for key in ALLOWED_INFO_KEYS:
        if key not in source:
            continue
        value = source[key]
        if isinstance(value, Mapping):
            out[key] = {
                str(name): _finite(number)
                for name, number in value.items()
            }
        elif isinstance(value, bool) or isinstance(value, str):
            out[key] = value
        elif isinstance(value, (int, float, np.integer, np.floating)):
            out[key] = _finite(value)
    return out


def as_action(speed: Any, steering: Any, max_speed: float = DEFAULT_MAX_SPEED) -> Tuple[float, float]:
    """Return a finite, bounded ``(target_speed, steering)`` action pair."""

    cap = abs(_finite(max_speed, DEFAULT_MAX_SPEED))
    if cap <= 0.0:
        cap = DEFAULT_MAX_SPEED
    return (
        float(np.clip(_finite(speed), -cap, cap)),
        float(np.clip(_finite(steering), -1.0, 1.0)),
    )


def wrap_angle(angle: float) -> float:
    """Wrap an angle into [-pi, pi] using a numerically stable formulation."""

    value = _finite(angle)
    return math.atan2(math.sin(value), math.cos(value))


def path_waypoint_distance(public: Mapping[str, Any]) -> Optional[float]:
    """Metres from the robot pose to the public A* lookahead waypoint, if exposed.

    Used by pure pursuit for its real lookahead length. The four scalars are
    otherwise pose telemetry: they do not drive steering (see
    :func:`path_heading_error`).
    """

    if not all(key in public for key in PATH_TARGET_INFO_KEYS):
        return None
    px = _finite(public["pose_x"])
    py = _finite(public["pose_y"])
    tx = _finite(public["path_target_x"])
    ty = _finite(public["path_target_y"])
    distance = math.hypot(tx - px, ty - py)
    return distance if math.isfinite(distance) and distance > 1e-9 else None


def path_heading_error(decoded: Mapping[str, float]) -> float:
    """Heading error (rad) to the planner's lookahead A* waypoint.

    ``sim.sensors.SensorSuite.read`` computes observation[1] as
    ``wrap_angle(bearing_to_waypoint - pose_heading)`` against the SAME
    ``path_index + lookahead`` waypoint the gym plans on its PUBLIC occupancy
    grid. Undoing the fixed 1.5 scale in :func:`decode_observation` therefore
    yields the path heading error directly; it is the steering signal for every
    baseline. It contains no hidden terrain sample and no goal bearing
    (obs[15] stays decoding/progress telemetry only).

    The four exposed info scalars (``pose_x``, ``pose_y``, ``path_target_x``,
    ``path_target_y``) supply lookahead distance and pose telemetry, not the
    steering bearing: their world bearing would cancel the pose-heading term
    already embedded in obs[1], so re-deriving a bearing from them would be an
    algebraic identity rather than an independent measurement.
    """

    return wrap_angle(decoded.get("heading_error_path", 0.0))


class BaselineProtocol(Protocol):
    """Structural interface every baseline satisfies (used by the runner)."""

    name: str
    privileged: bool
    advantage: str

    def reset(self, seed: int, family: str) -> None: ...

    def act(
        self,
        observation: Any,
        info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[float, float]: ...


class Baseline(ABC):
    """Base class for observation-only TerrainGym controllers.

    Subclasses declare ``name``, ``algorithm`` and ``citation`` and implement
    ``reset`` and ``act``. ``last_info`` always holds the sanitised whitelist,
    so any baseline can be logged with exactly the same info keys as the gym.
    """

    name: str = "unnamed"
    algorithm: str = "unspecified"
    citation: str = "unspecified"
    privileged: bool = False
    advantage: str = "none; observation and whitelisted info only"
    # No baseline in this suite learns online. The proposed method (outside
    # this package) is the only controller with an OnlineTerrainAdapter.
    online_adaptation: bool = False

    def __init__(self, max_speed: float = DEFAULT_MAX_SPEED) -> None:
        self.max_speed = abs(_finite(max_speed, DEFAULT_MAX_SPEED)) or DEFAULT_MAX_SPEED
        self.seed: Optional[int] = None
        self.family: Optional[str] = None
        self.last_info: Dict[str, Any] = {}

    @abstractmethod
    def reset(self, seed: int, family: str) -> None:
        """Start a fresh episode with the given seed and terrain family."""

    @abstractmethod
    def act(
        self,
        observation: Any,
        info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[float, float]:
        """Map one observation/info pair to ``(target_speed, steering)``."""

    def _record(self, seed: int, family: str) -> None:
        """Store episode labels; never used to look up hidden terrain data."""

        self.seed = int(seed)
        self.family = str(family)
        self.last_info = {}

    def _observe(
        self,
        observation: Any,
        info: Optional[Mapping[str, Any]],
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Decode the observation and sanitise info for one control step."""

        decoded = decode_observation(observation)
        public = public_info(info)
        self.last_info = public
        return decoded, public

    def describe(self) -> Dict[str, Any]:
        """Metadata for the benchmark report, including the oracle caveat."""

        return {
            "name": self.name,
            "algorithm": self.algorithm,
            "citation": self.citation,
            "privileged": bool(self.privileged),
            "advantage": self.advantage,
            "online_adaptation": bool(self.online_adaptation),
            "info_keys": sorted(self.last_info),
        }


# Imported last so the submodules can use the interface and helpers above.
from .classical import APurePursuitBaseline, DWABaseline  # noqa: E402
from .terrain import (  # noqa: E402
    OracleBaseline,
    SlopeCostmapBaseline,
    TERPStyleBaseline,
)
from .static_ltc import StaticLTCBaseline  # noqa: E402

# All six baselines. The oracle is included for reference but must never be
# averaged into a fair comparison; FAIR_BASELINES is the comparison set.
BASELINES: Tuple[type, ...] = (
    APurePursuitBaseline,
    DWABaseline,
    SlopeCostmapBaseline,
    TERPStyleBaseline,
    StaticLTCBaseline,
    OracleBaseline,
)
FAIR_BASELINES: Tuple[type, ...] = tuple(b for b in BASELINES if not b.privileged)


def make_baselines(gym: Any = None) -> Dict[str, Baseline]:
    """Construct one instance of every baseline, keyed by ``name``.

    Pass the gym to bind the privileged oracle to its private field. Without a
    gym the oracle is still listed (and labelled) but raises on ``act`` until
    ``bind_gym`` is called; the five fair baselines need no gym at all.
    """

    instances: Dict[str, Baseline] = {}
    for cls in BASELINES:
        if cls is OracleBaseline:
            instance = cls(gym=gym)
        else:
            instance = cls()
        instances[instance.name] = instance
    return instances


__all__ = [
    "Baseline", "BaselineProtocol", "BASELINES", "FAIR_BASELINES",
    "make_baselines", "ALLOWED_INFO_KEYS", "FORBIDDEN_INFO_TOKENS",
    "PATH_TARGET_INFO_KEYS", "path_waypoint_distance", "path_heading_error",
    "OBSERVATION_SIZE", "OBS_FEATURES", "OBS_CONDITION",
    "OBS_GOAL_DISTANCE", "OBS_HEADING_TO_GOAL", "OBS_STEPS",
    "OBS_TERMINATED", "OBS_TRUNCATED", "FEATURE_SCALES",
    "DEFAULT_MAX_SPEED", "DEFAULT_OMEGA_MAX", "DEFAULT_WHEEL_BASE",
    "DEFAULT_SAFETY_DISTANCE", "DEFAULT_LIDAR_RANGE",
    "decode_observation", "public_info", "as_action", "wrap_angle",
    "APurePursuitBaseline", "DWABaseline", "SlopeCostmapBaseline",
    "TERPStyleBaseline", "StaticLTCBaseline", "OracleBaseline",
]
