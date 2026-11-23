"""Terrain-aware baselines: Nav2-style costmap, TERP-style attention, and oracle.

The two fair controllers in this module read only the six-condition vector in
observation[8:14], the sensor features in observation[0:8] and the whitelisted
info. Since D-044 they steer toward the gym's public occupancy-grid A* waypoint
via the heading error in observation[1] (the sensor's error to that same waypoint),
NOT straight at the goal, so they can traverse the 0.6 m gate. The exposed
``pose_x``/``pose_y``/``path_target_x``/``path_target_y`` scalars supply lookahead
distance and pose telemetry only. That A* path is NOT hidden terrain data: it is
derived only from the public occupancy grid and is provided to every method equally.

The oracle is the only controller in the whole suite that is allowed to touch
the hidden field, and it is marked privileged in its metadata. Since D-044 its
privileged field samples are used for SPEED only; its STEERING follows the same
public A* waypoint as the fair baselines. It stays excluded from FAIR_BASELINES.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from . import (
    Baseline,
    DEFAULT_LIDAR_RANGE,
    DEFAULT_MAX_SPEED,
    DEFAULT_SAFETY_DISTANCE,
    as_action,
    path_heading_error,
    wrap_angle,
)


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a finite 1-D score vector."""

    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size == 0:
        return values
    values = np.where(np.isfinite(values), values, -1e30)
    shifted = values - float(np.max(values))
    weights = np.exp(shifted)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        return np.full(values.shape, 1.0 / values.size)
    return weights / total


class SlopeCostmapBaseline(Baseline):
    """Nav2-style inflated local costmap over candidate headings.

    Algorithm
    ---------
    A 2-D occupancy costmap with an inflation layer grows obstacle and
    high-cost terrain outwards before the planner picks a low-cost route. Here
    the same operation is performed in the one-dimensional heading space the
    observation supports: the measured slope/roughness/slip hazard is inflated
    with a Gaussian footprint over nearby headings, an obstacle layer is
    inflated from the measured minimum LiDAR range, and the lowest-cost heading
    is followed. No terrain samples beyond the observation are used.

    Since D-044 the "goal" cost term uses the heading error to the public
    occupancy-grid A* waypoint from observation[1], not the goal endpoint. The
    A* path is shared with every method equally and is not hidden terrain data.

    Citation
    --------
    Navigation2 costmap_2d inflation layer (ROS 2 Navigation stack documentation);
    Lu, Hershberger & Smart (2014), "Layered Costmaps for Context-Sensitive
    Navigation", IEEE/RSJ IROS.
    """

    name = "slope_costmap_nav2"
    algorithm = "Nav2 layered costmap: inflated slope/roughness and obstacle layers, lowest-cost heading toward the public A* waypoint"
    citation = "Lu, Hershberger & Smart 2014, IEEE/RSJ IROS (layered costmaps); ROS 2 Navigation2 costmap_2d"

    def __init__(
        self,
        max_speed: float = DEFAULT_MAX_SPEED,
        headings: int = 13,
        terrain_sigma: float = 0.70,
        obstacle_sigma: float = 0.60,
        inflation_radius: float = 1.00,
        w_goal: float = 1.20,
        w_obstacle: float = 1.50,
    ) -> None:
        super().__init__(max_speed)
        self.headings = max(3, int(headings))
        self.terrain_sigma = max(0.05, float(terrain_sigma))
        self.obstacle_sigma = max(0.05, float(obstacle_sigma))
        self.inflation_radius = max(0.10, float(inflation_radius))
        self.w_goal = float(w_goal)
        self.w_obstacle = float(w_obstacle)

    def reset(self, seed: int, family: str) -> None:
        self._record(seed, family)

    def act(
        self,
        observation: Any,
        info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[float, float]:
        state, public = self._observe(observation, info)

        measured_slope = float(np.clip(public.get("slope", 0.0), 0.0, math.pi / 2.0))
        slope_norm = max(state["slope_norm"], measured_slope / (math.pi / 2.0))
        hazard = float(
            np.clip(
                0.50 * slope_norm
                + 0.30 * state["roughness"]
                + 0.20 * state["slip"],
                0.0,
                1.0,
            )
        )
        obstacle = float(
            np.clip(1.0 - state["min_lidar"] / self.inflation_radius, 0.0, 1.0)
        )
        # D-044: align the costmap's goal layer with the public A* waypoint.
        alpha = path_heading_error(state)

        best_heading = 0.0
        best_cost = math.inf
        for theta in np.linspace(-math.pi / 2.0, math.pi / 2.0, self.headings):
            heading_cost = abs(wrap_angle(alpha - float(theta))) / math.pi
            terrain_layer = hazard * math.exp(
                -0.5 * (float(theta) / self.terrain_sigma) ** 2
            )
            obstacle_layer = self.w_obstacle * obstacle * math.exp(
                -0.5 * (float(theta) / self.obstacle_sigma) ** 2
            )
            cost = self.w_goal * heading_cost + terrain_layer + obstacle_layer
            if math.isfinite(cost) and cost < best_cost:
                best_cost = cost
                best_heading = float(theta)

        steering = best_heading / (math.pi / 2.0)
        clearance_scale = float(
            np.clip((state["min_lidar"] - 0.15) / DEFAULT_SAFETY_DISTANCE, 0.20, 1.0)
        )
        speed = self.max_speed * float(np.clip(1.0 - 0.60 * hazard, 0.15, 1.0)) * clearance_scale
        return as_action(speed, steering, self.max_speed)


class TERPStyleBaseline(Baseline):
    """TERP-style elevation-attention analogue over candidate waypoints.

    Algorithm
    ---------
    TERP builds a risk-aware graph whose edge costs grow with elevation
    variance and chooses a least-risk route. Here the graph is replaced by an
    additive-attention layer over angular waypoint candidates: the query is the
    six-dimensional self-supervised terrain condition plus local slope; each
    key is that condition gated by a forward sensor footprint, together with
    heading and obstacle costs. Softmax attention weights turn the risks into a
    soft least-cost waypoint, whose bearing sets steering and whose expected
    risk sets speed. This is an analogue of TERP's risk attention, not a claim
    to reproduce its exact graph search.

    Since D-044 the heading term uses the heading error to the public
    occupancy-grid A* waypoint from observation[1], not the goal endpoint. That
    path is shared with every method equally and is not hidden terrain data.

    Citation
    --------
    Weerakoon, Kim & Kapadia (2022), "TERP: Reliable and Efficient Path Planning
    in Unknown Terrain", IEEE International Conference on Robotics and
    Automation (ICRA). Attention mechanism: Bahdanau, Cho & Bengio (2015),
    ICLR.
    """

    name = "terp_elevation_attention"
    algorithm = "TERP-style risk attention over elevation/condition features producing a least-cost waypoint aligned to the public A* path"
    citation = "Weerakoon, Kim & Kapadia, ICRA 2022 (TERP); Bahdanau, Cho & Bengio, ICLR 2015 (attention)"

    def __init__(
        self,
        max_speed: float = DEFAULT_MAX_SPEED,
        headings: int = 11,
        waypoint_radius: float = 0.80,
        footprint_sigma: float = 0.80,
        temperature: float = 0.50,
        w_heading: float = 0.50,
        w_obstacle: float = 0.40,
    ) -> None:
        super().__init__(max_speed)
        self.headings = max(3, int(headings))
        self.waypoint_radius = max(0.10, float(waypoint_radius))
        self.footprint_sigma = max(0.05, float(footprint_sigma))
        self.temperature = max(0.05, float(temperature))
        self.w_heading = float(w_heading)
        self.w_obstacle = float(w_obstacle)

    def reset(self, seed: int, family: str) -> None:
        self._record(seed, family)

    def act(
        self,
        observation: Any,
        info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[float, float]:
        state, public = self._observe(observation, info)

        cond = np.array(
            [
                state["condition_roughness"],
                state["condition_slip"],
                state["tilt_variance"],
                state["odom_error"],
                state["slope_norm"],
                state["contact_uncertainty"],
            ],
            dtype=float,
        )
        measured_slope = float(np.clip(public.get("slope", 0.0), 0.0, math.pi / 2.0))
        local_slope = max(state["slope_norm"], measured_slope / (math.pi / 2.0))
        query = np.concatenate([cond, np.array([local_slope], dtype=float)])
        # D-044: the attention key's heading cost follows the public A* waypoint.
        alpha = path_heading_error(state)
        obstacle = float(
            np.clip(1.0 - state["min_lidar"] / DEFAULT_LIDAR_RANGE, 0.0, 1.0)
        )

        risks = []
        points = []
        for theta in np.linspace(-math.pi / 2.0, math.pi / 2.0, self.headings):
            gate = math.exp(-0.5 * (float(theta) / self.footprint_sigma) ** 2)
            key = np.concatenate(
                [
                    cond * gate,
                    np.array([local_slope * gate], dtype=float),
                    np.array(
                        [
                            self.w_heading * abs(wrap_angle(alpha - float(theta))) / math.pi,
                            self.w_obstacle * obstacle * gate,
                        ],
                        dtype=float,
                    ),
                ]
            )
            risk = float(np.dot(query, key[: query.size])) + float(key[query.size])
            risk += float(key[query.size + 1])
            risks.append(risk if math.isfinite(risk) else 1e6)
            points.append(
                (
                    self.waypoint_radius * math.cos(float(theta)),
                    self.waypoint_radius * math.sin(float(theta)),
                )
            )

        risk_array = np.asarray(risks, dtype=float)
        weights = _softmax(-risk_array / self.temperature)
        waypoint_x = float(np.dot(weights, np.array([p[0] for p in points])))
        waypoint_y = float(np.dot(weights, np.array([p[1] for p in points])))
        bearing = math.atan2(waypoint_y, waypoint_x)
        steering = bearing / (math.pi / 2.0)

        expected_risk = float(np.clip(np.dot(weights, risk_array) / query.size, 0.0, 1.0))
        clearance_scale = float(
            np.clip((state["min_lidar"] - 0.15) / DEFAULT_SAFETY_DISTANCE, 0.20, 1.0)
        )
        speed = self.max_speed * float(np.clip(1.0 - 0.80 * expected_risk, 0.15, 1.0)) * clearance_scale
        return as_action(speed, steering, self.max_speed)


class OracleBaseline(Baseline):
    """PRIVILEGED upper bound using local samples of the hidden terrain field.

    This baseline is NOT a fair comparison. It is bound to a TerrainGym and
    reads local point samples from the gym's private ``_terrain`` field. Since
    D-044 that privilege is used for SPEED ONLY: STEERING uses the same obs[1]
    heading error to the public A* waypoint as every fair baseline, so the
    oracle is not given a free pass through the 0.6 m gate.
    It never reads the global height/soil arrays or any generation parameter
    directly; it uses the field's public point query API at a short lookahead,
    which is information no onboard sensor provides. It therefore bounds what
    perfect local terrain knowledge could contribute to the speed law and must
    be reported separately from the five fair baselines.
    """

    name = "oracle_terrain_upper_bound"
    algorithm = "Public A* waypoint steering plus privileged local terrain sampling for SPEED only"
    citation = "Upper-bound control (not a published fair baseline); uses hidden field point queries for speed"
    privileged = True
    advantage = (
        "PRIVILEGED: private TerrainField local samples for speed only; "
        "unfair advantage, never average with the fair baselines"
    )

    def __init__(
        self,
        gym: Any = None,
        max_speed: float = DEFAULT_MAX_SPEED,
        lookahead: float = 0.90,
        headings: int = 13,
        robot_radius: float = 0.16,
    ) -> None:
        super().__init__(max_speed)
        self._gym = gym
        self.lookahead = max(0.10, float(lookahead))
        self.headings = max(3, int(headings))
        self.robot_radius = max(0.0, float(robot_radius))

    def bind_gym(self, gym: Any) -> None:
        """Attach the gym whose private field may be sampled (privilege)."""

        self._gym = gym

    def reset(self, seed: int, family: str) -> None:
        self._record(seed, family)

    def _field(self) -> Any:
        """Resolve the private field lazily; only the oracle may do this."""

        field = getattr(self._gym, "_terrain", None)
        if field is None:
            raise RuntimeError(
                "OracleBaseline needs a bound, reset TerrainGym. "
                "Call OracleBaseline(gym=...) or bind_gym(gym) and reset the gym first."
            )
        return field

    def act(
        self,
        observation: Any,
        info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[float, float]:
        # Validate the same contract the fair baselines see. STEERING uses only
        # the obs[1] heading error to the public A* waypoint, never the field.
        state, _public = self._observe(observation, info)
        beta = path_heading_error(state)
        steering = float(np.clip(wrap_angle(beta) / (math.pi / 2.0), -1.0, 1.0))

        # SPEED ONLY: privileged local point samples of the hidden field. The
        # probes are placed around the waypoint bearing purely to size a speed
        # hazard; no heading is ever selected from a terrain sample.
        field = self._field()
        pose = self._gym.bot.pose
        heading = wrap_angle(float(pose.theta) + beta)
        # A narrow privilege-only fan of lookahead probes around the waypoint
        # bearing. It chooses NO heading; it only measures the worst local
        # hazard so the speed law can brake conservatively.
        hazards = []
        blocked = False
        for offset in np.linspace(-0.25, 0.25, self.headings):
            theta = wrap_angle(heading + float(offset))
            sx = float(pose.x) + self.lookahead * math.cos(theta)
            sy = float(pose.y) + self.lookahead * math.sin(theta)
            probe = field.sample(sx, sy)
            hazards.append(
                max(0.0, float(probe.step_height)) + max(0.0, float(probe.slope))
            )
            blocked = blocked or bool(field.is_blocked(sx, sy, self.robot_radius))
        here = field.sample(float(pose.x), float(pose.y))
        friction = float(np.clip(here.friction, 0.0, 1.0))
        slope = float(np.clip(here.slope, 0.0, math.pi / 2.0))
        roughness = float(np.clip(here.roughness, 0.0, 1.0))
        forward_hazard = float(
            np.clip(0.50 * max(hazards), 0.0, 1.0)
        )
        speed = (
            self.max_speed
            * float(np.clip(friction, 0.20, 1.0))
            * float(np.clip(1.0 - slope / (math.pi / 2.0), 0.10, 1.0))
            * float(np.clip(1.0 - 0.50 * roughness, 0.20, 1.0))
            * float(np.clip(1.0 - 0.50 * forward_hazard, 0.20, 1.0))
            * (0.30 if blocked else 1.0)
        )
        return as_action(speed, steering, self.max_speed)


__all__ = [
    "SlopeCostmapBaseline", "TERPStyleBaseline", "OracleBaseline",
]
