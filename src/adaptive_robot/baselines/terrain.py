"""Terrain-aware baselines: Nav2-style costmap, TERP-style attention, and oracle.

The two fair controllers in this module read only the six-condition vector in
observation[8:14], the sensor features in observation[0:8] and the whitelisted
info. The oracle is the only controller in the whole suite that is allowed to
touch the hidden field, and it is marked privileged in its metadata.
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

    Citation
    --------
    Navigation2 costmap_2d inflation layer (ROS 2 Navigation stack documentation);
    Lu, Hershberger & Smart (2014), "Layered Costmaps for Context-Sensitive
    Navigation", IEEE/RSJ IROS.
    """

    name = "slope_costmap_nav2"
    algorithm = "Nav2 layered costmap: inflated slope/roughness and obstacle layers, lowest-cost heading"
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
        alpha = wrap_angle(state["heading_to_goal"])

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
    goal-heading and obstacle costs. Softmax attention weights turn the risks
    into a soft least-cost waypoint, whose bearing sets steering and whose
    expected risk sets speed. This is an analogue of TERP's risk attention, not
    a claim to reproduce its exact graph search.

    Citation
    --------
    Weerakoon, Kim & Kapadia (2022), "TERP: Reliable and Efficient Path Planning
    in Unknown Terrain", IEEE International Conference on Robotics and
    Automation (ICRA). Attention mechanism: Bahdanau, Cho & Bengio (2015),
    ICLR.
    """

    name = "terp_elevation_attention"
    algorithm = "TERP-style risk attention over elevation/condition features producing a least-cost waypoint"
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
        alpha = wrap_angle(state["heading_to_goal"])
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
    reads local point samples from the gym's private ``_terrain`` field plus
    the true robot pose and goal. It never reads the global height/soil arrays
    or any generation parameter directly; it uses the field's public point
    query API at a short lookahead, which is information no onboard sensor
    provides. It therefore bounds what perfect local terrain knowledge could
    achieve and must be reported separately from the five fair baselines.
    """

    name = "oracle_terrain_upper_bound"
    algorithm = "Privileged local terrain sampling: least-cost heading from true slope/roughness/friction/steps"
    citation = "Upper-bound control (not a published fair baseline); uses hidden field point queries"
    privileged = True
    advantage = (
        "PRIVILEGED: private TerrainField local samples plus true pose/goal; "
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
        # Validate the same contract the fair baselines see, then use the
        # privileged field for the terrain part of the decision.
        self._observe(observation, info)
        field = self._field()
        bot = self._gym.bot
        pose = bot.pose
        goal = self._gym.goal
        desired = math.atan2(float(goal[1]) - pose.y, float(goal[0]) - pose.x)

        best_heading = pose.theta
        best_cost = math.inf
        blocked_lookahead = False
        for offset in np.linspace(-math.pi / 2.0, math.pi / 2.0, self.headings):
            theta = float(pose.theta) + float(offset)
            sx = float(pose.x) + self.lookahead * math.cos(theta)
            sy = float(pose.y) + self.lookahead * math.sin(theta)
            sample = field.sample(sx, sy)
            blocked = bool(field.is_blocked(sx, sy, self.robot_radius))
            cost = (
                1.20 * max(0.0, float(sample.step_height))
                + 1.00 * max(0.0, float(sample.slope))
                + 0.80 * max(0.0, float(sample.roughness))
                + 0.80 * (1.0 - max(0.0, min(1.0, float(sample.friction))))
                + 3.00 * blocked
                + 1.00 * abs(wrap_angle(desired - theta)) / math.pi
            )
            if math.isfinite(cost) and cost < best_cost:
                best_cost = cost
                best_heading = theta
                blocked_lookahead = blocked

        here = field.sample(float(pose.x), float(pose.y))
        friction = float(np.clip(here.friction, 0.0, 1.0))
        slope = float(np.clip(here.slope, 0.0, math.pi / 2.0))
        roughness = float(np.clip(here.roughness, 0.0, 1.0))
        speed = (
            self.max_speed
            * float(np.clip(friction, 0.20, 1.0))
            * float(np.clip(1.0 - slope / (math.pi / 2.0), 0.10, 1.0))
            * float(np.clip(1.0 - 0.50 * roughness, 0.20, 1.0))
            * (0.30 if blocked_lookahead else 1.0)
        )
        steering = wrap_angle(best_heading - pose.theta) / (math.pi / 2.0)
        return as_action(speed, steering, self.max_speed)


__all__ = [
    "SlopeCostmapBaseline", "TERPStyleBaseline", "OracleBaseline",
]
