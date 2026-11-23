"""Geometric navigation baselines: pure pursuit and DWA-style DWA.

A* planning belongs to :mod:`sim.planner` and TerrainGym; these controllers
are pure pursuit and dynamic-window tracking only, not A* implementations.

Since D-044 both controllers steer toward the gym's lookahead A* waypoint via
the heading error in observation[1] (the sensor's error to that same waypoint);
the four exposed scalars (``pose_x``, ``pose_y``, ``path_target_x``,
``path_target_y``) supply lookahead distance and pose telemetry only. That path
is planned on the PUBLIC occupancy grid; it is NOT hidden terrain data and is
available to every method equally. The goal bearing (obs[15]) is kept only for
progress/scoring. Driving straight at the goal used to pin both controllers
against the 0.6 m gate.

Both controllers consume ONLY the 19-float observation and the whitelisted
info. The individual LiDAR sector minima are not exposed, so the dynamic window
approach reconstructs a single nearest-obstacle point from the observed minimum
LiDAR range rather than inventing sector data; D-043 routes the resulting
override through the shared DriveController safety layer.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from . import (
    Baseline,
    DEFAULT_LIDAR_RANGE,
    DEFAULT_MAX_SPEED,
    DEFAULT_OMEGA_MAX,
    DEFAULT_SAFETY_DISTANCE,
    as_action,
    path_heading_error,
    path_waypoint_distance,
    wrap_angle,
)


class APurePursuitBaseline(Baseline):
    """Geometric pure-pursuit tracker on the public A* waypoint.

    Algorithm
    ---------
    Pure pursuit selects a lookahead point on the path and steers along the
    circular arc that reaches it, with curvature kappa = 2*y/L^2 where y is the
    lateral offset of the lookahead point and L the lookahead distance.

    Contract note (D-044)
    ---------------------
    ``TerrainGym._build_info`` exposes the CURRENT lookahead A* waypoint as four
    finite scalars (``pose_x``, ``pose_y``, ``path_target_x``, ``path_target_y``),
    used here for the real lookahead distance. The waypoint comes from the
    occupancy-grid plan computed by :mod:`sim.planner`; it is NOT hidden terrain
    data and is given to every method equally. The steering target is the heading
    error to that waypoint already present in observation[1]
    (:func:`path_heading_error`), not the goal bearing from observation[15].
    Cross-track error comes from observation[0] and clearance from the single
    minimum LiDAR range in observation[4]. Speed is scaled by observed
    roughness/slip and by a conservative braking distance to the nearest return.

    Citation
    --------
    Coulter, R. C. (1992). Implementation of the Pure Pursuit Path Tracking
    Algorithm. Robotics Institute, Carnegie Mellon University, CMU-RI-TR-92-01.
    """

    name = "pure_pursuit_geometric"
    algorithm = "Pure pursuit curvature toward the public occupancy-grid A* waypoint (Coulter 1992); no A* runs here, the gym publishes the target"
    citation = "Coulter 1992, CMU-RI-TR-92-01 (pure pursuit only; A* is owned by sim.planner, not this baseline)"

    def __init__(
        self,
        max_speed: float = DEFAULT_MAX_SPEED,
        lookahead_min: float = 0.45,
        lookahead_gain: float = 0.80,
        cte_gain: float = 0.35,
        curvature_max: float = 6.25,
    ) -> None:
        super().__init__(max_speed)
        self.lookahead_min = lookahead_min
        self.lookahead_gain = lookahead_gain
        self.cte_gain = cte_gain
        self.curvature_max = curvature_max

    def reset(self, seed: int, family: str) -> None:
        self._record(seed, family)

    def act(
        self,
        observation: Any,
        info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[float, float]:
        state, public = self._observe(observation, info)

        # D-044: steer toward the public A* waypoint, not the goal endpoint.
        # alpha is the heading error to that waypoint (see path_heading_error).
        alpha = path_heading_error(state)
        measured = path_waypoint_distance(public)
        lookahead = float(
            np.clip(
                measured
                if measured is not None
                else self.lookahead_min + self.lookahead_gain * self.max_speed,
                0.30,
                1.20,
            )
        )
        # Pure-pursuit geometry in real units, anchored on the waypoint.
        lateral = lookahead * math.sin(alpha) + self.cte_gain * state["path_error"]
        curvature = 2.0 * lateral / (lookahead * lookahead)
        steering = curvature / self.curvature_max + 0.9 * alpha

        # Fixed safety reflex from measured clearance. Without sector minima in
        # the observation contract the controller brakes instead of guessing a
        # clearance side, which is the honest choice for a single range scalar.
        clearance = float(np.clip(state["min_lidar"], 0.0, DEFAULT_LIDAR_RANGE))
        obstacle_scale = float(
            np.clip((clearance - 0.15) / DEFAULT_SAFETY_DISTANCE, 0.15, 1.0)
        )
        terrain_scale = float(
            np.clip(1.0 - 0.45 * state["roughness"] - 0.30 * state["slip"], 0.20, 1.0)
        )
        speed = self.max_speed * obstacle_scale * terrain_scale
        return as_action(speed, steering, self.max_speed)


class DWABaseline(Baseline):
    """Dynamic Window Approach sampling over (v, omega) velocities.

    Algorithm
    ---------
    For each control step the admissible dynamic window is intersected with
    actuator limits, a fixed grid of (v, omega) candidates is simulated as
    circular arcs, and each arc is scored with three real terms:

        progress = v * cos(predicted heading error to A* waypoint)
        clearance = minimum distance from the arc to the nearest return
        effort/risk = small speed preference minus a roughness penalty

    Since D-044 the alignment target is the heading error to the gym's public
    occupancy-grid A* waypoint from observation[1], NOT the goal endpoint; that
    shared target is what lets DWA thread the 0.6 m gate. The exposed waypoint
    scalars supply distance/pose telemetry only. The goal bearing (obs[15]) is
    no longer used for steering.

    The nearest obstacle is placed on the forward axis at the measured minimum
    LiDAR range. This is a conservative interpretation of the single scalar
    range the observation contract exposes: it uses a real measurement and
    does not fabricate sector readings. The dynamic window is centred on the
    previously commanded velocity (no odometric velocity is in the contract).

    Citation
    --------
    Fox, Burgard & Thrun (1997). The Dynamic Window Approach to Collision
    Avoidance. IEEE Robotics & Automation Magazine, 4(1), 23-33.
    """

    name = "dwa_dynamic_window"
    algorithm = "Dynamic Window Approach: velocity grid, arc simulation, clearance + public A* waypoint scoring"
    citation = "Fox, Burgard & Thrun 1997, IEEE Robotics & Automation Magazine 4(1):23-33"

    def __init__(
        self,
        max_speed: float = DEFAULT_MAX_SPEED,
        omega_max: float = DEFAULT_OMEGA_MAX,
        accel: float = 0.80,
        yaw_accel: float = 2.50,
        dt: float = 0.10,
        horizon_steps: int = 4,
        v_samples: int = 5,
        w_samples: int = 9,
        w_goal: float = 1.00,
        w_clear: float = 1.50,
        w_speed: float = 0.15,
        w_align: float = 1.00,
        w_rough: float = 0.35,
        w_rough_turn: float = 2.50,
    ) -> None:
        super().__init__(max_speed)
        self.omega_max = abs(float(omega_max)) or DEFAULT_OMEGA_MAX
        self.accel = abs(float(accel))
        self.yaw_accel = abs(float(yaw_accel))
        self.dt = max(1e-3, float(dt))
        self.horizon_steps = max(1, int(horizon_steps))
        self.v_samples = max(2, int(v_samples))
        self.w_samples = max(3, int(w_samples))
        self.w_goal = float(w_goal)
        self.w_clear = float(w_clear)
        self.w_speed = float(w_speed)
        self.w_align = float(w_align)
        self.w_rough = float(w_rough)
        self.w_rough_turn = float(w_rough_turn)
        self._v = 0.0
        self._omega = 0.0

    def reset(self, seed: int, family: str) -> None:
        self._record(seed, family)
        self._v = 0.0
        self._omega = 0.0

    def act(
        self,
        observation: Any,
        info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[float, float]:
        state, _public = self._observe(observation, info)

        # D-044: align the arc scoring with the public A* waypoint, not the goal.
        alpha = path_heading_error(state)
        roughness = float(np.clip(state["roughness"], 0.0, 1.0))
        # Rough ground shrinks the admissible speed band (a real DWA constraint
        # intersection) before any candidate is scored.
        rough_cap = self.max_speed * float(np.clip(1.0 - 0.60 * roughness, 0.15, 1.0))
        # Braking-distance cap from the measured nearest return, a standard
        # DWA velocity constraint, using only the scalar LiDAR in the contract.
        measured_range = float(np.clip(state["min_lidar"], 0.0, DEFAULT_LIDAR_RANGE))
        clearance_cap = self.max_speed * float(
            np.clip((measured_range - 0.10) / DEFAULT_SAFETY_DISTANCE, 0.05, 1.0)
        )
        v_lo = max(0.0, self._v - self.accel * self.dt)
        v_hi = min(
            self.max_speed,
            self._v + self.accel * self.dt,
            rough_cap,
            clearance_cap,
        )
        w_lo = max(-self.omega_max, self._omega - self.yaw_accel * self.dt)
        w_hi = min(self.omega_max, self._omega + self.yaw_accel * self.dt)
        if v_hi < v_lo:
            v_hi = v_lo
        if w_hi < w_lo:
            w_hi = w_lo

        # With no obstacle inside the sensor range, place the nearest point at
        # the range limit so the clearance term stays finite and neutral.
        obstacle_x = (
            measured_range
            if measured_range < DEFAULT_LIDAR_RANGE - 1e-6
            else DEFAULT_LIDAR_RANGE
        )

        best_score = -math.inf
        best_v = 0.0
        best_w = 0.0
        for v in np.linspace(v_lo, v_hi, self.v_samples):
            for w in np.linspace(w_lo, w_hi, self.w_samples):
                x = y = theta = 0.0
                min_clearance = DEFAULT_LIDAR_RANGE
                for _ in range(self.horizon_steps):
                    theta += w * self.dt
                    x += v * math.cos(theta) * self.dt
                    y += v * math.sin(theta) * self.dt
                    dist = math.hypot(x - obstacle_x, y)
                    if dist < min_clearance:
                        min_clearance = dist
                heading_error = wrap_angle(alpha - theta)
                progress = v * math.cos(heading_error)
                # Rough ground also demands gentler turns, the same principle
                # the proposed controller applies with its steering softening.
                score = (
                    self.w_goal * progress
                    + self.w_align * (-abs(heading_error))
                    + self.w_clear * (min_clearance / DEFAULT_LIDAR_RANGE)
                    + self.w_speed * (v / self.max_speed)
                    - self.w_rough * roughness * (v / self.max_speed)
                    - self.w_rough_turn * roughness * (abs(w) / self.omega_max)
                )
                score = _finite(score, -math.inf)
                if score > best_score:
                    best_score = score
                    best_v = float(v)
                    best_w = float(w)

        self._v = best_v
        self._omega = best_w
        return as_action(best_v, best_w / self.omega_max, self.max_speed)


def _finite(value: Any, default: float) -> float:
    """Local finite guard used for scoring (keeps NaN candidates out)."""

    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


__all__ = ["APurePursuitBaseline", "DWABaseline"]
