"""Adaptive MPC + sensor fusion + terrain estimation + skid-steer kinematics.

Honest scope. This is a small, real, **constrained finite-horizon MPC**, not a
claim of production-grade Nav2 replacement. It optimises `(v, omega)` over a
horizon on a simple differential/skid-steer kinematic model with hard safety
filtering. Sensor fusion is an `ExtendedKalmanFilter` for pose; it is not full
SLAM. Terrain adaptation is an OPTIONAL estimate; nothing is invented.

**Robot targeting (verified read-only from VEEROBOT/BeetleBot @ latest master,
not merged here, not hardware-tested):** official `lyra_bridge` `_inverse_kinematics`
uses `v_left = vx - wz*track_width/2`, `v_right = vx + wz*track_width/2`,
`wheel_radius=0.065`, `track_width=0.377`, `max_wheel_speed=15.7 rad/s`, emits
**4-wheel** `[w_left,w_left,w_right,w_right]` `[FL,RL,FR,RR]`, sends
`CMD_SET_WHEEL_VEL` rad/s to STM32, `cmd_vel_timeout_s=0.5`, `CMD_ARM`/
`CMD_DISARM`/`CMD_EMERGENCY_STOP`. Official `lyra_nav2` uses
**`nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController`**
(`FollowPath`), NOT MPPI. My MPC outputs `geometry_msgs/Twist`-style
`(linear_x, angular_z)`; I preserve `/cmd_vel` -> `lyra_bridge` and do NOT
publish raw motor frames. **Four-wheel skid-steer**, not two-wheel balancing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .command_mapper import CommandMapper
from .liquid_command_adapter import RobotCommand

Vec2 = Tuple[float, float]


def wrap_angle(a: float) -> float:
    return float(math.atan2(math.sin(a), math.cos(a)))


# --------------------------- terrain estimation ---------------------------

@dataclass(frozen=True)
class TerrainEstimate:
    """Terrain/motion estimate. Unknown values stay None; nothing is invented."""

    slip: Optional[float] = None            # [0,1]; None = unknown
    traction: Optional[float] = None        # [0,1]; None = unknown
    motion_error: float = 0.0               # predicted - actual; 0 = none/unknown
    hazard: float = 0.0                     # scalar severity prior; NOT slip proof
    speed_scale: float = 1.0                # MPC speed cap multiplier in (0,1]
    trained: bool = False
    source: str = "untrained"


class TerrainEstimator(Protocol):
    def estimate(self, sequence: Optional[np.ndarray] = None, **kw: Any) -> TerrainEstimate: ...


@dataclass
class ConstantTerrainEstimator:
    estimate_value: TerrainEstimate = field(default_factory=TerrainEstimate)
    name: str = "constant_unknown_terrain"

    def estimate(self, sequence: Optional[np.ndarray] = None, **kw: Any) -> TerrainEstimate:
        return self.estimate_value


@dataclass
class ScalarTerrainEstimator:
    """Wrap a scalar model (LTC/CfC/Govind/DWA...) as a terrain estimate.

    `fn(sequence)->float`. Only `hazard` + `speed_scale` are set. `slip` and
    `traction` stay None unless `provide_slip`/`provide_traction` are explicitly
    given — a generic scalar hazard model is NOT assumed to measure slip. `trained`
    is honest default False.
    """

    fn: Any
    hazard_weight: float = 0.5
    min_speed_scale: float = 0.2
    provide_slip: Optional[float] = None
    provide_traction: Optional[float] = None
    trained: bool = False
    source: str = "scalar_model"
    name: str = "scalar_terrain_estimator"

    def estimate(self, sequence: Optional[np.ndarray] = None, **kw: Any) -> TerrainEstimate:
        raw = float(self.fn(np.asarray(sequence, dtype=float))) if sequence is not None else 0.0
        if not np.isfinite(raw):
            raw = 0.0
        hazard = float(np.clip(raw, 0.0, 1.0)) if (0.0 <= raw <= 1.0) else float(raw)
        speed_scale = float(np.clip(1.0 - self.hazard_weight * max(0.0, hazard), self.min_speed_scale, 1.0))
        return TerrainEstimate(
            slip=self.provide_slip, traction=self.provide_traction, motion_error=0.0,
            hazard=hazard, speed_scale=speed_scale, trained=self.trained, source=self.source,
        )


# ------------------------------ sensor fusion -----------------------------

@dataclass
class EKFPose:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0


class ExtendedKalmanFilter:
    """Pose EKF `(x,y,theta)`. Honest: no SLAM, no bias, no async handling."""

    def __init__(self, pose: Optional[EKFPose] = None, P: Optional[np.ndarray] = None,
                 Q: Optional[np.ndarray] = None, R_pose: Optional[np.ndarray] = None,
                 R_yaw: Optional[np.ndarray] = None):
        self.pose = pose or EKFPose()
        self.P = (P if P is not None else np.diag([0.05, 0.05, 0.05])).astype(float)
        self.Q = (Q if Q is not None else np.diag([0.01, 0.01, 0.005])).astype(float)
        self.R_pose = (R_pose if R_pose is not None else np.diag([0.02, 0.02, 0.02])).astype(float)
        self.R_yaw = float(R_yaw if R_yaw is not None else 0.01)

    def state(self) -> np.ndarray:
        return np.array([self.pose.x, self.pose.y, self.pose.theta], dtype=float)

    def predict(self, v: float, omega: float, dt: float) -> None:
        x, y, th = self.pose.x, self.pose.y, self.pose.theta
        mid = th + 0.5 * omega * dt
        nx = x + v * math.cos(mid) * dt
        ny = y + v * math.sin(mid) * dt
        nth = wrap_angle(th + omega * dt)
        F = np.array([
            [1.0, 0.0, -v * math.sin(mid) * dt],
            [0.0, 1.0, v * math.cos(mid) * dt],
            [0.0, 0.0, 1.0],
        ])
        self.P = F @ self.P @ F.T + self.Q * dt
        self.pose = EKFPose(nx, ny, nth)

    def update_pose(self, z: Sequence[float], R: Optional[np.ndarray] = None) -> None:
        """Fuse an absolute pose measurement `(x,y,theta)` (e.g. SLAM/AMCL)."""

        z = np.asarray(z, dtype=float).reshape(3)
        Rm = R if R is not None else self.R_pose
        y = z - self.state(); y[2] = wrap_angle(y[2])
        H = np.eye(3); S = H @ self.P @ H.T + Rm
        K = self.P @ H.T @ np.linalg.inv(S)
        x_new = self.state() + K @ y; x_new[2] = wrap_angle(x_new[2])
        self.P = (np.eye(3) - K @ H) @ self.P
        self.pose = EKFPose(float(x_new[0]), float(x_new[1]), float(x_new[2]))

    def update_odometry_pose(self, z_xy_theta: Sequence[float], R: Optional[np.ndarray] = None) -> None:
        self.update_pose(z_xy_theta, R)

    def update_imu_yaw(self, yaw: float, R: Optional[float] = None) -> None:
        """Fuse an IMU heading measurement (rad)."""

        Rv = self.R_yaw if R is None else float(R)
        y = wrap_angle(float(yaw) - self.pose.theta)
        H = np.array([[0.0, 0.0, 1.0]])
        S = float(np.asarray(H @ self.P @ H.T + Rv, dtype=float).reshape(-1)[0])
        K = (self.P @ H.T / S).reshape(3)
        x_new = self.state() + K * y; x_new[2] = wrap_angle(x_new[2])
        self.P = (np.eye(3) - np.outer(K, H)) @ self.P
        self.pose = EKFPose(float(x_new[0]), float(x_new[1]), float(x_new[2]))


# ------------------------------ skid steer --------------------------------

@dataclass(frozen=True)
class SkidSteerKinematics:
    """Four-wheel skid-steer approximation matching `lyra_bridge` structure."""

    track_width: float = 0.377
    wheel_radius: float = 0.065
    max_wheel_speed: float = 15.7            # rad/s
    wheels: int = 4

    def wheel_linear_speeds(self, v: float, omega: float) -> Tuple[float, float]:
        half = self.track_width / 2.0
        return v - omega * half, v + omega * half

    def wheel_vels_rad_s(self, v: float, omega: float) -> List[float]:
        """4-wheel `[FL,RL,FR,RR]` = `[w_left,w_left,w_right,w_right]` rad/s, clamped."""

        vl, vr = self.wheel_linear_speeds(v, omega)
        wl = float(np.clip(vl / self.wheel_radius, -self.max_wheel_speed, self.max_wheel_speed))
        wr = float(np.clip(vr / self.wheel_radius, -self.max_wheel_speed, self.max_wheel_speed))
        return [wl, wl, wr, wr]

    def wheel_rpm(self, v: float, omega: float) -> List[float]:
        return [w * 60.0 / (2.0 * math.pi) for w in self.wheel_vels_rad_s(v, omega)]


# --------------------------------- MPC ------------------------------------

@dataclass
class MPCConfig:
    horizon: int = 8
    dt: float = 0.1
    v_max: float = 0.5
    v_min: float = 0.0
    omega_max: float = 1.2
    v_accel: float = 0.8
    yaw_accel: float = 2.5
    v_samples: int = 5
    omega_samples: int = 9
    safety_distance: float = 0.35
    robot_radius: float = 0.18
    speed_scale_min: float = 0.1
    w_track: float = 4.0
    w_heading: float = 1.0
    w_terminal: float = 8.0
    w_u: float = 0.05
    w_du: float = 0.5
    w_slip: float = 1.0
    w_clearance: float = 1.0
    v_ref: float = 0.4
    kinematics: str = "skid_steer"             # "skid_steer" | "differential"
    track_width: float = 0.377
    wheel_radius: float = 0.065
    max_wheel_speed: float = 15.7

    def steer(self) -> SkidSteerKinematics:
        return SkidSteerKinematics(self.track_width, self.wheel_radius, self.max_wheel_speed, 4)


@dataclass
class MPCResult:
    linear_x: float
    angular_z: float
    command: str
    steering: float
    safe: bool
    speed_scale: float
    wheel_vels_rad_s: List[float]
    wheel_rpm: List[float]
    predicted_cost: float
    candidates_evaluated: int
    terrain: TerrainEstimate
    pose_predicted: List[Vec2]
    horizon: int


def _nearest_path_idx(pose: Vec2, path: Sequence[Vec2]) -> int:
    if not path:
        return 0
    d = [ (pose[0]-p[0])**2 + (pose[1]-p[1])**2 for p in path ]
    return int(np.argmin(d))


def _tracking(pose3: Tuple[float, float, float], path: Sequence[Vec2]) -> Tuple[float, float, int]:
    x, y, th = pose3
    if not path:
        return 0.0, 0.0, 0
    i = _nearest_path_idx((x, y), path)
    px, py = path[i]
    path_err = math.hypot(x - px, y - py)
    if i + 1 < len(path):
        nx, ny = path[i + 1]
        desired = math.atan2(ny - py, nx - px)
    elif i > 0:
        desired = math.atan2(py - path[i-1][1], px - path[i-1][0])
    else:
        desired = th
    heading_err = wrap_angle(desired - th)
    return path_err, heading_err, i


def _min_clearance(pt: Vec2, obstacles: Sequence[Tuple[float, float, float]]) -> float:
    if not obstacles:
        return float("inf")
    return min(math.hypot(pt[0]-o[0], pt[1]-o[1]) - o[2] for o in obstacles)


class AdaptiveMPCController:
    """Constrained finite-horizon MPC `(v,omega)` + independent safety filter."""

    def __init__(self, config: Optional[MPCConfig] = None, kinematics: Optional[SkidSteerKinematics] = None):
        self.cfg = config or MPCConfig()
        self.steer = kinematics or self.cfg.steer()
        self.mapper = CommandMapper()
        self.v_prev = 0.0
        self.omega_prev = 0.0

    def reset(self) -> None:
        self.v_prev = 0.0; self.omega_prev = 0.0

    def _effective(self, v: float, omega: float, terrain: TerrainEstimate) -> Tuple[float, float]:
        slip = terrain.slip if terrain.slip is not None else 0.0
        traction = terrain.traction if terrain.traction is not None else 1.0
        scale = float(np.clip(terrain.speed_scale, self.cfg.speed_scale_min, 1.0))
        v_eff = v * scale * traction * (1.0 - float(np.clip(slip, 0.0, 0.95)))
        w_eff = omega * (1.0 - 0.5 * float(np.clip(slip, 0.0, 0.95)))
        return v_eff, w_eff

    def _predict_arc(self, pose3, v, omega, terrain, n=None):
        n = self.cfg.horizon if n is None else n
        v_eff, w_eff = self._effective(v, omega, terrain)
        x, y, th = pose3; traj = []
        for _ in range(n):
            mid = th + 0.5 * w_eff * self.cfg.dt
            x += v_eff * math.cos(mid) * self.cfg.dt
            y += v_eff * math.sin(mid) * self.cfg.dt
            th = wrap_angle(th + w_eff * self.cfg.dt)
            traj.append((x, y))
        return traj

    def _cost(self, pose3, v, omega, path, obstacles, terrain, v_prev, omega_prev):
        c = self.cfg
        traj = self._predict_arc(pose3, v, omega, terrain)
        total = 0.0
        # tracking along horizon
        for k, (x, y) in enumerate(traj):
            pe, he, _ = _tracking((x, y, pose3[2] + omega * self.cfg.dt * (k + 1)), path)
            total += c.w_track * pe**2 + c.w_heading * he**2
        pe0, he0, _ = _tracking(pose3, path)
        # terminal
        if traj:
            tx, ty = traj[-1]
            pe_t, he_t, _ = _tracking((tx, ty, pose3[2] + omega * self.cfg.dt * len(traj)), path)
            total += c.w_terminal * pe_t**2
        # reference speed + control effort + smoothness
        total += c.w_u * (v - c.v_ref)**2 + 0.02 * omega**2
        total += c.w_du * ((v - v_prev)**2 + 0.25 * (omega - omega_prev)**2)
        # terrain slip/motion error penalty (only if known)
        slip = terrain.slip if terrain.slip is not None else 0.0
        total += c.w_slip * (slip**2 + terrain.motion_error**2 + 0.1 * terrain.hazard**2)
        # clearance penalty along predicted arc
        cl = _min_clearance(traj[-1], obstacles) if traj else float("inf")
        if np.isfinite(cl):
            total += c.w_clearance * max(0.0, c.safety_distance + c.robot_radius - cl)**2
        return total, traj

    def _collision_free(self, traj, obstacles, terrain) -> bool:
        margin = self.cfg.safety_distance + self.cfg.robot_radius
        for pt in traj:
            if _min_clearance(pt, obstacles) < margin:
                return False
        return True

    def plan(self, pose, path, *, obstacles=(), terrain=None, v_prev=None, omega_prev=None,
             obstacle_distance=None, goal_active=True, extra_safe=True, speed_scale=1.0,
             max_speed=None, safety_distance=None) -> MPCResult:
        c = self.cfg
        terrain = terrain or TerrainEstimate()
        vprev = self.v_prev if v_prev is None else float(v_prev)
        wprev = self.omega_prev if omega_prev is None else float(omega_prev)
        pose3 = (float(pose[0]), float(pose[1]), float(pose[2]) if len(pose) > 2 else 0.0)
        path = [(float(p[0]), float(p[1])) for p in path] or [pose3[:2]]
        obstacles = [(float(o[0]), float(o[1]), float(o[2]) if len(o) > 2 else 0.0) for o in obstacles]
        if obstacle_distance is not None and np.isfinite(obstacle_distance):
            # nearest obstacle on forward axis (conservative; like DWA scalar contract)
            ox = pose3[0] + max(0.0, float(obstacle_distance)) * math.cos(pose3[2])
            oy = pose3[1] + max(0.0, float(obstacle_distance)) * math.sin(pose3[2])
            obstacles = obstacles + [(ox, oy, 0.0)]

        vmax = (c.v_max if max_speed is None else min(c.v_max, float(max_speed)))
        scale = float(np.clip(terrain.speed_scale * speed_scale, c.speed_scale_min, 1.0))
        v_hi = min(vmax, vprev + c.v_accel * c.dt); v_lo = max(c.v_min, vprev - c.v_accel * c.dt)
        if v_hi < v_lo: v_hi = v_lo
        w_hi = min(c.omega_max, wprev + c.yaw_accel * c.dt); w_lo = max(-c.omega_max, wprev - c.yaw_accel * c.dt)
        if w_hi < w_lo: w_hi = w_lo

        cands_v = list(np.linspace(v_lo, v_hi, c.v_samples)) + [0.0, vprev]
        cands_w = list(np.linspace(w_lo, w_hi, c.omega_samples)) + [0.0, wprev]
        best = None; evaluated = 0
        for v in cands_v:
            for w in cands_w:
                v = float(np.clip(v, c.v_min, vmax)); w = float(np.clip(w, -c.omega_max, c.omega_max))
                cost, traj = self._cost(pose3, v, w, path, obstacles, terrain, vprev, wprev)
                evaluated += 1
                collision_free = self._collision_free(traj, obstacles, terrain)
                if not collision_free:
                    cost += 1e6                       # hard-ish safety penalty
                key = (0 if collision_free else 1, cost)
                if best is None or key < best[0]:
                    best = (key, v, w, cost, traj, collision_free)
        _, v, w, cost, traj, collision_free = best

        # independent safety filter: model/cost cannot override
        sd = c.safety_distance if safety_distance is None else float(safety_distance)
        margin = sd + c.robot_radius
        obstacle_clear = _min_clearance((pose3[0], pose3[1]), obstacles) >= margin
        safe = bool(extra_safe and goal_active and obstacle_clear and collision_free)
        if not safe:
            v, w = 0.0, 0.0

        self.v_prev, self.omega_prev = v, w
        steer = float(np.clip(w / c.omega_max, -1.0, 1.0))
        command = "left" if steer < -0.1 else "right" if steer > 0.1 else "forward"
        wheel = self.steer.wheel_vels_rad_s(v, w)
        rpm = [x * 60.0 / (2.0 * math.pi) for x in wheel]
        return MPCResult(
            linear_x=float(v), angular_z=float(w), command=command, steering=steer, safe=safe,
            speed_scale=scale, wheel_vels_rad_s=wheel, wheel_rpm=rpm, predicted_cost=float(cost),
            candidates_evaluated=evaluated, terrain=terrain, pose_predicted=[(float(a), float(b)) for a, b in traj],
            horizon=c.horizon,
        )


# --------------------------- hot-swappable backend -------------------------

@dataclass
class AdaptiveMPCBackend:
    """`RobotBackend`: hot-swappable adaptive MPC producing `RobotCommand`."""

    controller: AdaptiveMPCController = field(default_factory=AdaptiveMPCController)
    terrain_estimator: Optional[TerrainEstimator] = None
    name: str = "mpc"
    kind: str = "slip_aware_adaptive_mpc"
    trained: bool = False                     # terrain model honesty; MPC itself needn't train

    def reset(self, *args, **kwargs) -> None:
        self.controller.reset()

    def robot_command(self, ctx) -> RobotCommand:   # ctx: BackendContext
        info = dict(ctx.info or {}); info.update(ctx.kwargs or {})
        pose = info.get("pose", (0.0, 0.0, 0.0))
        path = info.get("path", [(pose[0] + 1.0, pose[1])])
        obstacles = info.get("obstacles", ())
        terrain = info.get("terrain", None)
        if terrain is None and self.terrain_estimator is not None and ctx.sequence is not None:
            terrain = self.terrain_estimator.estimate(np.asarray(ctx.sequence, dtype=float), **info.get("terrain_kw", {}))
        terrain = terrain or TerrainEstimate()
        r = self.controller.plan(
            pose, path, obstacles=obstacles, terrain=terrain,
            obstacle_distance=ctx.obstacle_distance, safety_distance=ctx.safety_distance,
            goal_active=ctx.goal_active, extra_safe=ctx.extra_safe, speed_scale=ctx.speed_scale,
            max_speed=ctx.max_speed,
        )
        return RobotCommand(
            command=r.command, steering=r.steering, y_unit=None, y_raw=r.predicted_cost,
            safe=r.safe, trained=self.trained, speed_scale=r.speed_scale,
            linear_x=r.linear_x, angular_z=r.angular_z,
        )

    # convenience: full MPCResult (RPM + wheel rad/s + prediction)
    def plan(self, *args, **kwargs) -> MPCResult:
        return self.controller.plan(*args, **kwargs)
