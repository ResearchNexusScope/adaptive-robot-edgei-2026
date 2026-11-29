"""Terrain-aware speed AND direction governor (ROS-neutral, testable).

This is the honest runtime core for the VEEROBOT BeetleBot plan. Nav2's
`nav2_msgs/SpeedLimit` only caps LINEAR speed; direction needs a separate
`Twist` angular cap. This module computes both. **SpeedLimit 0.0 means NO
restriction, not stop** — stop is a zero `Twist` through the manufacturer's
`lyra_cmd_vel_gate` -> `lyra_bridge` pipeline.

Official verified facts (read-only source):
  * `lyra_cmd_vel_gate` subscribes `/cmd_vel_nav` and `/cmd_vel_joy`, publishes
    `/cmd_vel` to `lyra_bridge`. Joystick override + arm/disarm stay intact.
  * `lyra_nav2` `FollowPath` = `RegulatedPurePursuitController` (NOT MPPI);
    `speed_limit_topic` is NOT set in the shipped config — verify on robot.
  * 4-wheel skid-steer, `/cmd_vel` (v, omega) -> `lyra_bridge` wheel rad/s.

Synthetic/simulated guidance only. No real-robot or safety certification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

FloatMap = Mapping[str, float]


@dataclass
class GovernorConfig:
    """Conservative STARTING limits; not manufacturer-certified."""

    terrain_speed: Dict[str, float] = field(default_factory=lambda: {
        "tiles": 0.30, "grass": 0.18, "gravel": 0.12, "rough": 0.15, "unknown": 0.10,
    })
    terrain_omega: Dict[str, float] = field(default_factory=lambda: {
        "tiles": 1.20, "grass": 0.80, "gravel": 0.55, "rough": 0.70, "unknown": 0.50,
    })
    min_confidence: float = 0.55                # below this -> unknown terrain
    disturbance_full_scale: float = 0.60        # disturbance=1 at this residual
    disturbance_speed_floor: float = 0.0        # speed ceiling floor under disturbance
    max_linear_accel: float = 0.35              # m/s^2 when raising speed
    max_angular_accel: float = 1.0              # rad/s^2 when raising omega
    reduce_tau: float = 0.05                    # s: fast conservative reduction
    increase_tau: float = 0.50                  # s: slow increase (hysteresis)
    min_publishable_speed_limit: float = 0.01   # Nav2: 0.0 == NO limit, never send as stop
    safety_distance: float = 0.35               # obstacle clearance for stop
    stop_on_unsafe: bool = True

    def ceiling_for(self, label: str) -> Tuple[float, float]:
        return (float(self.terrain_speed.get(label, self.terrain_speed["unknown"])),
                float(self.terrain_omega.get(label, self.terrain_omega["unknown"])))


@dataclass(frozen=True)
class TerrainPerception:
    probabilities: Dict[str, float]
    confidence: float = 0.0
    label: str = "unknown"
    stale: bool = True                           # stale perception -> unknown

    @classmethod
    def from_array(cls, labels: Sequence[str], values: Sequence[float],
                   stale: bool = False, config: Optional[GovernorConfig] = None) -> "TerrainPerception":
        cfg = config or GovernorConfig()
        probs = {str(label): float(np.clip(float(v), 0.0, 1.0))
                 for label, v in zip(labels, values)}
        if not probs:
            return cls(probabilities={}, confidence=0.0, label="unknown", stale=True)
        label = max(sorted(probs), key=lambda k: probs[k])
        conf = float(probs[label])
        total = float(sum(probs.values()))
        if total > 0.0:
            conf = conf / total
        if stale or conf < cfg.min_confidence or label not in cfg.terrain_speed:
            label = "unknown"
        return cls(probabilities=probs, confidence=conf, label=label, stale=stale)


@dataclass(frozen=True)
class MotionResidual:
    """Residual from independent-ish motion sources. Never assumes ground truth."""

    speed_residual: Optional[float] = None       # measured - commanded (m/s)
    omega_residual: Optional[float] = None       # measured - commanded (rad/s)
    source: str = "none"
    valid: bool = False

    @property
    def disturbance(self) -> float:
        if not self.valid:
            return 0.0
        parts = [abs(x) for x in (self.speed_residual, self.omega_residual) if x is not None]
        return float(max(parts)) if parts else 0.0


def finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def compute_motion_residual(*, commanded_v: float, commanded_w: float,
                            measured_v: Optional[float] = None,
                            measured_w: Optional[float] = None,
                            source: str = "imu+localization") -> MotionResidual:
    """Compute residuals; wheel-derived odom is NOT independent slip ground truth.

    `source` is recorded honestly so downstream users can judge independence.
    Missing/non-finite measurements leave that residual None (not invented).
    """

    rv = (float(measured_v) - float(commanded_v)) if finite(measured_v) and finite(commanded_v) else None
    rw = (float(measured_w) - float(commanded_w)) if finite(measured_w) and finite(commanded_w) else None
    valid = (rv is not None) or (rw is not None)
    return MotionResidual(speed_residual=rv, omega_residual=rw, source=source, valid=valid)


@dataclass(frozen=True)
class CommandLimits:
    speed_ceiling: float
    omega_ceiling: float
    disturbance: float
    safe_stop: bool
    reason: str
    source: str = "terrain+motion"


def combine_limits(perception: TerrainPerception, motion: MotionResidual,
                   config: Optional[GovernorConfig] = None,
                   obstacle_clear: bool = True, extra_safe: bool = True) -> CommandLimits:
    """Combine vision + motion into both a speed and a DIRECTION ceiling.

    Unknown/stale perception, missing safety, or high disturbance reduce caps;
    never invent terrain. `extra_safe=False` / obstacle forces safe stop.
    """

    cfg = config or GovernorConfig()
    v_cap, w_cap = cfg.ceiling_for(perception.label)
    disturbance = float(np.clip(motion.disturbance / max(1e-6, cfg.disturbance_full_scale), 0.0, 1.0))

    # disturbance reduces BOTH speed and angular authority (skid-steer direction).
    if motion.valid:
        v_cap *= (1.0 - 0.85 * disturbance)
        w_cap *= (1.0 - 0.60 * disturbance)
    v_cap = float(np.clip(v_cap, 0.0, max(0.0, v_cap)))
    w_cap = max(0.0, float(w_cap))

    unsafe = bool(cfg.stop_on_unsafe and (not extra_safe or not obstacle_clear))
    if unsafe:
        v_cap = w_cap = 0.0
    return CommandLimits(
        speed_ceiling=v_cap, omega_ceiling=w_cap, disturbance=disturbance,
        safe_stop=unsafe,
        reason=(f"label={perception.label} conf={perception.confidence:.2f} "
                f"stale={perception.stale} disturbance={disturbance:.2f} "
                f"obstacle_clear={obstacle_clear} extra_safe={extra_safe}"),
    )


class HysteresisLimiter:
    """Reduce caps immediately, increase slowly; prevents class chatter."""

    def __init__(self, config: Optional[GovernorConfig] = None):
        self.cfg = config or GovernorConfig()
        self.v_cap = self.cfg.ceiling_for("unknown")[0]
        self.w_cap = self.cfg.ceiling_for("unknown")[1]

    def update(self, target: CommandLimits, dt: float) -> Tuple[float, float]:
        dt = max(1e-3, float(dt))
        self.v_cap = self._approach(self.v_cap, target.speed_ceiling, dt,
                                    self.cfg.reduce_tau, self.cfg.increase_tau,
                                    self.cfg.max_linear_accel)
        self.w_cap = self._approach(self.w_cap, target.omega_ceiling, dt,
                                    self.cfg.reduce_tau, self.cfg.increase_tau,
                                    self.cfg.max_angular_accel)
        return self.v_cap, self.w_cap

    @staticmethod
    def _approach(current: float, target: float, dt: float, reduce_tau: float,
                  increase_tau: float, rate_limit: float) -> float:
        tau = reduce_tau if target < current else increase_tau
        alpha = 1.0 - math.exp(-dt / max(1e-6, tau))
        nxt = current + (target - current) * alpha
        if nxt > current:
            nxt = min(nxt, current + rate_limit * dt)
        return float(np.clip(nxt, 0.0, max(current, target)))

    def reset(self, config: Optional[GovernorConfig] = None) -> None:
        cfg = config or self.cfg
        self.v_cap, self.w_cap = cfg.ceiling_for("unknown")


@dataclass(frozen=True)
class LimitedCommand:
    linear_x: float
    angular_z: float
    safe_stop: bool
    speed_ceiling: float
    omega_ceiling: float
    speed_limit_msg: float         # never 0.0; 0.0 means NO restriction in Nav2
    reason: str


def limit_twist(commanded_v: float, commanded_w: float, *, v_cap: float, w_cap: float,
                prev_v: float = 0.0, prev_w: float = 0.0, dt: float = 0.05,
                safe_stop: bool = False, reason: str = "",
                config: Optional[GovernorConfig] = None) -> LimitedCommand:
    """Clamp BOTH linear and angular command; rate-limit only when increasing."""

    cfg = config or GovernorConfig()
    if safe_stop or v_cap <= 0.0 or w_cap <= 0.0:
        return LimitedCommand(0.0, 0.0, True, v_cap, w_cap,
                              cfg.min_publishable_speed_limit, reason + " | SAFE_STOP")
    v = float(np.clip(commanded_v, -v_cap, v_cap))
    w = float(np.clip(commanded_w, -w_cap, w_cap))
    dt = max(1e-3, float(dt))
    v = min(v, prev_v + cfg.max_linear_accel * dt)
    w = min(w, prev_w + cfg.max_angular_accel * dt) if w > prev_w else max(w, prev_w - cfg.max_angular_accel * dt)
    v = float(np.clip(v, -v_cap, v_cap)); w = float(np.clip(w, -w_cap, w_cap))
    return LimitedCommand(v, w, False, v_cap, w_cap,
                          max(cfg.min_publishable_speed_limit, v_cap), reason)


def speed_limit_for_nav2(cap: float, cfg: Optional[GovernorConfig] = None) -> float:
    """Nav2 `SpeedLimit`: 0.0 == NO restriction. Never emit 0.0 as a stop."""

    cfg = cfg or GovernorConfig()
    return max(cfg.min_publishable_speed_limit, float(cap))


def terrain_profile(labels: Sequence[str], probabilities: Sequence[float]) -> Dict[str, float]:
    """Tiny debugging helper; no hidden state."""

    return {str(k): float(np.clip(float(v), 0.0, 1.0)) for k, v in zip(labels, probabilities)}
