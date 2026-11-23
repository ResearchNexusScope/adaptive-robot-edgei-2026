"""Hierarchical controller: path tracking + LQR-style balance + adaptive RPM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

import numpy as np

from ..config import SimConfig
from ..deploy.command_mapper import CommandMapper

if TYPE_CHECKING:  # annotations are lazy; no runtime import / cycle risk
    from .adaptive import OnlineTerrainAdapter
    from .protocol import TerrainCondition


# D-021 terrain conditioning. The adapter returns a POSITIVE slow-down demand
# in [0, max_bias]. Higher y from NumpyLTCNet means higher RPM, so the demand
# must be applied with an explicit NEGATIVE sign to speed_scale, never added to
# y_pred or to wheel RPM. The gain is < 1 so speed stays non-negative.
_ADAPTIVE_SLOWDOWN_GAIN = 0.8
_ADAPTIVE_STEERING_SOFTENING = 0.5


@dataclass(frozen=True)
class WheelCommands:
    left_rpm: float
    right_rpm: float
    mode: str
    correction: float
    command: str


class DriveController:
    """Differential-drive and two-wheel balance controller for the Beetlebot."""

    def __init__(self, config: SimConfig | None = None, mapper: CommandMapper | None = None):
        self.config = config or SimConfig()
        self.mapper = mapper or CommandMapper(self.config.alpha, self.config.beta)
        self.kp_heading = 0.7

    def compute(
        self,
        *,
        heading_error: float,
        path_error: float,
        roughness: float,
        slip: float,
        tilt: float,
        tilt_rate: float,
        y_pred: float,
        adaptive: bool = True,
        front_min: float = float("inf"),
        left_min: float = float("inf"),
        right_min: float = float("inf"),
        condition: "TerrainCondition | None" = None,
        adapter: "OnlineTerrainAdapter | None" = None,
    ) -> WheelCommands:
        """Compute wheel commands, optionally conditioned on real terrain.

        ``condition`` and ``adapter`` are additive optional inputs (D-021).
        Every legacy call omits them and takes the exact same code path as
        before: the terrain-condition branch below is entered only when BOTH
        arguments are supplied. When they are, the adapter is updated from the
        real self-supervised terrain target and its POSITIVE bias is used as a
        slow-down demand with an explicit negative sign on ``speed_scale``. It
        is deliberately NOT added to ``y_pred`` or to wheel RPM, where a
        positive bias would wrongly SPEED UP the rover on risky ground.
        """
        cfg = self.config
        command = self.mapper.map(y_pred)
        steering_model = self.mapper.steering(y_pred) if adaptive else 0.0

        # Cascaded position/heading loop (paper eq. 8/9/10).
        heading_correction = float(np.clip(self.kp_heading * heading_error + 0.20 * path_error, -0.6, 0.6))
        correction = float(np.clip(heading_correction + 0.20 * steering_model, -0.7, 0.7))

        # Reactive obstacle avoidance from the LiDAR sector minima. The model
        # still sets the high-level direction; this layer enforces clearance.
        speed_scale = 1.0
        if np.isfinite(front_min):
            # The baseline reacts later and more weakly: it has no learned
            # terrain model, only a fixed safety reflex.
            safe = max(0.1, cfg.safety_distance if adaptive else cfg.safety_distance * 0.6)
            strength = 1.0 if adaptive else 0.35
            open_side = float(np.clip((left_min - right_min) / safe, -1.0, 1.0))
            if abs(open_side) < 0.1:
                open_side = 1.0 if left_min >= right_min else -1.0
            if front_min < safe:
                # Too close to keep following the nominal heading: commit to
                # the clearer side until front clearance is restored.
                correction = float(np.clip(
                    strength * 0.45 * open_side + 0.25 * heading_correction, -0.7, 0.7
                ))
                speed_scale = float(np.clip(0.25 + 0.6 * front_min / safe, 0.15, 0.7))
            elif front_min < safe * 2.0:
                urgency = float(np.clip(1.0 - front_min / (safe * 2.0), 0.0, 1.0))
                avoid = float(np.clip(0.25 * strength * urgency * open_side, -0.25, 0.25))
                speed_scale = float(np.clip(0.4 + 0.6 * front_min / safe, 0.3, 1.0))
                correction = float(np.clip(correction + avoid, -0.7, 0.7))

        # ---- Adaptive terrain conditioning (D-021) ------------------------
        # Inert for every legacy call: both arguments must be supplied. The
        # adapter consumes the REAL terrain condition and its self-supervised
        # target (innovation = target - bias), so speed_bias_target is exercised
        # in production rather than duplicated here. The returned bias is a
        # POSITIVE slow-down demand; the explicit negative sign below makes
        # higher terrain risk REDUCE commanded speed, never increase it.
        if condition is not None and adapter is not None:
            raw_demand = float(adapter.update_from_target(condition))
            demand = float(np.clip(raw_demand, 0.0, adapter.max_bias)) if math.isfinite(raw_demand) else 0.0
            reduction = float(np.clip(_ADAPTIVE_SLOWDOWN_GAIN * demand, 0.0, 1.0))
            speed_scale *= (1.0 - reduction)  # NEGATIVE sign: risk slows down
            # Risky ground also warrants gentler steering. Softening shrinks
            # |correction| only; it cannot raise commanded speed.
            correction = float(correction * (1.0 - _ADAPTIVE_STEERING_SOFTENING * reduction))

        # Balance mode on rough ground: LQR-style state feedback (paper eq. 11).
        k_theta, k_theta_dot, k_x, k_v = cfg.balance_gain
        balance = float(
            np.clip(k_theta * tilt + k_theta_dot * tilt_rate + k_x * path_error + k_v * slip, -1.0, 1.0)
            if roughness > 0.55 else 0.0
        )

        base_rpm = 55.0 + 25.0 * roughness
        if adaptive:
            base_rpm += cfg.rpm_gain * (float(y_pred) - 0.5) * 0.18
        base_rpm = float(np.clip(base_rpm * speed_scale, 18.0, 140.0))

        if adaptive:
            left = base_rpm * (1.0 - correction) - balance * 12.0
            right = base_rpm * (1.0 + correction) + balance * 12.0
        else:
            # Baseline: no terrain adaptation and weaker correction.
            left = base_rpm * (1.0 - 0.7 * heading_correction)
            right = base_rpm * (1.0 + 0.7 * heading_correction)

        return WheelCommands(
            left_rpm=float(left),
            right_rpm=float(right),
            mode="balance" if roughness > 0.55 else "ground",
            correction=correction,
            command=command,
        )
