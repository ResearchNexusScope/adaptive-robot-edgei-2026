"""Self-supervised online terrain identification from interaction residuals.

This module converts a short stream of ``InteractionObservation`` records into
a bounded ``TerrainCondition``. Every field is derived from residuals between
what the robot was commanded to do and what it actually experienced (speed and
yaw tracking, IMU tilt, odometry drift, ranging-derived slope/roughness and
energy use). No terrain labels, no training and no randomness are involved, so
the estimate is deterministic and reproducible.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, List

from ..config import SimConfig
from .protocol import InteractionObservation, TerrainCondition

_EPS = 1e-9
_HALF_PI = math.pi / 2.0


def _finite(value: object, default: float = 0.0) -> float:
    """Return a finite float, substituting ``default`` for NaN/inf or bad input."""

    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into the inclusive range [low, high]."""

    if value < low:
        return low
    if value > high:
        return high
    return value


def _variance(values: List[float]) -> float:
    """Population variance of a finite list (0.0 for an empty or single list)."""

    count = len(values)
    if count == 0:
        return 0.0
    mean = sum(values) / count
    return sum((value - mean) * (value - mean) for value in values) / count


class TerrainIdentifier:
    """Rolling-window estimator of robot-terrain interaction state.

    The estimator only sees proprioceptive evidence: speed and yaw tracking
    errors, body tilt variation, odometry drift, local slope/roughness from
    ranging sensors, and energy consumption. It never receives a terrain class
    label, so its output is a continuous description of how the robot is
    interacting with the ground rather than a classification.

    The aggregation is closed-form and fixed: identical observation sequences
    always yield identical conditions. ``reset`` restores the exact initial
    state, and all produced fields obey the bounds declared in ``protocol.py``
    (everything in [0, 1] except ``slope_est``, which is in [0, pi/2]).
    """

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        window = int(_finite(getattr(config, "condition_window", 8), 8))
        # A non-positive window is degenerate; keep one sample so updates work.
        self._window_size = max(1, window)
        self._observations: Deque[InteractionObservation] = deque(maxlen=self._window_size)
        self._condition = TerrainCondition()

        # Sanitised physical scales used by the energy-residual normalisation.
        self._max_speed = max(_finite(getattr(config, "max_speed", 0.0)), _EPS)
        self._work_scale = (
            max(_finite(getattr(config, "energy_scale", 0.0)), 0.0)
            * max(_finite(getattr(config, "robot_mass", 0.0)), 0.0)
            * max(_finite(getattr(config, "gravity", 0.0)), 0.0)
            * self._max_speed
        )

    @property
    def condition(self) -> TerrainCondition:
        """Latest condition; the all-zero condition before the first update."""

        return self._condition

    def reset(self) -> None:
        """Discard the window and restore the all-zero condition."""

        self._observations.clear()
        self._condition = TerrainCondition()

    def update(self, obs: InteractionObservation) -> TerrainCondition:
        """Ingest one observation and publish the refreshed condition."""

        self._observations.append(self._sanitise(obs))
        self._condition = self._estimate()
        return self._condition

    @staticmethod
    def _sanitise(obs: InteractionObservation) -> InteractionObservation:
        """Snapshot one observation with finite fields only.

        Speeds, yaw rates, angles, residuals and ranges are kept unsclamped here
        so the aggregation can apply the documented bounds to their means.
        Non-finite values become 0.0, and negative energy becomes 0.0, which
        prevents NaN or inf propagation through the rolling statistics.
        """

        return InteractionObservation(
            commanded_speed=_finite(obs.commanded_speed),
            actual_speed=_finite(obs.actual_speed),
            commanded_yaw_rate=_finite(obs.commanded_yaw_rate),
            actual_yaw_rate=_finite(obs.actual_yaw_rate),
            roll=_finite(obs.roll),
            pitch=_finite(obs.pitch),
            odom_residual=_finite(obs.odom_residual),
            local_slope=_finite(obs.local_slope),
            local_roughness=_finite(obs.local_roughness),
            energy_j=max(0.0, _finite(obs.energy_j)),
            dt=_finite(obs.dt),  # non-finite dt becomes 0.0 and is skipped
        )

    def _estimate(self) -> TerrainCondition:
        """Compute the bounded condition from the current observation window."""

        samples = list(self._observations)
        if not samples:
            return TerrainCondition()

        count = len(samples)
        slip_sum = 0.0
        odom_sum = 0.0
        slope_sum = 0.0
        rough_sum = 0.0
        unexplained_sum = 0.0
        energy_samples = 0
        rolls: List[float] = []
        pitches: List[float] = []

        for obs in samples:
            # Linear slip: relative speed-tracking deficit.
            speed_den = max(abs(obs.commanded_speed), abs(obs.actual_speed), _EPS)
            speed_residual = abs(obs.commanded_speed - obs.actual_speed) / speed_den

            # Rotational slip: relative yaw-rate tracking deficit.
            yaw_den = max(abs(obs.commanded_yaw_rate), abs(obs.actual_yaw_rate), _EPS)
            yaw_residual = abs(obs.commanded_yaw_rate - obs.actual_yaw_rate) / yaw_den

            slip = _clamp(0.5 * (speed_residual + yaw_residual), 0.0, 1.0)
            slip_sum += slip
            rolls.append(obs.roll)
            pitches.append(obs.pitch)
            odom_sum += obs.odom_residual
            slope_sum += obs.local_slope
            rough_sum += obs.local_roughness

            # Unexplained energy: energy spent while motion was not achieved,
            # normalised by the nominal mechanical work for one control step.
            # A non-positive dt makes the per-step energy scale undefined, so
            # such samples are ignored for this field only.
            if obs.dt > 0.0 and self._work_scale > 0.0:
                work_per_step = max(_EPS, self._work_scale * obs.dt)
                unexplained_sum += _clamp(
                    obs.energy_j * slip / work_per_step, 0.0, 1.0
                )
                energy_samples += 1

        tilt_variance = 0.5 * (_variance(rolls) + _variance(pitches))
        mean_unexplained = (
            unexplained_sum / energy_samples if energy_samples else 0.0
        )

        return TerrainCondition(
            slip=_clamp(slip_sum / count, 0.0, 1.0),
            tilt_variance=_clamp(tilt_variance, 0.0, 1.0),
            odom_error=_clamp(odom_sum / count, 0.0, 1.0),
            slope_est=_clamp(slope_sum / count, 0.0, _HALF_PI),
            roughness=_clamp(rough_sum / count, 0.0, 1.0),
            contact_uncertainty=_clamp(mean_unexplained, 0.0, 1.0),
        )
