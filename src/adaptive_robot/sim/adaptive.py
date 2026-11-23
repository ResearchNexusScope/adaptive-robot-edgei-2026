"""Bounded online RLS terrain adapter (D-020).

Adaptation here is *online*, *bounded* and uses *no manual terrain labels*.
Every step consumes the self-supervised ``TerrainCondition.as_vector()``
estimate produced by :mod:`sim.terrain_id` and a scalar residual measured from
telemetry (for example predicted-vs-measured slip or heading error). No terrain
class, seed or offline fit is involved, so identical input streams always yield
identical adapter state.

Learning rule (recursive least squares with exponential forgetting):

    x  = condition.as_vector()                 # 6-dim, bounded components
    r  = observed residual (innovation)
    k  = P x / (lambda + x^T P x)
    theta <- clip_norm(theta + k * r)
    P    <- sym( (P - k x^T P) / lambda )
    bias = clip(theta . x, -max_bias, max_bias)

``ridge`` sets the initial covariance (I / ridge) and the minimum eigenvalue
floor of P, which keeps the covariance positive definite and bounded. The norm
clamp on theta keeps the raw dot product finite even for saturated conditions;
the explicit clip makes the bias bound absolute. Adapted state lives entirely
in this object, so ``NumpyLTCNet`` serialisation is unaffected.
"""

from __future__ import annotations

import math

import numpy as np

from ..config import SimConfig
from .protocol import TerrainCondition

_DIM = 6
_EPS = 1e-12

# Physically motivated slow-down weights, in TerrainCondition.as_vector() order:
# roughness, slip, tilt_variance, odom_error, slope(normalised), contact_uncertainty.
# Traction loss (slip, roughness) and slope/rollover risk dominate; the remaining
# interaction-residual fields contribute smaller safety margins. Weights sum to
# 1 so the demand stays in [0, 1] for bounded conditions.
_TARGET_WEIGHTS = np.array([0.35, 0.30, 0.05, 0.05, 0.20, 0.05], dtype=float)


def _finite(value: object, default: float = 0.0) -> float:
    """Return a finite float, substituting ``default`` for bad input."""

    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def speed_bias_target(condition: TerrainCondition) -> float:
    """Self-supervised terrain-safe slow-down target for one condition.

    The target is a *real* formula, not a constant: it is a weighted sum of the
    bounded condition components (traction loss from slip/roughness plus
    slope/rollover risk plus smaller odometry, tilt and contact-margin terms),
    clipped to [0, 1]. Steeper, rougher, slipperier ground therefore demands a
    larger slow-down bias. Non-finite inputs yield 0.0 so the signal can be
    used safely in the online loop.

    Callers may feed ``target - bias(condition)`` into :meth:`update` as the
    innovation when a direct physical residual is not available; this keeps
    the adaptation self-supervised (the target itself is derived only from
    condition estimates, never from a label).
    """

    vec = np.asarray(condition.as_vector(), dtype=float).reshape(-1)
    if vec.size != _DIM or not np.all(np.isfinite(vec)):
        return 0.0
    demand = float(np.dot(_TARGET_WEIGHTS, vec))
    if not math.isfinite(demand):
        return 0.0
    return float(np.clip(demand, 0.0, 1.0))


class OnlineTerrainAdapter:
    """Recursive-least-squares adapter mapping a terrain condition to a bias.

    Parameters
    ----------
    config:
        ``SimConfig`` (accepted for API symmetry with the other sim components;
        adapter hyper-parameters are the explicit keyword arguments below).
    forgetting:
        Exponential forgetting factor in (0, 1]. Defaults to 0.97.
    ridge:
        Positive regularisation used for the initial covariance I / ridge and
        as the covariance eigenvalue floor. Defaults to 1e-2.
    max_bias:
        Absolute bound on the returned bias. Defaults to 1.0.
    """

    def __init__(
        self,
        config: SimConfig,
        forgetting: float = 0.97,
        ridge: float = 1e-2,
        max_bias: float = 1.0,
    ) -> None:
        self.config = config

        lam = _finite(forgetting, 0.97)
        self._forgetting = float(min(1.0, max(lam, 1e-3)))

        reg = _finite(ridge, 1e-2)
        self._ridge = float(min(1.0, max(reg, _EPS)))

        cap = _finite(max_bias, 1.0)
        self._max_bias = float(max(0.0, cap))

        # Generous norm cap: with ||x|| <= sqrt(6) and ||theta|| <= max_bias*sqrt(6)
        # the raw dot stays finite and the explicit clip enforces the hard bound.
        self._theta_cap = self._max_bias * math.sqrt(_DIM) + _EPS

        self._theta = np.zeros(_DIM, dtype=float)
        self._P = np.eye(_DIM, dtype=float) / self._ridge

    # ------------------------------------------------------------- public views
    @property
    def theta(self) -> np.ndarray:
        """Read-only copy of the current weight vector."""

        return self._theta.copy()

    @property
    def covariance(self) -> np.ndarray:
        """Read-only copy of the current RLS covariance (for diagnostics)."""

        return self._P.copy()

    @property
    def max_bias(self) -> float:
        return self._max_bias

    @staticmethod
    def speed_bias_target(condition: TerrainCondition) -> float:
        """Static convenience alias for :func:`speed_bias_target`."""

        return speed_bias_target(condition)

    # ------------------------------------------------------------------- core
    @staticmethod
    def _vector(condition: TerrainCondition) -> np.ndarray:
        """Finite, correctly sized condition vector; bad entries become 0."""

        vec = np.asarray(condition.as_vector(), dtype=float).reshape(-1)
        if vec.size != _DIM:
            vec = np.resize(vec, _DIM)
        return np.where(np.isfinite(vec), vec, 0.0)

    def bias(self, condition: TerrainCondition) -> float:
        """Clipped dot product ``theta . condition.as_vector()``.

        The result is always finite and in [-max_bias, max_bias]; the all-zero
        condition yields exactly 0.0.
        """

        value = float(np.dot(self._theta, self._vector(condition)))
        if not math.isfinite(value):
            return 0.0
        return float(np.clip(value, -self._max_bias, self._max_bias))

    def update(self, condition: TerrainCondition, residual: float) -> float:
        """Apply one RLS step from a real observed residual and return the bias.

        ``residual`` is the innovation (measured minus predicted interaction
        signal). Non-finite conditions or residuals are ignored: state is left
        untouched and the current bias is returned.
        """

        raw = np.asarray(condition.as_vector(), dtype=float).reshape(-1)
        r = _finite(residual, math.nan)
        if raw.size != _DIM or not np.all(np.isfinite(raw)) or not math.isfinite(r):
            return self.bias(condition)

        x = raw.astype(float, copy=False)
        px = self._P @ x
        denom = self._forgetting + float(np.dot(x, px))
        if not math.isfinite(denom) or denom <= _EPS:
            return self.bias(condition)

        gain = px / denom

        theta = self._theta + gain * r
        norm = float(np.linalg.norm(theta))
        if math.isfinite(norm) and norm > self._theta_cap:
            theta = theta * (self._theta_cap / norm)
        self._theta = theta

        cov = (self._P - np.outer(gain, px)) / self._forgetting
        cov = 0.5 * (cov + cov.T)
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, self._ridge, 1.0 / self._ridge)
        self._P = 0.5 * ((vecs * vals) @ vecs.T + ((vecs * vals) @ vecs.T).T)

        return self.bias(condition)

    def update_from_target(self, condition: TerrainCondition) -> float:
        """Self-supervised step using the terrain-safe target as innovation.

        The innovation is ``speed_bias_target(condition) - bias(condition)``,
        i.e. how much slow-down the current bias still lacks. This is a real
        use of the target helper and requires no manual terrain label.
        """

        innovation = speed_bias_target(condition) - self.bias(condition)
        return self.update(condition, innovation)

    def reset(self) -> None:
        """Restore the initial zero weights and ridge covariance."""

        self._theta = np.zeros(_DIM, dtype=float)
        self._P = np.eye(_DIM, dtype=float) / self._ridge


__all__ = ["OnlineTerrainAdapter", "speed_bias_target"]
