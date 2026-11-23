"""Shared data contracts for the terrain-adaptive navigation swarm.

These definitions are mother-owned (D-001). Workers implement against them so
that Wave 1 D-IDs can proceed on disjoint files without waiting for each other.
No behaviour lives here except the vector/serialisation helpers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class TerrainSample:
    """Local terrain properties at one world point (metres, radians)."""

    height: float
    slope: float          # magnitude of the height gradient (rad-ish, 0 = flat)
    roughness: float      # 0 = smooth, 1 = severe
    soil: str             # one of: firm, gravel, sand, mud, rubble
    friction: float       # effective traction coefficient, 0..1
    step_height: float    # local height discontinuity (m)

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TerrainCondition:
    """Self-supervised, online estimate of robot-terrain interaction state.

    Produced by ``sim.terrain_id.TerrainIdentifier`` and consumed by the
    controller as conditioning for the LTC network. Producers must clamp fields
    to [0, 1] except ``slope_est`` (bounded to [0, pi/2]); ``as_vector`` applies
    the slope normalisation on that assumption. This is a producer contract,
    not a runtime-enforced invariant.
    """

    roughness: float = 0.0
    slip: float = 0.0
    tilt_variance: float = 0.0
    odom_error: float = 0.0
    slope_est: float = 0.0
    contact_uncertainty: float = 0.0

    def as_vector(self) -> np.ndarray:
        """Fixed-order conditioning vector; the LTC adapter consumes this order."""

        return np.array(
            [
                self.roughness,
                self.slip,
                self.tilt_variance,
                self.odom_error,
                self.slope_est / (np.pi / 2.0),
                self.contact_uncertainty,
            ],
            dtype=float,
        )

    @property
    def names(self) -> Tuple[str, ...]:
        return (
            "roughness", "slip", "tilt_variance", "odom_error",
            "slope_est", "contact_uncertainty",
        )


@dataclass
class InteractionObservation:
    """One control step of proprioceptive evidence for terrain identification."""

    commanded_speed: float
    actual_speed: float
    commanded_yaw_rate: float
    actual_yaw_rate: float
    roll: float
    pitch: float
    odom_residual: float       # |odometry increment - SLAM estimate increment| (m)
    local_slope: float         # local elevation slope from ranging sensor (rad-ish)
    local_roughness: float     # local elevation roughness from ranging sensor (0..1)
    energy_j: float            # energy consumed this step (J)
    dt: float
