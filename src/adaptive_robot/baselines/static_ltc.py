"""Static LTC ablation: the real NumpyLTCNet inside the real DriveController.

This is the key control for the novelty claim. It runs the SAME
:class:`~adaptive_robot.sim.controller.DriveController.compute` pipeline as the
proposed method (paper eq. 8/9/10/11/18: cascaded heading/path loop, LiDAR
sector reflex, LQR-style balance, rpm_gain and adapter-free speed law). The
ONLY deliberate difference is that ``condition=None`` and ``adapter=None`` are
passed, so the online terrain adaptation branch is disabled. The network is
the real ``NumpyLTCNet`` on observation[0:8] and its weights are never updated.

Path following (D-044)
----------------------
The frozen network and controller core are intentionally unchanged. They already
consume observation[1] (``heading_error``), which ``sim.sensors.SensorSuite.read``
computes as the heading error to the SAME lookahead A* waypoint the gym plans on
its public occupancy grid. The ablation therefore follows the occupancy-grid A*
path, not the goal endpoint; that path is NOT hidden terrain data and is given to
every method equally. The exposed info scalars (``pose_x``, ``pose_y``,
``path_target_x``, ``path_target_y``) supply pose telemetry and lookahead distance
only; only the shared info whitelist changed, not this core.

Observation-contract limitation (reported, not faked)
-----------------------------------------------------
Five inputs the proposed method supplies to ``DriveController.compute`` are
not exactly present in the 19-float observation or the whitelisted info:

    tilt                  - only noisy ``imu_tilt`` (obs[6] * 0.3) is observable;
                            robot.py passes the true body tilt
    tilt_rate             - no angular-rate feature exists; neutral 0.0
    front_min             - only the scalar ``min_lidar`` is observable
    left_min              - only the scalar ``min_lidar`` is observable
    right_min             - only the scalar ``min_lidar`` is observable

The three sector minima are set to the single measured ``min_lidar`` value: a
conservative symmetric interpretation of a real measurement, not invented
sector data. Exact parity would require the gym to expose the true body tilt,
sector minima and tilt rate; that change belongs to mother's owned files.

Controller constants (safety_distance, rpm_gain, wheel_radius, wheel_base,
alpha/beta, balance_gain) are NOT privileged terrain data. D-031 can inject the
actual gym config through the optional ``config`` constructor argument so this
ablation cannot silently diverge from the gym controller's tuning.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from ..config import ModelConfig, SimConfig
from ..core.model import NumpyLTCNet
from ..deploy.command_mapper import CommandMapper
from ..sim.controller import DriveController
from . import (
    Baseline,
    DEFAULT_LIDAR_RANGE,
    DEFAULT_MAX_SPEED,
    OBS_FEATURES,
    OBSERVATION_SIZE,
    as_action,
)

_RAD_PER_S = 2.0 * math.pi / 60.0


class StaticLTCBaseline(Baseline):
    """Frozen NumpyLTCNet + unmodified DriveController, no online adaptation.

    Citation
    --------
    The network is the paper's LTCNN (eq. 15), implemented by
    ``adaptive_robot.core.model.NumpyLTCNet``. The controller is paper eq.
    8/9/10/11 and the command mapping is eq. 18, implemented by
    ``sim.controller.DriveController`` and ``deploy.CommandMapper``.
    """

    name = "static_ltc_no_adaptation"
    algorithm = "Identical DriveController.compute path with condition=None and adapter=None; frozen NumpyLTCNet"
    citation = "EDGEI 2026 Adaptive Robot eq. 8/9/10/11/15/18; sim.controller.DriveController; core.model.NumpyLTCNet"
    privileged = False
    advantage = "none; same observation contract and controller path, online update disabled"

    def __init__(
        self,
        model: Any = None,
        max_speed: float = DEFAULT_MAX_SPEED,
        alpha: float = 0.40,
        beta: float = 0.60,
        config: Optional[SimConfig] = None,
    ) -> None:
        super().__init__(max_speed)
        self._injected_model = model
        self.model: Any = None
        self.alpha = float(alpha)
        self.beta = float(beta)
        # Optional non-privileged gym config. When supplied, reset() inherits
        # its controller constants via dataclasses.replace; alpha/beta from the
        # config then take precedence over the standalone constructor values.
        self._config = config
        self.controller: Any = None
        self._cfg: Any = None

    def reset(self, seed: int, family: str) -> None:
        self._record(seed, family)
        if self._injected_model is not None:
            self.model = self._injected_model
        else:
            # Seeded untrained network: deterministic for a fixed episode seed.
            self.model = NumpyLTCNet(ModelConfig(), seed=int(seed))
        if self._config is not None:
            self._cfg = replace(self._config, max_speed=self.max_speed)
            mapper = CommandMapper(self._cfg.alpha, self._cfg.beta)
        else:
            # Default preserves the pre-advisory behaviour exactly.
            self._cfg = SimConfig(max_speed=self.max_speed)
            mapper = CommandMapper(self.alpha, self.beta)
        self.controller = DriveController(self._cfg, mapper)

    def parameter_snapshot(self) -> dict:
        """Return copies of all trainable arrays for weight-drift checks."""

        if self.model is None or not hasattr(self.model, "_weights"):
            return {}
        return {name: np.array(value, copy=True) for name, value in self.model._weights().items()}

    def act(
        self,
        observation: Any,
        info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[float, float]:
        # _observe validates the 19-float contract and stores only whitelisted
        # info. It supplies no condition or adapter to the model or controller.
        self._observe(observation, info)
        if self.model is None or self.controller is None:
            raise RuntimeError("call reset(seed, family) before act()")

        obs = np.asarray(observation, dtype=float).reshape(-1)
        if obs.size != OBSERVATION_SIZE:
            raise ValueError("observation must have 19 floats")

        # The LTC consumes observation[0:8] directly: these are the normalised
        # FEATURE_NAMES values used by sensors.SensorSuite and by robot.py's
        # model.predict(reading.features[None, :]) call.
        features = obs[OBS_FEATURES].reshape(1, -1)
        y = float(np.asarray(self.model.predict(features)).reshape(-1)[0])
        if not math.isfinite(y):
            y = 0.5

        # Undo the sensor scaling for the exact inputs DriveController receives
        # from reading/path state in robot.py lines 175-187.
        heading_error = float(obs[1] * 1.5)       # reading.heading_error
        path_error = float(obs[0] * 1.5)          # reading.path_error
        roughness = float(obs[2])                 # world roughness (scale 1)
        slip = float(obs[3])                      # slip estimate (scale 1)
        tilt = float(obs[6] * 0.3)                # imu_tilt / 0.3 in sensors
        min_lidar = float(np.clip(obs[4] * 2.5, 0.0, DEFAULT_LIDAR_RANGE))

        wheels = self.controller.compute(
            heading_error=heading_error,
            path_error=path_error,
            roughness=roughness,
            slip=slip,
            tilt=tilt,
            tilt_rate=0.0,            # absent from the observation contract
            y_pred=y,
            adaptive=True,            # gym drives Beetlebot with adaptive=True
            front_min=min_lidar,      # conservative use of the scalar range
            left_min=min_lidar,       # conservative use of the scalar range
            right_min=min_lidar,      # conservative use of the scalar range
            condition=None,           # ONLY deliberate difference
            adapter=None,             # ONLY deliberate difference
        )

        # Invert the gym's _ActionController action -> wheel RPM mapping. The
        # override reproduces the DriveController wheel commands up to the
        # bounded action-interface re-clip: command RPMs can imply speed >
        # max_speed or |steering| > 1, which as_action clips, whereas
        # robot.py:189-212 applies no such cap. The noisy tilt and the scalar
        # sector substitution disclosed in the module docstring also limit
        # parity with the proposed method.
        rpm_scale = _RAD_PER_S * float(self._cfg.wheel_radius)
        left_v = float(wheels.left_rpm) * rpm_scale
        right_v = float(wheels.right_rpm) * rpm_scale
        speed = 0.5 * (left_v + right_v)
        yaw_rate = (right_v - left_v) / max(float(self._cfg.wheel_base), 1e-9)
        max_yaw_rate = 2.0 * self.max_speed / max(float(self._cfg.wheel_base), 1e-9)
        steering = yaw_rate / max_yaw_rate
        return as_action(speed, steering, self.max_speed)


__all__ = ["StaticLTCBaseline"]
