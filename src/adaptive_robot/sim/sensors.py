"""Sensor models that produce the exact feature vector used by the network."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

from ..config import FEATURE_NAMES, SimConfig
from .planner import cross_track_error
from .protocol import TerrainCondition
from .world import GridWorld, Pose


@dataclass(frozen=True)
class SensorReading:
    lidar_ranges: np.ndarray
    angles: np.ndarray
    features: np.ndarray
    min_lidar: float
    front_min: float
    left_min: float
    right_min: float
    ultrasonic: float
    imu_tilt: float
    path_error: float
    heading_error: float
    # Optional self-supervised terrain estimate, supplied by the previous
    # step's InteractionObservation. It never enters ``features``: the trained
    # LTC consumes exactly the eight FEATURE_NAMES values above. The value is
    # carried here for later LTC conditioning; the controller does not use it
    # yet (that wiring belongs to a later D-ID).
    condition: TerrainCondition | None = None

    def as_dict(self) -> Dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.features.tolist()))


class SensorSuite:
    """LiDAR, ultrasonic, IMU and proprioceptive sensors with realistic noise."""

    def __init__(self, config: SimConfig | None = None):
        self.config = config or SimConfig()
        self.angles = np.linspace(
            -np.pi, np.pi, self.config.lidar_rays, endpoint=False, dtype=float
        )

    def lidar(self, world: GridWorld, pose: Pose, rng: np.random.Generator | None = None) -> np.ndarray:
        ranges = np.array([
            world.raycast(pose, float(angle), self.config.lidar_range, self.config.lidar_step)
            for angle in self.angles
        ])
        generator = rng or np.random.default_rng()
        noise = generator.normal(0, self.config.lidar_noise, ranges.shape)
        return np.clip(ranges + noise, 0.0, self.config.lidar_range)

    def read(
        self,
        world: GridWorld,
        pose: Pose,
        path: Sequence[Tuple[float, float]],
        path_index: int,
        *,
        roughness: float,
        slip: float,
        tilt: float,
        rpm_delta: float,
        rng: np.random.Generator,
        goal_point: Tuple[float, float] | None = None,
        condition: TerrainCondition | None = None,
    ) -> SensorReading:
        ranges = np.array([
            world.raycast(pose, float(angle), self.config.lidar_range, self.config.lidar_step)
            for angle in self.angles
        ])
        ranges = np.clip(ranges + rng.normal(0, self.config.lidar_noise, ranges.shape), 0.0, self.config.lidar_range)
        min_lidar = float(ranges.min())

        # Sector minima give the controller a coarse obstacle picture without
        # exposing raw LiDAR to the small LTC network. Masks use angles so the
        # code is independent of how many rays the sensor has.
        front_mask = np.abs(self.angles) <= np.pi / 4
        # Positive rays are counter-clockwise from the heading, i.e. the left.
        left_mask = (self.angles >= np.pi / 4) & (self.angles <= 3 * np.pi / 4)
        right_mask = (self.angles >= -3 * np.pi / 4) & (self.angles <= -np.pi / 4)
        front_min = float(ranges[front_mask].min()) if front_mask.any() else min_lidar
        left_min = float(ranges[left_mask].min()) if left_mask.any() else min_lidar
        right_min = float(ranges[right_mask].min()) if right_mask.any() else min_lidar

        if goal_point is None:
            target = path[min(path_index + self.config.lookahead, len(path) - 1)]
        else:
            # Non-adaptive baseline: drive straight at the goal without SLAM.
            target = goal_point
        desired_heading = float(np.arctan2(target[1] - pose.y, target[0] - pose.x))
        heading_error = float(np.arctan2(np.sin(desired_heading - pose.theta), np.cos(desired_heading - pose.theta)))
        path_error = float(cross_track_error((pose.x, pose.y), path, anchor=path_index))

        ultrasonic = float(np.clip(0.55 - 0.18 * roughness + rng.normal(0, 0.02), 0.05, 1.0))
        imu_tilt = float(tilt + rng.normal(0, self.config.imu_noise))

        # Fixed scales keep runtime features comparable to the normalized
        # training distribution produced by ``data.generate_dataset``.
        features = np.array([
            path_error / 1.5,
            heading_error / 1.5,
            roughness,
            slip,
            min_lidar / 2.5,
            ultrasonic / 0.6,
            imu_tilt / 0.3,
            rpm_delta / 2.0,
        ], dtype=float)
        return SensorReading(
            lidar_ranges=ranges,
            angles=self.angles,
            features=features,
            min_lidar=min_lidar,
            front_min=front_min,
            left_min=left_min,
            right_min=right_min,
            ultrasonic=ultrasonic,
            imu_tilt=imu_tilt,
            path_error=path_error,
            heading_error=heading_error,
            condition=condition,
        )
