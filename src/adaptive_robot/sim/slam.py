"""Occupancy-grid SLAM approximation and localization metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

from ..config import SimConfig
from .world import GridWorld, Pose


@dataclass
class SLAMMapper:
    """Log-odds occupancy grid built from noisy LiDAR and odometry."""

    config: SimConfig
    log_odds: np.ndarray | None = None
    pose_estimate: Pose = field(default=Pose(0.0, 0.0, 0.0))
    localization_errors: List[float] = field(default_factory=list)
    drift_corrections: int = 0

    def __post_init__(self) -> None:
        if self.log_odds is None:
            cells = int(round(self.config.grid_size / self.config.resolution))
            self.log_odds = np.zeros((cells, cells), dtype=float)

    @property
    def grid(self) -> np.ndarray:
        assert self.log_odds is not None
        return self.log_odds > 0.0

    def update(
        self,
        world: GridWorld,
        true_pose: Pose,
        ranges: Sequence[float],
        angles: Sequence[float],
        rng: np.random.Generator,
    ) -> None:
        """Integrate one LiDAR scan at a noisy pose estimate."""

        assert self.log_odds is not None
        noise = rng.normal(0, self.config.localization_noise, size=3)
        self.pose_estimate = Pose(
            true_pose.x + noise[0],
            true_pose.y + noise[1],
            true_pose.theta + noise[2] * 0.1,
        )
        self.localization_errors.append(
            float(np.hypot(noise[0], noise[1]))
        )

        # Small loop-closure correction when revisiting a mapped area.
        row, col = world.to_cell(self.pose_estimate.x, self.pose_estimate.y)
        if self.log_odds[row, col] > 0.5 and len(self.localization_errors) % 25 == 0:
            self.pose_estimate = Pose(
                self.pose_estimate.x - 0.3 * noise[0],
                self.pose_estimate.y - 0.3 * noise[1],
                self.pose_estimate.theta,
            )
            self.drift_corrections += 1

        for angle, distance in zip(angles, ranges):
            end_x = self.pose_estimate.x + distance * np.cos(self.pose_estimate.theta + angle)
            end_y = self.pose_estimate.y + distance * np.sin(self.pose_estimate.theta + angle)
            steps = max(1, int(distance / self.config.resolution))
            for i in range(steps):
                t = (i + 1) / steps
                x = self.pose_estimate.x + t * (end_x - self.pose_estimate.x)
                y = self.pose_estimate.y + t * (end_y - self.pose_estimate.y)
                r, c = world.to_cell(x, y)
                if 0 <= r < self.log_odds.shape[0] and 0 <= c < self.log_odds.shape[1]:
                    if i == steps - 1:
                        self.log_odds[r, c] += self.config.map_log_odds_occ
                    else:
                        self.log_odds[r, c] += self.config.map_log_odds_free

    def mapping_accuracy(self, world: GridWorld) -> float:
        """Accuracy against ground truth over cells the robot has observed."""

        predicted = self.grid
        observed = np.abs(self.log_odds) > 1e-6
        if not observed.any():
            return 0.0
        truth = world.ground_truth()
        return float(np.mean(predicted[observed] == truth[observed]))

    def mean_localization_error(self) -> float:
        if not self.localization_errors:
            return 0.0
        return float(np.mean(self.localization_errors))
