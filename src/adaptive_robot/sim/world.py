"""2D disaster-scenario world models for Beetlebot simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from ..config import SimConfig


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    theta: float = 0.0


@dataclass
class GridWorld:
    """Occupancy grid; ``True`` means blocked, in world coordinates in metres."""

    size: float
    resolution: float
    grid: np.ndarray
    start: Tuple[float, float]
    goal: Tuple[float, float]
    survivors: List[Tuple[float, float]] = field(default_factory=list)
    narrow_gap: float = 0.60

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(self.grid.shape)  # type: ignore[return-value]

    @classmethod
    def empty(cls, config: SimConfig) -> "GridWorld":
        cells = int(round(config.grid_size / config.resolution))
        grid = np.zeros((cells, cells), dtype=bool)
        start = (1.0, 1.0)
        goal = (config.grid_size - 1.5, config.grid_size - 1.5)
        return cls(
            size=config.grid_size,
            resolution=config.resolution,
            grid=grid,
            start=start,
            goal=goal,
            narrow_gap=config.narrow_gap,
        )

    # ------------------------------------------------------------- coordinate IO
    def to_cell(self, x: float, y: float) -> Tuple[int, int]:
        col = int(np.clip(round(x / self.resolution), 0, self.grid.shape[1] - 1))
        row = int(np.clip(round(y / self.resolution), 0, self.grid.shape[0] - 1))
        return row, col

    def to_world(self, row: int, col: int) -> Tuple[float, float]:
        return (col + 0.5) * self.resolution, (row + 0.5) * self.resolution

    def is_free(self, x: float, y: float, radius: float = 0.0) -> bool:
        if x < radius or y < radius or x >= self.size - radius or y >= self.size - radius:
            return False
        row, col = self.to_cell(x, y)
        if self.grid[row, col]:
            return False
        if radius <= 0:
            return True
        r = int(np.ceil(radius / self.resolution))
        neighborhood = self.grid[
            max(0, row - r):row + r + 1,
            max(0, col - r):col + r + 1,
        ]
        return not bool(neighborhood.any())

    def add_rect(self, x0: float, y0: float, x1: float, y1: float) -> None:
        r0, c0 = self.to_cell(min(x0, x1), min(y0, y1))
        r1, c1 = self.to_cell(max(x0, x1), max(y0, y1))
        self.grid[r0:r1 + 1, c0:c1 + 1] = True

    def clear_rect(self, x0: float, y0: float, x1: float, y1: float) -> None:
        r0, c0 = self.to_cell(min(x0, x1), min(y0, y1))
        r1, c1 = self.to_cell(max(x0, x1), max(y0, y1))
        self.grid[r0:r1 + 1, c0:c1 + 1] = False

    def add_narrow_gate(self, x: float, y: float, gap: float | None = None) -> None:
        """Vertical collapsed wall with a horizontal passage of ``gap`` metres."""

        gap = self.narrow_gap if gap is None else gap
        half = gap / 2.0
        self.add_rect(x - 0.12, 0.0, x + 0.12, max(0.0, y - half))
        self.add_rect(x - 0.12, min(self.size, y + half), x + 0.12, self.size)

    def raycast(self, pose: Pose, angle: float, max_range: float, step: float | None = None) -> float:
        """Return distance to first occupied cell along a ray (LiDAR model)."""

        step = step or max(self.resolution, 0.2)
        d = step
        while d <= max_range:
            x = pose.x + d * np.cos(pose.theta + angle)
            y = pose.y + d * np.sin(pose.theta + angle)
            if not self.is_free(x, y):
                return float(d)
            d += step
        return float(max_range)

    def clear_around(self, point: Tuple[float, float], radius: float) -> None:
        row, col = self.to_cell(*point)
        cells = int(np.ceil(radius / self.resolution))
        for r in range(max(0, row - cells), min(self.grid.shape[0], row + cells + 1)):
            for c in range(max(0, col - cells), min(self.grid.shape[1], col + cells + 1)):
                x, y = self.to_world(r, c)
                if np.hypot(x - point[0], y - point[1]) <= radius:
                    self.grid[r, c] = False

    def roughness_at(self, x: float, y: float) -> float:
        """Local terrain roughness from nearby debris (0 = smooth, 1 = rubble)."""

        row, col = self.to_cell(x, y)
        patch = self.grid[
            max(0, row - 3):row + 4,
            max(0, col - 3):col + 4,
        ]
        return float(np.clip(patch.mean() * 3.0, 0.0, 1.0))

    def ground_truth(self) -> np.ndarray:
        return self.grid.copy()


def paper_scenario(config: SimConfig, index: int = 0) -> GridWorld:
    """Build a mock post-disaster arena with debris, corridors and a 0.6 m gap."""

    world = GridWorld.empty(config)
    rng = np.random.default_rng(config.seed + index * 101)

    # Perimeter.
    world.add_rect(0.0, 0.0, config.grid_size, 0.25)
    world.add_rect(0.0, config.grid_size - 0.25, config.grid_size, config.grid_size)
    world.add_rect(0.0, 0.0, 0.25, config.grid_size)
    world.add_rect(config.grid_size - 0.25, 0.0, config.grid_size, config.grid_size)

    # Collapsed infrastructure: random rubble blocks with reproducible layout.
    for _ in range(28 + (index % 4)):
        x = float(rng.uniform(3.0, config.grid_size - 3.0))
        y = float(rng.uniform(3.0, config.grid_size - 3.0))
        w = float(rng.uniform(0.7, 2.4))
        h = float(rng.uniform(0.7, 2.2))
        world.add_rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2)

    gap_y = float(rng.uniform(config.grid_size * 0.38, config.grid_size * 0.62))
    world.add_narrow_gate(config.grid_size * 0.52, gap_y, config.narrow_gap)

    # Carve a guaranteed route: start -> gate -> goal, leaving the gate walls in
    # place so the 0.6 m passage remains the only way through the collapse.
    gate_x = config.grid_size * 0.52
    lane = 0.75  # 1.5 m drivable corridor, leaving only the gate as a tight spot
    world.clear_rect(world.start[0], world.start[1] - lane, gate_x - 0.2, world.start[1] + lane)
    world.clear_rect(gate_x - 0.75 - lane, world.start[1], gate_x - 0.75 + lane, gap_y)
    gap_lane = max(0.2, config.narrow_gap / 2 - 0.02)
    world.clear_rect(gate_x - 0.75 - lane, gap_y - gap_lane, gate_x + 0.75 + lane, gap_y + gap_lane)
    world.clear_rect(gate_x + 0.75 - lane, gap_y, gate_x + 0.75 + lane, world.goal[1])
    world.clear_rect(gate_x + 0.75 - lane, world.goal[1] - lane, world.goal[0], world.goal[1] + lane)
    world.clear_around(world.start, 0.9)
    world.clear_around(world.goal, 0.9)

    world.survivors = [(4.5, 8.0), (17.0, 6.5), (14.5, 19.0)]
    world.survivors = [
        (x, y) for x, y in world.survivors
        if world.is_free(x, y, 0.2)
    ]
    return world
