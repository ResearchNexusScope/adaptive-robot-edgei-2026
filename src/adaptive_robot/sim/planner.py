"""A* path planning on the occupancy grid (SLAM map goal-setting in the paper)."""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .world import GridWorld

Point = Tuple[float, float]


def _neighbors(cell: Tuple[int, int], shape: Tuple[int, int]):
    row, col = cell
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        nr, nc = row + dr, col + dc
        if 0 <= nr < shape[0] and 0 <= nc < shape[1]:
            yield nr, nc, math.hypot(dr, dc)


def nearest_free_cell(world: GridWorld, point: Point) -> Tuple[int, int]:
    row, col = world.to_cell(*point)
    if not world.grid[row, col]:
        return row, col
    for radius in range(1, max(world.grid.shape)):
        for r in range(max(0, row - radius), min(world.grid.shape[0], row + radius + 1)):
            for c in range(max(0, col - radius), min(world.grid.shape[1], col + radius + 1)):
                if not world.grid[r, c]:
                    return r, c
    raise RuntimeError("no free cell found")


def plan_path(world: GridWorld, start: Point | None = None, goal: Point | None = None) -> List[Point]:
    """Return world-coordinate waypoints from start to goal, or an empty list."""

    start = world.start if start is None else start
    goal = world.goal if goal is None else goal
    src = nearest_free_cell(world, start)
    dst = nearest_free_cell(world, goal)
    shape = world.grid.shape

    open_set: List[Tuple[float, Tuple[int, int]]] = [(0.0, src)]
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: Dict[Tuple[int, int], float] = {src: 0.0}

    def heuristic(cell: Tuple[int, int]) -> float:
        return math.hypot(cell[0] - dst[0], cell[1] - dst[1])

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == dst:
            cells = [current]
            while current in came_from:
                current = came_from[current]
                cells.append(current)
            cells.reverse()
            return [world.to_world(r, c) for r, c in cells]

        for nr, nc, cost in _neighbors(current, shape):
            if world.grid[nr, nc]:
                continue
            # A zero-width path is not drivable: keep one robot radius of
            # clearance so the controller does not grind against debris.
            wx, wy = world.to_world(nr, nc)
            if not world.is_free(wx, wy, radius=0.16):
                continue
            # No corner cutting through collapsed infrastructure.
            if nr != current[0] and nc != current[1]:
                if world.grid[nr, current[1]] or world.grid[current[0], nc]:
                    continue
            neighbor = (nr, nc)
            tentative = g_score[current] + cost
            if tentative < g_score.get(neighbor, math.inf):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                heapq.heappush(open_set, (tentative + heuristic(neighbor), neighbor))
    return []


def path_length(path: Sequence[Point]) -> float:
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])))


def cross_track_error(point: Point, path: Sequence[Point], window: int = 12, anchor: int = 0) -> float:
    """Signed perpendicular distance from a point to the nearest path segment.

    ``anchor`` limits the search to a local window around the waypoint the
    robot is currently pursuing; this keeps the 10 Hz control loop cheap.
    """

    if len(path) < 2:
        return 0.0
    start = max(0, anchor - 3)
    end = min(len(path) - 1, anchor + window)
    best = math.inf
    best_sign = 0.0
    for a, b in zip(path[start:end], path[start + 1:end + 1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg_len2 = dx * dx + dy * dy
        if seg_len2 < 1e-12:
            continue
        t = np.clip(((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / seg_len2, 0.0, 1.0)
        px, py = a[0] + t * dx, a[1] + t * dy
        dist = math.hypot(point[0] - px, point[1] - py)
        if dist < best:
            best = dist
            best_sign = float(np.sign(dx * (point[1] - py) - dy * (point[0] - px)))
    return best * best_sign
