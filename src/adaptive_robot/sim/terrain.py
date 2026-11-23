"""Hidden terrain fields for local-only rover sensing.

A :class:`TerrainField` stores a seeded heightfield plus a soil/friction layer
over a square world.  The global arrays and every generation parameter are
private.  The only public interface is a set of point queries (``height``,
``slope``, ``roughness``, ``soil``, ``friction``, ``step_height``, ``sample``,
``is_blocked``) and ``describe`` which reveals only the public family name.

That is what "unknown terrain" means here: a planner can probe the field at the
points the rover reaches, but it can never read the map or reconstruct the
parameters that produced it.  No method returns an array or a seed.

Coordinates follow :mod:`sim.world`: x and y live in ``[0, size]`` metres, the
first array index tracks y (row) and the second tracks x (column).  Continuous
queries use bilinear interpolation of the node values; categorical soil uses
nearest-node lookup.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from .protocol import TerrainSample

# Public soil vocabulary shared with the terrain generators.
SOIL_NAMES: Tuple[str, ...] = ("firm", "gravel", "sand", "mud", "rubble")
SOIL_FRICTION: Tuple[float, ...] = (0.90, 0.72, 0.60, 0.38, 0.50)
SOIL_ROUGHNESS: Tuple[float, ...] = (0.08, 0.45, 0.35, 0.30, 0.85)

# Heights are clamped to a sane physical envelope (metres).
MAX_HEIGHT = 2.0
MAX_SLOPE = float(np.pi / 2.0)


class TerrainField:
    """Seeded height/soil field exposed only through local point queries.

    Generation parameters (family seed, amplitude, patch size, gap position)
    are deliberately *not* stored as public attributes and never returned.
    ``describe`` gives just the public family label so a caller may log which
    benchmark family is active without learning anything reconstructable.
    """

    __slots__ = (
        "_family", "_size", "_cell", "_n", "_height", "_soil", "_friction",
        "_roughness", "_step", "_blocked",
    )

    def __init__(
        self,
        family_name: str,
        size: float,
        resolution: float,
        height: np.ndarray,
        soil: np.ndarray,
        friction: np.ndarray,
        roughness: np.ndarray,
        step: np.ndarray,
        blocked: np.ndarray,
    ) -> None:
        size = float(size)
        resolution = float(resolution)
        if size <= 0.0:
            raise ValueError("terrain size must be positive")
        if resolution <= 0.0:
            raise ValueError("terrain resolution must be positive")

        n = max(1, int(round(size / resolution)))
        expected = (n + 1, n + 1)
        layers = {
            "height": np.asarray(height, dtype=float),
            "soil": np.asarray(soil),
            "friction": np.asarray(friction, dtype=float),
            "roughness": np.asarray(roughness, dtype=float),
            "step": np.asarray(step, dtype=float),
            "blocked": np.asarray(blocked, dtype=bool),
        }
        for name, array in layers.items():
            if array.shape != expected:
                raise ValueError(
                    "terrain layer %s has shape %s, expected %s"
                    % (name, array.shape, expected)
                )

        self._family = str(family_name)
        self._size = size
        self._n = n
        # Nodes span exactly [0, size]; _cell is their true spacing.
        self._cell = size / n
        self._height = np.array(layers["height"], dtype=float, copy=True)
        self._soil = np.array(layers["soil"], dtype=np.int8, copy=True)
        self._friction = np.array(layers["friction"], dtype=float, copy=True)
        self._roughness = np.array(layers["roughness"], dtype=float, copy=True)
        self._step = np.array(layers["step"], dtype=float, copy=True)
        self._blocked = np.array(layers["blocked"], dtype=bool, copy=True)

    # ------------------------------------------------------------- internals
    def _grid_coords(self, x: float, y: float) -> Tuple[int, int, float, float]:
        """Return clipped node indices and interpolation fractions for a point."""

        u = float(np.clip(x, 0.0, self._size)) / self._cell
        v = float(np.clip(y, 0.0, self._size)) / self._cell
        i0 = int(min(math.floor(u), self._n - 1))
        j0 = int(min(math.floor(v), self._n - 1))
        return i0, j0, u - i0, v - j0

    def _interp(self, grid: np.ndarray, x: float, y: float) -> float:
        """Bilinear sample of a scalar node layer at a world point."""

        i0, j0, fx, fy = self._grid_coords(x, y)
        a = grid[j0, i0]
        b = grid[j0, i0 + 1]
        c = grid[j0 + 1, i0]
        d = grid[j0 + 1, i0 + 1]
        return float(
            a * (1.0 - fx) * (1.0 - fy)
            + b * fx * (1.0 - fy)
            + c * (1.0 - fx) * fy
            + d * fx * fy
        )

    def _nearest(self, x: float, y: float) -> Tuple[int, int]:
        i = int(np.clip(round(float(x) / self._cell), 0, self._n))
        j = int(np.clip(round(float(y) / self._cell), 0, self._n))
        return i, j

    # ------------------------------------------------------------- public API
    def height(self, x: float, y: float) -> float:
        """Interpolated ground elevation at (x, y) in metres."""

        return self._interp(self._height, x, y)

    def slope(self, x: float, y: float) -> float:
        """Bounded gradient magnitude in radians (0 flat, pi/2 vertical)."""

        e = self._cell
        dx = (self.height(x + e, y) - self.height(x - e, y)) / (2.0 * e)
        dy = (self.height(x, y + e) - self.height(x, y - e)) / (2.0 * e)
        return float(np.clip(math.atan(math.hypot(dx, dy)), 0.0, MAX_SLOPE))

    def roughness(self, x: float, y: float) -> float:
        """Local roughness estimate in [0, 1]."""

        return float(np.clip(self._interp(self._roughness, x, y), 0.0, 1.0))

    def soil(self, x: float, y: float) -> str:
        """Nearest-node soil class, one of :data:`SOIL_NAMES`."""

        i, j = self._nearest(x, y)
        code = int(self._soil[j, i])
        return SOIL_NAMES[int(np.clip(code, 0, len(SOIL_NAMES) - 1))]

    def friction(self, x: float, y: float) -> float:
        """Effective traction coefficient in [0, 1]."""

        return float(np.clip(self._interp(self._friction, x, y), 0.0, 1.0))

    def step_height(self, x: float, y: float) -> float:
        """Local height discontinuity from ledges/walls, in metres."""

        return float(max(0.0, self._interp(self._step, x, y)))

    def sample(self, x: float, y: float) -> TerrainSample:
        """Bundle every local terrain property into one protocol record."""

        return TerrainSample(
            height=self.height(x, y),
            slope=self.slope(x, y),
            roughness=self.roughness(x, y),
            soil=self.soil(x, y),
            friction=self.friction(x, y),
            step_height=self.step_height(x, y),
        )

    def is_blocked(self, x: float, y: float, radius: float = 0.0) -> bool:
        """True when a step/ledge wall is at the point or within ``radius``.

        Uses a conservative square dilation of wall nodes, so a rover footprint
        can never partly overlap a wall that the query missed.  Points outside
        the world, or too close to its edge for the footprint, are blocked.
        """

        x = float(x)
        y = float(y)
        radius = max(0.0, float(radius))
        if x < 0.0 or x > self._size or y < 0.0 or y > self._size:
            return True
        if radius > 0.0 and (
            x < radius
            or y < radius
            or x > self._size - radius
            or y > self._size - radius
        ):
            return True

        i, j = self._nearest(x, y)
        r = int(math.ceil(radius / self._cell))
        i0 = max(0, i - r)
        j0 = max(0, j - r)
        i1 = min(self._n, i + r)
        j1 = min(self._n, j + r)
        return bool(self._blocked[j0:j1 + 1, i0:i1 + 1].any())

    def describe(self) -> str:
        """Return only the public family name; never seeds or parameters."""

        return self._family
