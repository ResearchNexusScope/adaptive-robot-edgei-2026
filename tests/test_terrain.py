"""Contract tests for the hidden procedural terrain fields (D-013 carry-over).

The generators are exercised with the default SimConfig grid so the known
small-grid edge case (size/resolution < 8) is never reached. Every build uses
the real make_terrain path; nothing here fabricates a TerrainField.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from adaptive_robot.config import SimConfig
from adaptive_robot.sim.terrain import MAX_HEIGHT, SOIL_NAMES
from adaptive_robot.sim.terrains import TERRAIN_FAMILIES, make_terrain

_FAMILIES = list(TERRAIN_FAMILIES)


def _config(seed: int = 42, terrain_seed: int = 7) -> SimConfig:
    # Default grid_size (24.0) and resolution (0.10) on purpose.
    return SimConfig(seed=seed, terrain_seed=terrain_seed)


def _grid_points(size: float, count: int = 13):
    axis = np.linspace(1.0, size - 1.0, count)
    for x in axis:
        for y in axis:
            yield float(x), float(y)


def _sample_grid(field, size: float, count: int = 13):
    return [field.sample(x, y).as_dict() for x, y in _grid_points(size, count)]


def _signature(field, size: float) -> np.ndarray:
    """A fixed local-probe fingerprint; no private field access is used."""

    values = []
    for x, y in _grid_points(size, count=6):
        sample = field.sample(x, y)
        values.extend([
            sample.height,
            sample.roughness,
            sample.friction,
            SOIL_NAMES.index(sample.soil),
            float(field.is_blocked(x, y, radius=0.0)),
        ])
    return np.asarray(values, dtype=float)


def test_identical_family_seed_and_terrain_seed_give_identical_grids():
    cfg = _config(seed=17, terrain_seed=99)
    for family in _FAMILIES:
        first = make_terrain(family, cfg)
        second = make_terrain(family, cfg)
        assert _sample_grid(first, cfg.grid_size) == _sample_grid(second, cfg.grid_size)


def test_seed_changes_the_field_for_a_fixed_family():
    base = make_terrain("hills", _config(seed=1, terrain_seed=7))
    other = make_terrain("hills", _config(seed=2, terrain_seed=7))
    assert _sample_grid(base, 24.0) != _sample_grid(other, 24.0)


@pytest.mark.parametrize("family", _FAMILIES)
def test_public_outputs_are_finite_and_bounded(family):
    cfg = _config()
    field = make_terrain(family, cfg)
    assert field.describe() == family

    for x, y in _grid_points(cfg.grid_size):
        sample = field.sample(x, y)
        for value in (
            sample.height, sample.slope, sample.roughness,
            sample.friction, sample.step_height,
        ):
            assert math.isfinite(value)

        assert -MAX_HEIGHT <= sample.height <= MAX_HEIGHT
        assert 0.0 <= sample.slope <= math.pi / 2.0
        assert 0.0 <= sample.roughness <= 1.0
        assert 0.0 <= sample.friction <= 1.0
        assert 0.0 <= sample.step_height <= MAX_HEIGHT
        assert sample.soil in SOIL_NAMES

        # The point queries agree with the bundled sample record.
        assert field.height(x, y) == sample.height
        assert field.slope(x, y) == sample.slope
        assert field.roughness(x, y) == sample.roughness
        assert field.friction(x, y) == sample.friction
        assert field.step_height(x, y) == sample.step_height
        assert field.soil(x, y) == sample.soil
        assert isinstance(field.is_blocked(x, y, radius=0.1), bool)


def test_families_have_distinct_signatures():
    cfg = _config()
    signatures = {
        family: _signature(make_terrain(family, cfg), cfg.grid_size)
        for family in _FAMILIES
    }
    for i, left in enumerate(_FAMILIES):
        for right in _FAMILIES[i + 1:]:
            assert not np.allclose(
                signatures[left], signatures[right], rtol=0.0, atol=1e-9
            ), "%s and %s produced the same local signature" % (left, right)


def _gate_column(field, size: float, resolution: float) -> float:
    """Locate the wall column purely through the public is_blocked query."""

    xs = np.arange(resolution, size - resolution, resolution)
    ys = np.arange(0.25, size - 0.25, 0.25)
    best_x = None
    best_count = -1
    for x in xs:
        count = sum(1 for y in ys if field.is_blocked(float(x), float(y)))
        if count > best_count:
            best_count = count
            best_x = float(x)
    assert best_x is not None and best_count > 0
    return best_x


def _aperture_width(field, x: float, size: float, step: float = 0.01) -> float:
    """Longest run of unblocked y values at a fixed x (metres)."""

    ys = np.arange(0.02, size - 0.02, step)
    longest = 0.0
    current = 0.0
    for y in ys:
        if not field.is_blocked(x, float(y), radius=0.0):
            current += step
            longest = max(longest, current)
        else:
            current = 0.0
    return longest


def test_gate_family_really_has_a_six_tenths_metre_aperture():
    cfg = _config()
    field = make_terrain("gate", cfg)
    gate_x = _gate_column(field, cfg.grid_size, cfg.resolution)

    # Beyond the passage the same wall column is solid.
    assert field.is_blocked(gate_x, 0.5, radius=0.0)
    assert field.is_blocked(gate_x, cfg.grid_size - 0.5, radius=0.0)

    # The open run matches the configured narrow_gap (0.6 m) to node
    # resolution; the nearest-node dilation used by is_blocked can add about
    # one cell of slack.
    width = _aperture_width(field, gate_x, cfg.grid_size)
    assert cfg.narrow_gap - 0.10 <= width <= cfg.narrow_gap + 0.20


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        make_terrain("not_a_family", _config())
