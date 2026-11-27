"""Seeded procedural terrain generators for the navigation benchmark.

Each family is built from a small deterministic recipe (multi-octave value
noise, seeded elliptical soil patches, smoothstep ledges and a gated wall) and
packaged into a :class:`~sim.terrain.TerrainField`.  A field exposes only local
point queries, so enabling ``config.unknown_terrain`` never has to leak the
height/soil arrays or the recipe parameters to the planner: they are private in
every case.  Determinism comes from one ``numpy.random.default_rng`` seeded by
the tuple ``(config.seed, config.terrain_seed, family_index)``; the same inputs
always produce the same field, while different families get independent noise.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Tuple

import numpy as np

from ..config import SimConfig
from .terrain import (
    MAX_HEIGHT,
    SOIL_FRICTION,
    SOIL_NAMES,
    SOIL_ROUGHNESS,
    TerrainField,
)

TERRAIN_FAMILIES: Tuple[str, ...] = (
    "flat", "hills", "rubble", "soil", "steps", "mixed", "gate",
)

# Soil category codes index into the shared SOIL_* tables from terrain.py.
_FIRM, _GRAVEL, _SAND, _MUD, _RUBBLE = range(len(SOIL_NAMES))


def _rng(config: SimConfig, family: str) -> np.random.Generator:
    """One reproducible generator per (family, seed, terrain_seed)."""

    index = TERRAIN_FAMILIES.index(family)
    return np.random.default_rng(
        (
            int(config.seed) & 0x7FFFFFFF,
            int(config.terrain_seed) & 0x7FFFFFFF,
            index,
        )
    )


def _cells(size: float, patch: float, factor: float) -> int:
    """Number of coarse noise cells over the world for a given patch scale."""

    return max(2, int(round(size / max(0.05, patch) / factor)))


def _grid(size: float, resolution: float) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    n = max(8, int(round(size / resolution)))
    axis = np.linspace(0.0, size, n + 1)
    xx, yy = np.meshgrid(axis, axis)
    return n, axis, xx, yy


def _value_noise(n: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    """Bilinearly upsample a random (cells+1)^2 lattice to an (n+1)^2 grid."""

    cells = max(1, int(cells))
    lattice = rng.random((cells + 1, cells + 1))
    t = np.linspace(0.0, cells, n + 1)
    i = np.clip(np.floor(t).astype(int), 0, cells - 1)
    f = t - i
    along_x = lattice[:, i] * (1.0 - f)[None, :] + lattice[:, i + 1] * f[None, :]
    return along_x[i, :] * (1.0 - f)[:, None] + along_x[i + 1, :] * f[:, None]


def _fbm(
    n: int,
    cells: int,
    octaves: int,
    rng: np.random.Generator,
    persistence: float = 0.5,
) -> np.ndarray:
    """Multi-octave value noise in [-1, 1] with decreasing amplitude."""

    total = np.zeros((n + 1, n + 1), dtype=float)
    amp = 1.0
    norm = 0.0
    c = max(1, int(cells))
    for _ in range(max(1, octaves)):
        total += amp * (2.0 * _value_noise(n, c, rng) - 1.0)
        norm += amp
        amp *= persistence
        c = min(256, max(2, c * 2))
    return np.clip(total / norm, -1.0, 1.0)


def _ellipse(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle: float,
) -> np.ndarray:
    """Smooth 0..1 elliptical patch weight centred at (cx, cy)."""

    dx = xx - cx
    dy = yy - cy
    ca = math.cos(angle)
    sa = math.sin(angle)
    u = ca * dx + sa * dy
    v = -sa * dx + ca * dy
    dist = np.sqrt((u / max(0.05, rx)) ** 2 + (v / max(0.05, ry)) ** 2)
    w = np.clip(1.0 - dist, 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def _blank(n: int) -> dict:
    shape = (n + 1, n + 1)
    return {
        "height": np.zeros(shape, dtype=float),
        "soil": np.zeros(shape, dtype=np.int8),
        "friction": np.full(shape, SOIL_FRICTION[_FIRM], dtype=float),
        "roughness": np.full(shape, SOIL_ROUGHNESS[_FIRM], dtype=float),
        "step": np.zeros(shape, dtype=float),
        "blocked": np.zeros(shape, dtype=bool),
    }


def _clear_spawns(data: dict, xx: np.ndarray, yy: np.ndarray, size: float) -> None:
    """Keep the nominal start and goal pockets navigable."""

    start = (xx < 2.0) & (yy < 2.0)
    goal = (xx > size - 2.5) & (yy > size - 2.5)
    data["blocked"][start | goal] = False


def _patch_centre(size: float, rng: np.random.Generator) -> Tuple[float, float]:
    return (
        float(rng.uniform(1.5, max(1.6, size - 1.5))),
        float(rng.uniform(1.5, max(1.6, size - 1.5))),
    )


# ------------------------------------------------------------------- families
def _build_flat(data, n, xx, yy, size, amp, patch, gap, rng) -> dict:
    """Featureless firm ground: zero height, uniform traction."""

    return data


def _build_hills(data, n, xx, yy, size, amp, patch, gap, rng) -> dict:
    """Smooth rolling relief from low-frequency multi-octave noise."""

    low = _cells(size, patch, 6.0)
    shape = _fbm(n, low, 4, rng)
    detail = _fbm(n, max(4, low * 2), 3, rng)
    data["height"] = amp * (1.3 * shape + 0.25 * detail)
    rough = np.clip(
        SOIL_ROUGHNESS[_FIRM] + 0.20 * np.abs(shape) + 0.10 * np.abs(detail),
        0.0, 1.0,
    )
    gravel = shape > 0.55
    data["soil"][gravel] = _GRAVEL
    data["friction"][gravel] = SOIL_FRICTION[_GRAVEL]
    rough[gravel] = np.maximum(rough[gravel], SOIL_ROUGHNESS[_GRAVEL])
    data["roughness"] = np.clip(rough, 0.0, 1.0)
    return data


def _build_rubble(data, n, xx, yy, size, amp, patch, gap, rng) -> dict:
    """Lumpy collapsed-debris piles from seeded elliptical patches."""

    low = _cells(size, patch, 6.0)
    base = _fbm(n, low, 3, rng)
    data["height"] = amp * 0.35 * base
    rough = np.full((n + 1, n + 1), SOIL_ROUGHNESS[_FIRM]) + 0.05 * np.abs(base)
    lump_cells = _cells(size, patch, 1.0)

    for _ in range(14 + int(rng.integers(0, 8))):
        cx, cy = _patch_centre(size, rng)
        rx = patch * float(rng.uniform(0.9, 2.2))
        ry = patch * float(rng.uniform(0.9, 2.2))
        w = _ellipse(xx, yy, cx, cy, rx, ry, float(rng.uniform(0.0, math.pi)))
        if not bool(w.any()):
            continue
        lumps = 0.5 + 0.5 * _value_noise(n, lump_cells, rng)
        bump = amp * float(rng.uniform(0.4, 1.1))
        data["height"] += w * bump * lumps
        rough = np.maximum(rough, w * (0.65 + 0.30 * lumps))
        core = w > 0.45
        data["soil"][core] = _RUBBLE
        data["friction"][core] = SOIL_FRICTION[_RUBBLE] * (0.85 + 0.15 * lumps[core])
        rim = (w > 0.15) & (w < 0.45)
        data["step"][rim] = np.maximum(data["step"][rim], bump * 0.4)
        data["blocked"][w > 0.82] = True

    data["roughness"] = np.clip(rough, 0.0, 1.0)
    _clear_spawns(data, xx, yy, size)
    return data


def _build_soil(data, n, xx, yy, size, amp, patch, gap, rng) -> dict:
    """Deformable soil regions: gravel, sand and sinking mud."""

    low = _cells(size, patch, 6.0)
    base = _fbm(n, low, 3, rng)
    data["height"] = amp * 0.18 * base
    rough = np.full((n + 1, n + 1), SOIL_ROUGHNESS[_FIRM]) + 0.05 * np.abs(base)
    kinds = (_GRAVEL, _SAND, _MUD)
    sink = {_GRAVEL: 0.0, _SAND: 0.06, _MUD: 0.14}

    for _ in range(9 + int(rng.integers(0, 6))):
        code = int(kinds[int(rng.integers(0, len(kinds)))])
        cx, cy = _patch_centre(size, rng)
        rx = patch * float(rng.uniform(1.2, 3.0))
        ry = patch * float(rng.uniform(1.0, 2.8))
        w = _ellipse(xx, yy, cx, cy, rx, ry, float(rng.uniform(0.0, math.pi)))
        inside = w > 0.25
        data["soil"][inside] = code
        data["friction"][inside] = SOIL_FRICTION[code]
        rough[inside] = np.maximum(rough[inside], w[inside] * SOIL_ROUGHNESS[code])
        data["height"][inside] -= sink[code] * amp * w[inside]

    data["roughness"] = np.clip(rough, 0.0, 1.0)
    return data


def _build_steps(data, n, xx, yy, size, amp, patch, gap, rng) -> dict:
    """Terraces split by sharp smoothstep ledges, with one ramp passage."""

    cell = size / n
    low = _cells(size, patch, 8.0)
    base = _fbm(n, low, 3, rng)
    data["height"] = amp * 0.12 * base

    count = 3 + int(rng.integers(0, 3))
    positions = np.sort(rng.uniform(size * 0.18, size * 0.85, count))
    ramp_index = int(rng.integers(0, count))
    band_lo = float(rng.uniform(size * 0.25, size * 0.5))
    band_hi = min(size, band_lo + max(1.2, patch * 4.0))
    sharp_w = max(0.12, patch * 0.45)
    ramp_w = max(0.5, patch * 3.0)

    for k, xk in enumerate(positions):
        dh = amp * float(rng.uniform(0.55, 0.95))
        if k == ramp_index:
            in_band = (yy >= band_lo) & (yy <= band_hi)
            width = np.where(in_band, ramp_w, sharp_w)
        else:
            width = np.full_like(xx, sharp_w)
        t = np.clip((xx - xk) / width, 0.0, 1.0)
        smooth = t * t * (3.0 - 2.0 * t)
        data["height"] += dh * smooth

    gx, gy = np.gradient(data["height"], cell)
    data["step"] = np.clip(np.hypot(gx, gy) * cell, 0.0, amp * 1.2)
    data["blocked"] = data["step"] > max(0.10, 0.25 * amp)

    ledge = data["step"] > 0.02
    data["soil"][ledge] = _GRAVEL
    data["friction"][ledge] = SOIL_FRICTION[_GRAVEL]
    data["roughness"] = np.clip(
        np.full_like(data["height"], SOIL_ROUGHNESS[_FIRM])
        + 0.25 * ledge
        + 0.08 * np.abs(base),
        0.0, 1.0,
    )
    _clear_spawns(data, xx, yy, size)
    return data


def _build_gate(data, n, xx, yy, size, amp, patch, gap, rng) -> dict:
    """A collapsed-wall ridge with one passage of exactly ``gap`` metres."""

    low = _cells(size, patch, 7.0)
    base = _fbm(n, low, 3, rng)
    data["height"] = amp * 0.20 * base

    gate_x = size * float(rng.uniform(0.45, 0.58))
    gap_y = size * float(rng.uniform(0.38, 0.62))
    half_gap = max(0.05, gap / 2.0)
    wall_half = max(0.12, patch * 0.35)
    wall_h = float(np.clip(2.2 * amp, 0.5, 1.6))

    tx = np.clip((wall_half - np.abs(xx - gate_x)) / wall_half, 0.0, 1.0)
    ridge = tx * tx * (3.0 - 2.0 * tx)
    data["height"] += wall_h * ridge

    wall = (np.abs(xx - gate_x) <= wall_half) & (np.abs(yy - gap_y) > half_gap)
    data["blocked"] = wall
    data["step"][wall] = wall_h
    data["soil"][wall] = _RUBBLE
    data["friction"][wall] = SOIL_FRICTION[_RUBBLE]
    data["roughness"] = np.clip(
        np.full_like(data["height"], SOIL_ROUGHNESS[_FIRM])
        + 0.10 * np.abs(base)
        + 0.4 * ridge,
        0.0, 1.0,
    )
    return data


def _build_mixed(data, n, xx, yy, size, amp, patch, gap, rng) -> dict:
    """Held-out blend of hills, rubble, soil and steps in seeded regions."""

    children = [
        np.random.default_rng(int(rng.integers(0, 2**63 - 1))) for _ in range(4)
    ]
    parts = [
        _build_hills(_blank(n), n, xx, yy, size, amp, patch, gap, children[0]),
        _build_rubble(_blank(n), n, xx, yy, size, amp, patch, gap, children[1]),
        _build_soil(_blank(n), n, xx, yy, size, amp, patch, gap, children[2]),
        _build_steps(_blank(n), n, xx, yy, size, amp, patch, gap, children[3]),
    ]

    zones = _fbm(n, _cells(size, patch, 9.0), 2, rng)
    centres = (-0.6, -0.2, 0.2, 0.6)
    widths = (0.7, 0.5, 0.5, 0.7)
    weights = [
        np.clip(1.0 - np.abs(zones - c) / w, 0.0, 1.0)
        for c, w in zip(centres, widths)
    ]
    total = sum(weights) + 1e-9
    for key in ("height", "friction", "roughness", "step"):
        blended = np.zeros_like(data[key])
        for weight, part in zip(weights, parts):
            blended += (weight / total) * part[key]
        data[key] = blended

    dominant = np.argmax(np.stack(weights, axis=0), axis=0)
    for index, part in enumerate(parts):
        mask = dominant == index
        data["soil"][mask] = part["soil"][mask]

    # Only rubble rocks and step ledges are hard obstacles in the blend.
    data["blocked"] = np.zeros((n + 1, n + 1), dtype=bool)
    for index in (1, 3):
        data["blocked"] |= parts[index]["blocked"] & (dominant == index)
    _clear_spawns(data, xx, yy, size)
    return data


_BUILDERS = {
    "flat": _build_flat,
    "hills": _build_hills,
    "rubble": _build_rubble,
    "soil": _build_soil,
    "steps": _build_steps,
    "mixed": _build_mixed,
    "gate": _build_gate,
}


# ---------------------------------------------------------------- hazard prior
# A hazard value here is a bounded SEVERITY PRIOR computed from aggregated REAL
# PEND-GDIS disaster events (see adaptive_robot.hazard). It is NOT a geographic
# map of this 24 m arena: no disaster latitude/longitude is projected onto the
# world and no event location places a particular obstacle. The disaster-type
# weights in hazard.DISASTER_WEIGHTS are a modelling choice, not a PEND-GDIS
# ground-truth severity measurement. The amplitude/patch/roughness scaling below
# is also a modelling choice: it sets how rough an episode's procedural terrain
# should be, not a measured property of any real disaster site or robot run.

HAZARD_AMP_BASE_SCALE = 0.4
HAZARD_AMP_SEVERITY_SPAN = 1.6
HAZARD_PATCH_BASE_SCALE = 1.25
HAZARD_PATCH_SEVERITY_SPAN = 0.50
HAZARD_ROUGH_BASE_SCALE = 0.6
HAZARD_ROUGH_SEVERITY_SPAN = 0.8
_MIN_HAZARD_PATCH = 0.05
# Height layers are already clipped to this envelope in make_terrain.
_MAX_HAZARD_AMPLITUDE = MAX_HEIGHT

# Internal recipe annotation carried by configs returned from
# terrain_config_for_hazard. It is NOT a SimConfig dataclass field, is never
# exposed through obs/info, and only lets make_terrain reproduce the exact same
# field when it is called directly with a hazard-scaled config.
_ROUGHNESS_SCALE_ATTR = "_hazard_roughness_scale"


def clamp_hazard(hazard: float) -> float:
    """Return a finite severity prior clipped to [0, 1].

    Non-finite or non-numeric input raises ValueError instead of silently
    substituting a severity, which would fabricate a prior with no real-event
    provenance. Finite values outside [0, 1] are clipped to the valid range.
    """

    try:
        value = float(hazard)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("hazard must be a finite float in [0, 1]") from exc
    if not math.isfinite(value):
        raise ValueError("hazard must be a finite float in [0, 1]")
    return float(min(1.0, max(0.0, value)))


def _roughness_scale_for_hazard(hazard: float) -> float:
    """Explicit severity-to-roughness scale: 0.6 at h=0, 1.4 at h=1.

    This is a modelling choice like the amplitude/patch mapping, not a measured
    property of a real disaster site or robot terrain.
    """

    return HAZARD_ROUGH_BASE_SCALE + HAZARD_ROUGH_SEVERITY_SPAN * clamp_hazard(hazard)


def terrain_config_for_hazard(config: SimConfig, hazard: float) -> SimConfig:
    """Return a terrain config whose roughness scales with a hazard prior.

    ``hazard`` is the bounded severity of a real PEND-GDIS event's 0.5-degree
    cell, NOT a coordinate, map or measurement of this 24 m arena. The mapping
    (constants above are explicit modelling choices) is::

        h          = clamp_hazard(hazard)                          # [0, 1]
        amplitude  = clip(config.terrain_amplitude * (0.4 + 1.6*h), 0, 2.0 m)
        patch_size = max(0.05, config.terrain_patch_size * (1.25 - 0.50*h))
        roughness_scale = 0.6 + 0.8*h                              # applied by make_terrain

    Amplitude rises monotonically with severity (bounded by the simulator's
    height envelope); patch size falls monotonically, placing more fine-grained
    roughness patches in the same arena. The explicit roughness scale is a
    modelling choice too: it multiplies the generated roughness layer so every
    non-flat family, including `gate`, responds monotonically to severity. It is
    NOT a measured property of a real disaster site or robot terrain. All
    dataclass fields, including the seeds, are copied unchanged, so severity
    changes the terrain recipe but never the RNG streams. The roughness scale is
    carried only as a private recipe annotation (not a SimConfig field and never
    in obs/info) so calling `make_terrain` directly with this config reproduces
    exactly the same field as `make_hazard_terrain`. This does not make the
    hazard a robot measurement and does not make the event weights ground truth.
    """

    h = clamp_hazard(hazard)
    base_amplitude = max(0.0, float(config.terrain_amplitude))
    amplitude = base_amplitude * (
        HAZARD_AMP_BASE_SCALE + HAZARD_AMP_SEVERITY_SPAN * h
    )
    amplitude = min(_MAX_HAZARD_AMPLITUDE, max(0.0, amplitude))

    base_patch = max(_MIN_HAZARD_PATCH, float(config.terrain_patch_size))
    patch = base_patch * (
        HAZARD_PATCH_BASE_SCALE - HAZARD_PATCH_SEVERITY_SPAN * h
    )
    patch = max(_MIN_HAZARD_PATCH, patch)

    scaled = replace(
        config,
        terrain_amplitude=amplitude,
        terrain_patch_size=patch,
    )
    # Private recipe annotation, not a SimConfig dataclass field. It lets a
    # direct make_terrain(family, scaled_config) call reproduce the exact same
    # field as make_hazard_terrain; it never enters obs/info or any public view.
    object.__setattr__(scaled, _ROUGHNESS_SCALE_ATTR, _roughness_scale_for_hazard(h))
    return scaled


def make_hazard_terrain(
    family: str,
    hazard: float,
    config: SimConfig,
) -> TerrainField:
    """Build ``family`` with terrain parameters scaled by a real-event prior.

    Uses the same seeded, private ``TerrainField`` recipe as :func:`make_terrain`;
    amplitude, patch granularity and (for every non-flat family) the explicit
    roughness layer scale ``0.6 + 0.8*h`` change with ``hazard``. That scale is a
    modelling choice, not a measured property of a real disaster site. The
    hazard is a severity prior from aggregated real PEND-GDIS events, not a
    geographic map of the arena, and the severity weights are a modelling choice.
    ``flat`` stays featureless: no roughness or height is fabricated there.
    """

    h = clamp_hazard(hazard)
    return make_terrain(
        family,
        terrain_config_for_hazard(config, h),
        roughness_scale=_roughness_scale_for_hazard(h),
    )


def make_terrain(
    family: str,
    config: SimConfig,
    size: float | None = None,
    roughness_scale: float | None = None,
) -> TerrainField:
    """Build a reproducible hidden terrain field for ``family``.

    ``size`` defaults to ``config.grid_size``.  Unknown families raise
    ``ValueError`` rather than silently falling back to flat ground.

    ``roughness_scale`` is an optional multiplier on the generated roughness
    layer, applied in the final sanitation block and clipped to [0, 1]. ``None``
    (the default) uses the private recipe annotation set by
    :func:`terrain_config_for_hazard`, or 1.0 for an ordinary config, so every
    existing caller is bit-identical. The ``flat`` family is never scaled and
    stays featureless.
    """

    family = str(family).strip().lower()
    if family not in TERRAIN_FAMILIES:
        raise ValueError(
            "unknown terrain family %r; expected one of %s"
            % (family, ", ".join(TERRAIN_FAMILIES))
        )

    world_size = float(config.grid_size if size is None else size)
    if world_size <= 0.0:
        raise ValueError("terrain size must be positive")
    resolution = max(0.02, float(config.resolution))
    amplitude = max(0.0, float(config.terrain_amplitude))
    patch = max(0.05, float(config.terrain_patch_size))
    gap = max(0.10, float(config.narrow_gap))

    if roughness_scale is None:
        effective_scale = float(getattr(config, _ROUGHNESS_SCALE_ATTR, 1.0))
    else:
        effective_scale = float(roughness_scale)
    if not math.isfinite(effective_scale):
        raise ValueError("roughness_scale must be finite")

    n, _, xx, yy = _grid(world_size, resolution)
    data = _BUILDERS[family](
        _blank(n), n, xx, yy, world_size, amplitude, patch, gap,
        _rng(config, family),
    )

    # Final sanitation keeps every layer inside its documented envelope.
    data["height"] = np.clip(data["height"], -MAX_HEIGHT, MAX_HEIGHT)
    data["friction"] = np.clip(data["friction"], 0.0, 1.0)
    if family != "flat":
        data["roughness"] = np.clip(
            data["roughness"] * effective_scale, 0.0, 1.0
        )
    else:
        data["roughness"] = np.clip(data["roughness"], 0.0, 1.0)
    data["step"] = np.clip(np.abs(data["step"]), 0.0, MAX_HEIGHT)
    data["soil"] = np.clip(data["soil"], 0, len(SOIL_NAMES) - 1).astype(np.int8)
    data["blocked"] = np.asarray(data["blocked"], dtype=bool)

    return TerrainField(
        family,
        world_size,
        resolution,
        data["height"],
        data["soil"],
        data["friction"],
        data["roughness"],
        data["step"],
        data["blocked"],
    )


__all__ = [
    "TERRAIN_FAMILIES",
    "make_terrain",
    "clamp_hazard",
    "terrain_config_for_hazard",
    "make_hazard_terrain",
]
