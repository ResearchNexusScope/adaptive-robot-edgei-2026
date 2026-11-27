"""D-053: real-event hazard prior -> terrain scaling -> gym info contract.

Runs are short but use the real terrain/sensor/robot pipeline. The hazard is a
bounded severity prior from aggregated real PEND-GDIS events; the offline TF
sensor windows are SYNTHETIC. Nothing in this file is experimental data.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from adaptive_robot.config import SimConfig
from adaptive_robot.sim.gym import TerrainGym
from adaptive_robot.sim.terrain import MAX_HEIGHT
from adaptive_robot.sim.terrains import (
    TERRAIN_FAMILIES,
    clamp_hazard,
    make_hazard_terrain,
    make_terrain,
    terrain_config_for_hazard,
)

# Duplicated from tests/test_gym.py on purpose: that file is mother-owned, so
# this test owns its own copy of the legacy (non-hazard) whitelist.
_BASE_INFO_KEYS = {
    "energy_j", "step_energy_j", "slope", "roll", "pitch", "tilt",
    "collisions", "tipped", "terrain_sample_failed", "steps",
    "goal_distance", "reached_goal", "command", "condition", "adapter_bias",
    "pose_x", "pose_y", "path_target_x", "path_target_y",
}

_FORBIDDEN_TOKENS = (
    "seed", "height", "soil", "gap", "array", "amplitude", "patch",
    "resolution", "grid", "param", "family", "generation",
)


def _config(**overrides: object) -> SimConfig:
    values = dict(
        grid_size=12.0,
        resolution=0.20,
        lidar_rays=8,
        max_steps=8,
        slam_update_every=2,
        terrain_amplitude=0.8,
        terrain_patch_size=1.0,
        terrain_seed=3,
        rollover_tilt=1.5,
    )
    values.update(overrides)
    return SimConfig(**values)


def _sample_points(cfg: SimConfig):
    axis = np.linspace(1.0, cfg.grid_size - 1.0, 7)
    return [(float(x), float(y)) for x in axis for y in axis]


def test_clamp_hazard_bounds_and_rejects_non_finite():
    assert clamp_hazard(-3.0) == 0.0
    assert clamp_hazard(0.25) == 0.25
    assert clamp_hazard(1.0) == 1.0
    assert clamp_hazard(7.0) == 1.0
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            clamp_hazard(bad)


def test_terrain_config_for_hazard_is_monotonic_and_bounded():
    cfg = _config()
    levels = (0.0, 0.25, 0.5, 0.75, 1.0)
    scaled = [terrain_config_for_hazard(cfg, h) for h in levels]
    amps = [item.terrain_amplitude for item in scaled]
    patches = [item.terrain_patch_size for item in scaled]

    assert all(0.0 <= value <= MAX_HEIGHT for value in amps)
    assert all(a < b for a, b in zip(amps, amps[1:]))
    assert all(0.05 <= value <= cfg.terrain_patch_size * 1.25 for value in patches)
    assert all(a > b for a, b in zip(patches, patches[1:]))

    # Exact endpoints follow the documented formula.
    assert amps[0] == pytest.approx(cfg.terrain_amplitude * 0.4)
    assert amps[-1] == pytest.approx(cfg.terrain_amplitude * 2.0)
    assert patches[0] == pytest.approx(cfg.terrain_patch_size * 1.25)
    assert patches[-1] == pytest.approx(cfg.terrain_patch_size * 0.75)

    # Out-of-range inputs clip to the same endpoints.
    assert terrain_config_for_hazard(cfg, -5.0).terrain_amplitude == amps[0]
    assert terrain_config_for_hazard(cfg, 5.0).terrain_amplitude == amps[-1]

    # Seeds and every unrelated config field survive the scaling.
    for item in scaled:
        assert item.seed == cfg.seed
        assert item.terrain_seed == cfg.terrain_seed
        assert item.grid_size == cfg.grid_size
        assert item.resolution == cfg.resolution
        assert item.terrain_family == cfg.terrain_family
        assert item.slip_gain == cfg.slip_gain


def test_make_hazard_terrain_uses_the_same_scaled_config():
    cfg = _config()
    hazard = 0.85
    built = make_hazard_terrain("hills", hazard, cfg)
    expected = make_terrain("hills", terrain_config_for_hazard(cfg, hazard))
    for x, y in _sample_points(cfg):
        assert built.sample(x, y) == expected.sample(x, y)
    assert built.describe() == "hills"


@pytest.mark.parametrize("family", [f for f in TERRAIN_FAMILIES if f != "flat"])
def test_hazard_zero_and_one_change_samples_and_roughness(family):
    cfg = _config()
    points = _sample_points(cfg)
    low = make_hazard_terrain(family, 0.0, cfg)
    high = make_hazard_terrain(family, 1.0, cfg)
    low_height = np.array([low.height(x, y) for x, y in points])
    high_height = np.array([high.height(x, y) for x, y in points])
    low_rough = np.array([low.roughness(x, y) for x, y in points])
    high_rough = np.array([high.roughness(x, y) for x, y in points])

    # Both layers are real point samples from the seeded field, not labels.
    assert not np.allclose(low_height, high_height)
    assert not np.allclose(low_rough, high_rough)


def test_hazard_gym_zero_and_one_build_different_private_fields():
    cfg = _config()
    points = _sample_points(cfg)
    fields = []
    for hazard in (0.0, 1.0):
        gym = TerrainGym(cfg, "rubble", hazard=hazard)
        gym.reset(seed=7, family="rubble")
        fields.append(gym._terrain)
    low, high = fields
    assert any(
        low.height(x, y) != high.height(x, y)
        or low.roughness(x, y) != high.roughness(x, y)
        for x, y in points
    )


def test_flat_family_stays_featureless_at_every_hazard_level():
    cfg = _config()
    for hazard in (0.0, 0.5, 1.0):
        field = make_hazard_terrain("flat", hazard, cfg)
        for x, y in _sample_points(cfg):
            assert field.height(x, y) == 0.0
            assert field.roughness(x, y) == pytest.approx(0.08)


def test_hazard_prior_in_info_only_for_hazard_runs():
    cfg = _config()

    plain = TerrainGym(cfg, "hills")
    plain.reset(seed=7, family="hills")
    assert set(plain.step((0.2, 0.0))[4]) == _BASE_INFO_KEYS

    hazard_gym = TerrainGym(cfg, "hills", hazard=0.65)
    hazard_gym.reset(seed=7, family="hills")
    info = hazard_gym.step((0.2, 0.0))[4]
    assert set(info) == _BASE_INFO_KEYS | {"hazard_prior"}
    value = info["hazard_prior"]
    assert isinstance(value, float) and not isinstance(value, bool)
    assert math.isfinite(value)
    assert value == 0.65

    # reset(hazard=...) overrides construction, and the prior persists.
    override = TerrainGym(cfg, "hills")
    override.reset(seed=7, family="hills", hazard=0.2)
    assert override.step((0.2, 0.0))[4]["hazard_prior"] == 0.2
    override.reset(seed=7, family="hills")
    assert override.step((0.2, 0.0))[4]["hazard_prior"] == 0.2

    clipped = TerrainGym(cfg, "hills", hazard=3.0)
    clipped.reset(seed=7)
    assert clipped.step((0.2, 0.0))[4]["hazard_prior"] == 1.0

    with pytest.raises(ValueError):
        TerrainGym(cfg, "hills", hazard=float("nan"))


def test_hazard_gym_does_not_leak_terrain_seed_or_arrays():
    cfg = _config()
    gym = TerrainGym(cfg, "rubble", hazard=0.9)
    gym.reset(seed=31, family="rubble")

    for _ in range(2):
        obs, _reward, terminated, truncated, info = gym.step((0.2, 0.0))
        lowered = {str(key).lower() for key in info}
        for token in _FORBIDDEN_TOKENS:
            assert not any(token in key for key in lowered), (
                "info leaks %r" % token
            )
        for key, value in info.items():
            if key == "condition":
                assert isinstance(value, dict)
                for number in value.values():
                    assert isinstance(number, (int, float)) and not isinstance(number, bool)
                    assert math.isfinite(number)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                assert math.isfinite(value)
            elif isinstance(value, bool):
                pass  # tipped / reached_goal / terrain_sample_failed flags
            elif isinstance(value, str):
                assert key == "command"
            else:
                pytest.fail("unexpected info value type for %s" % key)
        assert isinstance(obs, np.ndarray)
        assert obs.ndim == 1 and obs.size == gym.observation_size
        assert np.isfinite(obs).all()
        assert not hasattr(gym, "terrain")
        assert not hasattr(gym, "world")
        if terminated or truncated:
            break


@pytest.mark.parametrize("family", list(TERRAIN_FAMILIES))
def test_hazard_episodes_run_without_nan_for_all_families(family):
    cfg = _config(max_steps=8)
    gym = TerrainGym(cfg, family, hazard=0.7)
    obs = gym.reset(seed=7, family=family)
    assert obs.shape == (gym.observation_size,)
    assert np.isfinite(obs).all()

    for _ in range(3):
        obs, reward, terminated, truncated, info = gym.step((0.25, 0.0))
        assert obs.shape == (gym.observation_size,)
        assert np.isfinite(obs).all()
        assert math.isfinite(reward)
        for value in info.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                assert math.isfinite(value)
        if terminated or truncated:
            break
        assert info["hazard_prior"] == 0.7


def test_default_non_hazard_gym_behaviour_is_unchanged():
    # The gym overrides the config seed at reset, so use the same seed here for
    # a bit-identical reference field.
    cfg = _config(seed=41)
    gym = TerrainGym(cfg, "hills")
    reference = make_terrain("hills", cfg)
    points = _sample_points(cfg)

    gym.reset(seed=41, family="hills")
    for x, y in points:
        assert gym._terrain.sample(x, y) == reference.sample(x, y)

    # A zero hazard is NOT the same as no hazard: the prior still scales the
    # recipe even at its lowest severity.
    zero = make_hazard_terrain("hills", 0.0, cfg)
    assert any(zero.height(x, y) != reference.height(x, y) for x, y in points)

    twin = TerrainGym(cfg, "hills")
    gym.reset(seed=41, family="hills")
    twin.reset(seed=41, family="hills")
    for _ in range(3):
        a = gym.step((0.2, 0.0))
        b = twin.step((0.2, 0.0))
        assert np.array_equal(a[0], b[0])
        assert a[1] == b[1]
        assert a[2:4] == b[2:4]
        assert a[4] == b[4]
