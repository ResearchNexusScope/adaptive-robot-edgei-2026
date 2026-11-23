"""D-030 / D-044 baseline suite contract tests.

Every check runs the real TerrainGym for a few steps with small configurations.
No synthetic performance numbers are produced here; these tests only verify
interfaces, determinism, bounded actions, genuine reactions to terrain, the
frozen-LTC ablation and the unknown-terrain contract (plus the oracle
exception). D-044 adds comparator-sanity episodes proving each fair baseline
follows the public occupancy-grid A* waypoint and is not pinned at the gate.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from adaptive_robot.baselines import (
    ALLOWED_INFO_KEYS,
    BASELINES,
    FAIR_BASELINES,
    FORBIDDEN_INFO_TOKENS,
    PATH_TARGET_INFO_KEYS,
    OracleBaseline,
    StaticLTCBaseline,
    make_baselines,
    public_info,
)
from adaptive_robot.config import ModelConfig, SimConfig
from adaptive_robot.core.model import NumpyLTCNet
from adaptive_robot.sim.controller import DriveController
from adaptive_robot.sim.gym import TerrainGym
from adaptive_robot.sim.terrains import TERRAIN_FAMILIES
from adaptive_robot.sim.world import Pose

SEED = 123

# D-044 comparator-sanity episode. A real hills run of 240 control steps from a
# fixed seed must close >2 m of goal distance. The collision bound is calibrated
# against two signatures: the pre-remediation pinned comparators collided on
# about 1600/1800 steps = 0.89 of all steps, while the coupled verifier measured
# 85/240 = 0.354 for DWA and 136/240 = 0.567 for TERP after the path-following
# fix. 0.65 sits between them: it rejects the old pinned signature but tolerates
# the noisiest current baseline. All forward-progress assertions passed in that
# same run, so the >2 m threshold is the primary anti-pinning signal and stays
# unchanged.
SANITY_SEED = 404
SANITY_FAMILY = "hills"
SANITY_STEPS = 240
PROGRESS_MIN_M = 2.0
COLLISION_FRACTION_MAX = 0.65


def _config(**overrides: object) -> SimConfig:
    values = dict(
        grid_size=12.0,
        resolution=0.20,
        lidar_rays=8,
        max_steps=6,
        slam_update_every=2,
        terrain_amplitude=0.8,
        terrain_patch_size=1.0,
        terrain_seed=3,
        rollover_tilt=1.5,
    )
    values.update(overrides)
    return SimConfig(**values)


def _sanity_config() -> SimConfig:
    """Longer hills episode used only by the D-044 progress sanity check."""

    return _config(
        grid_size=16.0,
        resolution=0.20,
        lidar_rays=12,
        max_steps=SANITY_STEPS,
        slam_update_every=2,
        terrain_amplitude=0.8,
        terrain_patch_size=1.0,
        terrain_seed=3,
        rollover_tilt=1.5,
    )


def _make(cls: type, gym: TerrainGym | None = None):
    """Construct a baseline, binding the privileged oracle when needed."""

    if cls is OracleBaseline:
        return cls(gym=gym)
    return cls()


def _assert_action(action) -> None:
    assert isinstance(action, tuple) and len(action) == 2
    speed, steering = action
    assert math.isfinite(speed) and math.isfinite(steering)
    assert -0.55 - 1e-12 <= speed <= 0.55 + 1e-12
    assert -1.0 <= steering <= 1.0


def test_registry_is_complete_and_metadata_is_honest():
    names = [cls.name for cls in BASELINES]
    assert len(names) == len(set(names)) == 6
    for cls in BASELINES:
        assert isinstance(cls.name, str) and cls.name
        assert isinstance(cls.algorithm, str) and len(cls.algorithm) > 10
        assert isinstance(cls.citation, str) and len(cls.citation) > 10
        assert cls.online_adaptation is False
    assert OracleBaseline in BASELINES
    assert OracleBaseline not in FAIR_BASELINES
    assert len(FAIR_BASELINES) == 5


@pytest.mark.parametrize("cls", BASELINES)
@pytest.mark.parametrize("family", list(TERRAIN_FAMILIES))
def test_every_baseline_runs_a_real_episode_on_every_family(cls, family):
    gym = TerrainGym(_config(max_steps=6), family)
    observation = gym.reset(seed=SEED, family=family)
    baseline = _make(cls, gym)
    baseline.reset(seed=SEED, family=family)

    info: dict = {}
    steps = 0
    for _ in range(3):
        action = baseline.act(observation, info)
        _assert_action(action)
        observation, _reward, terminated, truncated, info = gym.step(action)
        assert observation.shape == (19,)
        assert np.isfinite(observation).all()
        steps += 1
        if terminated or truncated:
            break
    assert steps >= 1


@pytest.mark.parametrize("cls", BASELINES)
def test_fixed_seed_is_deterministic(cls):
    runs = []
    for _ in range(2):
        gym = TerrainGym(_config(max_steps=6), "hills")
        observation = gym.reset(seed=77, family="hills")
        baseline = _make(cls, gym)
        baseline.reset(seed=77, family="hills")
        actions = []
        info: dict = {}
        for _ in range(3):
            action = baseline.act(observation, info)
            actions.append(action)
            observation, _reward, _t, _tr, info = gym.step(action)
        runs.append(actions)
    assert runs[0] == runs[1]


@pytest.mark.parametrize("cls", FAIR_BASELINES)
def test_fair_baselines_slow_down_on_high_risk_conditions(cls):
    """High-risk observations must command a LOWER speed, not just differ.

    The condition vector ([8:14]) and the nearest-return feature [4] are
    changed; note that [4] lies INSIDE the legacy slice [0:8], so the LTC input
    changes too. The slowdown is therefore attributable to the real LiDAR and
    terrain risk reflex of each controller, not to an unchanged network output.
    """

    gym = TerrainGym(_config(max_steps=6), "flat")
    reference = gym.reset(seed=11, family="flat")
    baseline = _make(cls)

    low_risk = reference.copy()
    high_risk = reference.copy()
    # [8] condition roughness, [9] condition slip, [12] condition slope.
    high_risk[8] = 0.90
    high_risk[9] = 0.85
    high_risk[12] = 0.80
    # [4] is min_lidar / 2.5: 4.0 m clear vs 0.12 m measured obstruction.
    low_risk[4] = 1.60
    high_risk[4] = 0.048

    low_info = {"slope": 0.0}
    high_info = {"slope": 1.20}
    # Reset between calls so internal velocity state (DWA) is identical.
    baseline.reset(seed=11, family="flat")
    action_low = baseline.act(low_risk, low_info)
    baseline.reset(seed=11, family="flat")
    action_high = baseline.act(high_risk, high_info)

    _assert_action(action_low)
    _assert_action(action_high)
    assert action_high[0] < action_low[0] - 1e-6, (
        "%s sped up on high-risk conditions: %s vs %s"
        % (cls.name, action_high, action_low)
    )
    assert max(abs(a - b) for a, b in zip(action_low, action_high)) > 1e-9


def test_oracle_reacts_to_true_terrain_at_the_same_pose():
    """Privilege is real: identical pose, different hidden fields."""

    observation = None
    actions = []
    for family in ("flat", "hills"):
        gym = TerrainGym(_config(max_steps=6), family)
        obs = gym.reset(seed=19, family=family)
        gym.bot.pose = Pose(3.0, 3.0, 0.0)
        observation = obs
        oracle = OracleBaseline(gym=gym)
        oracle.reset(seed=19, family=family)
        actions.append(oracle.act(observation, {"slope": 0.0}))
    assert max(abs(a - b) for a, b in zip(actions[0], actions[1])) > 1e-9


def test_static_ltc_runs_the_identical_drive_controller_path(monkeypatch):
    """The ablation must differ ONLY by condition=None and adapter=None."""

    gym = TerrainGym(_config(max_steps=6), "hills")
    observation = gym.reset(seed=31, family="hills")
    baseline = StaticLTCBaseline()
    baseline.reset(seed=31, family="hills")
    assert isinstance(baseline.controller, DriveController)

    captured: dict = {}
    real_compute = baseline.controller.compute

    def spy(**kwargs):
        captured.update(kwargs)
        return real_compute(**kwargs)

    monkeypatch.setattr(baseline.controller, "compute", spy)
    action = baseline.act(observation, {})

    _assert_action(action)
    assert captured["condition"] is None
    assert captured["adapter"] is None
    assert captured["adaptive"] is True
    assert math.isfinite(captured["y_pred"])
    assert captured["heading_error"] == pytest.approx(observation[1] * 1.5)
    assert captured["path_error"] == pytest.approx(observation[0] * 1.5)
    assert captured["roughness"] == pytest.approx(observation[2])
    assert captured["slip"] == pytest.approx(observation[3])
    assert captured["front_min"] == pytest.approx(observation[4] * 2.5)
    assert captured["left_min"] == captured["front_min"]
    assert captured["right_min"] == captured["front_min"]


def test_static_ltc_uses_non_default_injected_gym_config():
    """D-031 config constants reach the shared controller, unlike defaults."""

    cfg = _config(
        safety_distance=1.00,
        rpm_gain=40.0,
        wheel_base=0.50,
        wheel_radius=0.09,
        balance_gain=(1.0, 0.5, 0.1, 0.2),
    )
    gym = TerrainGym(cfg, "flat")
    observation = gym.reset(seed=17, family="flat")
    model = NumpyLTCNet(ModelConfig(), seed=5)

    injected = StaticLTCBaseline(model=model, config=cfg)
    injected.reset(seed=17, family="flat")
    default = StaticLTCBaseline(model=model)
    default.reset(seed=17, family="flat")

    assert isinstance(injected.controller, DriveController)
    assert injected.controller.config is injected._cfg
    assert injected._cfg.safety_distance == 1.00
    assert injected._cfg.rpm_gain == 40.0
    assert injected._cfg.wheel_base == 0.50
    assert injected._cfg.wheel_radius == 0.09
    assert injected._cfg.balance_gain == (1.0, 0.5, 0.1, 0.2)
    assert default._cfg.safety_distance == 0.50  # unchanged default behaviour

    # Same injected model and observation; only the controller constants differ.
    near = observation.copy()
    near[4] = 0.16  # min_lidar = 0.4 m, inside both safety distances
    injected_action = injected.act(near, {})
    default_action = default.act(near, {})
    _assert_action(injected_action)
    _assert_action(default_action)
    assert abs(injected_action[0] - default_action[0]) > 1e-6


def test_static_ltc_has_no_adapter_and_never_changes_weights():
    baseline = StaticLTCBaseline()
    assert not hasattr(baseline, "adapter")
    assert not hasattr(baseline, "_adapter")

    gym = TerrainGym(_config(max_steps=6), "hills")
    observation = gym.reset(seed=29, family="hills")
    baseline.reset(seed=29, family="hills")
    before = baseline.parameter_snapshot()
    assert before, "the static baseline must run the real NumpyLTCNet"

    info: dict = {}
    for _ in range(4):
        action = baseline.act(observation, info)
        _assert_action(action)
        observation, _r, _t, _tr, info = gym.step(action)

    after = baseline.parameter_snapshot()
    assert set(before) == set(after)
    for name in before:
        assert np.array_equal(before[name], after[name]), "LTC weights changed"


def test_static_ltc_uses_an_injected_model_without_touching_it():
    model = NumpyLTCNet(ModelConfig(), seed=5)
    snapshot = {k: v.copy() for k, v in model._weights().items()}
    baseline = StaticLTCBaseline(model=model)
    baseline.reset(seed=1, family="rubble")
    baseline.reset(seed=2, family="flat")
    assert baseline.model is model
    for name, value in model._weights().items():
        assert np.array_equal(snapshot[name], value)


def test_oracle_is_labelled_privileged_and_not_a_fair_baseline():
    assert OracleBaseline.privileged is True
    assert "PRIVILEGED" in OracleBaseline.advantage
    assert "PRIVILEGED" in OracleBaseline(gym=None).describe()["advantage"]

    gym = TerrainGym(_config(max_steps=6), "flat")
    observation = gym.reset(seed=3, family="flat")
    oracle = OracleBaseline(gym=gym)
    oracle.reset(seed=3, family="flat")
    description = oracle.describe()
    assert description["privileged"] is True
    assert "field" in description["advantage"].lower()

    unbound = OracleBaseline(gym=None)
    unbound.reset(seed=3, family="flat")
    with pytest.raises(RuntimeError, match="OracleBaseline"):
        unbound.act(observation, {})


def test_no_baseline_observation_or_info_leaks_global_terrain_data():
    gym = TerrainGym(_config(max_steps=6), "gate")
    observation = gym.reset(seed=33, family="gate")
    instances = make_baselines(gym)
    assert set(instances) == {cls.name for cls in BASELINES}

    for name, baseline in instances.items():
        baseline.reset(seed=33, family="gate")
        action = baseline.act(observation, {})
        _assert_action(action)
        next_obs, _r, _t, _tr, info = gym.step(action)

        assert isinstance(next_obs, np.ndarray)
        assert next_obs.ndim == 1 and next_obs.size == 19
        assert set(info) == ALLOWED_INFO_KEYS
        for key in info:
            lowered = key.lower()
            for token in FORBIDDEN_INFO_TOKENS:
                assert token not in lowered, "%s leaked %s through %s" % (name, token, key)

        assert set(baseline.last_info) <= ALLOWED_INFO_KEYS
        for key in baseline.last_info:
            for token in FORBIDDEN_INFO_TOKENS:
                assert token not in key.lower()
        assert isinstance(baseline.last_info.get("condition", {}), dict)

        if name != OracleBaseline.name:
            assert getattr(baseline, "_gym", None) is None
            assert getattr(baseline, "_terrain", None) is None
            assert getattr(baseline, "field", None) is None


def test_public_info_drops_extra_leaked_fields_even_if_passed_in():
    dirty = {
        "seed": 7,
        "terrain_seed": 3,
        "terrain": object(),
        "gap_position": (1.0, 2.0),
        "path": [(0.0, 0.0), (1.0, 1.0)],
        "condition": {"roughness": 0.25, "slope_est": 0.4},
        "slope": 0.3,
        "tipped": False,
    }
    clean = public_info(dirty)
    assert set(clean) == {"condition", "slope", "tipped"}
    assert clean["condition"] == {"roughness": 0.25, "slope_est": 0.4}
    for key in clean:
        for token in FORBIDDEN_INFO_TOKENS:
            assert token not in key.lower()


def test_public_info_allows_path_scalars_but_rejects_hidden_terrain():
    """D-044: the four A* scalars are public; arrays and seeds are not."""

    assert set(PATH_TARGET_INFO_KEYS) <= ALLOWED_INFO_KEYS
    for hidden in ("seed", "height", "soil", "gap", "array", "grid", "param"):
        assert any(hidden in token for token in FORBIDDEN_INFO_TOKENS)

    dirty = {
        "seed": 7,
        "terrain_seed": 3,
        "height": np.zeros((4, 4)),
        "soil": np.zeros((4, 4)),
        "terrain_array": np.zeros((4, 4)),
        "grid": np.zeros((4, 4)),
        "gap_position": (1.0, 2.0),
        "param": {"amplitude": 0.5},
        "path": [(0.0, 0.0), (1.0, 1.0)],  # full waypoint list stays private
        "condition": {"roughness": 0.25},
        "slope": 0.3,
        "tipped": False,
        "pose_x": 1.0,
        "pose_y": 2.0,
        "path_target_x": 3.0,
        "path_target_y": 4.0,
    }
    clean = public_info(dirty)
    assert set(clean) == {
        "condition", "slope", "tipped",
        "pose_x", "pose_y", "path_target_x", "path_target_y",
    }
    for key in PATH_TARGET_INFO_KEYS:
        assert isinstance(clean[key], float) and math.isfinite(clean[key])
    for hidden in ("seed", "terrain_seed", "height", "soil", "terrain_array",
                   "grid", "gap_position", "param", "path"):
        assert hidden not in clean


@pytest.mark.parametrize("cls", FAIR_BASELINES)
def test_fair_baselines_sanitise_public_path_target_info(cls):
    """SANITISATION ONLY: the four public scalars are accepted, hidden terrain dropped.

    This test deliberately makes NO claim that steering depends on these scalars.
    Steering follows the A* waypoint heading error already present in observation[1];
    the scalars carry pose telemetry and lookahead distance only.
    """

    gym = TerrainGym(_config(max_steps=6), "hills")
    observation = gym.reset(seed=101, family="hills")
    baseline = _make(cls)
    baseline.reset(seed=101, family="hills")
    waypoint_info = {
        "pose_x": 1.0,
        "pose_y": 1.0,
        "path_target_x": 1.8,
        "path_target_y": 1.6,
        "slope": 0.05,
        "seed": 999,                  # hidden generation state: must be dropped
        "height": np.zeros((4, 4)),   # hidden terrain array: must be dropped
    }
    action = baseline.act(observation, waypoint_info)
    _assert_action(action)
    assert set(PATH_TARGET_INFO_KEYS) <= set(baseline.last_info)
    for key in PATH_TARGET_INFO_KEYS:
        assert math.isfinite(baseline.last_info[key])
    assert "seed" not in baseline.last_info
    assert "height" not in baseline.last_info


@pytest.mark.parametrize("cls", FAIR_BASELINES)
def test_fair_baseline_makes_forward_progress_without_pinning(cls):
    """D-044 comparator sanity: a real hills episode must not be pinned.

    A 240-step episode from a fixed seed closes at least 2 m of goal distance
    and stays under the calibrated collision fraction (see
    COLLISION_FRACTION_MAX: 0.65, versus the old pinned signature of about
    1600/1800 = 0.89 and measured post-fix values up to 136/240 = 0.567).
    These documented bounds reject a straight-at-goal controller wedged on the
    0.6 m gate while tolerating sensor noise and terrain drag.
    """

    gym = TerrainGym(_sanity_config(), SANITY_FAMILY)
    observation = gym.reset(seed=SANITY_SEED, family=SANITY_FAMILY)
    baseline = _make(cls, gym)
    baseline.reset(seed=SANITY_SEED, family=SANITY_FAMILY)

    start, goal = gym.start, gym.goal
    start_distance = math.hypot(goal[0] - start[0], goal[1] - start[1])
    info: dict = {}
    steps = 0
    seen_path_keys = False
    for _ in range(SANITY_STEPS):
        action = baseline.act(observation, info)
        _assert_action(action)
        observation, _reward, terminated, truncated, info = gym.step(action)
        steps += 1
        if all(key in info for key in PATH_TARGET_INFO_KEYS):
            seen_path_keys = True
        if terminated or truncated:
            break

    final_distance = float(info["goal_distance"])
    progress = start_distance - final_distance
    collisions = int(info["collisions"])

    assert seen_path_keys, "the gym must expose the four public A* scalars"
    assert set(baseline.last_info) <= ALLOWED_INFO_KEYS
    assert progress > PROGRESS_MIN_M, (
        "%s made only %.2f m of goal progress in %d steps"
        % (cls.name, progress, steps)
    )
    assert collisions < COLLISION_FRACTION_MAX * steps, (
        "%s accumulated %d collisions in %d steps (pinned comparator)"
        % (cls.name, collisions, steps)
    )
