"""D-031 paired benchmark contract tests.

Every test drives the real TerrainGym with tiny episodes. No pytest run of the
mother's suite is needed here; these tests are written for the central verifier.
They check determinism, report provenance, fair/privileged separation, withheld
p-values, config injection and that reported measurements match direct runs.
D-043 adds one info-key whitelist check for the four public A* path scalars.
"""

from __future__ import annotations

import json
import math

import pytest

from adaptive_robot.baselines import FAIR_BASELINES, StaticLTCBaseline
from adaptive_robot.bench import (
    ORACLE_NAME,
    PROPOSED_METHOD,
    BenchmarkRunner,
    compute_spl,
    write_json,
    write_markdown,
)
from adaptive_robot.config import SimConfig
from adaptive_robot.sim.gym import TerrainGym

FAMILIES = ("flat", "hills")
SEEDS = (11, 12)
# D-043: benchmark-facing info contract. Baselines (D-044) will consume these
# four finite scalars to steer toward the public occupancy-grid A* waypoint.
_PATH_TARGET_INFO_KEYS = ("pose_x", "pose_y", "path_target_x", "path_target_y")
METHODS = (
    PROPOSED_METHOD,
    "pure_pursuit_geometric",
    "static_ltc_no_adaptation",
    ORACLE_NAME,
)


def _config(**overrides: object) -> SimConfig:
    values = dict(
        grid_size=10.0,
        resolution=0.30,
        lidar_rays=6,
        max_steps=3,
        slam_update_every=2,
        terrain_amplitude=0.6,
        terrain_patch_size=1.0,
        terrain_seed=3,
        rollover_tilt=1.5,
    )
    values.update(overrides)
    return SimConfig(**values)


def _run(methods=METHODS, config=None):
    return BenchmarkRunner(
        config or _config(), families=FAMILIES, seeds=SEEDS, methods=methods
    ).run(len(SEEDS))


def test_paired_protocol_is_deterministic(tmp_path):
    first, second = _run(), _run()

    first_json, second_json = tmp_path / "a.json", tmp_path / "b.json"
    first_md, second_md = tmp_path / "a.md", tmp_path / "b.md"
    write_json(first, first_json)
    write_json(second, second_json)
    write_markdown(first, first_md)
    write_markdown(second, second_md)
    assert first_json.read_text(encoding="utf-8") == second_json.read_text(encoding="utf-8")
    assert first_md.read_text(encoding="utf-8") == second_md.read_text(encoding="utf-8")

    # One row per (family, seed, method); every method sees the identical seed.
    cells = {}
    for row in first.episodes:
        cells.setdefault((row["family"], row["seed"]), set()).add(row["method"])
    assert set(cells) == {(f, s) for f in FAMILIES for s in SEEDS}
    for methods in cells.values():
        assert methods == set(METHODS)
    assert len(first.episodes) == len(FAMILIES) * len(SEEDS) * len(METHODS)


def test_report_files_have_required_keys_and_sections(tmp_path):
    result = _run()
    out_json = write_json(result, tmp_path / "bench.json")
    out_md = write_markdown(result, tmp_path / "bench.md")
    payload = json.loads(out_json.read_text(encoding="utf-8"))

    for key in (
        "schema_version", "status", "not_experimental_data", "config",
        "families", "seeds", "methods", "design", "per_episode",
        "aggregates", "paired_tests", "wins", "limitations",
    ):
        assert key in payload
    assert payload["status"] == "simulated"
    assert payload["not_experimental_data"] is True
    assert payload["families"] == list(FAMILIES)
    assert payload["seeds"] == list(SEEDS)
    assert payload["config"]["max_steps"] == 3
    assert len(payload["per_episode"]) == len(FAMILIES) * len(SEEDS) * len(METHODS)
    assert "paired_tests" in payload and isinstance(payload["paired_tests"], list)

    markdown = out_md.read_text(encoding="utf-8")
    for section in (
        "## Design and provenance", "## Main results", "## Privileged upper bound",
        "## Paired tests", "## Wins", "## Method limitations", "## Novelty evidence",
    ):
        assert section in markdown
    assert "simulated (not experimental data)" in markdown
    assert "DWA limitation" in markdown
    assert "static_ltc" in markdown.lower()
    assert "do NOT support" in markdown


def test_only_fair_baselines_are_fair_and_oracle_is_separate():
    # Use the default method set so the whole FAIR_BASELINES registry is checked.
    result = BenchmarkRunner(_config(), families=FAMILIES, seeds=SEEDS).run(len(SEEDS))
    payload = result.as_dict()

    fair_names = {cls.name for cls in FAIR_BASELINES}
    assert set(payload["aggregates"]["fair"]) == {PROPOSED_METHOD} | fair_names
    assert set(payload["aggregates"]["privileged"]) == {ORACLE_NAME}
    assert ORACLE_NAME not in payload["aggregates"]["fair"]

    paired_baselines = {test["baseline"] for test in payload["paired_tests"]}
    assert paired_baselines == fair_names
    assert ORACLE_NAME not in paired_baselines

    for scope in payload["wins"].values():
        for metric in scope.values():
            assert ORACLE_NAME not in metric["winners"]
            assert ORACLE_NAME not in metric["means"]

    for row in payload["per_episode"]:
        if row["method"] == ORACLE_NAME:
            assert row["privileged"] is True
        else:
            assert row["privileged"] is False


def test_paired_tests_withhold_pvalues_for_tiny_samples(tmp_path):
    result = _run()
    assert result.paired_tests, "expected paired comparisons"
    for test in result.paired_tests:
        assert test["n_pairs"] <= len(FAMILIES) * len(SEEDS)
        if test["scope"] == "overall":
            assert test["n_pairs"] == len(FAMILIES) * len(SEEDS)
        assert test["p_value"] is None
        assert test["sign_test_p"] is None
        assert test["computable"] is False
        assert "withheld" in test["note"]

    payload = json.loads(write_json(result, tmp_path / "bench.json").read_text(encoding="utf-8"))
    for test in payload["paired_tests"]:
        assert test["p_value"] is None

    markdown = write_markdown(result, tmp_path / "bench.md").read_text(encoding="utf-8")
    lines = markdown.splitlines()
    start = lines.index("## Paired tests (proposed minus each fair baseline)")
    end = lines.index("## Wins (fair methods only)")
    table_lines = [line for line in lines[start:end] if line.startswith("| ")]
    # First two lines are the header and separator; the rest are data rows.
    paired_rows = table_lines[2:]
    assert len(paired_rows) == len(result.paired_tests)
    assert all("n/a" in line for line in paired_rows)


def test_gym_config_is_injected_into_static_ltc(monkeypatch):
    captured = []
    original = StaticLTCBaseline.__init__

    def spy(self, *args, **kwargs):
        captured.append(kwargs.get("config"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(StaticLTCBaseline, "__init__", spy)
    config = _config()
    BenchmarkRunner(config, families=FAMILIES, seeds=SEEDS, methods=METHODS).run(len(SEEDS))

    injected = [value for value in captured if value is not None]
    assert injected, "no StaticLTCBaseline was constructed with a config"
    assert all(value is config for value in injected), "injected config must be the gym config"


def test_reported_metrics_match_direct_gym_telemetry():
    family, seed = "hills", 5
    config = _config()
    result = BenchmarkRunner(
        config, families=(family,), seeds=(seed,), methods=(PROPOSED_METHOD,)
    ).run(1)
    row = result.episodes[0]

    gym = TerrainGym(config, family)
    gym.reset(seed=seed, family=family)
    info = {}
    for _ in range(int(config.max_steps)):
        _obs, _reward, terminated, truncated, info = gym.step()
        if terminated or truncated:
            break

    expected_success = bool(info["reached_goal"] and not info["tipped"])
    expected_spl = compute_spl(
        gym.start, gym.goal, gym.bot.distance_travelled, expected_success
    )
    assert row["reached_goal"] == info["reached_goal"]
    assert row["tipped"] == info["tipped"]
    assert row["success"] is expected_success
    assert row["spl"] == pytest.approx(expected_spl, abs=1e-12)
    assert row["steps"] == info["steps"]
    assert row["time_s"] == pytest.approx(info["steps"] * config.dt, abs=1e-12)
    assert row["energy_j"] == pytest.approx(info["energy_j"], abs=1e-12)
    assert row["collisions"] == info["collisions"]
    assert row["adapter_bias"] == pytest.approx(info["adapter_bias"], abs=1e-12)
    assert row["final_condition_roughness"] == pytest.approx(
        info["condition"]["roughness"], abs=1e-12
    )


def test_gym_info_whitelist_exposes_public_path_targets():
    """D-043: the benchmark-visible info whitelist carries four A* scalars."""

    gym = TerrainGym(_config(), "hills")
    gym.reset(seed=11, family="hills")
    _obs, _reward, _terminated, _truncated, info = gym.step((0.2, 0.0))

    for key in _PATH_TARGET_INFO_KEYS:
        assert key in info
        value = info[key]
        assert isinstance(value, float) and not isinstance(value, bool)
        assert math.isfinite(value)
        lowered = key.lower()
        for token in (
            "seed", "height", "soil", "gap", "array", "amplitude", "patch",
            "resolution", "grid", "param", "family", "terrain_seed", "generation",
        ):
            assert token not in lowered, "info leaks %r through %r" % (token, key)
