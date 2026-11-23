"""D-032 ablation and stress-test contract tests.

Every test drives the real TerrainGym with tiny episodes and tiny configs.
Nothing here fabricates telemetry, and no test claims the simulated numbers are
experimental or paper data. The mother runs the central verifier once.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

from adaptive_robot.bench import PROPOSED_METHOD, write_json
from adaptive_robot.bench.ablate import (
    ABLATION_VARIANTS,
    ARCHITECTURE_SETTINGS,
    FULL,
    MLP_PARAMETER_TOLERANCE,
    WO_LTC,
    WO_ONLINE_ADAPTATION,
    WO_SELF_SUPERVISED_ID,
    WO_SHMS,
    AblationRunner,
    AblationStudy,
    NumpyFeedForwardNet,
    choose_feedforward_shape,
    feedforward_parameter_count,
    ltc_parameter_count,
    load_experiment_yaml,
    run_heldout_generalization,
    run_mid_episode_adaptation,
    run_noise_sweep,
    select_architecture,
    write_ablation_json,
    write_ablation_report,
)
from adaptive_robot.config import ModelConfig, SimConfig

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
CONDITION_FIELDS = (
    "roughness", "slip", "tilt_variance", "odom_error",
    "slope_est", "contact_uncertainty",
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


def _architecture() -> ModelConfig:
    """A deliberately non-default architecture for fast, deterministic tests."""

    return ModelConfig(ltc_units=16, dense1=8, dense2=4, lr=0.002)


def _ablation_result(families=("flat", "hills"), seeds=(11, 12)):
    return AblationRunner(
        _config(),
        families=families,
        seeds=seeds,
        architecture=_architecture(),
    ).run(len(seeds))


def _adaptation_result():
    return run_mid_episode_adaptation(
        _config(max_steps=12),
        families=("hills",),
        seeds=(11,),
        change_steps=(6,),
        change_family_sequence=("soil",),
        settle_window=2,
        threshold=0.10,
        architecture=_architecture(),
        with_control=True,
    )


def _heldout_result():
    return run_heldout_generalization(
        _config(),
        families=("flat", "hills"),
        heldout_family="mixed",
        seeds=(11, 12),
        methods=(PROPOSED_METHOD, "static_ltc_no_adaptation"),
    )


def _noise_result():
    grid = (
        {"lidar_noise": 0.0, "odom_noise": 0.0, "imu_noise": 0.0},
        {"lidar_noise": 0.20, "odom_noise": 0.0, "imu_noise": 0.05},
    )
    return run_noise_sweep(
        _config(),
        grid=grid,
        families=("hills",),
        seeds=(11,),
        methods=(PROPOSED_METHOD,),
    )


# ---------------------------------------------------------------------------
# Architecture selection provenance
# ---------------------------------------------------------------------------
def test_architecture_selection_is_real_and_excludes_default_sizes():
    selection = select_architecture(
        seed=7, num_snails=2, iterations=1, epochs=1,
        samples_per_class=(16, 14),
    )
    defaults = ModelConfig()

    assert isinstance(selection.config, ModelConfig)
    assert selection.config != defaults, "selected sizes must differ from default"
    assert selection.evaluations >= 2
    assert math.isfinite(selection.best_score)
    for key in ("ltc_units", "dense1", "dense2"):
        assert key in selection.best_params
        assert all(value != getattr(defaults, key) for value in selection.search_space[key])
    payload = selection.as_dict()
    assert payload["status"] == "simulated"
    assert payload["search_excludes_default_sizes"] is True
    assert payload["baseline_default_config"]["ltc_units"] == defaults.ltc_units


def test_feedforward_control_is_parameter_matched_for_every_searchable_config():
    """No searchable LTC size may produce an under-sized straw-man MLP."""

    space = ModelConfig().as_search_space()
    checked = 0
    for ltc_units in space["ltc_units"]:
        for dense1 in space["dense1"]:
            for dense2 in space["dense2"]:
                cfg = ModelConfig(ltc_units=ltc_units, dense1=dense1, dense2=dense2)
                target = ltc_parameter_count(cfg)
                hidden1, hidden2, count = choose_feedforward_shape(
                    int(cfg.n_features), target
                )
                assert hidden1 >= 8 and hidden2 >= 4
                assert count == feedforward_parameter_count(
                    int(cfg.n_features), hidden1, hidden2
                )
                assert abs(count - target) <= MLP_PARAMETER_TOLERANCE, (
                    "under-sized w/o LTC control for %s: target %d, got %d"
                    % ((ltc_units, dense1, dense2), target, count)
                )
                net = NumpyFeedForwardNet(cfg)
                assert net.parameter_count == count
                assert abs(net.ltc_parameter_count - target) == 0
                checked += 1
    assert checked == len(space["ltc_units"]) * len(space["dense1"]) * len(space["dense2"])


def test_feedforward_predict_has_no_dead_adapter_interface():
    # inspect.signature on the unbound method includes self.
    params = inspect.signature(NumpyFeedForwardNet.predict).parameters
    assert list(params) == ["self", "x"], "no unused condition/adapter branch expected"


def test_declared_architecture_settings_equal_executed_settings():
    """experiments/ablations.yaml is a manifest of the real executed run."""

    declared = load_experiment_yaml(EXPERIMENTS / "ablations.yaml")["architecture"]
    assert declared["seed"] == ARCHITECTURE_SETTINGS["seed"]
    assert declared["num_snails"] == ARCHITECTURE_SETTINGS["num_snails"]
    assert declared["iterations"] == ARCHITECTURE_SETTINGS["iterations"]
    assert declared["epochs"] == ARCHITECTURE_SETTINGS["epochs"]
    assert tuple(declared["samples_per_class"]) == ARCHITECTURE_SETTINGS["samples_per_class"]

    signature = inspect.signature(select_architecture).parameters
    assert signature["num_snails"].default == declared["num_snails"]
    assert signature["iterations"].default == declared["iterations"]
    assert signature["epochs"].default == declared["epochs"]
    assert signature["samples_per_class"].default == tuple(declared["samples_per_class"])


# ---------------------------------------------------------------------------
# Variant distinctness and real telemetry
# ---------------------------------------------------------------------------
def test_each_variant_is_distinct_and_produces_a_real_report(tmp_path):
    architecture = _architecture()
    result = AblationRunner(
        _config(),
        families=("flat", "hills"),
        seeds=(11, 12),
        architecture=architecture,
    ).run(2)

    assert len(result.episodes) == 2 * 2 * len(ABLATION_VARIANTS)
    assert {row["method"] for row in result.episodes} == set(ABLATION_VARIANTS)
    meta = result.design["variants"]
    assert set(meta) == set(ABLATION_VARIANTS)

    isolates = [meta[name]["isolates"] for name in ABLATION_VARIANTS]
    assert len(set(isolates)) == len(ABLATION_VARIANTS)
    assert meta[WO_LTC]["model_kind"] == "feedforward_mlp"
    assert all(
        meta[name]["model_kind"] == "ltc_recurrent"
        for name in ABLATION_VARIANTS if name != WO_LTC
    )
    assert meta[WO_ONLINE_ADAPTATION]["adapter_in_control_loop"] is False
    assert meta[WO_SELF_SUPERVISED_ID]["real_self_supervised_id"] is False
    assert meta[WO_SHMS]["architecture"]["ltc_units"] == ModelConfig().ltc_units
    assert meta[FULL]["architecture"]["ltc_units"] == architecture.ltc_units

    target_parameters = ltc_parameter_count(architecture)
    assert meta[FULL]["parameter_count"] == target_parameters
    assert abs(meta[WO_LTC]["parameter_count"] - target_parameters) <= MLP_PARAMETER_TOLERANCE
    assert NumpyFeedForwardNet(architecture).parameter_count == meta[WO_LTC]["parameter_count"]

    for test in result.paired_tests:
        assert test["direction"] == "full_minus_ablation"
        assert test["p_value"] is None
        assert test["computable"] is False

    payload = json.loads(write_json(result, tmp_path / "ablate.json").read_text(encoding="utf-8"))
    assert payload["status"] == "simulated"
    assert payload["not_experimental_data"] is True
    assert payload["families"] == ["flat", "hills"]
    assert payload["seeds"] == [11, 12]
    limitations = " ".join(payload["limitations"])
    assert "StaticLTCBaseline" in limitations
    assert "odom_noise" in limitations
    assert "not hardware" in limitations


def test_constant_id_control_reports_zero_condition_but_adapter_runs():
    result = _ablation_result(families=("hills",), seeds=(11,))

    zero_rows = [row for row in result.episodes if row["method"] == WO_SELF_SUPERVISED_ID]
    full_rows = [row for row in result.episodes if row["method"] == FULL]
    assert len(zero_rows) == len(full_rows) == 1

    for row in zero_rows:
        for name in CONDITION_FIELDS:
            assert row["final_condition_" + name] == 0.0
        # The adapter still produced a bounded scalar even with no evidence.
        assert math.isfinite(row["adapter_bias"])
    assert any(
        row["final_condition_" + name] != 0.0
        for row in full_rows for name in CONDITION_FIELDS
    ), "the full stack must report a real nonzero condition on hills"


# ---------------------------------------------------------------------------
# Mid-episode terrain change
# ---------------------------------------------------------------------------
def test_mid_episode_change_actually_changes_terrain_and_telemetry():
    adaptation = _adaptation_result()

    assert {trace["track"] for trace in adaptation.traces} == {FULL, WO_SELF_SUPERVISED_ID}
    full = next(trace for trace in adaptation.traces if trace["track"] == FULL)
    control = next(
        trace for trace in adaptation.traces
        if trace["track"] == WO_SELF_SUPERVISED_ID
    )

    assert full["family"] == "hills"
    steps = full["step_trace"]
    assert len(steps) >= 8
    assert steps[0]["injected_family"] == "hills"
    assert steps[6]["injected_family"] == "soil"
    assert full["events"][0]["injected_family"] == "soil"

    for row in steps:
        for key in ("adapter_bias", "target", "error", "condition_norm", "realized_speed"):
            assert math.isfinite(row[key]), "non-finite adaptation telemetry"
        assert len(row["condition"]) == 6

    # Same physical change, but the constant-ID track receives no condition.
    assert all(
        all(value == 0.0 for value in row["condition"])
        for row in control["step_trace"]
    )
    assert any(
        any(value != 0.0 for value in row["condition"])
        for row in steps
    ), "the real identifier must respond to the changed field"

    summary = adaptation.summary[FULL]
    assert summary["n_events"] == 1
    assert summary["mean_condition_delta_norm"]["n"] == 1
    assert math.isfinite(summary["mean_condition_delta_norm"]["mean"])
    assert summary["pre_error"]["n"] == 1
    assert summary["error_is_structural"] is False
    control_summary = adaptation.summary[WO_SELF_SUPERVISED_ID]
    assert control_summary["error_is_structural"] is True
    assert all(
        row["error"] == 0.0 for row in control["step_trace"]
    ), "control error is zero by construction, not better tracking"
    assert adaptation.design["primary_control_contrast"] == "condition_delta_norm"
    assert "structurally zero" in adaptation.design["control_track_note"]
    payload = adaptation.as_dict()
    assert payload["status"] == "simulated"
    assert payload["not_experimental_data"] is True
    assert payload["change_steps"] == [6]


# ---------------------------------------------------------------------------
# Additional-family evaluation
# ---------------------------------------------------------------------------
def test_heldout_config_selects_mixed_and_runner_uses_only_mixed():
    config = load_experiment_yaml(EXPERIMENTS / "heldout_generalization.yaml")
    assert config["heldout_family"] == "mixed"
    assert "mixed" not in config["other_suite_families"]
    assert "flat" in config["other_suite_families"]

    result = _heldout_result()
    assert result.families == ("mixed",)
    assert all(row["family"] == "mixed" for row in result.episodes)
    protocol = result.design["heldout_protocol"]
    assert protocol["heldout_family"] == "mixed"
    assert protocol["designated_evaluation_family"] == "mixed"
    assert protocol["terrain_specific_tuning_performed"] is False
    assert protocol["retrained_per_family"] is False
    assert "flat" in protocol["other_suite_families"]
    assert "mixed" not in protocol["other_suite_families"]
    assert "no terrain-specific tuning" in protocol["note"].lower()


# ---------------------------------------------------------------------------
# Sensor-noise sweep
# ---------------------------------------------------------------------------
def test_noise_sweep_varies_fields_and_records_real_metrics():
    config = load_experiment_yaml(EXPERIMENTS / "noise_sweep.yaml")
    assert len(config["grid"]) >= 2
    assert set(config["grid"][0]) == {"lidar_noise", "odom_noise", "imu_noise"}
    assert config["grid"][0] != config["grid"][-1]

    sweep = _noise_result()
    assert len(sweep.records) == 2
    first, last = sweep.records
    assert first["noise"]["lidar_noise"] != last["noise"]["lidar_noise"]
    assert first["noise"]["imu_noise"] != last["noise"]["imu_noise"]
    for record in sweep.records:
        stats = record["metrics"][PROPOSED_METHOD]["success"]
        assert stats["n"] == 1
        assert stats["mean"] is not None
        assert math.isfinite(stats["mean"])

    payload = sweep.as_dict()
    assert payload["status"] == "simulated"
    assert "odom_noise" in payload["design"]["odom_noise_caveat"]
    assert payload["grid"][0] == dict(config["grid"][0])


# ---------------------------------------------------------------------------
# Declarative configs and documentation provenance
# ---------------------------------------------------------------------------
def test_all_experiment_yamls_parse_without_external_dependencies():
    names = (
        "main_comparison.yaml", "ablations.yaml", "adaptation_stress.yaml",
        "heldout_generalization.yaml", "noise_sweep.yaml",
    )
    parsed = {}
    for name in names:
        config = load_experiment_yaml(EXPERIMENTS / name)
        assert config["name"] == name.replace(".yaml", "")
        assert config["status"] == "simulated_not_experimental"
        assert "results" not in config
        parsed[name] = config

    assert "mixed" in parsed["main_comparison.yaml"]["families"]
    assert PROPOSED_METHOD in parsed["main_comparison.yaml"]["methods"]
    assert set(parsed["ablations.yaml"]["variants"]) == set(ABLATION_VARIANTS)
    stress = parsed["adaptation_stress.yaml"]
    assert len(stress["change_steps"]) == len(stress["change_family_sequence"])
    assert stress["with_control"] is True


def test_docs_exist_with_required_protocol_sections():
    benchmark = (ROOT / "docs" / "BENCHMARK.md").read_text(encoding="utf-8")
    sections = (
        "## Terrain families and parameters",
        "## Paired protocol",
        "## Ablations and what each isolates",
        "## Mid-episode terrain-change adaptation",
        "## Additional-family evaluation (`mixed`)",
        "## Sensor-noise sweep",
        "## Baselines and citations",
        "## Metrics",
        "## Paired statistics and their limits",
        "## Known interface limitations",
        "## Runtime guidance",
        "## Honest novelty statement",
        "## Paper discrepancy pointer",
    )
    for section in sections:
        assert section in benchmark
    for needle in (
        "Coulter", "Fox, Burgard", "Lu, Hershberger", "Weerakoon", "AAAI 2020",
        "legacy/train.py", "490,000", "DWA scalar LiDAR", "odom_noise",
        "not experimental", "not a fair comparison", "withheld",
        "ARCHITECTURE_SETTINGS", "MLP_PARAMETER_TOLERANCE", "7297",
        "no terrain-specific tuning", "structurally zero", "condition_delta_norm",
    ):
        assert needle.lower() in benchmark.lower()

    paper = (ROOT / "docs" / "PAPER_RESULTS.md").read_text(encoding="utf-8")
    assert "## Provenance of benchmark results (D-032)" in paper
    assert "not_experimental_data" in paper
    assert "six-scenario emulation" in paper
    assert "static LTC" in paper.lower() or "static_ltc" in paper.lower()


def test_study_bundle_writes_json_and_markdown(tmp_path):
    study = AblationStudy(
        main=_ablation_result(families=("flat",), seeds=(11,)),
        adaptation=_adaptation_result(),
        heldout=_heldout_result(),
        noise=_noise_result(),
        config=_config(),
    )
    payload = json.loads(
        write_ablation_json(study, tmp_path / "study.json").read_text(encoding="utf-8")
    )
    for key in ("benchmark", "adaptation", "heldout", "noise_sweep"):
        assert key in payload
    assert payload["status"] == "simulated"
    assert payload["not_experimental_data"] is True

    markdown = write_ablation_report(study, tmp_path / "study.md").read_text(encoding="utf-8")
    for section in (
        "## Paired protocol", "## Variants and what each isolates",
        "## Architecture selection provenance", "## Paired results",
        "## Mid-episode terrain-change adaptation",
        "## Additional-family evaluation (`mixed`)",
        "## Sensor-noise sweep", "## Limitations", "## Honest novelty statement",
    ):
        assert section in markdown
    assert "simulated (not experimental data)" in markdown
    assert "odom_noise" in markdown
    assert "NO SIGNAL: error zero by construction" in markdown
    assert "condition_delta_norm" in markdown
    assert "Terrain-specific tuning performed: False" in markdown
