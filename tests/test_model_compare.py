"""Tests for the D-072 offline + navigation comparison harness.

The tests that need torch/ncps are skipped in environments without the research
dependencies. All lazy-import, registry, validation, provenance and report-schema
tests run everywhere and never import torch or ncps.
"""

from __future__ import annotations

import copy
import importlib
import json
import pathlib
import sys

import numpy as np
import pytest

from adaptive_robot.bench import model_compare as mc
from adaptive_robot.config import ModelConfig, SimConfig
from adaptive_robot.core.model import NumpyLTCNet
from adaptive_robot.models import research_models as rm
from adaptive_robot.sim.gym import TerrainGym

MODEL_NAMES = {"ltc_ncp", "cfc", "lstm", "gru", "rnn"}
RESEARCH_AVAILABLE = bool(mc.TORCH_AVAILABLE and mc.NCPS_AVAILABLE)


def _tiny_dataset(n: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Small, finite, in-range fixture; never used as a report measurement."""

    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 1.0, size=(n, 8, 8)).astype(np.float32)
    y = np.clip(X[:, :, 2].mean(axis=1) + 0.05 * rng.normal(size=n), 0.0, 1.0)
    return X, y


def test_import_is_lazy_and_registry_coverage():
    module = importlib.import_module("adaptive_robot.bench.model_compare")
    assert isinstance(module.TORCH_AVAILABLE, bool)
    assert isinstance(module.NCPS_AVAILABLE, bool)
    assert set(module.MODEL_NAMES) == MODEL_NAMES
    assert module.REFERENCE_METHOD == "numpy_adaptive_reference"
    grid = module.default_grid()
    assert set(grid) == MODEL_NAMES
    for name in MODEL_NAMES:
        entries = grid[name]
        assert len(entries) >= 3
        assert all("hidden_size" in e and "units" in e for e in entries)
        capacities = {(e["hidden_size"], e["units"]) for e in entries}
        assert len(capacities) >= 3
    if not module.TORCH_AVAILABLE:
        assert "torch" not in sys.modules
        assert "ncps" not in sys.modules


def test_split_is_deterministic_and_matches_sklearn_semantics():
    X, y = _tiny_dataset(100)
    first = mc.train_test_split(X, y, test_size=0.2, random_state=42)
    second = mc.train_test_split(X, y, test_size=0.2, random_state=42)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    train_x, test_x, train_y, test_y = first
    assert train_x.shape == (80, 8, 8)
    assert test_x.shape == (20, 8, 8)
    assert train_y.shape == (80,)
    assert test_y.shape == (20,)
    order = np.random.RandomState(42).permutation(100)
    np.testing.assert_array_equal(test_x, X[order[:20]])
    np.testing.assert_array_equal(train_x, X[order[20:]])
    with pytest.raises(ValueError, match="test_size"):
        mc.train_test_split(X, y, test_size=0.0, random_state=42)


def test_dataset_validation():
    X, y = _tiny_dataset()
    clean_x, clean_y = mc.validate_dataset(X, y)
    assert clean_x.dtype == np.float32
    assert clean_y.dtype == np.float64
    with pytest.raises(ValueError, match=r"\(N, T, F\)"):
        mc.validate_dataset(X[0], y)
    with pytest.raises(ValueError, match="window length"):
        mc.validate_dataset(X[:, :7, :], y)
    with pytest.raises(ValueError, match="feature count"):
        mc.validate_dataset(X[:, :, :7], y)
    with pytest.raises(ValueError, match=r"y must lie in \[0, 1\]"):
        mc.validate_dataset(X, y + 2.0)
    with pytest.raises(ValueError, match="finite"):
        bad = X.copy()
        bad[0, 0, 0] = np.nan
        mc.validate_dataset(bad, y)


def test_seed_validation():
    assert mc.validate_seeds([5, 6, 7], 3, "test seeds") == (5, 6, 7)
    with pytest.raises(ValueError, match="at least 3 distinct seeds"):
        mc.validate_seeds([5, 6], 3, "test seeds")
    with pytest.raises(ValueError, match="distinct"):
        mc.validate_seeds([5, 5, 6], 3, "test seeds")
    with pytest.raises(TypeError, match="iterable"):
        mc.validate_seeds(5, 3, "test seeds")


def test_grid_validation_requires_both_capacity_keys():
    grid = mc.default_grid()
    normalised = mc.validate_grid(grid, 8)
    assert set(normalised) == MODEL_NAMES
    assert all(len(points) >= 3 for points in normalised.values())

    missing_units = copy.deepcopy(grid)
    del missing_units["lstm"][0]["units"]
    with pytest.raises(ValueError, match="units"):
        mc.validate_grid(missing_units, 8)

    missing_hidden = copy.deepcopy(grid)
    del missing_hidden["cfc"][1]["hidden_size"]
    with pytest.raises(ValueError, match="hidden_size"):
        mc.validate_grid(missing_hidden, 8)

    short = {name: entries[:2] for name, entries in grid.items()}
    with pytest.raises(ValueError, match="at least 3 capacity configs"):
        mc.validate_grid(short, 8)

    collapsed = copy.deepcopy(grid)
    collapsed["gru"][1] = dict(collapsed["gru"][0])
    with pytest.raises(ValueError, match="repeats capacity"):
        mc.validate_grid(collapsed, 8)

    wrong_features = copy.deepcopy(grid)
    wrong_features["rnn"][0]["input_size"] = 4
    with pytest.raises(ValueError, match="input_size"):
        mc.validate_grid(wrong_features, 8)

    bad_lr = copy.deepcopy(grid)
    bad_lr["ltc_ncp"][0]["lr"] = -1.0
    with pytest.raises(ValueError, match="lr"):
        mc.validate_grid(bad_lr, 8)

    partial = {name: entries for name, entries in grid.items() if name != "cfc"}
    with pytest.raises(ValueError, match="missing models"):
        mc.validate_grid(partial, 8)


def test_best_models_validation():
    winner = {
        name: {
            "config": {"input_size": 8, "hidden_size": 4, "units": 6},
            "checkpoint_path": "unused.pt",
        }
        for name in MODEL_NAMES
    }
    assert set(mc.validate_best_models(winner)) == MODEL_NAMES
    bad = copy.deepcopy(winner)
    del bad["gru"]["config"]["units"]
    with pytest.raises(ValueError, match="units"):
        mc.validate_best_models(bad)
    with pytest.raises(ValueError, match="missing models"):
        mc.validate_best_models({"lstm": winner["lstm"]})


def test_missing_research_env_raises_clear_error(monkeypatch):
    X, y = _tiny_dataset()
    good_grid = mc.default_grid()
    winner = {
        name: {"config": {"input_size": 8, "hidden_size": 4, "units": 6}}
        for name in MODEL_NAMES
    }
    monkeypatch.setattr(mc, "TORCH_AVAILABLE", False)
    monkeypatch.setattr(rm, "TORCH_AVAILABLE", False)
    with pytest.raises(RuntimeError, match=r"\.venv-research"):
        mc.ModelComparison().run_offline(X, y, (1, 2, 3), good_grid)
    with pytest.raises(RuntimeError, match=r"\.venv-research"):
        mc.ModelComparison().run_navigation(
            winner, families=("flat",), hazards=(0.0,), seeds=(1, 2), max_steps=2
        )

    # A module-level flag alone must not let a torch-free process proceed.
    monkeypatch.setattr(mc, "TORCH_AVAILABLE", True)
    monkeypatch.setattr(rm, "TORCH_AVAILABLE", False)
    with pytest.raises(RuntimeError, match=r"\.venv-research"):
        mc.ModelComparison().run_offline(X, y, (1, 2, 3), good_grid)


def _reference_descriptor(path=None, trained=True) -> dict:
    return {
        "method": mc.REFERENCE_METHOD,
        "framework": "numpy",
        "model_kind": "NumpyLTCNet",
        "trained": trained,
        "same_windows_as_torch_models": True,
        "checkpoint_path": path,
        "checkpoint_seed": 1234,
        "seed": 1234,
        "best_epoch": 1,
        "weights_changed_from_init": True,
        "history_contract": mc.HISTORY_CONTRACT,
        "model_config": {"ltc_units": 32, "dense1": 16, "dense2": 8,
                         "seq_len": 8, "n_features": 8, "lr": 3e-3},
    }


def test_reference_requires_a_trained_checkpoint(tmp_path):
    with pytest.raises(RuntimeError, match="call run_offline first"):
        mc.validate_reference_descriptor(None)
    with pytest.raises(RuntimeError, match="not marked as trained"):
        mc.validate_reference_descriptor(_reference_descriptor(trained=False))
    valid = _reference_descriptor()
    assert mc.validate_reference_descriptor(valid)["trained"] is True

    harness = mc.ModelComparison()
    missing = str(tmp_path / "reference.npz")
    with pytest.raises(RuntimeError, match="no trained NumPy reference checkpoint"):
        harness.resolve_reference(_reference_descriptor(missing), None)

    # An in-memory fitted model must be bound to the descriptor; no file or
    # torch import is required.
    bound = NumpyLTCNet(ModelConfig(), seed=1234)
    bound._model_compare_seed = 1234
    bound._model_compare_config = dict(ModelConfig().__dict__)
    assert harness.resolve_reference(_reference_descriptor(), bound) is bound
    wrong_seed = NumpyLTCNet(ModelConfig(), seed=999)
    wrong_seed._model_compare_seed = 999
    wrong_seed._model_compare_config = dict(ModelConfig().__dict__)
    with pytest.raises(ValueError, match="seed .* does not match"):
        harness.resolve_reference(_reference_descriptor(), wrong_seed)
    unbound = NumpyLTCNet(ModelConfig(), seed=1234)
    with pytest.raises(RuntimeError, match="not bound to a descriptor"):
        harness.resolve_reference(_reference_descriptor(), unbound)


def test_numpy_rolling_predictor_uses_same_history_contract():
    class FakeNumpyModel:
        def __init__(self):
            self.windows = []
            self.value = 2.0

        def predict(self, x):
            self.windows.append(np.asarray(x, dtype=float).copy())
            return np.array([self.value])

    fake = FakeNumpyModel()
    predictor = mc.NumpyRollingPredictor(fake, window_length=8)
    for step in range(10):
        out = predictor.predict(np.full((1, 8), step / 10.0))
        assert out.shape == (1,)
        assert np.isfinite(out).all()
        assert out[0] == 1.0
        window = fake.windows[-1]
        assert window.shape == (1, 8, 8)
        assert window[0, -1, 0] == pytest.approx(step / 10.0)

    # Early steps pad by repeating the first observation, exactly like the
    # torch-side predictor.
    predictor.reset()
    predictor.predict(np.full((1, 8), 0.25))
    assert fake.windows[-1].shape == (1, 8, 8)
    assert np.all(fake.windows[-1] == pytest.approx(0.25))

    fake.value = -2.0
    assert float(predictor.predict(np.full((1, 8), 0.5))[0]) == 0.0
    fake.value = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        predictor.predict(np.full((1, 8), 0.5))


def test_rolling_window_predictor_contract(monkeypatch):
    observed = {}

    def fake_predict_windows(model, X):
        array = np.asarray(X)
        observed["shape"] = array.shape
        observed["last"] = float(array[0, -1, 0])
        return np.array([2.0])  # must be clipped to 1.0

    monkeypatch.setattr(mc.research_models, "predict_windows", fake_predict_windows)
    predictor = mc.RollingWindowPredictor(object(), window_length=8)
    for step in range(10):
        value = float(predictor.predict(np.full((1, 8), step / 10.0))[0])
        assert observed["shape"] == (1, 8, 8)
        assert value == 1.0
        assert observed["last"] == pytest.approx(step / 10.0)

    predictor.reset()
    predictor.predict(np.full((1, 8), 0.25))
    assert observed["last"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="sensor features"):
        predictor.predict(np.zeros(7))


def test_effective_navigation_config_honours_requested_step_cap():
    baseline = SimConfig()
    assert baseline.max_steps == 1000
    effective = mc.effective_navigation_config(baseline, 4)
    assert effective.max_steps == 4
    assert baseline.max_steps == 1000  # frozen original untouched

    class FakeNumpyModel:
        def predict(self, x):
            return np.array([0.5])

    gym = TerrainGym(effective, "flat", hazard=0.0)
    gym.model_factory = mc.NumpyRollingPredictor(FakeNumpyModel(), 8)
    gym.reset(seed=101, family="flat", hazard=0.0)
    steps = 0
    for _ in range(effective.max_steps):
        _obs, _reward, terminated, truncated, _info = gym.step(action=None)
        steps += 1
        if terminated or truncated:
            break
    assert steps <= 4
    assert gym.config.max_steps == 4


def test_report_schema_and_strict_json(tmp_path):
    report = mc.report_skeleton()
    report["offline"] = {"runs": [], "aggregates": {}, "best_models": {}}
    report["navigation"] = {
        "episodes": [], "aggregates": {}, "paired_vs_reference": {}
    }
    report["probe_non_finite"] = float("nan")
    path = mc.write_json(report, tmp_path / "report.json")
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    loaded = json.loads(
        text,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    assert loaded["status"] == "simulated"
    assert loaded["not_experimental_data"] is True
    assert loaded["synthetic_sensor_windows"] is True
    assert loaded["not_real_robot_data"] is True
    assert loaded["d_id"] == "D-072/D-073"
    assert loaded["probe_non_finite"] is None
    assert loaded["provenance"]["source_csv_sha256"]
    assert loaded["provenance"]["environment"]["torch_version"]
    assert loaded["provenance"]["environment"]["ncps_version"]
    assert isinstance(loaded["limitations"], list) and loaded["limitations"]

    bad = dict(report)
    bad["status"] = "experimental"
    with pytest.raises(ValueError, match="status"):
        mc.write_json(bad, tmp_path / "bad.json")


def test_merge_reports_rejects_divergent_provenance():
    offline = mc.report_skeleton()
    offline["offline"] = {}
    navigation = mc.report_skeleton()
    navigation["navigation"] = {}
    merged = mc.merge_reports(offline, navigation)
    assert merged["section"] == "combined"
    assert "offline" in merged and "navigation" in merged
    navigation["provenance"] = {"source_csv_sha256": "different"}
    with pytest.raises(ValueError, match="provenance"):
        mc.merge_reports(offline, navigation)


def test_markdown_writer_has_main_tables_and_no_spin(tmp_path):
    report = mc.report_skeleton()
    report["provenance"]["dataset_shapes"] = {"X": [785, 8, 8], "y": [785]}
    report["offline"] = {
        "seeds": [1, 2, 3], "n_train": 38, "n_test": 10,
        "epoch_budget": 40,
        "runs": [
            {"model": "ltc_ncp", "guard_passed": True,
             "cell_module": "ncps.torch.LTC"},
            {"model": "cfc", "guard_passed": True,
             "cell_module": "ncps.torch.CfC"},
        ],
        "aggregates": {"by_model": {}},
        "best_models": {},
        "reference": {"test_mse": 0.0304},
    }
    report["navigation"] = {
        "families": ["flat"], "hazards": [0.0], "seeds": [101, 102],
        "max_steps": 4, "effective_max_steps": 4,
        "episodes": [], "aggregates": {"by_method": {}},
        "paired_vs_reference": {
            "lstm": {"spl": {"n_pairs": 3, "mean_difference": -0.2,
                             "n_positive": 0, "n_negative": 3,
                             "sign_test_p": 1.2e-5, "computable": True,
                             "note": "exact two-sided sign test"}}
        },
    }
    path = mc.write_markdown(report, tmp_path / "report.md")
    text = path.read_text(encoding="utf-8")
    assert "D-072/D-073" in text
    assert "simulated (not experimental data)" in text
    assert "numpy_adaptive_reference" in text
    assert "[785, 8, 8]" in text
    assert "ncps.torch.LTC" in text and "ncps.torch.CfC" in text
    assert "2/2 continuous-time runs passed" in text
    assert "1.20e-05" in text
    assert "optimistically biased" in text
    assert "What these numbers support" in text
    assert "What these numbers do not support" in text
    assert "not in the navigation loop" in text


@pytest.mark.skipif(
    not RESEARCH_AVAILABLE,
    reason="torch and official ncps are installed only in .venv-research",
)
def test_tiny_sweep_and_paired_navigation(tmp_path):
    X, y = _tiny_dataset()
    harness = mc.ModelComparison(
        epochs=1, latency_windows=50, checkpoint_dir=tmp_path / "checkpoints"
    )
    offline_seeds = (11, 12, 13)
    offline = harness.run_offline(X, y, offline_seeds, mc.default_grid())
    runs = offline["offline"]["runs"]
    assert len(runs) == 5 * 3 * 3
    assert {row["model"] for row in runs} == MODEL_NAMES
    for row in runs:
        assert row["parameters"] > 0
        assert row["latency"]["n_windows"] >= 50
        assert len(row["history"]) == 1
        assert "hidden_size" in row["config"] and "units" in row["config"]
        assert math_isfinite(row["best_test_mse"])
        assert "learning_rate_note" in row
        if row["model"] in ("ltc_ncp", "cfc"):
            assert row["guard_passed"] is True
            expected = "LTC" if row["model"] == "ltc_ncp" else "CfC"
            assert row["cell_module"].startswith("ncps.torch.")
            assert row["cell_module"].endswith("." + expected)

    reference = offline["offline"]["reference"]
    assert reference["trained"] is True
    assert reference["same_windows_as_torch_models"] is True
    assert reference["n_train"] == offline["offline"]["n_train"]
    assert reference["n_test"] == offline["offline"]["n_test"]
    assert len(reference["history"]) == 1
    assert math_isfinite(reference["test_mse"])
    assert reference["checkpoint_seed"] == reference["run_seed"]
    assert reference["weights_changed_from_init"] or reference["best_epoch"] >= 1
    assert reference["history_contract"] == mc.HISTORY_CONTRACT
    assert pathlib.Path(reference["checkpoint_path"]).is_file()

    winners = mc.select_best_models(offline)
    assert set(winners) == MODEL_NAMES
    for name in MODEL_NAMES:
        assert winners[name]["selection_metric"] == "mean_best_test_mse_over_seeds"
        assert winners[name]["n_seeds"] == 3
        assert winners[name]["user_seed"] in offline_seeds
        assert winners[name]["checkpoint_seed"] == winners[name]["run_seed"]
        assert winners[name]["config"]["seed"] == winners[name]["run_seed"]

    navigation = harness.run_navigation(
        winners, families=("flat",), hazards=(0.0,),
        seeds=(101, 102, 103), max_steps=4,
    )
    episodes = navigation["navigation"]["episodes"]
    assert len(episodes) == 6 * 3
    assert {row["method"] for row in episodes} == MODEL_NAMES | {
        mc.REFERENCE_METHOD
    }
    for row in episodes:
        assert 0.0 <= row["spl"] <= 1.0
        assert row["action"] == "TerrainGym.step(action=None)"
        assert isinstance(row["success"], bool)
        assert row["steps"] >= 1
        assert row["trained_model"] is True
    reference_rows = [
        row for row in episodes if row["method"] == mc.REFERENCE_METHOD
    ]
    assert len(reference_rows) == 3
    assert all(row["reference"] is True for row in reference_rows)
    assert all(row["model_kind"] == "NumpyLTCNet" for row in reference_rows)
    assert all(
        row["prediction_source"] == "trained_8step_numpy_ltc_reference"
        for row in reference_rows
    )
    assert all(row["history_contract"] == mc.HISTORY_CONTRACT for row in episodes)
    assert navigation["navigation"]["effective_max_steps"] == 4
    assert all(row["steps"] <= 4 for row in episodes)
    assert navigation["navigation"]["reference"]["trained"] is True
    assert navigation["navigation"]["reference"]["history_contract"] == mc.HISTORY_CONTRACT
    assert "8-step rolling" in navigation["design"]["navigation_protocol"]
    assert "optimiser" in navigation["design"]["remaining_asymmetry"]
    assert set(navigation["navigation"]["paired_vs_reference"]) == MODEL_NAMES

    combined = mc.merge_reports(offline, navigation)
    json_path = mc.write_json(combined, tmp_path / "model_compare.json")
    md_path = mc.write_markdown(combined, tmp_path / "model_compare.md")
    assert json_path.stat().st_size > 0
    assert md_path.stat().st_size > 0


def math_isfinite(value) -> bool:
    return bool(np.isfinite(float(value)))
