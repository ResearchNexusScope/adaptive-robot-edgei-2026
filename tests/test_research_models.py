"""Tests for the optional research model wrappers.

The tests that need torch are skipped in the default Python 3.14 suite.  The
lazy-import, registry and error-message tests run everywhere and must never
require torch or ncps to be installed.
"""

from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest

from adaptive_robot.models import research_models as rm

MODEL_NAMES = {"ltc_ncp", "cfc", "lstm", "gru", "rnn"}
# torch can be present without ncps (e.g. the main 3.14 environment). In that
# case only the plain-torch controls are buildable; ncps models are covered by
# the explicit missing-ncps test and by the .venv-research run.
BUILDABLE_NAMES = (
    MODEL_NAMES if rm.NCPS_AVAILABLE else {"lstm", "gru", "rnn"}
)


def _config(seed: int = 5) -> dict:
    return {"input_size": 4, "hidden_size": 6, "units": 6, "seed": seed}


def test_import_is_lazy_and_registry_is_complete():
    module = importlib.import_module("adaptive_robot.models.research_models")
    assert isinstance(module.TORCH_AVAILABLE, bool)
    assert isinstance(module.NCPS_AVAILABLE, bool)
    assert set(module.RESEARCH_MODELS) == MODEL_NAMES
    assert all(callable(builder) for builder in module.RESEARCH_MODELS.values())
    if not module.TORCH_AVAILABLE:
        assert "torch" not in sys.modules
        assert "ncps" not in sys.modules


def test_unknown_model_is_rejected_before_any_torch_import():
    with pytest.raises(ValueError, match="Unknown research model"):
        rm.build_model("not_a_model", {})


def test_missing_torch_raises_clear_runtime_error(monkeypatch):
    monkeypatch.setattr(rm, "TORCH_AVAILABLE", False)
    with pytest.raises(RuntimeError, match=r"\.venv-research") as excinfo:
        rm.build_model("lstm", _config())
    assert "torch" in str(excinfo.value).lower()

    with pytest.raises(RuntimeError, match=r"\.venv-research"):
        rm.predict_windows(object(), np.zeros((2, 3, 4), dtype=np.float32))
    with pytest.raises(RuntimeError, match=r"\.venv-research"):
        rm.parameter_count(object())


def test_missing_ncps_blocks_only_ncps_models(monkeypatch):
    if not rm.TORCH_AVAILABLE:
        pytest.skip("torch is only installed in .venv-research")
    monkeypatch.setattr(rm, "NCPS_AVAILABLE", False)
    for name in ("ltc_ncp", "cfc"):
        with pytest.raises(RuntimeError, match=r"\.venv-research") as excinfo:
            rm.build_model(name, _config())
        assert "ncps" in str(excinfo.value).lower()
    # Controls are plain torch and must still build without ncps.
    control = rm.build_model("lstm", _config())
    assert rm.parameter_count(control) > 0


@pytest.mark.skipif(not rm.TORCH_AVAILABLE, reason="torch is only installed in .venv-research")
def test_forward_shape_finite_bounded_and_positive_parameters():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(3, 5, 4)).astype(np.float32)
    for name in sorted(BUILDABLE_NAMES):
        model = rm.build_model(name, _config())
        y = rm.predict_windows(model, X)
        assert y.shape == (3,), (name, y.shape)
        assert np.all(np.isfinite(y)), name
        assert np.max(np.abs(y)) < 1e6, (name, np.max(np.abs(y)))
        assert rm.parameter_count(model) > 0, name


@pytest.mark.skipif(not rm.TORCH_AVAILABLE, reason="torch is only installed in .venv-research")
def test_parameter_count_equals_torch_numel_sum():
    torch = importlib.import_module("torch")
    for name in sorted(BUILDABLE_NAMES):
        model = rm.build_model(name, _config())
        expected = sum(int(p.numel()) for p in model.parameters())
        assert isinstance(model, torch.nn.Module)
        assert rm.parameter_count(model) == expected


@pytest.mark.skipif(not rm.TORCH_AVAILABLE, reason="torch is only installed in .venv-research")
def test_deterministic_reseeding_and_seed_sensitivity():
    rng = np.random.default_rng(23)
    X = rng.normal(size=(2, 4, 4)).astype(np.float32)
    for name in sorted(BUILDABLE_NAMES):
        first = rm.predict_windows(rm.build_model(name, _config(seed=17)), X)
        second = rm.predict_windows(rm.build_model(name, _config(seed=17)), X)
        changed = rm.predict_windows(rm.build_model(name, _config(seed=18)), X)
        np.testing.assert_allclose(first, second, rtol=1e-6, atol=1e-8)
        assert not np.allclose(first, changed, rtol=1e-3, atol=1e-8), name


@pytest.mark.skipif(not rm.TORCH_AVAILABLE, reason="torch is only installed in .venv-research")
def test_config_validation_in_torch_environment():
    with pytest.raises(ValueError, match="return_sequences"):
        rm.build_model("lstm", {"return_sequences": True})
    with pytest.raises(ValueError, match="input_size"):
        rm.build_model("lstm", {"input_size": 0})
    with pytest.raises(ValueError, match=r"\(N, T, F\)"):
        rm.predict_windows(rm.build_model("lstm", _config()), np.zeros((2, 3), dtype=np.float32))
