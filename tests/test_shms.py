import builtins
import math

import numpy as np

from adaptive_robot.config import ModelConfig, SHMSConfig, SimConfig
from adaptive_robot.optim import (
    ADAPTER_CATEGORICAL_KEYS,
    AdapterSurrogate,
    SHMSOptimizer,
    adapter_search_setup,
    build_search_space,
    extended_search_space,
    infer_categorical_keys,
    legacy_search_space,
    optimize_adapter,
)
from adaptive_robot.optim.shms import (
    _ReferenceRLSAdapter,
    _run_episode,
)

try:
    from adaptive_robot.sim.adaptive import OnlineTerrainAdapter
except ImportError:
    OnlineTerrainAdapter = None


def test_legacy_space_is_unchanged_and_reproducible():
    space = legacy_search_space()
    assert space == dict(ModelConfig().as_search_space())
    assert build_search_space(extended=False) == space
    assert "use_condition" not in space
    assert "adapter_forgetting" not in space
    assert infer_categorical_keys(space) == ()
    assert SHMSOptimizer(space, lambda p: 0.0, SHMSConfig(seed=11)).categorical_keys == frozenset()

    def evaluator(params):
        return (params["ltc_units"] - 32) ** 2 / 1000 + abs(params["lr"] - 0.003)

    first = SHMSOptimizer(space, evaluator, SHMSConfig(seed=11)).optimize()
    second = SHMSOptimizer(space, evaluator, SHMSConfig(seed=11)).optimize()
    assert first.best_params == second.best_params
    assert abs(first.best_score - second.best_score) < 1e-12
    assert first.best_params["ltc_units"] in space["ltc_units"]
    assert first.best_params["dense1"] in space["dense1"]
    assert 1e-4 <= first.best_params["lr"] <= 5e-3
    assert len(first.history) == SHMSConfig().iterations + 1
    assert first.evaluations >= SHMSConfig().num_snails


def test_extended_space_keeps_legacy_dimensions_and_adds_adapter_choices():
    legacy = legacy_search_space()
    extended = extended_search_space()
    assert build_search_space() == extended
    for key, values in legacy.items():
        assert extended[key] == values
    assert extended["use_condition"] == (True, False)
    assert extended["adapter_forgetting"] == (0.90, 0.95, 0.97, 0.99)
    assert extended["adapter_ridge"] == (1e-3, 1e-2, 1e-1)
    assert "adapter_max_bias" in extended
    assert set(ADAPTER_CATEGORICAL_KEYS).issubset(extended)
    assert "adapter_max_bias" not in extended_search_space(include_max_bias=False)


def test_extended_space_reproducible_with_surrogate():
    space = extended_search_space()
    surrogate = AdapterSurrogate(seed=SHMSConfig().seed)

    first = SHMSOptimizer(space, surrogate.evaluate, SHMSConfig(seed=11)).optimize()
    second = SHMSOptimizer(space, surrogate.evaluate, SHMSConfig(seed=11)).optimize()

    assert first.best_params == second.best_params
    assert abs(first.best_score - second.best_score) < 1e-12
    assert math.isfinite(first.best_score)
    assert first.best_params["adapter_forgetting"] in space["adapter_forgetting"]
    assert first.best_params["adapter_ridge"] in space["adapter_ridge"]
    assert isinstance(first.best_params["use_condition"], bool)
    assert len(first.history) == SHMSConfig().iterations + 1


def test_conditioning_off_applies_no_adapter_bias():
    surrogate = AdapterSurrogate(seed=3)
    params = {
        "use_condition": False,
        "adapter_forgetting": 0.97,
        "adapter_ridge": 1e-2,
        "adapter_max_bias": 1.0,
    }
    off_trace = surrogate.evaluate(params, return_trace=True)
    assert off_trace.biases
    assert all(bias == 0.0 for bias in off_trace.biases)
    assert math.isfinite(off_trace.score)
    assert len(off_trace.targets) == surrogate.steps

    on_trace = surrogate.evaluate(
        {**params, "use_condition": True}, return_trace=True
    )
    assert any(bias != 0.0 for bias in on_trace.biases)
    assert on_trace.score < off_trace.score


def test_reference_adapter_matches_real_adapter_semantics():
    assert OnlineTerrainAdapter is not None
    surrogate = AdapterSurrogate(seed=17, adapter_cls=None)
    hyper = {"forgetting": 0.97, "ridge": 1e-2, "max_bias": 1.0}
    real = OnlineTerrainAdapter(SimConfig(), **hyper)
    reference = _ReferenceRLSAdapter(SimConfig(), **hyper)

    real_biases = _run_episode(
        real, surrogate.conditions, surrogate.residuals, use_condition=True
    )
    reference_biases = _run_episode(
        reference, surrogate.conditions, surrogate.residuals, use_condition=True
    )
    assert len(real_biases) == len(reference_biases) == surrogate.steps
    assert all(abs(a - b) < 1e-10 for a, b in zip(real_biases, reference_biases))
    assert np.allclose(real.theta, reference._theta, atol=1e-10)
    assert np.allclose(real.covariance, reference._P, atol=1e-10)


def test_selection_is_non_degenerate_with_auto_adapter():
    surrogate = AdapterSurrogate(seed=5)
    assert surrogate.adapter_cls is not None
    space = extended_search_space()
    base = {
        "ltc_units": 32,
        "dense1": 16,
        "dense2": 8,
        "lr": 3e-3,
        "use_condition": True,
        "adapter_forgetting": 0.97,
        "adapter_ridge": 1e-2,
        "adapter_max_bias": 1.0,
    }
    off_score = surrogate.evaluate({**base, "use_condition": False})
    on_score = surrogate.evaluate(base)
    assert on_score < off_score

    forgetting_scores = [
        surrogate.evaluate({**base, "adapter_forgetting": value})
        for value in space["adapter_forgetting"]
    ]
    assert len(set(round(score, 12) for score in forgetting_scores)) > 1

    result = SHMSOptimizer(space, surrogate.evaluate, SHMSConfig(seed=5)).optimize()
    assert result.best_score < off_score
    assert result.best_params["use_condition"] is True


def test_missing_adapter_module_does_not_crash(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "sim.adaptive" or name.endswith(".sim.adaptive"):
            raise ImportError("adapter module intentionally unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    surrogate = AdapterSurrogate(seed=9)
    assert surrogate.adapter_cls is None
    score = surrogate.evaluate({
        "ltc_units": 32,
        "dense1": 16,
        "dense2": 8,
        "lr": 3e-3,
        "use_condition": True,
        "adapter_forgetting": 0.97,
        "adapter_ridge": 1e-2,
        "adapter_max_bias": 1.0,
    })
    assert math.isfinite(score)


def test_helper_and_auto_inference_prevent_categorical_misconfiguration():
    extended = extended_search_space()
    assert set(infer_categorical_keys(extended)) == set(ADAPTER_CATEGORICAL_KEYS)

    space, keys, evaluator = adapter_search_setup(seed=3)
    assert space == extended
    assert set(keys) == set(ADAPTER_CATEGORICAL_KEYS)
    assert callable(evaluator)

    optimizer = SHMSOptimizer(space, evaluator, SHMSConfig(seed=3))
    assert set(optimizer.categorical_keys) == set(ADAPTER_CATEGORICAL_KEYS)
    for _ in range(12):
        params = optimizer._random_params()
        assert isinstance(params["use_condition"], bool)
        assert params["adapter_forgetting"] in extended["adapter_forgetting"]
        assert params["adapter_ridge"] in extended["adapter_ridge"]
        assert params["adapter_max_bias"] in extended["adapter_max_bias"]


def test_optimize_adapter_entry_point():
    result = optimize_adapter(SHMSConfig(seed=5))
    space = extended_search_space()
    assert math.isfinite(result.best_score)
    assert result.best_params["adapter_forgetting"] in space["adapter_forgetting"]
    assert result.best_params["adapter_ridge"] in space["adapter_ridge"]
    assert isinstance(result.best_params["use_condition"], bool)
