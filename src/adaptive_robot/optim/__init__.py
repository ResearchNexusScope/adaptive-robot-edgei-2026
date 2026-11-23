"""Hyperparameter search algorithms."""

from .shms import (
    ADAPTER_CATEGORICAL_KEYS,
    AdapterSearchSetup,
    AdapterSurrogate,
    OptimizationResult,
    SHMSOptimizer,
    SurrogateTrace,
    adapter_search_setup,
    build_search_space,
    extended_search_space,
    infer_categorical_keys,
    legacy_search_space,
    make_adapter_evaluator,
    optimize_adapter,
)

__all__ = [
    "SHMSOptimizer",
    "OptimizationResult",
    "ADAPTER_CATEGORICAL_KEYS",
    "AdapterSearchSetup",
    "AdapterSurrogate",
    "SurrogateTrace",
    "adapter_search_setup",
    "build_search_space",
    "extended_search_space",
    "infer_categorical_keys",
    "legacy_search_space",
    "make_adapter_evaluator",
    "optimize_adapter",
]
