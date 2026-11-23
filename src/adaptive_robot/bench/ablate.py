"""Controlled ablations and stress tests for the terrain-adaptive stack (D-032).

Every number produced here comes from driving the real
:class:`~adaptive_robot.sim.gym.TerrainGym`. There are no paper figures, fitted
surrogates or placeholder tables. Machine-readable output always carries the
same ``status: simulated`` / ``not_experimental_data: true`` markers as
:mod:`adaptive_robot.bench.runner`.

What is reused from D-031
-------------------------
The paired episode protocol, the telemetry row builder, the aggregate and win
calculations and the pure-Python statistics all come from ``bench.runner``.
This module adds only the variant definitions, a small generic episode driver
that can swap the injected model/identifier, and three stress analyses.

Variants (one factor changed at a time from ``full``)
-----------------------------------------------------
``full``
    Real proposed stack: SHMS-selected NumpyLTCNet, real self-supervised ID,
    online adapter active, real DriveController path (``step(action=None)``).
``w/o online adaptation``
    Same selected LTC architecture and the same DriveController, but the online
    update is disabled. This is the D-030 ``StaticLTCBaseline`` reused honestly;
    its disclosed residuals still apply.
``w/o SHMS``
    Same LTC/adapter/ID/controller, but the default ``ModelConfig`` is injected
    instead of the SHMS-selected architecture.
``w/o LTC``
    Same selected sizes, adapter, ID and controller, but the recurrent LTC layer
    is replaced by a real feed-forward MLP of comparable parameter count.
``w/o self-supervised ID``
    Same LTC, adapter and controller, but the identifier is replaced by a
    constant-condition source. The adapter still runs; it receives no real
    terrain evidence.

Nothing in this module changes files owned by other D-IDs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..config import (
    DataConfig,
    ModelConfig,
    SHMSConfig,
    SimConfig,
    to_dict,
    with_overrides,
)
from ..core.model import NumpyLTCNet
from ..optim.shms import SHMSOptimizer, legacy_search_space
from ..sim.adaptive import speed_bias_target
from ..sim.gym import TerrainGym
from ..sim.protocol import TerrainCondition
from ..sim.terrains import TERRAIN_FAMILIES, make_terrain
from .runner import (
    AGGREGATE_METRICS,
    MIN_SIGN_TEST_NONZERO,
    PAIRED_METRICS,
    PROPOSED_METHOD,
    BenchmarkResult,
    BenchmarkRunner,
    _LIMITATIONS,
    _describe,
    _EPS,
    _sign_p_value,
)

# ---------------------------------------------------------------------------
# Variant names and protocol constants
# ---------------------------------------------------------------------------
FULL = "full"
WO_ONLINE_ADAPTATION = "w/o online adaptation"
WO_SHMS = "w/o SHMS"
WO_LTC = "w/o LTC"
WO_SELF_SUPERVISED_ID = "w/o self-supervised ID"

ABLATION_VARIANTS: Tuple[str, ...] = (
    FULL,
    WO_ONLINE_ADAPTATION,
    WO_SHMS,
    WO_LTC,
    WO_SELF_SUPERVISED_ID,
)

TRAIN_FAMILIES: Tuple[str, ...] = (
    "flat", "hills", "rubble", "soil", "steps", "gate",
)
HELD_OUT_FAMILY = "mixed"

# Default settings for the real, deterministic SHMS architecture selection.
# The default sizes are excluded from the integer dimensions so the searched
# architecture is always identifiable against the default-ModelConfig control.
# This is a documented experimental-control choice, not a fabricated result.
ARCHITECTURE_SETTINGS: Dict[str, Any] = {
    "seed": 42,
    "num_snails": 2,
    "iterations": 1,
    "epochs": 2,
    "samples_per_class": (24, 20),
}

# Widest gap between the LTC parameter count and the matched MLP count over
# every searchable ModelConfig combination. It is measured by the exhaustive
# shape search below, not assumed; a larger gap is rejected rather than shipped
# as a straw-man control.
MLP_PARAMETER_TOLERANCE = 2

_ABLATION_LIMITATIONS: Tuple[str, ...] = (
    "All ablations are simulated. They are not hardware, field or paper data.",
    "The SHMS-selected architecture is produced by a real, deterministic short "
    "search on the synthetic dataset in data.py. The default sizes are excluded "
    "from the integer search dimensions so the w/o SHMS control is identifiable; "
    "this is a controlled comparison, not a claim about every possible SHMS run.",
    "w/o online adaptation is the D-030 static-LTC control reused unchanged. Its "
    "noisy tilt, symmetric sector minima and action-interface re-clip residuals "
    "apply, so its gap to full cannot be attributed solely to adaptation.",
    "w/o LTC uses a feed-forward MLP matched on parameter count, not on training "
    "dynamics or recurrence. A gap bounds the value of the recurrent layer under "
    "this probe, not of LTC networks in general.",
    "w/o self-supervised ID feeds a constant zero TerrainCondition. It removes "
    "all real interaction evidence; it does not model a noisy or delayed identifier.",
    "There is no terrain-specific tuning anywhere in this pipeline: the SHMS "
    "architecture is selected on the terrain-independent data.py dataset and "
    "the adapter constants are fixed. 'mixed' is an additional designated "
    "evaluation family, not a split held back from a fit, and no learning "
    "curve or training-set claim follows from it.",
    "odom_noise is declared in SimConfig but has no consumer in the simulator. "
    "Its sweep rows are measured controls that are expected to stay unchanged; "
    "no effect is claimed or imputed for it.",
    "Paired tests are computed per comparison and are not corrected for "
    "multiplicity across variants, families, metrics or stress analyses.",
    "The mid-episode probe changes the hidden field directly through the gym's "
    "private handle. This is diagnostic instrumentation: the planner keeps its "
    "original start/goal and never receives the global height/soil arrays.",
)


# ---------------------------------------------------------------------------
# Real feed-forward control network for the w/o LTC ablation
# ---------------------------------------------------------------------------
def ltc_parameter_count(config: ModelConfig) -> int:
    """Count trainable scalars in a NumpyLTCNet with ``config``."""

    n, u = int(config.n_features), int(config.ltc_units)
    d1, d2 = int(config.dense1), int(config.dense2)
    return (
        n * u + u * u + u
        + u * d1 + d1
        + d1 * d2 + d2
        + d2 + 1
    )


def feedforward_parameter_count(n_features: int, hidden1: int, hidden2: int) -> int:
    """Count trainable scalars in the 8-to-H1-to-H2-to-1 feed-forward net."""

    n = int(n_features)
    h1, h2 = int(hidden1), int(hidden2)
    return n * h1 + h1 + h1 * h2 + h2 + h2 + 1


@lru_cache(maxsize=128)
def choose_feedforward_shape(
    n_features: int, target_parameters: int
) -> Tuple[int, int, int]:
    """Pick two hidden widths whose parameter count matches ``target``.

    The widths are searched up to 384 so the MLP can also match the large
    ``ltc_units=64`` architectures (up to 7297 parameters). Widths start at 8
    to avoid degenerate one-neuron layers. Over all 27 searchable
    ``(ltc_units, dense1, dense2)`` combinations the worst absolute gap is
    ``MLP_PARAMETER_TOLERANCE`` parameters; a larger gap raises instead of
    silently shipping an under-sized control. The result is cached because a
    fresh MLP is built for every ablation episode.
    """

    target = int(target_parameters)
    best: Optional[Tuple[int, int, int, int]] = None
    for hidden1 in range(8, 385):
        for hidden2 in range(4, 385):
            count = feedforward_parameter_count(n_features, hidden1, hidden2)
            gap = abs(count - target)
            candidate = (gap, hidden1, hidden2, count)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise RuntimeError("empty feed-forward shape search")
    gap, hidden1, hidden2, count = best
    if gap > MLP_PARAMETER_TOLERANCE:
        raise RuntimeError(
            "no parameter-matched feed-forward shape for %d parameters "
            "(closest %d, gap %d > %d)"
            % (target, count, gap, MLP_PARAMETER_TOLERANCE)
        )
    return hidden1, hidden2, count


class NumpyFeedForwardNet:
    """Real two-hidden-layer ReLU MLP used only by the ``w/o LTC`` ablation.

    It consumes the same eight normalised features as ``NumpyLTCNet`` and
    returns one bounded continuous scalar. It has no recurrence and no
    ``LTCLayer``.

    The adapter is deliberately NOT applied here. ``sim.robot.Beetlebot.step``
    calls ``model.predict(features)`` with one argument and the gym injects the
    adapter into ``DriveController.compute``, where the slow-down sign lives.
    ``NumpyLTCNet.predict`` also has an optional adapter branch, but it is not
    used by the gym either. Keeping a dead branch in this class would imply an
    effect that does not exist, so ``predict`` accepts only the feature array.
    """

    def __init__(
        self,
        config: ModelConfig,
        seed: int = 42,
        hidden1: Optional[int] = None,
        hidden2: Optional[int] = None,
    ) -> None:
        self.config = config
        target = ltc_parameter_count(config)
        if hidden1 is None or hidden2 is None:
            h1, h2, count = choose_feedforward_shape(int(config.n_features), target)
        else:
            h1, h2 = int(hidden1), int(hidden2)
            count = feedforward_parameter_count(int(config.n_features), h1, h2)
        self.hidden1 = h1
        self.hidden2 = h2
        self.parameter_count = count
        self.ltc_parameter_count = target
        rng = np.random.default_rng(int(seed))
        n = int(config.n_features)
        self.W1 = self._he(rng, n, h1)
        self.b1 = np.zeros(h1, dtype=float)
        self.W2 = self._he(rng, h1, h2)
        self.b2 = np.zeros(h2, dtype=float)
        self.W3 = self._he(rng, h2, 1)
        self.b3 = np.zeros(1, dtype=float)

    @staticmethod
    def _he(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
        return rng.normal(
            0.0, np.sqrt(2.0 / max(1, fan_in)), size=(fan_in, fan_out)
        )

    def predict(self, x: Any) -> np.ndarray:
        """Return one continuous output per feature row. No adapter branch."""

        array = np.asarray(x, dtype=float)
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2 or array.shape[1] != int(self.config.n_features):
            raise ValueError("expected rows of %d features" % self.config.n_features)
        hidden = np.maximum(array @ self.W1 + self.b1, 0.0)
        hidden = np.maximum(hidden @ self.W2 + self.b2, 0.0)
        return (hidden @ self.W3 + self.b3).reshape(-1)


# ---------------------------------------------------------------------------
# Real, deterministic SHMS architecture selection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArchitectureSelection:
    """Provenance of the selected LTC architecture (no result figures invented)."""

    config: ModelConfig
    best_params: Dict[str, Any]
    best_score: float
    evaluations: int
    search_space: Dict[str, Tuple[Any, ...]]

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly record of the selection."""

        return {
            "config": to_dict(self.config),
            "best_params": dict(self.best_params),
            "best_score": float(self.best_score),
            "evaluations": int(self.evaluations),
            "search_space": {k: list(v) for k, v in self.search_space.items()},
            "baseline_default_config": to_dict(ModelConfig()),
            "search_excludes_default_sizes": True,
            "status": "simulated",
        }


def _architecture_search_space() -> Dict[str, Tuple[Any, ...]]:
    """Legacy SHMS space with the unsearch default sizes removed."""

    space = legacy_search_space()
    defaults = ModelConfig()
    filtered: Dict[str, Tuple[Any, ...]] = {}
    for key, values in space.items():
        options = tuple(values)
        if key in ("ltc_units", "dense1", "dense2"):
            options = tuple(v for v in options if v != getattr(defaults, key))
        filtered[key] = options
    return filtered


def select_architecture(
    seed: Optional[int] = None,
    num_snails: int = 2,
    iterations: int = 1,
    epochs: int = 2,
    samples_per_class: Tuple[int, int] = (24, 20),
) -> ArchitectureSelection:
    """Run a real short SHMS search and return the selected ModelConfig.

    The evaluator trains a fresh NumpyLTCNet on a small deterministic dataset
    from ``data.py`` and returns held-out MSE. It is a real measurement of that
    synthetic task; it is not a surrogate table and not a paper result.
    """

    from ..data import generate_dataset, stratified_split

    seed_value = int(ARCHITECTURE_SETTINGS["seed"] if seed is None else seed)
    dataset = generate_dataset(
        DataConfig(samples_per_class=tuple(samples_per_class)), seed=seed_value
    )
    split = stratified_split(dataset, test_size=12, seed=seed_value)

    def evaluate(params: Mapping[str, Any]) -> float:
        cfg = ModelConfig.from_params(dict(params))
        model = NumpyLTCNet(cfg, seed=seed_value)
        model.fit(
            split.X_train,
            split.y_train,
            epochs=int(epochs),
            batch_size=16,
            validation_data=(split.X_test, split.y_test),
            seed=seed_value,
        )
        prediction = np.asarray(model.predict(split.X_test), dtype=float).reshape(-1)
        score = float(np.mean((prediction - split.y_test) ** 2))
        return score if math.isfinite(score) else float("inf")

    space = _architecture_search_space()
    optimizer = SHMSOptimizer(
        space,
        evaluate,
        SHMSConfig(seed=seed_value, num_snails=int(num_snails), iterations=int(iterations)),
    )
    result = optimizer.optimize()
    return ArchitectureSelection(
        config=ModelConfig.from_params(result.best_params),
        best_params=dict(result.best_params),
        best_score=float(result.best_score),
        evaluations=int(result.evaluations),
        search_space={k: tuple(v) for k, v in space.items()},
    )


# ---------------------------------------------------------------------------
# Evidence-free identifier and static-LTC carrier (real control objects)
# ---------------------------------------------------------------------------
class ConstantTerrainIdentifier:
    """Constant-condition source used only by ``w/o self-supervised ID``.

    It deliberately ignores interaction observations. The online adapter still
    runs on every control step (the gym advances it), but it receives no real
    terrain evidence, which is exactly the factor this control isolates.
    """

    name = "constant_condition"

    def __init__(self, condition: Optional[TerrainCondition] = None) -> None:
        self.condition = condition if condition is not None else TerrainCondition()

    def update(self, observation: Any) -> TerrainCondition:
        """Ignore the observation and republish the fixed condition."""

        return self.condition

    def reset(self) -> TerrainCondition:
        """Return the same fixed condition (the object is stateless)."""

        return self.condition


class _StaticLTCWithArchitecture:
    """Static-LTC control with the selected architecture reseeded per episode.

    It subclasses no owned file. It only overrides model construction on
    ``reset`` so the online-adaptation ablation uses the same LTC sizes as
    ``full``; all decision logic stays in the D-030 ``StaticLTCBaseline``.
    """

    def __init__(self, architecture: ModelConfig, config: SimConfig) -> None:
        from ..baselines import StaticLTCBaseline

        self._architecture = architecture
        self._delegate = StaticLTCBaseline(config=config)
        self.name = self._delegate.name
        self.algorithm = self._delegate.algorithm

    def reset(self, seed: int, family: str) -> None:
        """Reset the delegate and rebuild its frozen model with this seed."""

        self._delegate.reset(seed, family)
        self._delegate.model = NumpyLTCNet(self._architecture, seed=int(seed))

    def act(self, observation: Any, info: Optional[Mapping[str, Any]] = None):
        """Delegate the action unchanged to the D-030 baseline."""

        return self._delegate.act(observation, info)


# ---------------------------------------------------------------------------
# Main ablation runner
# ---------------------------------------------------------------------------
class AblationRunner:
    """Run each one-factor variant through the same paired gym protocol."""

    def __init__(
        self,
        config: SimConfig,
        families: Optional[Iterable[str]] = None,
        seeds: Optional[Iterable[int]] = None,
        variants: Iterable[str] = ABLATION_VARIANTS,
        architecture: Optional[ModelConfig] = None,
        selection: Optional[ArchitectureSelection] = None,
    ) -> None:
        self.config = config
        if isinstance(families, str):
            families = (families,)
        self.families = (
            tuple(str(f) for f in families)
            if families is not None else TRAIN_FAMILIES
        )
        if not self.families:
            raise ValueError("at least one terrain family is required")
        unknown = [f for f in self.families if f not in TERRAIN_FAMILIES]
        if unknown:
            raise ValueError("unknown terrain families: %s" % ", ".join(unknown))

        self._seed_base = int(config.seed)
        if isinstance(seeds, int):
            self._seed_base = int(seeds)
            self.seeds = None
        else:
            self.seeds = tuple(int(s) for s in seeds) if seeds is not None else None

        self.variants = tuple(dict.fromkeys(str(v) for v in variants))
        bad = [v for v in self.variants if v not in ABLATION_VARIANTS]
        if bad:
            raise ValueError("unknown ablation variants: %s" % ", ".join(bad))

        if selection is None and architecture is None:
            selection = select_architecture(**ARCHITECTURE_SETTINGS)
        self.selection = selection
        self.architecture = architecture if architecture is not None else selection.config

    # --------------------------------------------------------------- helpers
    def _resolve_seeds(self, episodes_per_cell: int) -> Tuple[int, ...]:
        n = int(episodes_per_cell)
        if n < 1:
            raise ValueError("episodes_per_cell must be at least 1")
        if self.seeds is None:
            return tuple(self._seed_base + i for i in range(n))
        if len(self.seeds) != n:
            raise ValueError(
                "episodes_per_cell (%d) must match len(seeds) (%d)"
                % (n, len(self.seeds))
            )
        return self.seeds

    def _architecture_for(self, variant: str) -> ModelConfig:
        """Return the architecture injected for one variant."""

        if variant == WO_SHMS:
            return ModelConfig()
        return self.architecture

    def _model_factory(self, variant: str, architecture: ModelConfig):
        """Build a deterministic model factory for the gym's ``model`` slot."""

        if variant == WO_LTC:
            return lambda _cfg, seed: NumpyFeedForwardNet(architecture, seed=int(seed))
        return lambda _cfg, seed: NumpyLTCNet(architecture, seed=int(seed))

    @staticmethod
    def _run_variant_episode(
        gym: TerrainGym,
        seed: int,
        family: str,
        variant: str,
        config: SimConfig,
        architecture: ModelConfig,
    ) -> Dict[str, Any]:
        """Drive one real episode for one variant and return its telemetry row."""

        observation = gym.reset(seed=seed, family=family)
        if variant == WO_SELF_SUPERVISED_ID:
            gym.terrain_id = ConstantTerrainIdentifier()

        static_controller = None
        if variant == WO_ONLINE_ADAPTATION:
            static_controller = _StaticLTCWithArchitecture(architecture, gym.config)
            static_controller.reset(seed, family)
            # The gym still computes a network prediction each step, but the
            # action override bypasses DriveController; the adapter therefore
            # has no effect on the wheel commands in this control.

        info: Dict[str, Any] = {}
        for _ in range(int(config.max_steps)):
            action = (
                None if static_controller is None
                else static_controller.act(observation, info)
            )
            observation, _reward, terminated, truncated, info = gym.step(action)
            if terminated or truncated:
                break
        if not info:
            raise RuntimeError("episode produced no telemetry; check max_steps >= 1")
        return BenchmarkRunner._episode_row(
            family, seed, variant, False, gym, info, config
        )

    @staticmethod
    def _paired_tests(
        episodes: Sequence[Dict[str, Any]],
        families: Sequence[str],
        ablations: Sequence[str],
    ) -> List[Dict[str, Any]]:
        """Paired full-minus-ablation tests using the D-031 statistics."""

        lookup = {
            (row["family"], row["seed"], row["method"]): row
            for row in episodes
        }
        records: List[Dict[str, Any]] = []
        for ablation in ablations:
            for metric in PAIRED_METRICS:
                for scope in ("overall",) + tuple(families):
                    scope_families = families if scope == "overall" else (scope,)
                    diffs: List[float] = []
                    for family in scope_families:
                        for row in episodes:
                            if row["family"] != family or row["method"] != FULL:
                                continue
                            other = lookup.get((family, row["seed"], ablation))
                            if other is not None:
                                diffs.append(float(row[metric]) - float(other[metric]))
                    stats = _describe(diffs)
                    nonzero = [
                        d for d in diffs
                        if math.isfinite(d) and abs(d) > _EPS
                    ]
                    positive = sum(1 for d in nonzero if d > 0.0)
                    negative = sum(1 for d in nonzero if d < 0.0)
                    p_value = _sign_p_value(positive, negative)
                    computable = (
                        p_value is not None
                        and len(nonzero) >= MIN_SIGN_TEST_NONZERO
                    )
                    if p_value is None:
                        note = (
                            "no nonzero paired differences: sign-test p-value "
                            "withheld (not computable)"
                        )
                    elif not computable:
                        note = (
                            "too few nonzero paired differences (%d < %d): "
                            "p-value withheld rather than fabricated"
                            % (len(nonzero), MIN_SIGN_TEST_NONZERO)
                        )
                    else:
                        note = "exact two-sided binomial sign test, H0: P(diff>0)=0.5"
                    if stats["n"] < 2:
                        note += "; paired interval also withheld (n<2)"
                    records.append({
                        "baseline": str(ablation),
                        "metric": str(metric),
                        "scope": str(scope),
                        "direction": "full_minus_ablation",
                        "n_pairs": int(stats["n"]),
                        "n_nonzero": int(len(nonzero)),
                        "n_positive": int(positive),
                        "n_negative": int(negative),
                        "mean_difference": stats["mean"],
                        "se": stats["se"],
                        "ci95_low": stats["ci95_low"],
                        "ci95_high": stats["ci95_high"],
                        "ci95": stats["ci95"],
                        "ci_method": stats["ci_method"],
                        "test": "exact_sign_test",
                        "p_value": float(p_value) if computable else None,
                        "sign_test_p": float(p_value) if computable else None,
                        "computable": bool(computable),
                        "note": note,
                    })
        return records

    # ------------------------------------------------------------------- main
    def run(
        self,
        episodes_per_cell: int,
        max_steps: Optional[int] = None,
    ) -> BenchmarkResult:
        """Execute the paired ablation run and return a measured result."""

        seeds = self._resolve_seeds(episodes_per_cell)
        config = (
            self.config
            if max_steps is None
            else with_overrides(self.config, max_steps=max_steps)
        )
        if int(config.max_steps) < 1:
            raise ValueError("config.max_steps must be at least 1")

        episodes: List[Dict[str, Any]] = []
        for family in self.families:
            for seed in seeds:
                for variant in self.variants:
                    architecture = self._architecture_for(variant)
                    factory = self._model_factory(variant, architecture)
                    # A fresh gym per (cell, variant) so each variant can inject
                    # its own model. All are reset with the identical seed, so
                    # terrain, sensors and robot streams stay paired.
                    gym = TerrainGym(config, family, model=factory)
                    episodes.append(
                        self._run_variant_episode(
                            gym, seed, family, variant, config, architecture
                        )
                    )

        aggregates = BenchmarkRunner._aggregate_episodes(
            episodes, self.families, self.variants
        )
        ablations = [v for v in self.variants if v != FULL]
        paired = self._paired_tests(episodes, self.families, ablations)
        wins = BenchmarkRunner._wins(aggregates, self.families, self.variants)

        variants_meta: Dict[str, Any] = {}
        for variant in self.variants:
            architecture = self._architecture_for(variant)
            variants_meta[variant] = {
                "isolates": _VARIANT_ISOLATES[variant],
                "architecture": to_dict(architecture),
                "model_kind": (
                    "feedforward_mlp" if variant == WO_LTC else "ltc_recurrent"
                ),
                "adapter_in_control_loop": variant != WO_ONLINE_ADAPTATION,
                "real_self_supervised_id": variant != WO_SELF_SUPERVISED_ID,
                "parameter_count": (
                    NumpyFeedForwardNet(architecture).parameter_count
                    if variant == WO_LTC
                    else ltc_parameter_count(architecture)
                ),
            }

        methods_meta: Dict[str, Any] = {
            "proposed": FULL,
            "fair": list(self.variants),
            "privileged": [],
            "order": list(self.variants),
            "proposed_action": (
                "TerrainGym.step(action=None) with the selected NumpyLTCNet, "
                "real self-supervised condition and the online adapter"
            ),
            "baseline_action": (
                "one-factor ablation controllers described in design.variants"
            ),
            "config_injection": {
                "static_ltc_config": "gym.config (actual SimConfig used by TerrainGym)",
                "injected": WO_ONLINE_ADAPTATION in self.variants,
            },
        }

        design: Dict[str, Any] = {
            "protocol": (
                "For every (family, seed) cell and every variant a fresh "
                "TerrainGym is constructed and reset with the identical seed. "
                "Only the one documented factor is changed; all telemetry is "
                "read from the gym and its final info dict."
            ),
            "variants": variants_meta,
            "architecture_selection": (
                self.selection.as_dict() if self.selection is not None
                else {"source": "caller_supplied", "config": to_dict(self.architecture)}
            ),
            "episodes_per_cell": int(episodes_per_cell),
            "seeds": "explicit constructor seeds, else config.seed + i",
            "statistics": (
                "Per (variant, family): mean, sample standard error and 95% "
                "Student-t interval. Paired comparisons use per-cell "
                "full-minus-ablation differences with their own interval. "
                "Non-finite values are excluded from a statistic and reported "
                "as null per episode; they are never replaced by a guess."
            ),
            "significance": (
                "Exact two-sided binomial sign test on paired differences; "
                "p-values are withheld unless at least %d nonzero pairs exist."
                % MIN_SIGN_TEST_NONZERO
            ),
            "minimum_sign_test_nonzero_pairs": MIN_SIGN_TEST_NONZERO,
            "ci_method": "student_t_incomplete_beta (pure Python)",
            "fair_set": "all ablation variants; no privileged method is included",
            "time_s": "executed steps * config.dt (simulated control time)",
            "spl": "success * straight_line_start_goal / max(commanded_travel, reference)",
            "status": "simulated",
        }
        return BenchmarkResult(
            config=config,
            families=self.families,
            seeds=seeds,
            methods=methods_meta,
            episodes=episodes,
            aggregates=aggregates,
            paired_tests=paired,
            wins=wins,
            design=design,
            limitations=tuple(_LIMITATIONS) + _ABLATION_LIMITATIONS,
        )


_VARIANT_ISOLATES: Dict[str, str] = {
    FULL: "Reference: selected LTC + real ID + online adaptation + SHMS search.",
    WO_ONLINE_ADAPTATION: "Online adapter contribution (D-030 static-LTC control).",
    WO_SHMS: "Architecture selection by SHMS (default ModelConfig substituted).",
    WO_LTC: "Recurrent LTC layer (feed-forward MLP of comparable size substituted).",
    WO_SELF_SUPERVISED_ID: "Real interaction evidence (constant condition substituted).",
}


# ---------------------------------------------------------------------------
# Mid-episode terrain-change adaptation probe
# ---------------------------------------------------------------------------
@dataclass
class AdaptationResult:
    """Measured before/after telemetry for a real mid-episode field swap."""

    config: SimConfig
    families: Tuple[str, ...]
    seeds: Tuple[int, ...]
    change_steps: Tuple[int, ...]
    change_family_sequence: Tuple[str, ...]
    threshold: float
    settle_window: int
    traces: List[Dict[str, Any]] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    design: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly copy with explicit simulation provenance."""

        return {
            "schema_version": 1,
            "status": "simulated",
            "not_experimental_data": True,
            "config": to_dict(self.config),
            "families": list(self.families),
            "seeds": list(self.seeds),
            "change_steps": list(self.change_steps),
            "change_family_sequence": list(self.change_family_sequence),
            "threshold": float(self.threshold),
            "settle_window": int(self.settle_window),
            "traces": self.traces,
            "summary": self.summary,
            "design": self.design,
            "limitations": list(_ABLATION_LIMITATIONS),
        }


def _condition_from_info(info: Mapping[str, Any]) -> TerrainCondition:
    """Rebuild a TerrainCondition from the gym's whitelisted condition dict."""

    values = dict(info.get("condition") or {})
    return TerrainCondition(**{
        key: float(values.get(key, 0.0))
        for key in TerrainCondition().names
    })


def _condition_vector(info: Mapping[str, Any]) -> List[float]:
    """Return the six bounded condition components as plain floats."""

    return [float(v) for v in _condition_from_info(info).as_vector()]


def _window_stats(
    rows: Sequence[Dict[str, Any]], start: int, end: int
) -> Dict[str, Any]:
    """Mean adapter/target error, condition norm, bias and realized speed."""

    window = [r for r in rows if start <= int(r["step"]) < end]
    if not window:
        return {
            "n": 0, "mean_error": None, "mean_condition_norm": None,
            "mean_bias": None, "mean_speed": None,
        }
    return {
        "n": len(window),
        "mean_error": float(np.mean([r["error"] for r in window])),
        "mean_condition_norm": float(np.mean([r["condition_norm"] for r in window])),
        "mean_bias": float(np.mean([r["adapter_bias"] for r in window])),
        "mean_speed": float(np.mean([r["realized_speed"] for r in window])),
    }


def run_mid_episode_adaptation(
    config: SimConfig,
    families: Iterable[str] = ("hills",),
    seeds: Iterable[int] = (11,),
    change_steps: Iterable[int] = (20,),
    change_family_sequence: Iterable[str] = ("soil",),
    threshold: float = 0.05,
    settle_window: int = 8,
    architecture: Optional[ModelConfig] = None,
    with_control: bool = True,
) -> AdaptationResult:
    """Drive real episodes whose hidden terrain field changes mid-run.

    The swap is performed by assigning a freshly generated ``TerrainField`` to
    ``gym._terrain`` at the documented step. The planner's world, start, goal
    and path are untouched; no height/soil array, seed or family label is
    written into the observation or info. The robot only perceives the change
    through its sensors, and the self-supervised identifier updates the
    condition from those interaction residuals.

    Recovery evidence is reported from measured quantities: the adapter bias
    ``b``, its self-supervised target ``T = speed_bias_target(condition)`` and
    the absolute tracking error ``|b - T|`` before and after each change, plus
    the realized wheel speed ``delta(distance_travelled)/dt``. A second track
    with a constant identifier shows what happens when the same physical change
    is not observed by the ID.
    """

    fams = tuple(str(f) for f in families)
    seed_tuple = tuple(int(s) for s in seeds)
    steps = tuple(int(s) for s in change_steps)
    targets = tuple(str(f) for f in change_family_sequence)
    if not steps or len(steps) != len(targets):
        raise ValueError("change_steps and change_family_sequence must match and be nonempty")
    if any(f not in TERRAIN_FAMILIES for f in targets):
        raise ValueError("unknown change family")
    if settle_window < 1:
        raise ValueError("settle_window must be at least 1")
    if architecture is None:
        architecture = select_architecture(**ARCHITECTURE_SETTINGS).config

    tracks = [FULL]
    if with_control:
        tracks.append(WO_SELF_SUPERVISED_ID)
    # The constant-ID track pins condition, target and bias to zero, so its
    # abs(bias - target) error is zero by construction. It is a no-signal
    # control, not a controller that tracks better than the real ID.
    structural_error_tracks = {WO_SELF_SUPERVISED_ID} if with_control else set()

    traces: List[Dict[str, Any]] = []
    for family in fams:
        for seed in seed_tuple:
            for track in tracks:
                gym = TerrainGym(
                    config, family,
                    model=lambda _cfg, seed: NumpyLTCNet(architecture, seed=int(seed)),
                )
                gym.reset(seed=seed, family=family)
                if track == WO_SELF_SUPERVISED_ID:
                    gym.terrain_id = ConstantTerrainIdentifier()

                change_map = dict(zip(steps, targets))
                active_family = family
                rows: List[Dict[str, Any]] = []
                previous_distance = float(gym.bot.distance_travelled)
                info: Dict[str, Any] = {}
                for step_index in range(int(config.max_steps)):
                    if step_index in change_map:
                        active_family = change_map[step_index]
                        # Injected through the gym's private field handle only.
                        gym._terrain = make_terrain(active_family, gym._cfg)
                    _obs, _reward, terminated, truncated, info = gym.step(None)
                    condition = _condition_from_info(info)
                    bias = float(info.get("adapter_bias", 0.0))
                    target = float(speed_bias_target(condition))
                    vector = np.asarray(condition.as_vector(), dtype=float)
                    distance = float(gym.bot.distance_travelled)
                    realized_speed = (distance - previous_distance) / float(config.dt)
                    previous_distance = distance
                    rows.append({
                        "step": int(step_index + 1),
                        "injected_family": active_family,
                        "adapter_bias": bias,
                        "target": target,
                        "error": abs(bias - target),
                        "condition_norm": float(np.linalg.norm(vector)),
                        "realized_speed": float(realized_speed),
                        "condition": [float(v) for v in vector],
                    })
                    if terminated or truncated:
                        break

                events: List[Dict[str, Any]] = []
                for change_step, change_family in zip(steps, targets):
                    boundary = int(change_step + 1)
                    pre = _window_stats(rows, boundary - settle_window, boundary)
                    post = _window_stats(rows, boundary, boundary + settle_window)
                    late_start = max(boundary + settle_window, len(rows) - settle_window)
                    late = _window_stats(rows, late_start, len(rows) + 1)
                    recovered_step: Optional[int] = None
                    for row in rows:
                        idx = int(row["step"])
                        if idx < boundary:
                            continue
                        horizon = [r for r in rows if idx <= int(r["step"]) < idx + settle_window]
                        if len(horizon) == settle_window and all(
                            float(r["error"]) <= float(threshold) for r in horizon
                        ):
                            recovered_step = idx
                            break
                    pre_vector = [
                        float(np.mean([r["condition"][i] for r in rows
                                       if boundary - settle_window <= int(r["step"]) < boundary]))
                        for i in range(6)
                    ] if pre["n"] else [0.0] * 6
                    post_vector = [
                        float(np.mean([r["condition"][i] for r in rows
                                       if boundary <= int(r["step"]) < boundary + settle_window]))
                        for i in range(6)
                    ] if post["n"] else [0.0] * 6
                    events.append({
                        "change_step": int(change_step),
                        "injected_family": str(change_family),
                        "pre": pre,
                        "post": post,
                        "late": late,
                        "steps_to_error_threshold": recovered_step,
                        "condition_delta_norm": float(
                            np.linalg.norm(np.asarray(post_vector) - np.asarray(pre_vector))
                        ),
                    })

                traces.append({
                    "track": track,
                    "family": family,
                    "seed": seed,
                    "steps_recorded": len(rows),
                    "events": events,
                    "step_trace": rows,
                    "first_condition": rows[0]["condition"] if rows else [0.0] * 6,
                    "last_condition": rows[-1]["condition"] if rows else [0.0] * 6,
                })

    summary: Dict[str, Any] = {}
    for track in tracks:
        track_traces = [t for t in traces if t["track"] == track]
        events = [e for t in track_traces for e in t["events"]]
        summary[track] = {
            "n_events": len(events),
            "mean_condition_delta_norm": _describe(
                [e["condition_delta_norm"] for e in events]
            ),
            "pre_error": _describe(
                [e["pre"]["mean_error"] for e in events if e["pre"]["mean_error"] is not None]
            ),
            "post_error": _describe(
                [e["post"]["mean_error"] for e in events if e["post"]["mean_error"] is not None]
            ),
            "late_error": _describe(
                [e["late"]["mean_error"] for e in events if e["late"]["mean_error"] is not None]
            ),
            "pre_speed": _describe(
                [e["pre"]["mean_speed"] for e in events if e["pre"]["mean_speed"] is not None]
            ),
            "post_speed": _describe(
                [e["post"]["mean_speed"] for e in events if e["post"]["mean_speed"] is not None]
            ),
            "steps_to_error_threshold": [
                e["steps_to_error_threshold"] for e in events
            ],
            "error_is_structural": track in structural_error_tracks,
        }

    design: Dict[str, Any] = {
        "protocol": (
            "A real TerrainGym episode is stepped with action=None. At each "
            "documented step the private _terrain field is replaced by a freshly "
            "generated field from the change family. The planner, start, goal "
            "and path are never changed and no global terrain data enters the "
            "observation or info. This is diagnostic instrumentation of the gym, "
            "not a privileged input to the controller."
        ),
        "tracks": {
            FULL: "real self-supervised identifier and active adapter",
            WO_SELF_SUPERVISED_ID: "constant condition, adapter still runs",
        },
        "error_definition": "abs(adapter_bias - speed_bias_target(condition))",
        "speed_definition": "delta(bot.distance_travelled) / config.dt",
        "control_track_note": (
            "The constant-ID track holds condition, target and bias at zero, "
            "so its tracking error is structurally zero and carries no signal. "
            "Use condition_delta_norm and the pre/post condition and speed "
            "contrast as the primary control comparison, not its error row."
        ),
        "primary_control_contrast": "condition_delta_norm",
        "status": "simulated",
    }
    return AdaptationResult(
        config=config,
        families=fams,
        seeds=seed_tuple,
        change_steps=steps,
        change_family_sequence=targets,
        threshold=float(threshold),
        settle_window=int(settle_window),
        traces=traces,
        summary=summary,
        design=design,
    )


# ---------------------------------------------------------------------------
# Additional-family evaluation (uses the D-031 paired API directly)
# ---------------------------------------------------------------------------
def run_heldout_generalization(
    config: SimConfig,
    families: Iterable[str] = TRAIN_FAMILIES,
    heldout_family: str = HELD_OUT_FAMILY,
    seeds: Iterable[int] = (11, 12, 13),
    methods: Optional[Iterable[str]] = None,
) -> BenchmarkResult:
    """Evaluate on an additional designated family with the paired runner.

    This pipeline performs NO terrain-specific tuning: the SHMS architecture is
    selected on the terrain-independent synthetic dataset in ``data.py`` and
    the adapter constants are fixed. ``families`` are simply the other families
    covered by the main suite, listed for context; they are not a training or
    tuning set. ``heldout_family`` is an extra evaluation family (``mixed`` in
    the published configuration), not a split held back from a fit.
    """

    others = tuple(str(f) for f in families)
    held = str(heldout_family)
    if held in others:
        raise ValueError("designated evaluation family must not be listed among the other suite families")
    if held not in TERRAIN_FAMILIES:
        raise ValueError("unknown evaluation family: %s" % held)

    result = BenchmarkRunner(
        config, families=(held,), seeds=seeds, methods=methods
    ).run(len(tuple(int(s) for s in seeds)))
    result.design["heldout_protocol"] = {
        "other_suite_families": list(others),
        "heldout_family": held,
        "designated_evaluation_family": held,
        "terrain_specific_tuning_performed": False,
        "retrained_per_family": False,
        "note": (
            "No terrain-specific tuning exists in this pipeline: architecture "
            "selection uses the terrain-independent data.py dataset and the "
            "adapter constants are fixed. 'mixed' is an additional designated "
            "evaluation family, not a split held back from a training run."
        ),
    }
    result.design["limitations_addendum"] = list(_ABLATION_LIMITATIONS)
    return result


# ---------------------------------------------------------------------------
# Sensor-noise sweep
# ---------------------------------------------------------------------------
@dataclass
class NoiseSweepResult:
    """Measured aggregate metrics for each real SimConfig noise grid point."""

    config: SimConfig
    families: Tuple[str, ...]
    seeds: Tuple[int, ...]
    grid: List[Dict[str, float]]
    records: List[Dict[str, Any]] = field(default_factory=list)
    design: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly copy with explicit simulation provenance."""

        return {
            "schema_version": 1,
            "status": "simulated",
            "not_experimental_data": True,
            "base_config": to_dict(self.config),
            "families": list(self.families),
            "seeds": list(self.seeds),
            "grid": [dict(row) for row in self.grid],
            "records": self.records,
            "design": self.design,
            "limitations": list(_ABLATION_LIMITATIONS),
        }


def run_noise_sweep(
    config: SimConfig,
    grid: Iterable[Mapping[str, float]],
    families: Iterable[str] = ("hills",),
    seeds: Iterable[int] = (11, 12),
    methods: Optional[Iterable[str]] = None,
) -> NoiseSweepResult:
    """Run paired benchmarks at each noise grid point and record real deltas."""

    points = [dict(row) for row in grid]
    allowed = {"lidar_noise", "odom_noise", "imu_noise"}
    for point in points:
        unknown = set(point) - allowed
        if unknown:
            raise ValueError("unknown noise fields: %s" % ", ".join(sorted(unknown)))

    fams = tuple(str(f) for f in families)
    seed_tuple = tuple(int(s) for s in seeds)
    records: List[Dict[str, Any]] = []
    for point in points:
        point_config = with_overrides(config, **point)
        result = BenchmarkRunner(
            point_config, families=fams, seeds=seed_tuple, methods=methods
        ).run(len(seed_tuple))
        metrics: Dict[str, Any] = {}
        for method in result.methods.get("fair", []):
            overall = result.aggregates["fair"][method]["overall"]
            metrics[method] = {
                name: overall[name] for name in AGGREGATE_METRICS
            }
        records.append({
            "noise": {key: float(point[key]) for key in allowed if key in point},
            "effective_config": {
                "lidar_noise": float(point_config.lidar_noise),
                "odom_noise": float(point_config.odom_noise),
                "imu_noise": float(point_config.imu_noise),
            },
            "metrics": metrics,
        })

    design: Dict[str, Any] = {
        "protocol": (
            "Each grid point is a real SimConfig override. The unmodified "
            "BenchmarkRunner runs the paired protocol on the same families and "
            "seeds at every point; recorded metrics are its own aggregates."
        ),
        "odom_noise_caveat": (
            "SimConfig.odom_noise has no consumer in this simulator. Its sweep "
            "rows are measured controls and are expected to be unchanged; no "
            "effect is claimed for it."
        ),
        "status": "simulated",
    }
    return NoiseSweepResult(
        config=config,
        families=fams,
        seeds=seed_tuple,
        grid=points,
        records=records,
        design=design,
    )


# ---------------------------------------------------------------------------
# Bundle and report writers
# ---------------------------------------------------------------------------
@dataclass
class AblationStudy:
    """All D-032 analyses in one machine-readable bundle."""

    main: BenchmarkResult
    adaptation: AdaptationResult
    heldout: BenchmarkResult
    noise: NoiseSweepResult
    config: SimConfig = field(default_factory=SimConfig)

    def as_dict(self) -> Dict[str, Any]:
        """Return a single JSON-friendly study payload."""

        return {
            "schema_version": 1,
            "status": "simulated",
            "not_experimental_data": True,
            "benchmark": self.main.as_dict(),
            "adaptation": self.adaptation.as_dict(),
            "heldout": self.heldout.as_dict(),
            "noise_sweep": self.noise.as_dict(),
            "limitations": list(self.main.limitations),
        }


def write_ablation_json(study: AblationStudy, path: Path | str) -> Path:
    """Write the strict JSON study payload and return its path."""

    from .report import _json_safe
    import json

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(_json_safe(study.as_dict()), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return destination


def _markdown_stat(stats: Mapping[str, Any]) -> str:
    """Format one D-031 describe record for a Markdown cell."""

    mean = stats.get("mean")
    if mean is None:
        return "n/a"
    low, high = stats.get("ci95_low"), stats.get("ci95_high")
    if low is None or high is None:
        return "%.4f (CI n/a; n=%s)" % (float(mean), stats.get("n"))
    return "%.4f [%.4f, %.4f]" % (float(mean), float(low), float(high))


def write_ablation_report(study: AblationStudy, path: Path | str) -> Path:
    """Write a human-readable Markdown report for the whole study."""

    from .report import _table

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    main = study.main
    lines: List[str] = []

    lines.append("# Ablation and stress-test benchmark report")
    lines.append("")
    lines.append("**Status: simulated (not experimental data).** All numbers come "
                 "from the deterministic TerrainGym simulator, not hardware trials, "
                 "not the published paper and not the legacy six-scenario emulation.")
    lines.append("")
    lines.append("**Not experimental data: true.** These figures describe this "
                 "codebase's controller pipeline only.")
    lines.append("")

    lines.append("## Paired protocol")
    lines.append("")
    lines.append(main.design.get("protocol", ""))
    lines.append("")
    lines.append("- Families: %s" % ", ".join(main.families))
    lines.append("- Paired seeds: %s" % ", ".join(str(s) for s in main.seeds))
    lines.append("- Episodes per cell: %s" % main.design.get("episodes_per_cell", "n/a"))
    lines.append("- Per-cell control steps: %s" % main.config.max_steps)
    lines.append("")

    lines.append("## Variants and what each isolates")
    lines.append("")
    variant_rows = []
    for name, meta in main.design.get("variants", {}).items():
        variant_rows.append([
            name,
            meta["isolates"],
            meta["model_kind"],
            "yes" if meta["adapter_in_control_loop"] else "no",
            "yes" if meta["real_self_supervised_id"] else "no",
            meta["parameter_count"],
        ])
    _table(
        lines,
        ["variant", "isolates", "model", "adapter", "real ID", "parameters"],
        variant_rows,
    )

    lines.append("## Architecture selection provenance")
    lines.append("")
    selection = main.design.get("architecture_selection", {})
    lines.append("- Best params: %s" % selection.get("best_params", "n/a"))
    lines.append("- Selection score (synthetic held-out MSE): %s" % selection.get("best_score", "n/a"))
    lines.append("- SHMS evaluations: %s" % selection.get("evaluations", "n/a"))
    lines.append("- Default sizes excluded from integer search dimensions: %s"
                 % selection.get("search_excludes_default_sizes", "n/a"))
    lines.append("")

    lines.append("## Paired results (full minus ablation)")
    lines.append("")
    lines.append("Positive differences favour `full`. `p` is an exact two-sided "
                 "paired sign test; `n/a` means the test was not computed (too few "
                 "nonzero pairs), never that p = 1 was fabricated.")
    lines.append("")
    paired_rows = []
    for test in main.paired_tests:
        paired_rows.append([
            test["baseline"], test["metric"], test["scope"], test["n_pairs"],
            _markdown_stat({
                "mean": test["mean_difference"],
                "ci95_low": test["ci95_low"],
                "ci95_high": test["ci95_high"],
                "n": test["n_pairs"],
            }),
            "%.4f" % test["p_value"] if test["computable"] else "n/a",
            test["note"],
        ])
    _table(
        lines,
        ["ablation", "metric", "scope", "n_pairs", "mean diff [95% CI]", "p", "note"],
        paired_rows,
    )

    lines.append("## Mid-episode terrain-change adaptation")
    lines.append("")
    lines.append(study.adaptation.design.get("protocol", ""))
    lines.append("")
    lines.append(study.adaptation.design.get("control_track_note", ""))
    lines.append("")
    adaptation_rows = []
    for track, summary in study.adaptation.summary.items():
        label = track + (" (NO SIGNAL: error zero by construction)"
                         if summary.get("error_is_structural") else "")
        adaptation_rows.append([
            label, "condition_delta_norm",
            summary["mean_condition_delta_norm"]["n"],
            _markdown_stat(summary["mean_condition_delta_norm"]),
        ])
        for key in ("pre_error", "post_error", "late_error", "pre_speed", "post_speed"):
            adaptation_rows.append([
                label, key, summary[key]["n"], _markdown_stat(summary[key]),
            ])
    _table(lines, ["track", "quantity", "n events", "mean [95% CI]"], adaptation_rows)
    lines.append("`condition_delta_norm` is the primary real contrast between "
                 "the tracks. Error rows for the no-signal control are printed "
                 "for completeness only and are not evidence of better tracking. "
                 "Per-event condition deltas and steps-to-threshold are in "
                 "`traces` in the JSON payload.")
    lines.append("")

    lines.append("## Additional-family evaluation (`mixed`)")
    lines.append("")
    heldout = study.heldout.design.get("heldout_protocol", {})
    lines.append("- Other suite families: %s"
                 % ", ".join(heldout.get("other_suite_families", [])))
    lines.append("- Designated evaluation family: %s"
                 % heldout.get("heldout_family", "n/a"))
    lines.append("- Terrain-specific tuning performed: %s"
                 % heldout.get("terrain_specific_tuning_performed", "n/a"))
    lines.append("- Retrained per family: %s" % heldout.get("retrained_per_family", "n/a"))
    lines.append("")
    heldout_rows = []
    for method in study.heldout.methods.get("fair", []):
        group = study.heldout.aggregates["fair"][method]["overall"]
        heldout_rows.append([
            method, group["success"]["n"],
            _markdown_stat(group["success"]), _markdown_stat(group["spl"]),
            _markdown_stat(group["time_s"]), _markdown_stat(group["collisions"]),
        ])
    _table(
        lines,
        ["method", "n", "success", "SPL", "time_s", "collisions"],
        heldout_rows,
    )

    lines.append("## Sensor-noise sweep")
    lines.append("")
    lines.append(study.noise.design.get("odom_noise_caveat", ""))
    lines.append("")
    noise_rows = []
    for record in study.noise.records:
        noise = record["noise"]
        proposed = record["metrics"].get(PROPOSED_METHOD, {})
        noise_rows.append([
            noise.get("lidar_noise", 0.0),
            noise.get("odom_noise", 0.0),
            noise.get("imu_noise", 0.0),
            _markdown_stat(proposed.get("success", {})),
            _markdown_stat(proposed.get("spl", {})),
            _markdown_stat(proposed.get("collisions", {})),
            _markdown_stat(proposed.get("adapter_bias", {})),
        ])
    _table(
        lines,
        ["lidar_noise", "odom_noise", "imu_noise", "success", "SPL", "collisions", "adapter_bias"],
        noise_rows,
    )

    lines.append("## Limitations")
    lines.append("")
    for note in main.limitations:
        lines.append("- %s" % note)
    lines.append("")

    lines.append("## Honest novelty statement")
    lines.append("")
    lines.append("These simulated ablations can bound the contribution of each "
                 "named factor inside this controller: the online adapter, the "
                 "SHMS-selected sizes, the recurrent LTC layer and the real "
                 "self-supervised identifier. They do not establish hardware "
                 "performance, paper-level novelty or a causal claim that any "
                 "single component explains a gap to a baseline whose sensing "
                 "and geometry also differ. The privileged oracle is excluded "
                 "from every fair comparison. All p-values that could not be "
                 "computed are withheld rather than invented.")
    lines.append("")

    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


# ---------------------------------------------------------------------------
# Minimal ASCII YAML helper (no external dependency)
# ---------------------------------------------------------------------------
def _parse_scalar(text: str) -> Any:
    """Parse one restricted YAML scalar (string, bool, int or float)."""

    value = text.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _parse_value(text: str) -> Any:
    """Parse a scalar, flow list or flow map value."""

    value = text.strip()
    if value.startswith("[") and value.endswith("]"):
        body = value[1:-1].strip()
        if not body:
            return []
        return [_parse_scalar(part) for part in body.split(",") if part.strip()]
    if value.startswith("{") and value.endswith("}"):
        body = value[1:-1].strip()
        result: Dict[str, Any] = {}
        if not body:
            return result
        for part in body.split(","):
            if ":" not in part:
                raise ValueError("bad flow map entry: %s" % part)
            key, raw = part.split(":", 1)
            result[key.strip()] = _parse_value(raw)
        return result
    return _parse_scalar(value)


def load_experiment_yaml(path: Path | str) -> Dict[str, Any]:
    """Parse the small block-style YAML subset used by ``experiments/*.yaml``.

    Supports comments, nested maps, block lists, inline lists and inline maps.
    It intentionally does not implement the full YAML specification; the config
    files are plain ASCII and dependency-free by design.
    """

    rows: List[Tuple[int, str]] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        rows.append((indent, line.strip()))
    if not rows:
        return {}

    position = 0

    def parse_block(indent: int) -> Any:
        nonlocal position
        if position >= len(rows):
            return {}
        is_list = rows[position][1].startswith("- ")
        node: Any = [] if is_list else {}
        while position < len(rows):
            current_indent, text = rows[position]
            if current_indent < indent:
                break
            if current_indent > indent:
                raise ValueError("unexpected indentation at: %s" % text)
            if is_list:
                if not text.startswith("- "):
                    break
                item = text[2:].strip()
                position += 1
                node.append(_parse_value(item))
            else:
                if text.startswith("- "):
                    break
                if ":" not in text:
                    raise ValueError("expected key: value at: %s" % text)
                key, raw = text.split(":", 1)
                key = key.strip()
                raw = raw.strip()
                position += 1
                if raw == "":
                    if position < len(rows) and rows[position][0] > indent:
                        node[key] = parse_block(rows[position][0])
                    else:
                        node[key] = {}
                else:
                    node[key] = _parse_value(raw)
        return node

    parsed = parse_block(rows[0][0])
    if not isinstance(parsed, dict):
        raise ValueError("experiment config root must be a map")
    return parsed


__all__ = [
    "FULL", "WO_ONLINE_ADAPTATION", "WO_SHMS", "WO_LTC",
    "WO_SELF_SUPERVISED_ID", "ABLATION_VARIANTS", "TRAIN_FAMILIES",
    "HELD_OUT_FAMILY", "ARCHITECTURE_SETTINGS",
    "ltc_parameter_count", "feedforward_parameter_count", "MLP_PARAMETER_TOLERANCE",
    "choose_feedforward_shape", "NumpyFeedForwardNet",
    "ArchitectureSelection", "select_architecture",
    "ConstantTerrainIdentifier", "AblationRunner", "AdaptationResult",
    "run_mid_episode_adaptation", "run_heldout_generalization",
    "NoiseSweepResult", "run_noise_sweep", "AblationStudy",
    "write_ablation_json", "write_ablation_report", "load_experiment_yaml",
]
