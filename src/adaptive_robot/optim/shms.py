"""Snail-inspired Heuristic Meta Search (SHMS).

Port of the meta-heuristic in ``legacy/train.py`` with injectable evaluation,
seeded randomness and a recorded search trace.  Each "snail" is a candidate
hyperparameter set; candidates take stochastic steps and a fraction of the
population is randomly relocated to escape local minima.

D-022 extension
---------------
The search space can now carry adapter/conditioning variants next to the legacy
architecture dimensions.  ``build_search_space()`` defaults to ``extended=True``
and adds ``use_condition``, ``adapter_forgetting``, ``adapter_ridge`` and
``adapter_max_bias`` as discrete choices; ``build_search_space(extended=False)``
or ``legacy_search_space()`` reproduce the legacy paper space exactly.  Discrete
dimensions are detected automatically and sampled as alternatives, so a float
like 0.97 is never turned into a continuous range.

Adapter objective (documented surrogate)
----------------------------------------
Running full offline training for every snail is too expensive, so the built-in
adapter objective uses a SMALL DETERMINISTIC VALIDATION EPISODE instead of a
training run.  A seeded stream of terrain conditions carries a deterministic
self-supervised slow-down target plus small measurement noise, with a target
weight change at the midpoint.  At each step the adapter predicts a bias, the
innovation fed to ``update`` is ``residual - bias`` (the same innovation
convention as ``OnlineTerrainAdapter.update_from_target``), and the score is the
mean squared error between the adapter bias and the *clean* target over the
post-warm-up steps.  Lower is better.

Both code paths share one episode driver.  When importable, the production
``sim.adaptive.OnlineTerrainAdapter`` is used; otherwise a local pure-NumPy RLS
adapter is used that mirrors the production convention exactly (6-dim condition
vector, no intercept, ``theta <- clip_norm(theta + gain * innovation)`` and a
symmetrised, eigenvalue-clipped covariance).  They are validated against each
other in the tests, so the two paths optimise the same function.  This episode is
a surrogate for full training, not a replacement for it, and no result is
fabricated.  Callers can still inject any evaluator they like.

Advisory: selected adapter hyperparameters are SURROGATE-tuned only.  Before
production use they must be re-evaluated with the real innovation signal and
the explicit negative slow-down sign used by the controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ..config import ModelConfig, SHMSConfig, SimConfig
from ..sim.protocol import TerrainCondition


_CONDITION_DIM = len(TerrainCondition().as_vector())
_EPS = 1e-12

ADAPTER_CATEGORICAL_KEYS: Tuple[str, ...] = (
    "use_condition",
    "adapter_forgetting",
    "adapter_ridge",
    "adapter_max_bias",
)


def _finite(value: object, default: float = 0.0) -> float:
    """Return a finite float, substituting ``default`` for bad input."""

    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


@dataclass
class OptimizationResult:
    best_params: Dict[str, Any]
    best_score: float
    history: List[Dict[str, Any]] = field(default_factory=list)
    evaluations: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "best_params": self.best_params,
            "best_score": round(float(self.best_score), 8),
            "evaluations": self.evaluations,
            "history": self.history,
        }


def infer_categorical_keys(space: Dict[str, Sequence[Any]]) -> Tuple[str, ...]:
    """Detect dimensions whose listed values are alternatives, not a range.

    Booleans and multi-valued float lists are categorical.  Integer lists keep
    their legacy sampling path, and two-valued float lists (the legacy ``lr``
    range) stay continuous, so legacy spaces consume exactly the same RNG draws
    as before.
    """

    keys: List[str] = []
    for key, values in space.items():
        options = list(values)
        if not options:
            continue
        first = options[0]
        if isinstance(first, (bool, np.bool_)):
            keys.append(key)
        elif isinstance(first, (float, np.floating)) and len(options) > 2:
            keys.append(key)
    return tuple(keys)


class SHMSOptimizer:
    """Search a discrete/continuous hyperparameter space with SHMS.

    ``categorical_keys`` marks dimensions whose listed values are alternatives
    rather than the two ends of a continuous range.  When it is ``None`` the
    keys are inferred from the space (see :func:`infer_categorical_keys`).  The
    legacy space infers none, so legacy behaviour is unchanged.
    """

    def __init__(
        self,
        search_space: Dict[str, Sequence[Any]],
        evaluator: Callable[[Dict[str, Any]], float],
        config: SHMSConfig | None = None,
        categorical_keys: Optional[Sequence[str]] = None,
    ):
        self.search_space = dict(search_space)
        self.evaluator = evaluator
        self.config = config or SHMSConfig()
        self.rng = np.random.default_rng(self.config.seed)
        if categorical_keys is None:
            categorical_keys = infer_categorical_keys(self.search_space)
        self.categorical_keys = frozenset(categorical_keys)

    def _pick(self, values: Sequence[Any]) -> Any:
        """Draw one of the listed values, preserving its original Python type."""

        options = list(values)
        if not options:
            raise ValueError("empty candidate list")
        return options[int(self.rng.integers(len(options)))]

    def _random_params(self) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        for key, values in self.search_space.items():
            values = list(values)
            if not values:
                raise ValueError(f"empty search space for {key}")
            if key in self.categorical_keys:
                params[key] = self._pick(values)
            elif isinstance(values[0], (int, np.integer)):
                params[key] = int(self.rng.choice(values))
            elif isinstance(values[0], (float, np.floating)):
                low, high = float(values[0]), float(values[1])
                params[key] = float(self.rng.uniform(low, high))
            else:
                params[key] = values[int(self.rng.integers(len(values)))]
        return params

    def _perturb(self, params: Dict[str, Any]) -> Dict[str, Any]:
        new = dict(params)
        for key, values in self.search_space.items():
            values = list(values)
            if key in self.categorical_keys:
                new[key] = self._pick(values)
            elif isinstance(values[0], (int, np.integer)):
                new[key] = int(self.rng.choice(values))
            else:
                low, high = float(values[0]), float(values[1])
                scale = self.config.perturbation_scale * (high - low)
                new[key] = float(np.clip(new[key] + self.rng.normal(0, scale), low, high))
        return new

    def optimize(self) -> OptimizationResult:
        cfg = self.config
        snails = [self._random_params() for _ in range(cfg.num_snails)]
        fitness = [float(self.evaluator(s)) for s in snails]
        evaluations = len(snails)
        history: List[Dict[str, Any]] = []

        best_idx = int(np.argmin(fitness))
        history.append({
            "iteration": 0,
            "best_params": dict(snails[best_idx]),
            "best_score": float(fitness[best_idx]),
        })

        for iteration in range(1, cfg.iterations + 1):
            for i in range(cfg.num_snails):
                candidate = self._perturb(snails[i])
                score = float(self.evaluator(candidate))
                evaluations += 1
                if score < fitness[i]:
                    snails[i], fitness[i] = candidate, score

            if float(self.rng.random()) > (1.0 - cfg.relocation_probability):
                idx = int(self.rng.integers(0, cfg.num_snails))
                snails[idx] = self._random_params()
                fitness[idx] = float(self.evaluator(snails[idx]))
                evaluations += 1

            best_idx = int(np.argmin(fitness))
            history.append({
                "iteration": iteration,
                "best_params": dict(snails[best_idx]),
                "best_score": float(fitness[best_idx]),
            })

        best_idx = int(np.argmin(fitness))
        return OptimizationResult(
            best_params=dict(snails[best_idx]),
            best_score=float(fitness[best_idx]),
            history=history,
            evaluations=evaluations,
        )


# ---------------------------------------------------------------- search spaces
def build_search_space(
    *, extended: bool = True, include_max_bias: bool = True
) -> Dict[str, Sequence[Any]]:
    """Build the SHMS space.  ``extended`` defaults to True.

    Legacy dimensions and their ranges always come from ``ModelConfig`` and are
    never altered.  With ``extended=False`` the result is exactly the legacy
    paper space.  With ``extended=True`` adapter variants are appended.
    """

    space = dict(ModelConfig().as_search_space())
    if not extended:
        return space
    space["use_condition"] = (True, False)
    space["adapter_forgetting"] = (0.90, 0.95, 0.97, 0.99)
    space["adapter_ridge"] = (1e-3, 1e-2, 1e-1)
    if include_max_bias:
        space["adapter_max_bias"] = (0.25, 0.5, 1.0)
    return space


def legacy_search_space() -> Dict[str, Sequence[Any]]:
    """Return the unchanged legacy paper search space."""

    return build_search_space(extended=False)


def extended_search_space(
    *, include_max_bias: bool = True
) -> Dict[str, Sequence[Any]]:
    """Return the legacy space plus adapter/conditioning dimensions."""

    return build_search_space(extended=True, include_max_bias=include_max_bias)


# ------------------------------------------------------------------- objectives
def _resolve_adapter_cls() -> Optional[type]:
    """Import the project adapter lazily; return None when it is unavailable."""

    try:
        from ..sim.adaptive import OnlineTerrainAdapter
    except (ImportError, AttributeError):
        return None
    return OnlineTerrainAdapter


class _ReferenceRLSAdapter:
    """Local RLS adapter mirroring the production update convention.

    This is the fallback for environments without ``sim.adaptive``.  It uses the
    6-dim ``condition.as_vector()`` with no intercept, adds ``gain * innovation``
    directly to the weight vector (with a norm cap), and symmetrises and
    eigenvalue-clips the covariance.  The test suite checks bias-by-bias parity
    with ``OnlineTerrainAdapter`` on an identical innovation stream.
    """

    def __init__(
        self,
        config: Any,
        forgetting: float = 0.97,
        ridge: float = 1e-2,
        max_bias: float = 1.0,
    ) -> None:
        self.config = config
        lam = _finite(forgetting, 0.97)
        self._forgetting = float(min(1.0, max(lam, 1e-3)))
        reg = _finite(ridge, 1e-2)
        self._ridge = float(min(1.0, max(reg, _EPS)))
        cap = _finite(max_bias, 1.0)
        self._max_bias = float(max(0.0, cap))
        self._theta_cap = self._max_bias * math.sqrt(_CONDITION_DIM) + _EPS
        self.reset()

    def reset(self) -> None:
        self._theta = np.zeros(_CONDITION_DIM, dtype=float)
        self._P = np.eye(_CONDITION_DIM, dtype=float) / self._ridge

    @staticmethod
    def _vector(condition: Any) -> np.ndarray:
        vec = np.asarray(condition.as_vector(), dtype=float).reshape(-1)
        if vec.size != _CONDITION_DIM:
            vec = np.resize(vec, _CONDITION_DIM)
        return np.where(np.isfinite(vec), vec, 0.0)

    def bias(self, condition: Any) -> float:
        value = float(np.dot(self._theta, self._vector(condition)))
        if not math.isfinite(value):
            return 0.0
        return float(np.clip(value, -self._max_bias, self._max_bias))

    def update(self, condition: Any, residual: float) -> float:
        raw = np.asarray(condition.as_vector(), dtype=float).reshape(-1)
        r = _finite(residual, math.nan)
        if (
            raw.size != _CONDITION_DIM
            or not np.all(np.isfinite(raw))
            or not math.isfinite(r)
        ):
            return self.bias(condition)
        x = raw.astype(float, copy=False)
        px = self._P @ x
        denom = self._forgetting + float(np.dot(x, px))
        if not math.isfinite(denom) or denom <= _EPS:
            return self.bias(condition)
        gain = px / denom
        theta = self._theta + gain * r
        norm = float(np.linalg.norm(theta))
        if math.isfinite(norm) and norm > self._theta_cap:
            theta = theta * (self._theta_cap / norm)
        self._theta = theta
        cov = (self._P - np.outer(gain, px)) / self._forgetting
        cov = 0.5 * (cov + cov.T)
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, self._ridge, 1.0 / self._ridge)
        self._P = 0.5 * ((vecs * vals) @ vecs.T + ((vecs * vals) @ vecs.T).T)
        return self.bias(condition)


@dataclass(frozen=True)
class SurrogateTrace:
    """Diagnostics from one deterministic surrogate episode."""

    score: float
    biases: Tuple[float, ...]
    targets: Tuple[float, ...]
    residuals: Tuple[float, ...]


def _adapter_bias(adapter: Any, condition: TerrainCondition) -> float:
    """Read a bias, accepting condition objects or plain vectors."""

    try:
        return float(adapter.bias(condition))
    except (AttributeError, TypeError, ValueError):
        return float(adapter.bias(condition.as_vector()))


def _adapter_update(
    adapter: Any, condition: TerrainCondition, innovation: float
) -> None:
    """Feed an innovation, accepting condition objects or plain vectors."""

    try:
        adapter.update(condition, innovation)
    except (AttributeError, TypeError, ValueError):
        adapter.update(condition.as_vector(), innovation)


def _run_episode(
    adapter: Any,
    conditions: Sequence[TerrainCondition],
    residuals: Sequence[float],
    *,
    use_condition: bool,
) -> Tuple[float, ...]:
    """One shared episode driver for the real and fallback adapters."""

    biases: List[float] = []
    for condition, residual in zip(conditions, residuals):
        bias = _adapter_bias(adapter, condition) if use_condition else 0.0
        innovation = float(residual) - bias
        _adapter_update(adapter, condition, innovation)
        biases.append(float(bias))
    return tuple(biases)


class AdapterSurrogate:
    """Deterministic adapter meta-search objective.

    See the module docstring for the surrogate definition.  ``seed`` defaults to
    the SHMS seed so a given SHMSConfig reproduces both the search trajectory
    and the validation episode.  Pass ``adapter_cls=None`` to force the local
    reference adapter, or a class to inject another implementation.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        *,
        steps: int = 48,
        warmup: int = 6,
        adapter_cls: Any = "auto",
    ) -> None:
        self.seed = int(seed) if seed is not None else int(SHMSConfig().seed)
        self.steps = max(8, int(steps))
        self.warmup = max(0, int(warmup))
        self.config = SimConfig()
        if adapter_cls == "auto":
            self.adapter_cls = _resolve_adapter_cls()
        else:
            self.adapter_cls = adapter_cls
        self.conditions, self.targets, self.residuals = self._build_episode()

    def _build_episode(
        self,
    ) -> Tuple[
        Tuple[TerrainCondition, ...], Tuple[float, ...], Tuple[float, ...]
    ]:
        """Create one seeded validation stream with a mid-episode target shift."""

        rng = np.random.default_rng(self.seed)
        regimes = (
            TerrainCondition(
                roughness=0.10, slip=0.05, tilt_variance=0.02,
                odom_error=0.03, slope_est=0.05, contact_uncertainty=0.04,
            ),
            TerrainCondition(
                roughness=0.55, slip=0.30, tilt_variance=0.18,
                odom_error=0.22, slope_est=0.45, contact_uncertainty=0.35,
            ),
            TerrainCondition(
                roughness=0.25, slip=0.65, tilt_variance=0.40,
                odom_error=0.50, slope_est=0.20, contact_uncertainty=0.60,
            ),
            TerrainCondition(
                roughness=0.80, slip=0.45, tilt_variance=0.30,
                odom_error=0.35, slope_est=0.80, contact_uncertainty=0.25,
            ),
        )
        weights_before = np.array(
            [0.30, 0.35, 0.05, 0.05, 0.20, 0.05], dtype=float
        )
        weights_after = np.array(
            [0.10, 0.15, 0.20, 0.25, 0.25, 0.05], dtype=float
        )
        phase = max(2, self.steps // 2)
        conditions: List[TerrainCondition] = []
        targets: List[float] = []
        residuals: List[float] = []
        for t in range(self.steps):
            condition = regimes[t % len(regimes)]
            weights = weights_before if t < phase else weights_after
            vector = np.asarray(condition.as_vector(), dtype=float)
            target = float(
                np.clip(vector @ weights + 0.02 * math.sin(0.7 * t), 0.0, 1.0)
            )
            observed = target + 0.01 * float(rng.normal())
            conditions.append(condition)
            targets.append(target)
            residuals.append(observed)
        return tuple(conditions), tuple(targets), tuple(residuals)

    def _scored(self, t: int) -> bool:
        phase = max(2, self.steps // 2)
        return (t % phase) >= self.warmup

    def evaluate(
        self, params: Dict[str, Any], *, return_trace: bool = False
    ) -> Any:
        """Return mean squared target-tracking error for one candidate."""

        forgetting = float(params.get("adapter_forgetting", 0.97))
        ridge = float(params.get("adapter_ridge", 1e-2))
        max_bias = float(params.get("adapter_max_bias", 1.0))
        use_condition = bool(params.get("use_condition", True))

        cls = self.adapter_cls or _ReferenceRLSAdapter
        try:
            adapter = cls(
                self.config,
                forgetting=forgetting,
                ridge=ridge,
                max_bias=max_bias,
            )
        except (TypeError, ValueError, AttributeError):
            adapter = _ReferenceRLSAdapter(
                self.config,
                forgetting=forgetting,
                ridge=ridge,
                max_bias=max_bias,
            )
        adapter.reset()
        biases = _run_episode(
            adapter, self.conditions, self.residuals,
            use_condition=use_condition,
        )

        errors = [
            (target - biases[t]) ** 2
            for t, target in enumerate(self.targets)
            if self._scored(t)
        ]
        score = float(np.mean(errors)) if errors else float("inf")
        if return_trace:
            return SurrogateTrace(
                score=score,
                biases=biases,
                targets=self.targets,
                residuals=self.residuals,
            )
        return score


def make_adapter_evaluator(**kwargs: Any) -> Callable[[Dict[str, Any]], float]:
    """Convenience wrapper returning a SHMS-compatible adapter evaluator."""

    surrogate = AdapterSurrogate(**kwargs)
    return surrogate.evaluate


class AdapterSearchSetup(NamedTuple):
    """Everything needed to run the adapter search without misconfiguration."""

    space: Dict[str, Sequence[Any]]
    categorical_keys: Tuple[str, ...]
    evaluator: Callable[[Dict[str, Any]], float]


def adapter_search_setup(
    *,
    seed: Optional[int] = None,
    include_max_bias: bool = True,
    adapter_cls: Any = "auto",
    steps: int = 48,
    warmup: int = 6,
) -> AdapterSearchSetup:
    """Return ``(space, categorical_keys, evaluator)`` for an adapter search."""

    space = build_search_space(extended=True, include_max_bias=include_max_bias)
    surrogate = AdapterSurrogate(
        seed=seed, steps=steps, warmup=warmup, adapter_cls=adapter_cls
    )
    keys = tuple(key for key in ADAPTER_CATEGORICAL_KEYS if key in space)
    return AdapterSearchSetup(space=space, categorical_keys=keys, evaluator=surrogate.evaluate)


def optimize_adapter(
    config: SHMSConfig | None = None,
    *,
    seed: Optional[int] = None,
    **kwargs: Any,
) -> OptimizationResult:
    """Run the full extended adapter search from a single entry point."""

    cfg = config or SHMSConfig()
    setup = adapter_search_setup(
        seed=seed if seed is not None else cfg.seed, **kwargs
    )
    return SHMSOptimizer(
        setup.space, setup.evaluator, cfg, categorical_keys=setup.categorical_keys
    ).optimize()
