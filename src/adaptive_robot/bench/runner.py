"""Paired benchmark runner for the terrain-adaptive controller (D-031).

Every number in a :class:`BenchmarkResult` is measured by driving the real
:class:`~adaptive_robot.sim.gym.TerrainGym`. Nothing here is a table of paper
figures, a fitted surrogate or a placeholder.

Paired protocol
---------------
For each ``(family, seed)`` cell ONE gym is constructed. Every method is then
run through an equivalent episode on that same gym, starting each episode with
``gym.reset(seed=seed, family=family)``. Fair baselines receive the identical
seed via ``baseline.reset(seed, family)`` and act through the public 19-float
observation plus the gym's whitelisted info. The proposed method is the gym's
own default path (``gym.step(action=None)``). The privileged oracle is bound to
the same gym and reset before ``act``, but is kept on a separate track and is
never averaged, ranked or tested together with the fair methods.

The gym's actual ``SimConfig`` is injected into ``StaticLTCBaseline(config=...)``
so the frozen-LTC ablation cannot silently use different controller constants.

Hazard levels (D-060)
---------------------
When ``hazards`` are supplied the cell key becomes ``(family, seed, hazard)``
and each gym is built and reset with that matched severity. The gym publishes
one bounded float ``hazard_prior`` per episode; it is copied into the row only
for hazard runs, and per-(method, family, hazard) means are added under
``aggregates["by_hazard"]``. With ``hazards=None`` the legacy hazard-free
protocol, cell keys, report bytes and info whitelist are unchanged.

Statistics and their limits are documented in ``design`` and ``limitations``
of the produced report; no p-value is emitted when a test cannot be computed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..baselines import FAIR_BASELINES, OracleBaseline, StaticLTCBaseline, make_baselines
from ..config import SimConfig, to_dict, with_overrides
from ..sim.gym import TerrainGym
from ..sim.terrains import TERRAIN_FAMILIES, clamp_hazard

# Name of the proposed (unprivileged) controller: the gym's default adaptive
# path. It is kept distinct from every baseline name in the baseline registry.
PROPOSED_METHOD = "proposed_adaptive"
ORACLE_NAME = OracleBaseline.name

DEFAULT_EPISODES_PER_CELL = 5
AGGREGATE_METRICS: Tuple[str, ...] = (
    "success", "spl", "time_s", "energy_j", "collisions", "tipped", "adapter_bias",
)
PAIRED_METRICS: Tuple[str, ...] = ("success", "spl")
# An exact sign test on fewer than five informative pairs is arithmetically
# possible but not informative; it is withheld rather than reported as evidence.
MIN_SIGN_TEST_NONZERO = 5
_EPS = 1e-12


def hazard_key(hazard: float) -> str:
    """Canonical, deterministic JSON key for a clamped hazard severity."""

    return str(float(hazard))


_LIMITATIONS: Tuple[str, ...] = (
    "DWA limitation: the observation contract exposes one scalar minimum LiDAR "
    "range, not per-sector minima. DWABaseline places its nearest obstacle on "
    "the forward axis at that measured range, so its clearance term is a "
    "conservative scalar approximation of DWA, not a full sector-aware window. "
    "Part of any gap to the proposed method is an observation/interface limit.",
    "StaticLTCBaseline disclosed residuals: it sees noisy imu_tilt instead of "
    "the true body tilt, substitutes the same scalar min_lidar for front, left "
    "and right sector minima (symmetric sector minima), and its wheel commands "
    "are re-clipped by the (speed, steering) action interface. A gap to this "
    "ablation therefore cannot be attributed solely to online adaptation.",
    "TerrainIdentifier publishes six continuous interaction-condition fields, "
    "not a terrain-family class label. The gym contract has no terrain-ID "
    "accuracy or confusion matrix, so none is reported or inferred.",
    "SPL uses the straight-line start-to-goal distance as an optimistic lower "
    "bound (the A* reference length is private to the gym) and the robot's "
    "cumulative commanded wheel travel, which also counts motion while blocked. "
    "The resulting SPL is conservative; it is not the paper's A* path efficiency.",
    "time_s is simulated control time (executed steps multiplied by config.dt), "
    "not wall-clock runtime or an embedded-platform timing measurement.",
    "OracleBaseline samples the hidden terrain field and is privileged. It is "
    "reported separately and excluded from every fair mean, win and test.",
    "95% intervals use Student-t critical values computed in pure Python via "
    "the regularised incomplete beta function. They assume approximately "
    "normal sampling error; with small n they are wide and descriptive. "
    "Significance uses an exact two-sided paired sign test and is withheld "
    "when fewer than five nonzero paired differences are available.",
)


# ---------------------------------------------------------------------------
# Pure-Python statistics (no SciPy dependency, deterministic across machines)
# ---------------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz method)."""

    max_iter = 300
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    try:
        front = math.exp(
            math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
            + a * math.log(x) + b * math.log1p(-x)
        )
    except (ValueError, OverflowError):
        return float("nan")
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_critical_975(df: float) -> Optional[float]:
    """Two-sided 95% Student-t critical value for ``df`` degrees of freedom.

    Solves ``I_{df/(df+t^2)}(df/2, 1/2) = 0.05`` by bisection. Returns None only
    for a non-positive or non-finite degrees-of-freedom value.
    """

    if not math.isfinite(df) or df <= 0.0:
        return None
    a = df / 2.0
    target = 0.05  # 0.5 * target is the upper tail for a 95% two-sided interval

    def tail(t: float) -> float:
        x = df / (df + t * t)
        value = _betai(a, 0.5, x)
        return value if math.isfinite(value) else float("nan")

    lo = 0.0
    hi = 1.0
    for _ in range(128):
        value = tail(hi)
        if math.isfinite(value) and value <= target:
            break
        hi *= 2.0
        if hi > 1.0e8:
            return None
    else:
        return None

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        value = tail(mid)
        if not math.isfinite(value):
            return None
        if value > target:
            lo = mid
        else:
            hi = mid
    result = 0.5 * (lo + hi)
    return result if math.isfinite(result) and result > 0.0 else None


def _describe(values: Sequence[float]) -> Dict[str, Any]:
    """Mean, standard error and 95% interval for one sample of finite values."""

    array = np.asarray([float(v) for v in values], dtype=float)
    array = array[np.isfinite(array)]
    n = int(array.size)
    record: Dict[str, Any] = {
        "n": n,
        "mean": None,
        "se": None,
        "ci95_low": None,
        "ci95_high": None,
        "ci95": None,
        "t_critical": None,
        "ci_method": "not_computable",
        "note": None,
    }
    if n == 0:
        record["note"] = "no finite samples were available"
        return record
    mean = float(np.mean(array))
    record["mean"] = mean
    if n < 2:
        record["note"] = "insufficient samples (n=1): no standard error or interval"
        return record
    se = float(np.std(array, ddof=1) / math.sqrt(n))
    critical = _t_critical_975(n - 1)
    record["se"] = se
    if critical is None:
        record["note"] = "could not compute a t critical value; interval withheld"
        return record
    half = critical * se
    record["t_critical"] = float(critical)
    record["ci95_low"] = mean - half
    record["ci95_high"] = mean + half
    record["ci95"] = [mean - half, mean + half]
    record["ci_method"] = "student_t_incomplete_beta"
    if n < 5:
        record["note"] = (
            "small-sample caveat: the t interval assumes approximate normality "
            "and is wide with n<5; treat it as descriptive"
        )
    return record


def _sign_p_value(positive: int, negative: int) -> Optional[float]:
    """Exact two-sided binomial sign-test p-value under p = 0.5."""

    n = positive + negative
    if n <= 0:
        return None
    k = min(positive, negative)
    total = 2 ** n
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(1.0, 2.0 * tail / total))


def compute_spl(
    start: Sequence[float],
    goal: Sequence[float],
    distance_travelled: float,
    success: bool,
) -> float:
    """Success-weighted path length using real start/goal/wheel-travel values.

    The reference length is the straight-line start-to-goal distance (an
    optimistic lower bound, since the gym's A* length is private). Travel is the
    robot's cumulative commanded wheel motion. The ratio is clipped to [0, 1]
    and weighted by success, so a failed episode scores exactly zero.
    """

    if not success:
        return 0.0
    reference = math.hypot(float(goal[0]) - float(start[0]),
                           float(goal[1]) - float(start[1]))
    if not math.isfinite(reference) or reference <= 0.0:
        return 0.0
    travelled = float(distance_travelled)
    if not math.isfinite(travelled) or travelled < 0.0:
        travelled = 0.0
    return float(min(1.0, reference / max(travelled, reference)))


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class BenchmarkResult:
    """Measured, machine-readable outcome of one paired benchmark run."""

    config: SimConfig
    families: Tuple[str, ...]
    seeds: Tuple[int, ...]
    methods: Dict[str, Any]
    episodes: List[Dict[str, Any]] = field(default_factory=list)
    aggregates: Dict[str, Any] = field(default_factory=dict)
    paired_tests: List[Dict[str, Any]] = field(default_factory=list)
    wins: Dict[str, Any] = field(default_factory=dict)
    design: Dict[str, Any] = field(default_factory=dict)
    limitations: Tuple[str, ...] = _LIMITATIONS

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly copy with explicit simulation provenance."""

        payload: Dict[str, Any] = {
            "schema_version": 1,
            "status": "simulated",
            "not_experimental_data": True,
            "config": to_dict(self.config),
            "families": list(self.families),
            "seeds": list(self.seeds),
            "methods": self.methods,
            "design": self.design,
            "per_episode": self.episodes,
            "aggregates": self.aggregates,
            "paired_tests": self.paired_tests,
            "wins": self.wins,
            "limitations": list(self.limitations),
        }
        # D-060: the top-level hazards key exists only for hazard runs, so the
        # legacy hazard-free payload keeps exactly the same bytes as before.
        if self.design.get("hazards") is not None:
            payload["hazards"] = list(self.design["hazards"])
        return payload


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
class BenchmarkRunner:
    """Run the adaptive controller and every baseline on matched episodes."""

    def __init__(
        self,
        config: SimConfig,
        families: Optional[Iterable[str]] = None,
        seeds: Optional[Iterable[int]] = None,
        methods: Optional[Iterable[str]] = None,
        hazards: Optional[Iterable[float]] = None,
    ) -> None:
        self.config = config
        if isinstance(families, str):
            families = (families,)
        self.families = tuple(str(f) for f in families) if families is not None else TERRAIN_FAMILIES
        if not self.families:
            raise ValueError("at least one terrain family is required")
        unknown = [f for f in self.families if f not in TERRAIN_FAMILIES]
        if unknown:
            raise ValueError("unknown terrain families: %s" % ", ".join(unknown))
        # An integer seeds argument is a base seed; an iterable is the explicit
        # paired seed list. Both stay deterministic and paired across methods.
        self._seed_base = int(config.seed)
        if isinstance(seeds, int):
            self._seed_base = int(seeds)
            self.seeds = None
        else:
            self.seeds = tuple(int(s) for s in seeds) if seeds is not None else None

        fair_names = tuple(cls.name for cls in FAIR_BASELINES)
        default_methods: Tuple[str, ...] = (PROPOSED_METHOD,) + fair_names + (ORACLE_NAME,)
        if isinstance(methods, str):
            methods = (methods,)
        requested = tuple(str(m) for m in methods) if methods is not None else default_methods
        valid = set(default_methods)
        bad = [m for m in requested if m not in valid]
        if bad:
            raise ValueError("unknown methods: %s" % ", ".join(bad))
        # De-duplicate while preserving the documented method order.
        self.methods: Tuple[str, ...] = tuple(dict.fromkeys(requested))

        # D-060: an explicit, bounded severity per cell. None is the legacy
        # hazard-free protocol. clamp_hazard rejects non-finite input instead of
        # quietly inventing a severity; clipping and de-duplication happen once
        # here so every cell uses the exact same value.
        self.hazards: Optional[Tuple[float, ...]] = None
        if hazards is not None:
            if isinstance(hazards, (int, float)) and not isinstance(hazards, bool):
                hazards = (hazards,)
            try:
                requested_hazards = tuple(clamp_hazard(h) for h in hazards)
            except ValueError as exc:
                raise ValueError("hazards must be finite floats: %s" % exc) from exc
            if not requested_hazards:
                raise ValueError("at least one hazard is required")
            self.hazards = tuple(dict.fromkeys(requested_hazards))

    # --------------------------------------------------------------- helpers
    def _resolve_seeds(self, episodes_per_cell: int) -> Tuple[int, ...]:
        n = int(episodes_per_cell)
        if n < 1:
            raise ValueError("episodes_per_cell must be at least 1")
        if self.seeds is None:
            return tuple(self._seed_base + i for i in range(n))
        if len(self.seeds) != n:
            raise ValueError(
                "episodes_per_cell (%d) must match len(seeds) (%d) when seeds are supplied"
                % (n, len(self.seeds))
            )
        return self.seeds

    @staticmethod
    def _episode_row(
        family: str,
        seed: int,
        method: str,
        privileged: bool,
        gym: TerrainGym,
        info: Mapping[str, Any],
        config: SimConfig,
        hazard: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build one row exclusively from gym state and the final info dict."""

        reached = bool(info.get("reached_goal", False))
        tipped = bool(info.get("tipped", False))
        success = bool(reached and not tipped)
        start = gym.start
        goal = gym.goal
        travelled = float(getattr(gym.bot, "distance_travelled", 0.0))
        reference = math.hypot(float(goal[0]) - float(start[0]),
                               float(goal[1]) - float(start[1]))
        spl = compute_spl(start, goal, travelled, success)
        steps = int(info.get("steps", 0))
        clearance = float(getattr(gym.bot, "min_clearance", float("inf")))

        condition = info.get("condition") or {}
        condition_fields = {
            "final_condition_" + str(name): float(value)
            for name, value in dict(condition).items()
        }
        row: Dict[str, Any] = {
            "family": str(family),
            "seed": int(seed),
            "method": str(method),
            "privileged": bool(privileged),
            "reached_goal": reached,
            "success": success,
            "spl": spl,
            "steps": steps,
            "time_s": float(steps) * float(config.dt),
            "energy_j": float(info.get("energy_j", 0.0)),
            "collisions": int(info.get("collisions", 0)),
            "tipped": tipped,
            "rollover": tipped,
            "adapter_bias": float(info.get("adapter_bias", 0.0)),
            "terrain_sample_failed": bool(info.get("terrain_sample_failed", False)),
            "path_length_m": travelled,
            "reference_distance_m": reference,
            "goal_distance_final_m": float(info.get("goal_distance", 0.0)),
            "slope": float(info.get("slope", 0.0)),
            "roll": float(info.get("roll", 0.0)),
            "pitch": float(info.get("pitch", 0.0)),
            "tilt": float(info.get("tilt", 0.0)),
            "min_clearance_m": clearance if math.isfinite(clearance) else None,
        }
        row.update(condition_fields)
        # D-060: the gym publishes hazard_prior only for hazard runs. Legacy
        # rows keep the exact legacy key set (no new key, no null placeholder).
        if hazard is not None:
            row["hazard_prior"] = float(info.get("hazard_prior", hazard))
        return row

    @staticmethod
    def _run_episode(
        gym: TerrainGym,
        seed: int,
        family: str,
        method: str,
        baselines: Mapping[str, Any],
        config: SimConfig,
        hazard: Optional[float] = None,
    ) -> Dict[str, Any]:
        # The gym is reset for EVERY method, including the oracle, before any
        # controller acts. The identical seed and hazard also go to
        # baseline.reset() (the baselines' reset accepts seed/family only; the
        # gym owns the matched severity). Passing hazard=None is a no-op in
        # TerrainGym.reset, so legacy episodes are bit-identical.
        observation = gym.reset(seed=seed, family=family, hazard=hazard)
        baseline = None
        if method != PROPOSED_METHOD:
            baseline = baselines[method]
            baseline.reset(seed, family)

        info: Dict[str, Any] = {}
        for _ in range(int(config.max_steps)):
            action = None if baseline is None else baseline.act(observation, info)
            observation, _reward, terminated, truncated, info = gym.step(action)
            if terminated or truncated:
                break
        if not info:
            raise RuntimeError("episode produced no telemetry; check max_steps >= 1")
        return BenchmarkRunner._episode_row(
            family, seed, method, method == ORACLE_NAME, gym, info, config, hazard
        )

    # -------------------------------------------------------------- aggregate
    @staticmethod
    def _aggregate_episodes(
        episodes: Sequence[Dict[str, Any]],
        families: Sequence[str],
        methods: Sequence[str],
        hazards: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {"fair": {}, "privileged": {}}
        for method in methods:
            section = out["privileged"] if method == ORACLE_NAME else out["fair"]
            section[method] = {}
            for scope in ("overall",) + tuple(families):
                rows = [
                    row for row in episodes
                    if row["method"] == method
                    and (scope == "overall" or row["family"] == scope)
                ]
                section[method][scope] = {
                    metric: _describe([row[metric] for row in rows])
                    for metric in AGGREGATE_METRICS
                }
        if hazards:
            # D-060: additive section. The existing per-family/overall scopes
            # above stay byte-identical; hazard means are keyed by scope then
            # by the canonical severity string, and the oracle stays on its
            # separate privileged track.
            by_hazard: Dict[str, Any] = {"fair": {}, "privileged": {}}
            for method in methods:
                section = (
                    by_hazard["privileged"] if method == ORACLE_NAME
                    else by_hazard["fair"]
                )
                section[method] = {}
                for scope in ("overall",) + tuple(families):
                    section[method][scope] = {}
                    for hazard in hazards:
                        key = hazard_key(hazard)
                        rows = [
                            row for row in episodes
                            if row["method"] == method
                            and (scope == "overall" or row["family"] == scope)
                            and row.get("hazard_prior") is not None
                            and abs(float(row["hazard_prior"]) - float(hazard)) <= _EPS
                        ]
                        section[method][scope][key] = {
                            metric: _describe([row[metric] for row in rows])
                            for metric in AGGREGATE_METRICS
                        }
            out["by_hazard"] = by_hazard
        return out

    @staticmethod
    def _paired_tests(
        episodes: Sequence[Dict[str, Any]],
        families: Sequence[str],
        fair_baselines: Sequence[str],
    ) -> List[Dict[str, Any]]:
        if PROPOSED_METHOD not in {row["method"] for row in episodes}:
            return []
        # D-060: hazard runs have several rows per (family, seed, method), so
        # the pair key must include the recorded severity. Legacy rows carry no
        # hazard_prior and therefore pair on None exactly as before.
        lookup = {
            (row["family"], row["seed"], row.get("hazard_prior"), row["method"]): row
            for row in episodes
        }
        records: List[Dict[str, Any]] = []
        for baseline in fair_baselines:
            for metric in PAIRED_METRICS:
                for scope in ("overall",) + tuple(families):
                    scope_families = families if scope == "overall" else (scope,)
                    diffs: List[float] = []
                    for family in scope_families:
                        for row in episodes:
                            if row["family"] != family or row["method"] != PROPOSED_METHOD:
                                continue
                            other = lookup.get((
                                family, row["seed"], row.get("hazard_prior"), baseline
                            ))
                            if other is not None:
                                diffs.append(float(row[metric]) - float(other[metric]))
                    stats = _describe(diffs)
                    nonzero = [d for d in diffs if math.isfinite(d) and abs(d) > _EPS]
                    positive = sum(1 for d in nonzero if d > 0.0)
                    negative = sum(1 for d in nonzero if d < 0.0)
                    p_value = _sign_p_value(positive, negative)
                    computable = p_value is not None and len(nonzero) >= MIN_SIGN_TEST_NONZERO
                    if p_value is None:
                        note = "no nonzero paired differences: sign-test p-value withheld (not computable)"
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
                        "baseline": str(baseline),
                        "metric": str(metric),
                        "scope": str(scope),
                        "direction": "proposed_minus_baseline",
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

    @staticmethod
    def _wins(
        aggregates: Mapping[str, Any],
        families: Sequence[str],
        fair_method_order: Sequence[str],
    ) -> Dict[str, Any]:
        higher_is_better = {"success": True, "spl": True, "time_s": False,
                            "energy_j": False, "collisions": False, "tipped": False}
        wins: Dict[str, Any] = {}
        for scope in ("overall",) + tuple(families):
            wins[scope] = {}
            for metric, high in higher_is_better.items():
                values = {}
                for method in fair_method_order:
                    stats = aggregates["fair"][method][scope][metric]
                    if stats["mean"] is not None:
                        values[method] = float(stats["mean"])
                if not values:
                    wins[scope][metric] = {
                        "winners": [], "higher_is_better": bool(high),
                        "means": values, "note": "no finite fair means",
                    }
                    continue
                best = max(values.values()) if high else min(values.values())
                winners = sorted(m for m, v in values.items() if abs(v - best) <= _EPS)
                wins[scope][metric] = {
                    "winners": winners,
                    "higher_is_better": bool(high),
                    "means": values,
                    "note": "fair methods only; oracle excluded from wins",
                }
        return wins

    # ------------------------------------------------------------------- main
    def run(
        self,
        episodes_per_cell: int,
        max_steps: Optional[int] = None,
    ) -> BenchmarkResult:
        """Execute the paired benchmark and return measured results.

        ``seeds`` supplied to the constructor are the paired episode seeds and
        ``episodes_per_cell`` must match their count. When no seeds are given,
        they are derived deterministically as ``config.seed + i`` for
        ``i in range(episodes_per_cell)``.
        """

        seeds = self._resolve_seeds(episodes_per_cell)
        config = self.config if max_steps is None else with_overrides(self.config, max_steps=max_steps)
        if int(config.max_steps) < 1:
            raise ValueError("config.max_steps must be at least 1")

        fair_names = tuple(cls.name for cls in FAIR_BASELINES)
        fair_in_run = [m for m in self.methods if m == PROPOSED_METHOD or m in fair_names]
        privileged_in_run = [m for m in self.methods if m == ORACLE_NAME]
        fair_baselines_in_run = [m for m in self.methods if m in fair_names]

        episodes: List[Dict[str, Any]] = []
        # Hazards=None yields the single implicit hazard-free cell, preserving
        # the legacy loop order (family -> seed -> method) and every report byte.
        cell_hazards = self.hazards if self.hazards is not None else (None,)
        for family in self.families:
            for hazard in cell_hazards:
                for seed in seeds:
                    # ONE gym per paired cell, reused with a fresh reset per
                    # method. The matched severity is set at construction and
                    # again at every reset, so both proposed and baseline paths
                    # in a cell drive the same terrain.
                    gym = TerrainGym(config, family, hazard=hazard)
                    baselines = make_baselines(gym)  # binds the oracle to this gym
                    # D-030 integration: the ablation must use the gym's real
                    # controller constants, not SimConfig defaults.
                    for name, instance in list(baselines.items()):
                        if isinstance(instance, StaticLTCBaseline):
                            baselines[name] = StaticLTCBaseline(config=gym.config)
                    for method in self.methods:
                        episodes.append(
                            self._run_episode(
                                gym, seed, family, method, baselines, config, hazard
                            )
                        )

        aggregates = self._aggregate_episodes(
            episodes, self.families, self.methods, self.hazards
        )
        paired = self._paired_tests(episodes, self.families, fair_baselines_in_run)
        wins = self._wins(aggregates, self.families, fair_in_run)

        methods_meta: Dict[str, Any] = {
            "proposed": PROPOSED_METHOD,
            "fair": list(fair_in_run),
            "privileged": list(privileged_in_run),
            "order": list(self.methods),
            "proposed_action": "TerrainGym.step(action=None)",
            "baseline_action": "TerrainGym.step(action=baseline.act(observation, info))",
            "config_injection": {
                "static_ltc_config": "gym.config (actual SimConfig used by TerrainGym)",
                "injected": StaticLTCBaseline.name in baselines,
            },
        }
        design: Dict[str, Any] = {
            "protocol": (
                "For every (family, seed) cell one TerrainGym is built and reset "
                "with the identical seed before each method acts; all methods "
                "therefore see equivalent seeded episodes. The oracle is bound "
                "to that same gym but reported on a separate privileged track."
            ),
            "episodes_per_cell": int(episodes_per_cell),
            "seeds": "explicit constructor seeds, else config.seed + i",
            "statistics": (
                "Per (method, family): mean, sample standard error and 95% "
                "Student-t interval. Paired comparisons use per-cell differences "
                "proposed_minus_baseline with their own mean, SE and interval. "
                "Non-finite measurements are excluded from a statistic (and "
                "reported as null per episode); they are never replaced by a guess."
            ),
            "significance": (
                "Exact two-sided binomial sign test on paired differences; "
                "p-values are withheld unless at least %d nonzero pairs exist. "
                "No p-value is imputed when a test is not computable."
                % MIN_SIGN_TEST_NONZERO
            ),
            "minimum_sign_test_nonzero_pairs": MIN_SIGN_TEST_NONZERO,
            "ci_method": "student_t_incomplete_beta (pure Python)",
            "fair_set": "proposed method plus FAIR_BASELINES only; oracle excluded",
            "time_s": "executed steps * config.dt (simulated control time)",
            "spl": "success * straight_line_start_goal / max(commanded_travel, reference)",
            "status": "simulated",
        }
        if self.hazards is not None:
            design["hazards"] = list(self.hazards)
            design["cells"] = "family x seed x hazard (one gym per cell)"
            design["protocol"] = (
                "For every (family, seed, hazard) cell one TerrainGym is built "
                "with that hazard and reset with the identical seed, family and "
                "hazard before each method acts; all methods therefore see the "
                "same seeded terrain at that severity. The oracle is bound to "
                "that same gym but reported on a separate privileged track."
            )
            design["hazard_cell_protocol"] = (
                "Each (family, seed, hazard) cell builds one TerrainGym with "
                "hazard=h and resets it with the matched seed/family/hazard "
                "before every method acts. Every method in a cell therefore "
                "sees the identical terrain. hazard_prior is copied from the "
                "gym's info into every per-episode row. Per-(method, family, "
                "hazard) means are in aggregates['by_hazard']; the existing "
                "per-family/overall means, paired tests and wins stay as they "
                "were and are pooled over hazards."
            )
            design["hazard_provenance"] = (
                "Hazard is a bounded severity prior derived from aggregated "
                "real PEND-GDIS events, NOT a geographic map of this arena; "
                "no event location is projected onto the world. Scaling the "
                "procedural terrain recipe is a modelling choice, not a "
                "measured property of a real disaster site or robot run."
            )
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
        )


__all__ = [
    "BenchmarkRunner", "BenchmarkResult", "PROPOSED_METHOD", "ORACLE_NAME",
    "AGGREGATE_METRICS", "PAIRED_METRICS", "MIN_SIGN_TEST_NONZERO",
    "compute_spl", "hazard_key",
]
