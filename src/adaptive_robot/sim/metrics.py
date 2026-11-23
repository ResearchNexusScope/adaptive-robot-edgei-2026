"""Navigation metrics derived from simulated Beetlebot runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass(frozen=True)
class NavigationResult:
    scenario: int
    adaptive: bool
    reached_goal: bool
    steps: int
    path_length: float
    shortest_length: float
    collisions: int
    on_path_fraction: float
    mapping_accuracy: float
    localization_error_m: float
    narrow_gap_passed: bool
    min_clearance_m: float

    @property
    def path_efficiency(self) -> float:
        """Shortest path divided by distance actually travelled; 0 if stuck."""

        if not self.reached_goal or self.path_length <= 0:
            return 0.0
        return float(min(1.0, self.shortest_length / self.path_length))

    @property
    def obstacle_avoidance(self) -> float:
        """Fraction of control steps that did not end in a collision."""

        if self.steps <= 0:
            return 0.0
        return float(max(0.0, 1.0 - self.collisions / self.steps))

    def as_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["path_efficiency"] = self.path_efficiency
        data["obstacle_avoidance"] = self.obstacle_avoidance
        return data


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=float))) if len(values) else 0.0


def aggregate(
    adaptive: Sequence[NavigationResult],
    baseline: Sequence[NavigationResult],
) -> Dict[str, float]:
    """Aggregate runs and compute the paper's reported navigation figures."""

    if not adaptive or not baseline:
        raise ValueError("both adaptive and baseline runs are required")

    baseline_collisions = _mean([r.collisions for r in baseline])
    adaptive_collisions = _mean([r.collisions for r in adaptive])
    collision_reduction = (
        (baseline_collisions - adaptive_collisions) / baseline_collisions
        if baseline_collisions > 0 else 0.0
    )

    base_eff = _mean([r.path_efficiency for r in baseline])
    adaptive_eff = _mean([r.path_efficiency for r in adaptive])
    # When the naive baseline never reaches the goal its efficiency is zero;
    # report the absolute gain in that case instead of dividing by zero.
    efficiency_gain = (
        (adaptive_eff - base_eff) / base_eff if base_eff > 0
        else adaptive_eff - base_eff
    )

    return {
        "success_rate": _mean([float(r.reached_goal) for r in adaptive]),
        "mapping_accuracy": _mean([r.mapping_accuracy for r in adaptive]),
        "localization_error_m": _mean([r.localization_error_m for r in adaptive]),
        "obstacle_avoidance": _mean([r.obstacle_avoidance for r in adaptive]),
        "on_path_fraction": _mean([r.on_path_fraction for r in adaptive]),
        "collision_reduction_vs_baseline": float(np.clip(collision_reduction, -1.0, 1.0)),
        "path_efficiency_gain_vs_baseline": efficiency_gain,
        "narrow_gap_success": _mean([float(r.narrow_gap_passed) for r in adaptive]),
        "mean_collisions_adaptive": adaptive_collisions,
        "mean_collisions_baseline": baseline_collisions,
        "path_efficiency_adaptive": adaptive_eff,
        "path_efficiency_baseline": base_eff,
    }


def compare_to_paper(metrics: Dict[str, float], targets: Dict[str, float], tolerance: float) -> Dict[str, object]:
    """Compare simulated figures with the paper.

    Classification figures are checked two-sided because the synthetic data
    was designed around the published confusion matrix. Navigation figures
    are pass/fail against a *floor*: beating the paper on a synthetic arena is
    acceptable, while falling more than ``tolerance`` below it is not.
    Localization error is the exception: smaller is better.
    """

    two_sided = {
        "accuracy": "test_accuracy",
        "weighted_avg_f1": "test_f1",
        "auroc": "auroc",
        "mapping_accuracy": "mapping_accuracy",
    }
    at_least = {
        "obstacle_avoidance": "obstacle_avoidance",
        "on_path_fraction": "on_path_fraction",
        "collision_reduction_vs_baseline": "collision_reduction",
        "path_efficiency_gain_vs_baseline": "path_efficiency_gain",
    }
    checks: Dict[str, object] = {}
    for mapping, rule in ((two_sided, "near"), (at_least, "at_least")):
        for key, target_key in mapping.items():
            if key not in metrics or target_key not in targets:
                continue
            value, target = float(metrics[key]), float(targets[target_key])
            ok = abs(value - target) <= tolerance if rule == "near" else value >= target - tolerance
            checks[key] = {
                "simulated": round(value, 4),
                "paper": target,
                "abs_delta": round(abs(value - target), 4),
                "rule": rule,
                "within_tolerance": bool(ok),
            }
    # Localization error is "smaller is better"; paper reports +/- 0.15 m.
    if "localization_error_m" in metrics and "localization_error_m" in targets:
        value = float(metrics["localization_error_m"])
        target = float(targets["localization_error_m"])
        checks["localization_error_m"] = {
            "simulated": round(value, 4),
            "paper": target,
            "abs_delta": round(abs(value - target), 4),
            "rule": "at_most",
            "within_tolerance": bool(value <= target + tolerance),
        }
    return {
        "tolerance": tolerance,
        "checks": checks,
        "pass": all(bool(c["within_tolerance"]) for c in checks.values()),
    }
