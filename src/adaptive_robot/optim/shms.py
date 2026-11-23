"""Snail-inspired Heuristic Meta Search (SHMS).

Port of the meta-heuristic in ``legacy/train.py`` with injectable evaluation,
seeded randomness and a recorded search trace.  Each "snail" is a candidate
hyperparameter set; candidates take stochastic steps and a fraction of the
population is randomly relocated to escape local minima.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from ..config import SHMSConfig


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


class SHMSOptimizer:
    """Search a discrete/continuous hyperparameter space with SHMS."""

    def __init__(
        self,
        search_space: Dict[str, Sequence[Any]],
        evaluator: Callable[[Dict[str, Any]], float],
        config: SHMSConfig | None = None,
    ):
        self.search_space = dict(search_space)
        self.evaluator = evaluator
        self.config = config or SHMSConfig()
        self.rng = np.random.default_rng(self.config.seed)

    def _random_params(self) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        for key, values in self.search_space.items():
            values = list(values)
            if not values:
                raise ValueError(f"empty search space for {key}")
            if isinstance(values[0], (int, np.integer)):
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
            if isinstance(values[0], (int, np.integer)):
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
