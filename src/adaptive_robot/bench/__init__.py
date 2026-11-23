"""Paired terrain-adaptive benchmark (D-031).

The runner drives the real :mod:`adaptive_robot.sim.gym` through matched
episodes for the proposed controller and every baseline; the report writers
emit strictly simulated, reproducible results with explicit provenance.
"""

from __future__ import annotations

from .runner import (
    AGGREGATE_METRICS,
    MIN_SIGN_TEST_NONZERO,
    ORACLE_NAME,
    PAIRED_METRICS,
    PROPOSED_METHOD,
    BenchmarkResult,
    BenchmarkRunner,
    compute_spl,
)
from .report import write_json, write_markdown

__all__ = [
    "BenchmarkRunner", "BenchmarkResult", "PROPOSED_METHOD", "ORACLE_NAME",
    "AGGREGATE_METRICS", "PAIRED_METRICS", "MIN_SIGN_TEST_NONZERO",
    "compute_spl", "write_json", "write_markdown",
]
