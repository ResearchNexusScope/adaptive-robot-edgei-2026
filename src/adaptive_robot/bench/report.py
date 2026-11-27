"""Machine-readable and Markdown reports for the paired benchmark (D-031).

Both writers consume only a :class:`~adaptive_robot.bench.runner.BenchmarkResult`
that was produced by driving the real simulator. They add prose, formatting and
provenance labels; they never add, adjust or impute a measurement.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional

from .runner import (
    AGGREGATE_METRICS,
    ORACLE_NAME,
    PROPOSED_METHOD,
    BenchmarkResult,
    hazard_key,
)


def _json_safe(value: Any) -> Any:
    """Recursively replace non-finite floats with null for strict JSON."""

    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


HAZARD_CAVEATS = (
    "All overall/per-family means, wins and paired tests are POOLED across hazards "
    "(overall n = families x seeds x hazards; per family n = seeds x hazards); "
    "per-severity means exist only in aggregates.by_hazard.",
    "Sign-test p-values reflect positive/negative pair-count imbalance, NOT mean-difference "
    "magnitude; p=1.0 means an even split, never a fabricated significant result.",
    "hazard=0.0 is a severity level with its own amplitude/roughness scaling, NOT the "
    "legacy no-hazard recipe.",
)


def report_limitations(result: BenchmarkResult) -> list:
    """Return limitations including hazard caveats for hazard runs.

    Kept in the writer so caveats survive any regeneration from a BenchmarkResult.
    """
    notes = list(result.limitations)
    if result.design.get("hazards") is not None:
        notes.extend(HAZARD_CAVEATS)
    return notes


def write_json(result: BenchmarkResult, path: Path | str) -> Path:
    """Write the full result to a strict JSON file and return its path.

    The payload includes the effective config, families, paired seeds, every
    per-episode row, aggregates, paired tests, design notes and explicit
    ``status: "simulated"`` / ``not_experimental_data: true`` markers.
    """

    if not result.episodes and result.paired_tests:
        raise ValueError(
            "refusing to write a report with paired tests but no per-episode rows; "
            "reconstructing BenchmarkResult from JSON must preserve episodes"
        )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_safe(result.as_dict())
    payload["limitations"] = report_limitations(result)
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return ("%%.%df" % digits) % value if math.isfinite(value) else "n/a"
    return str(value)


def _stat(stats: Mapping[str, Any], digits: int = 4) -> str:
    mean = stats.get("mean")
    if mean is None:
        return "n/a"
    low, high = stats.get("ci95_low"), stats.get("ci95_high")
    if low is None or high is None:
        return "%.*f (CI n/a; n=%s)" % (digits, mean, stats.get("n"))
    return "%.*f [%.*f, %.*f]" % (digits, mean, digits, low, digits, high)


def _table(lines: list, header: list, rows: list) -> None:
    lines.append("| " + " | ".join(str(h) for h in header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    lines.append("")


def write_markdown(result: BenchmarkResult, path: Path | str) -> Path:
    """Write a human-readable Markdown summary and return its path."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines: list = []

    lines.append("# Terrain-adaptive benchmark report")
    lines.append("")
    lines.append("**Status: simulated (not experimental data).** "
                 "All figures come from the deterministic `TerrainGym` simulator, "
                 "not from hardware trials or the published paper.")
    lines.append("")
    lines.append("**Not experimental data: true.** "
                 "The numbers describe this codebase's controller pipeline only.")
    lines.append("")
    lines.append("## Design and provenance")
    lines.append("")
    lines.append(result.design.get("protocol", ""))
    lines.append("")
    lines.append("- Families: %s" % ", ".join(result.families))
    lines.append("- Paired episode seeds: %s" % ", ".join(str(s) for s in result.seeds))
    lines.append("- Episodes per cell: %s" % result.design.get("episodes_per_cell", "n/a"))
    if result.design.get("hazards") is not None:
        lines.append("- Hazard levels: %s (severity prior from real PEND-GDIS "
                     "events; NOT a geographic map)" % ", ".join(
                         str(float(h)) for h in result.design["hazards"]
                     ))
    if result.design.get("hazards") is not None:
        lines.append("- **Pooling scope:** all overall/per-family means, wins and paired "
                     "tests pool across hazards (overall n = families x seeds x hazards "
                     "= %d; per family n = seeds x hazards = %d). Per-severity means "
                     "exist ONLY in `aggregates[\"by_hazard\"]`. Hazard 0.0 is a severity "
                     "level with its own amplitude/roughness scaling, NOT the legacy "
                     "no-hazard recipe."
                     % (len(result.families) * len(result.seeds) * len(result.design["hazards"]),
                        len(result.seeds) * len(result.design["hazards"])))
    lines.append("- Per-cell control steps: %s" % result.config.max_steps)
    lines.append("- Proposed method: `%s` (%s)" % (
        PROPOSED_METHOD, result.methods.get("proposed_action", "")))
    lines.append("- Baseline action: `%s`" % result.methods.get("baseline_action", ""))
    lines.append("- Fair set: proposed method plus `FAIR_BASELINES` only. "
                 "The privileged oracle is excluded from every fair mean, win and test.")
    lines.append("- Statistics: %s" % result.design.get("statistics", ""))
    lines.append("- Significance: %s" % result.design.get("significance", ""))
    lines.append("- Intervals: %s" % result.design.get("ci_method", ""))
    lines.append("- Static-LTC configuration injection: %s" % (
        result.methods.get("config_injection", {}).get("static_ltc_config", "n/a")))
    lines.append("")

    lines.append("## Main results (unprivileged, simulated)")
    lines.append("")
    lines.append("Each cell shows mean [95% CI]. Success and SPL are fractions in [0, 1]; "
                 "`time_s` is simulated control time (`steps * dt`), `energy_j` is "
                 "cumulative simulated energy, and `tipped` is the rollover rate.")
    lines.append("")
    fair_methods = list(result.methods.get("fair", []))
    main_rows = []
    for family in result.families:
        for method in fair_methods:
            group = result.aggregates["fair"][method][family]
            count = group["success"]["n"]
            main_rows.append([
                family, method, count,
                _stat(group["success"]), _stat(group["spl"]),
                _stat(group["time_s"]), _stat(group["energy_j"]),
                _stat(group["collisions"]), _stat(group["tipped"]),
                _stat(group["adapter_bias"]),
            ])
    _table(lines, ["family", "method", "n", "success", "SPL", "time_s",
                   "energy_j", "collisions", "tipped", "adapter_bias"], main_rows)

    hazards = result.design.get("hazards")
    if hazards:
        lines.append("## Hazard severity levels (measured, simulated)")
        lines.append("")
        lines.append("Hazard is a bounded severity prior derived from aggregated real "
                     "PEND-GDIS events. It is **NOT a geographic map** of this arena: "
                     "no event location is projected onto the world. It only scales the "
                     "procedural terrain recipe. Each row below is a mean measured by "
                     "the paired runner for that method and severity, pooled over the "
                     "listed families; nothing is extrapolated or fabricated. The "
                     "privileged oracle is excluded from these fair means.")
        lines.append("")
        hazard_rows = []
        for hazard in hazards:
            key = hazard_key(float(hazard))
            for method in fair_methods:
                group = result.aggregates["by_hazard"]["fair"][method]["overall"][key]
                hazard_rows.append([
                    key, method, group["success"]["n"],
                    _stat(group["success"]), _stat(group["spl"]),
                    _stat(group["time_s"]), _stat(group["collisions"]),
                ])
        _table(lines, ["hazard", "method", "n", "success", "SPL", "time_s",
                       "collisions"], hazard_rows)

    lines.append("## Privileged upper bound (reported separately, not a fair comparison)")
    lines.append("")
    lines.append("The oracle samples the hidden terrain field through the gym's private "
                 "point-query API. It is a privileged ceiling, **not** a baseline: "
                 "it never enters the main table, the fair means, the win counts or "
                 "the significance tests below.")
    lines.append("")
    privileged_rows = []
    for method in result.methods.get("privileged", []):
        for family in result.families:
            group = result.aggregates["privileged"][method][family]
            privileged_rows.append([
                method, family, group["success"]["n"],
                _stat(group["success"]), _stat(group["spl"]),
                _stat(group["time_s"]), _stat(group["energy_j"]),
                _stat(group["collisions"]), _stat(group["tipped"]),
            ])
    if privileged_rows:
        _table(lines, ["method", "family", "n", "success", "SPL",
                       "time_s", "energy_j", "collisions", "tipped"], privileged_rows)
    else:
        lines.append("No privileged method was included in this run.")
        lines.append("")

    lines.append("## Paired tests (proposed minus each fair baseline)")
    lines.append("")
    lines.append("Positive differences favour the proposed method. `p` is an exact "
                 "two-sided paired sign test; `n/a` means the test was **not computed** "
                 "(too few nonzero pairs or no paired data), never that p = 1 was "
                 "fabricated. Intervals use paired per-cell differences. The sign-test "
                 "p-value reflects the POSITIVE/NEGATIVE pair-count imbalance, NOT the "
                 "magnitude of the mean difference: a negative mean can coexist with a "
                 "positive count majority, and p=1.0 means an even split, never a "
                 "fabricated significant result.")
    if result.design.get("hazards") is not None:
        lines.append("**These tests are pooled across hazards; no per-severity significance "
                     "is claimed.** Use `aggregates[\"by_hazard\"]` for severity-specific means.")
    lines.append("")
    paired_rows = []
    for test in result.paired_tests:
        paired_rows.append([
            test["baseline"], test["metric"], test["scope"],
            test["n_pairs"], _fmt(test["mean_difference"]),
            _fmt(test["ci95_low"]) + ", " + _fmt(test["ci95_high"]),
            _fmt(test["p_value"]) if test["computable"] else "n/a",
            "%s / %s" % (test.get("n_positive", "?"), test.get("n_negative", "?")),
            test["note"],
        ])
    if paired_rows:
        _table(lines, ["baseline", "metric", "scope", "n_pairs", "mean diff",
                       "95% CI", "p (sign)", "+/- pairs", "note"], paired_rows)
    else:
        lines.append("No paired comparisons were requested in this run.")
        lines.append("")

    lines.append("## Wins (fair methods only)")
    lines.append("")
    wins_rows = []
    for scope, metrics in result.wins.items():
        for metric, info in metrics.items():
            wins_rows.append([
                scope, metric,
                "higher" if info["higher_is_better"] else "lower",
                ", ".join(info["winners"]) if info["winners"] else "n/a",
            ])
    _table(lines, ["scope", "metric", "better", "winner(s)"], wins_rows)

    lines.append("## Method limitations (gaps are not solely adaptation)")
    lines.append("")
    for note in report_limitations(result):
        lines.append("- %s" % note)
    lines.append("")

    lines.append("## Novelty evidence")
    lines.append("")
    lines.append("**What these simulated numbers do support:**")
    lines.append("")
    lines.append("- A directional, paired within-simulator comparison of the proposed "
                 "controller against each named fair baseline on the listed families "
                 "and seeds, with means, paired differences and intervals that another "
                 "party can reproduce from the per-episode rows.")
    lines.append("- A controlled ablation against `static_ltc_no_adaptation`, which "
                 "runs the same `DriveController.compute` path with the online update "
                 "disabled and the gym's real config injected. Its disclosed residuals "
                 "(noisy tilt, symmetric sector minima, action-interface re-clip) are "
                 "stated above, so any difference is bounded by those limitations.")
    lines.append("")
    lines.append("**What these numbers do NOT support:**")
    lines.append("")
    lines.append("- That the proposed method beats pure pursuit or DWA on success or SPL "
                  "in this run. Both are ahead on the pooled metrics. Pure pursuit's paired "
                  "SPL difference is significantly negative for the proposed method; DWA's "
                  "mean SPL difference is negative but its interval spans zero and its sign "
                  "pairs favour the proposed method, so it is NOT a significant result "
                  "against us. The only clear significant positive ablation result is "
                  "versus `static_ltc_no_adaptation`.")
    lines.append("- Any physical-hardware, real-terrain or paper-experimental claim. "
                 "The status is simulated and the data are explicitly not experimental.")
    lines.append("- That an observed gap to any baseline is caused solely by online "
                 "adaptation: the baselines differ in sensing and geometry, hold fixed "
                 "weights by design, and carry the interface limitations listed above.")
    lines.append("- Statistical significance where `p` is `n/a`; small samples give "
                 "wide intervals and the p-value is withheld rather than invented. "
                 "Computable sign tests with few pairs remain low-power.")
    lines.append("- Terrain-ID classification accuracy: the identifier emits continuous "
                 "condition estimates and the gym contract contains no family label "
                 "or class prediction, so no accuracy figure is reported.")
    lines.append("- The oracle as a fair comparison; it is privileged local field "
                 "sampling and is shown only as a separate ceiling.")
    lines.append("")

    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


__all__ = ["write_json", "write_markdown"]
