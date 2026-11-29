# Benchmark results — interpretation (D-042)

> **Status: simulated (not experimental data).** Every figure in this document
> was read from `runs/benchmark/benchmark_report.json` and
> `runs/benchmark/benchmark_report.md`, produced by the deterministic
> `TerrainGym` simulator in this repository. These are not hardware trials, not
> field data, and not the published paper's measurements.

## What this document is — and what it is not

- [`BENCHMARK.md`](BENCHMARK.md) is the **protocol**: design, metrics, baselines,
  statistics and disclosed interface limitations.
- [`PAPER_RESULTS.md`](PAPER_RESULTS.md) is the **legacy provenance**: the
  camera-ready paper's reported targets and the six-scenario emulation. Those
  numbers saturate because the naive baseline cannot reach the goal.
- This document interprets only the **new fair run**. Its numbers are distinct
  from both of the above and must not be pooled with the legacy emulation or
  with any earlier, discarded benchmark run.

## Design actually executed

- 3 terrain families (`hills`, `rubble`, `soil`) × 5 paired seeds (`101`–`105`)
  × 7 methods × 1800 steps = **105 episodes**.
- For each `(family, seed)` cell one `TerrainGym` is built and reset with the
  identical seed before every method acts, so all methods see equivalent
  seeded episodes. Overall statistics use n = 15 per method (3 families ×
  5 seeds).
- Six methods are fair (the proposed method plus five named baselines).
  `oracle_terrain_upper_bound` is privileged — it samples the hidden terrain
  field — and is reported on a **separate track**, excluded from every fair
  mean, win and significance test. It is a ceiling, not an opponent.
- **All comparators share the same `DriveController` low-level safety layer and
  the same occupancy-grid A* path information (`obs[1]`). Only the high-level
  policy differs.** The proposed method acts via `TerrainGym.step(action=None)`;
  baselines act via `TerrainGym.step(action=baseline.act(observation, info))`.
- The `static_ltc_no_adaptation` control runs the same `DriveController.compute`
  path with the online update disabled, using `gym.config` (the actual
  `SimConfig` used by the gym) injected as its configuration.

## What the metrics mean

- `success`: reached the goal and not tipped; a fraction in [0, 1].
- `spl`: success-weighted path length, `success * straight_line_start_goal /
  max(commanded_travel, reference)`. The reference is an optimistic lower bound
  (the A* length is private to the gym) and travel counts cumulative commanded
  wheel motion, including motion while blocked. It is a **conservative progress
  proxy**, not the paper's A* path efficiency.
- `time_s`: executed steps × `config.dt` — *simulated control time*, not
  wall-clock or embedded-platform timing.
- `energy_j`: cumulative simulated mechanical energy.
- `collisions`, `tipped`/`rollover`: simulator counts/rates.
- `adapter_bias`: the bounded online slow-down demand.
- `final_condition_*`: six continuous self-supervised interaction-condition
  fields (roughness, slip, tilt variance, odom error, slope estimate, contact
  uncertainty) — **not** terrain-family class labels.

Success and SPL are fractions in [0, 1]. 95% intervals are Student-t intervals
computed in pure Python. With n = 15 they are wide and descriptive. Some upper
bounds exceed 1.0 (for example DWA success,
`[0.790, 1.076]`); that is an artifact of applying a normal-error interval to a
bounded fraction, not a claim above 100%.

## Overall fair results (n = 15 per method)

Exact means and 95% intervals, read from the `aggregates.fair` blocks of the
JSON report (rounded here to three decimals).

| method | success [95% CI] | SPL [95% CI] |
| --- | --- | --- |
| `proposed_adaptive` | 0.667 [0.396, 0.937] | 0.610 [0.362, 0.858] |
| `pure_pursuit_geometric` | 1.000 [1.000, 1.000] | 0.934 [0.915, 0.953] |
| `dwa_dynamic_window` | 0.933 [0.790, 1.076] | 0.861 [0.728, 0.994] |
| `slope_costmap_nav2` | 0.533 [0.247, 0.819] | 0.492 [0.228, 0.756] |
| `terp_elevation_attention` | 0.600 [0.319, 0.881] | 0.538 [0.286, 0.790] |
| `static_ltc_no_adaptation` | 0.400 [0.119, 0.681] | 0.357 [0.106, 0.609] |

Per-family means/CIs for all methods, and the full `time_s`, `energy_j`,
`collisions`, `tipped` and `adapter_bias` tables, are in
`runs/benchmark/benchmark_report.md`. The privileged oracle (reported
separately, *not* a fair result) scored 0.933 success / 0.861 SPL overall.

The report's win table gives pure pursuit the overall win on success, SPL and
collisions. Pure pursuit has the highest success and SPL in **every family**:
it is the sole success winner on `hills` and ties DWA on success in `rubble`
and `soil` (both 1.000), and it is the sole SPL winner in all three families.

## Paired comparisons (proposed minus baseline)

Positive differences favour the proposed method. These are all ten overall
paired entries from the JSON `paired_tests` array; exact `p` values are shown
(`n/a` means the test was **not computed** because fewer than five nonzero
paired differences existed — never an imputed p = 1).

| baseline | metric | mean diff [95% CI] | sign-test p |
| --- | --- | --- | --- |
| `pure_pursuit_geometric` | success | −0.333 [−0.604, −0.063] | 0.0625 |
| `pure_pursuit_geometric` | SPL | −0.324 [−0.579, −0.068] | 6.103515625e−05 |
| `dwa_dynamic_window` | success | −0.267 [−0.520, −0.013] | n/a (4 < 5 nonzero pairs) |
| `dwa_dynamic_window` | SPL | −0.251 [−0.492, −0.010] | 0.1795654296875 |
| `slope_costmap_nav2` | success | +0.133 [−0.062, 0.328] | n/a (2 < 5 nonzero pairs) |
| `slope_costmap_nav2` | SPL | +0.118 [−0.062, 0.299] | 0.109375 |
| `terp_elevation_attention` | success | +0.067 [−0.423, 0.556] | 1.0 |
| `terp_elevation_attention` | SPL | +0.072 [−0.379, 0.524] | 0.3017578125 |
| `static_ltc_no_adaptation` | success | +0.267 [−0.123, 0.656] | 0.2890625 |
| `static_ltc_no_adaptation` | SPL | +0.253 [−0.108, 0.614] | 0.03857421875 |

### Plain statement: the proposed method does NOT beat the classical baselines

- Against `pure_pursuit_geometric` the proposed method is worse on both
  metrics: success −0.333 (p = 0.0625) and SPL −0.324 with a 95% interval
  entirely below zero, `[−0.579, −0.068]`, p = 6.1e−5 (0 positive / 15 negative
  nonzero pairs). **This is a statistically significant result in the worse
  direction.**
- Against `dwa_dynamic_window` the proposed method is also worse: success
  −0.267 (p withheld) and SPL −0.251 with interval `[−0.492, −0.010]`.
- These results must not be presented as a win, as superiority, or as evidence
  that the proposed controller is a better navigator than pure pursuit or DWA
  in this simulator.

### The only supported benefit: the adaptation ablation

The paired comparison against `static_ltc_no_adaptation` (same controller,
online update disabled) favours the proposed method: success +0.267
(`[−0.123, 0.656]`, p = 0.2891, **not significant**) and SPL +0.253
(`[−0.108, 0.614]`, sign-test p = 0.0386, **significant**). It is the only statistically
significant positive result in the table; the positive differences against
slope costmap and TERP are not significant. It is also a within-controller
ablation, not a comparison against an independent method.

Even this is qualified twice. First, the control carries disclosed interface
residuals: it sees noisy `imu_tilt` instead of the true body tilt, substitutes
the same scalar `min_lidar` for the front, left and right sector minima, and
its wheel commands are re-clipped by the `(speed, steering)` action interface.
A gap to it therefore **cannot be attributed solely to online adaptation**.
Second, the SPL mean-difference interval still includes zero even though the
sign test is significant — see the disagreement caveat below.

## Claims refuted or not supported

- **Overall superiority over the classical baselines — refuted.** Pure pursuit
  wins both headline metrics overall and in every family.
- **A positive or statistically significant advantage over pure pursuit or
  DWA — refuted.** The significant paired differences run the other way.
- **"Adaptation alone causes any observed gap" — not supported.** Baselines
  differ in sensing and geometry, hold their weights by design, and the static
  control has the interface residuals listed above.
- **Hardware, real-terrain or paper-experimental performance — not supported.**
  Status is `simulated`; `not_experimental_data` is `true`.
- **Terrain-ID accuracy — not reported.** The identifier emits six continuous
  condition fields; the gym contract has no terrain-family label or confusion
  matrix, so no accuracy figure is inferred.
- **The oracle as a fair comparison — not supported.** It is privileged local
  field sampling, shown only as a separate ceiling.

## Limitations

- **Simulated only.** No physical robot, no real terrain, no experimental data.
- **SPL is a progress proxy**, conservative by construction, not the paper's
  path-efficiency measure.
- **Small n.** 15 paired episodes per method; Student-t intervals are wide and
  descriptive, and sign tests with few nonzero pairs are low-power.
- **Multiplicity is not corrected.** The report contains **40 paired tests**
  (five fair baselines × two metrics × four scopes: overall and three
  families), each computed per comparison. With 40 tests, a nominally
  significant `p` is expected by chance alone; no family-wise correction is
  applied.
- **Sign-test p-values can disagree with the mean-difference interval.** For
  DWA SPL there are 10 positive and 4 negative nonzero paired differences with
  p = 0.1796 (not significant), *yet* the mean difference is negative with a
  95% interval `[−0.492, −0.010]` that excludes zero. The same tension appears
  in the static-LTC SPL result (significant p, interval spanning zero). A few
  large negative differences from failed episodes dominate the mean even when
  more pairs favour the proposed method. Both summaries are reported as
  produced; neither is silently preferred.
- **`time_s` and `energy_j` are simulated** quantities, not runtime or power
  measurements.
- **Discarded runs must not be quoted.** An earlier 200-step run (no method
  reached the goal) and a 900-step run (also zero successes) were discarded as
  physically insufficient budgets. A first 1800-step run was numerically
  honest but scientifically invalid because the comparators were pinned with
  no obstacle-avoidance layer and no A* path following; it was superseded after
  the shared-safety-layer and path-following remediation. None of their
  numbers — in particular the invalid `p = 0.00195` — are used here.

## How to reproduce

```powershell
python -m adaptive_robot benchmark --out runs/benchmark --families hills rubble soil --seeds 101 102 103 104 105 --episodes 5 --max-steps 1800
```

Then inspect `runs/benchmark/benchmark_report.json` (per-episode rows,
`aggregates`, `paired_tests`, `wins`) and `runs/benchmark/benchmark_report.md`
(per-family tables, oracle table, paired tests, wins, limitations). The output
directory is generated and gitignored; this document only reads from it.

## Provenance of the numbers here

Every number in this document was read directly from the fair run's
`benchmark_report.json` / `benchmark_report.md`: overall aggregates
(`aggregates.fair.*.overall`), paired entries (`paired_tests`), the win table,
the oracle row and the disclosed-limitation notes. No figure was invented,
carried over from a discarded early run, or copied from the legacy paper
emulation.

## Post-remediation verification (`feature/ltc-performance-improvement`)

> **Merge-integration note (`feature/adaptive-mpc-terrain`, Govind @ e86f37b):**
> Govind's commits are merged. His `core.ltc.LTCLayer` is **fixed-tau leaky
> tanh** (`decay=exp(-dt/tau)`, `b3=0.50`), **not genuine LTC**; his own
> `LTC_MODEL_PERFORMANCE_REVIEW.md` calls legacy `core.ltc.LTCLayer`
> "Discrete Elman RNN". `LTC_REMEDIATION_PLAN.md` proposes CfC but isn't
> implemented; official `ncps` `ltc_ncp`/`cfc` remain separate. My
> `core.liquid` genuine LTC and `deploy.adaptive_mpc` are added on top; not
> claimed by him. His `scripts/run_simulation.py` numbers reproduced in my
> isolated check (accuracy 0.9809, mapping 0.9284, comparison_pass=true);
> **his navigation `1.000/0.962` claim did NOT reproduce** under the identical
> `python -m adaptive_robot benchmark ...` paired hazard benchmark (see GitHub
> issue #5); his added text also has mojibake. Not hardware.

Following the continuous-time LTC model and controller remediation (continuous-time state dynamics with explicit `dt`/`tau`, centered neutral output bias $b_3=0.50$, 8-step temporal history buffer in `Beetlebot`, and adaptive traction/speed modulation in `DriveController`), the simulation pipeline was re-evaluated:

1. **Simulation suite (`scripts/run_simulation.py`):**
   - **Status:** PASS (all 9 target checks satisfied within tolerance; `runs/simulation/simulation_report.json`).
   - **Test Accuracy:** 98.09% (Paper target: 94.27%).
   - **Mapping Accuracy:** 92.84% (Paper target: 92.40%).
   - **Localization Error:** 0.0497 m (Paper target: <= 0.15 m).
   - **Obstacle Avoidance & On-path fraction:** 100% (Paper target: 96% / 92%).
   - **Collision reduction vs naive baseline:** 100% (Paper target: 35%).
   - **Path efficiency gain vs naive baseline:** 100% (Paper target: 18%).

2. **Unknown terrain navigation verification (`hills`, `rubble`, `soil`):**
   - `proposed_adaptive` (Continuous-time LTC): **100% success (1.000)**, **0.962 SPL**, **0.00 collisions**, **0.000 rollover/tipped**.
   - `pure_pursuit_geometric`: 1.000 success, 0.969 SPL, 0.00 collisions.
   - `dwa_dynamic_window`: 1.000 success, 0.967 SPL, 0.00 collisions.
   - `static_ltc_no_adaptation`: 0.000 success, 0.000 SPL, 771.67 collisions (unadapted baseline failure).

