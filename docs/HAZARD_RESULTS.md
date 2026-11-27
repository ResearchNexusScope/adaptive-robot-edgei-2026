# Hazard-conditioned benchmark results (D-063)

> **Status: simulated (not experimental data).** Every navigation figure below was
> read from `runs/benchmark_hazard/benchmark_report.json` (315 `per_episode`
> rows, `aggregates.fair`, `aggregates.by_hazard`, `paired_tests`, `wins`,
> `limitations`) and cross-checked against
> `runs/benchmark_hazard/benchmark_report.md`. Every TFLite figure was read from
> `runs/tf_training/inference_report.json` and `training_summary.json`. These are
> deterministic-simulator and offline-deployment measurements, **not** hardware
> trials, field data, or the published paper's measurements.

## Headline honest result

In this hazard-conditioned simulated run the proposed adaptive controller
**does not beat the classical baselines on the headline navigation metrics**.
Pooled over all hazards, `proposed_adaptive` scores **0.644 success / 0.594 SPL**,
against **0.822 / 0.769** for `pure_pursuit_geometric` and **0.778 / 0.719** for
`dwa_dynamic_window`. The pooled paired SPL difference against pure pursuit is
significantly **against** the proposed method (−0.175, sign-test p = 2.84e−9,
2 positive / 37 negative pairs). Against DWA the mean difference is negative
(−0.125) but its 95% interval spans zero, so **no significant mean disadvantage
is established** there.

The one clear significant *positive ablation* result is the controlled ablation
against `static_ltc_no_adaptation` (SPL +0.317, p = 4.63e−7, 29 positive / 2 negative
pairs) — a within-controller ablation with disclosed sensing/interface
residuals, not an independent-method comparison. All six fair methods degrade
at hazard = 1.0.

The TFLite artifacts are **deployment-only**. Float TFLite prediction is
numerically identical to Keras on the single tested synthetic window; INT8
differs by 0.000814. No navigation metric was measured for TFLite, and the
benchmark used the NumPy controller, not a TFLite model.

## Design actually executed

- **3 terrain families** (`hills`, `rubble`, `soil`) × **3 hazard levels**
  (`0.0`, `0.5`, `1.0`) × **5 paired seeds** (`101`–`105`) × **7 methods**
  (proposed + 5 fair baselines + 1 privileged oracle), with a **1800-step cap** per
  episode (actual step counts vary because episodes terminate on goal, rollover or truncation)
  per episode = **315 episodes** (45 rows per method; 105 rows per family; 105
  rows per hazard level).
- Cells are `(family, seed, hazard)`. For each cell **one `TerrainGym` is built
  at that hazard and reset with the identical family/seed/hazard before every
  method acts**, so every method in a cell sees the same seeded terrain at that
  severity. `hazard_prior` is copied into every per-episode row.
- Six methods form the **fair set**: `proposed_adaptive`,
  `pure_pursuit_geometric`, `dwa_dynamic_window`, `slope_costmap_nav2`,
  `terp_elevation_attention`, `static_ltc_no_adaptation`.
  `oracle_terrain_upper_bound` is **privileged** (it samples the hidden terrain
  field), reported on a separate track, and excluded from every fair mean, win
  and significance test.
- **Pooling scope (mandatory reading rule):** all overall and per-family means,
  paired tests and wins are **pooled across hazards** — overall n = 3 families
  × 5 seeds × 3 hazards = **45**; per family n = 5 seeds × 3 hazards = **15**.
  Per-severity means exist **only** in `aggregates["by_hazard"]`. No
  per-severity significance is claimed.
- **`hazard = 0.0` is a severity level with its own amplitude/patch/roughness
  scaling, NOT the legacy no-hazard recipe.** The earlier no-hazard benchmark
  (`docs/RESULTS.md`) is a different run and must not be pooled with these
  numbers.
- `success`: reached goal and not tipped. `spl`:
  `success * straight_line_start_goal / max(commanded_travel, reference)` — a
  conservative progress proxy (straight-line reference and commanded travel
  that counts blocked motion), **not** the paper's A* path efficiency.
  `time_s` is simulated control time (`steps × dt`), not wall-clock.
- Statistics: per-cell means with 95% Student-t intervals; paired differences
  `proposed_minus_baseline`; exact two-sided binomial sign tests, withheld when
  fewer than five nonzero pairs exist.

## Pooled fair results (across hazards, n = 45 per method)

Means with 95% intervals, read from `aggregates.fair.*.overall`. The oracle is
excluded.

| method | success [95% CI] | SPL [95% CI] |
| --- | --- | --- |
| `proposed_adaptive` | 0.6444 [0.4990, 0.7899] | 0.5940 [0.4596, 0.7283] |
| `pure_pursuit_geometric` | 0.8222 [0.7061, 0.9384] | 0.7692 [0.6601, 0.8782] |
| `dwa_dynamic_window` | 0.7778 [0.6515, 0.9041] | 0.7191 [0.6019, 0.8363] |
| `slope_costmap_nav2` | 0.3333 [0.1901, 0.4766] | 0.3108 [0.1772, 0.4445] |
| `terp_elevation_attention` | 0.4889 [0.3370, 0.6408] | 0.4407 [0.3036, 0.5779] |
| `static_ltc_no_adaptation` | 0.3111 [0.1705, 0.4518] | 0.2774 [0.1517, 0.4030] |

The pooled win table gives pure pursuit the fair win on success, SPL and
collisions; DWA wins simulated time and slope costmap wins simulated energy;
the proposed method wins the lowest tipped rate. None of these pooled wins is a
per-severity claim.

## By hazard severity (fair means, pooled over families, n = 15 per cell)

Read from `aggregates.by_hazard.fair.<method>.overall.<hazard>`. Values are
`success / SPL`; no significance is attached to these rows.

| method | h = 0.0 | h = 0.5 | h = 1.0 |
| --- | --- | --- | --- |
| `proposed_adaptive` | 0.7333 / 0.6743 | 0.7333 / 0.6744 | 0.4667 / 0.4332 |
| `pure_pursuit_geometric` | 1.0000 / 0.9338 | 0.9333 / 0.8745 | 0.5333 / 0.4992 |
| `dwa_dynamic_window` | 1.0000 / 0.9236 | 0.8000 / 0.7404 | 0.5333 / 0.4933 |
| `slope_costmap_nav2` | 0.4000 / 0.3737 | 0.4000 / 0.3739 | 0.2000 / 0.1849 |
| `terp_elevation_attention` | 0.6000 / 0.5376 | 0.5333 / 0.4817 | 0.3333 / 0.3030 |
| `static_ltc_no_adaptation` | 0.4000 / 0.3566 | 0.4000 / 0.3571 | 0.1333 / 0.1185 |

**Every method is worse at h = 1.0 than at h = 0.0 on both metrics in this
run.** The proposed method is essentially flat between h = 0.0 and h = 0.5
(0.7333 / 0.6743 vs 0.7333 / 0.6744) and then drops to 0.4667 / 0.4332. This is
a measured severity trend inside the simulator, not a field observation.

## Paired tests (pooled across hazards; proposed minus baseline)

Positive differences favour the proposed method. All rows are from
`paired_tests` with `scope = "overall"`, `n_pairs = 45`; `p` is the exact
two-sided sign test. **The sign-test p-value reflects the positive/negative
pair-count imbalance, NOT the magnitude of the mean difference** — a negative
mean can coexist with a positive count majority, and `p = 1.0` means an even
split, never a fabricated significance.

| baseline | mean SPL diff [95% CI] | positive / negative pairs | sign-test p | reading |
| --- | --- | --- | --- | --- |
| `pure_pursuit_geometric` | −0.1752 [−0.3139, −0.0364] | 2 / 37 | 2.84e−9 | significantly **against** proposed |
| `dwa_dynamic_window` | −0.1251 [−0.2541, +0.0039] | 28 / 9 | 0.00256 | interval spans zero: **NOT a significant result against proposed**; the small p comes from the positive count majority, which favours proposed |
| `slope_costmap_nav2` | +0.2831 [+0.1528, +0.4135] | 14 / 15 | 1.0000 | even sign split: no sign-test evidence despite a positive mean |
| `terp_elevation_attention` | +0.1533 [−0.0584, +0.3649] | 29 / 10 | 0.0034 | count-majority significant; mean interval spans zero |
| `static_ltc_no_adaptation` | +0.3166 [+0.1604, +0.4728] | 29 / 2 | 4.63e−7 | clear significant ablation benefit |

For completeness on the success metric (also pooled, n = 45): pure pursuit
−0.1778 [−0.3251, −0.0305], p = 0.0386 (2 / 10) — significantly against the
proposed method; static LTC +0.3333 [+0.1639, +0.5028], p = 0.00073 (17 / 2).
**These tests are pooled across hazards; no per-severity significance is
claimed.** Where `p` is `n/a` in the full report, the test was *not computed*
(fewer than five nonzero pairs), never p = 1. The report contains 40 paired
tests in total, computed per comparison with no multiplicity correction.

## TFLite measurements (deployment-only; no navigation result)

Read from `runs/tf_training/inference_report.json`. Python **3.13.15**,
TensorFlow **2.21.0**. One synthetic 8-step window
(`runs/tf_training/X_norm.npy`, generated by the D-051 formulas), 3-call warmup,
**100 timed calls**; latency excludes model load and dataset generation.

| model / metric | value |
| --- | --- |
| Keras prediction (single window) | 0.95343 |
| Float TFLite prediction | 0.95343 |
| INT8 TFLite prediction | 0.95261 |
| Float abs. delta vs Keras | 0.000000 |
| INT8 abs. delta vs Keras | 0.000814 |
| Keras mean wall-clock / p50 (100 calls) | 109.67 ms / 102.06 ms |
| Float TFLite mean wall-clock / p50 | 0.0214 ms / 0.0209 ms |
| INT8 TFLite mean wall-clock / p50 | 0.0371 ms / 0.0363 ms |

Any ratio formed from these timings (e.g. roughly 5.1e3× Keras/float and 3.0e3×
Keras/INT8 by mean wall-clock) is a **single-window, framework-overhead-inflated
wall-clock comparison on one warm CPU thread**. It is **not** pure inference
compute speed, **not** a hardware benchmark, and **not** a navigation benefit.
The report explicitly states `synthetic_sensor_windows = true`,
`not_real_robot_data = true`, `not_experimental_data = true`, and
`severity_weights_are_modelling_choice = true`; the hazard targets come from
real PEND-GDIS events (source SHA-256
`3783ed736a9ef62557f944ddfd0f284ac82731597703ebac7f8842fa3d2d2fcf`). The
Keras test MAE 0.00512 / RMSE 0.00651 in `training_summary.json` are measured on
hold-out **synthetic** windows and say nothing about robot-data accuracy.

**The TFLite model was NOT used in the hazard benchmark.** The benchmark drove
the NumPy `NumpyLTCNet` controller; the TFLite/INT8 artifacts are offline
deployment outputs that are deliberately not wired into the rover loop. No
navigation metric was measured for TFLite.

## What these numbers SUPPORT

- A reproducible, directional, **paired within-simulator** comparison of the
  proposed controller against each named fair baseline at three hazard
  severities, with per-episode rows from which all means, paired differences
  and intervals can be recomputed.
- A **measured severity effect in this simulator**: all six fair methods lose
  success and SPL at h = 1.0 relative to h = 0.0; the proposed method's pooled
  per-severity means are 0.7333 / 0.6743 at h = 0.0, 0.7333 / 0.6744 at h = 0.5
  and 0.4667 / 0.4332 at h = 1.0.
- A **controlled online-adaptation ablation** benefit: paired SPL +0.3166
  (p = 4.63e−7) in favour of the adapted controller over
  `static_ltc_no_adaptation`, bounded by that control's disclosed residuals.
- **Numerical equivalence of the float TFLite export to Keras** on one synthetic
  window (delta 0.0), with a small INT8 deviation (0.000814), plus repeatable
  per-call wall-clock figures under the stated single-window setup. These
  support *deployment-artifact fidelity*, nothing about navigation.

## What they DO NOT support / REFUTE

- **Superiority over pure pursuit or DWA — refuted on the pooled headline
  metrics.** Both are ahead on success and SPL; the paired SPL difference
  against pure pursuit is significantly negative for the proposed method.
- **A significant disadvantage versus DWA — not established.** The mean
  difference is negative but its interval spans zero; the small sign-test p
  reflects a positive count majority (28 / 9), not evidence against proposed.
- **Per-severity significance — not claimed.** Paired tests and wins are pooled
  across hazards; severity-specific *means* only live in `by_hazard`.
- **That any observed gap is caused solely by online adaptation.** Baselines
  differ in sensing and geometry; the static-LTC control has disclosed noise,
  symmetric-sector and action-interface residuals; DWA uses a scalar
  minimum-LiDAR approximation.
- **Terrain-ID classification accuracy.** The identifier emits six continuous
  condition fields; the gym contract has no family label or confusion matrix.
- **A geographic interpretation of hazard.** Hazard is a bounded severity prior
  from aggregated real PEND-GDIS events that only scales the procedural terrain
  recipe; no event location is projected into the arena. The disaster-type
  severity weights and the amplitude/patch/roughness mapping are **modelling
  choices**, not measured site properties.
- **Any hardware, field-trial or paper-experimental claim.** Status is
  `simulated` and `not_experimental_data` is `true` in both reports.
- **TFLite as a navigation improvement, a compute-speedup measurement or a
  hardware benchmark.** No navigation metric was measured for TFLite and it was
  not in the benchmark loop; the timing ratios are framework-overhead-inflated
  single-window wall-clock values.
- **The oracle as a fair opponent.** It is privileged local field sampling,
  reported only as a separate ceiling (its pooled fair-track-excluded overall
  mean is 0.8222 success / 0.7603 SPL).

## Limitations

- **Simulated only.** Deterministic `TerrainGym`; no physical robot, real
  terrain or field data.
- **Small n and wide intervals.** n = 45 pooled, n = 15 per family and per
  hazard; Student-t intervals assume approximately normal error and are
  descriptive. Sign tests with few nonzero pairs are low-power; `n/a` means
  not computed, never imputed.
- **Pooled statistics.** Means, wins and paired tests pool over hazards;
  per-severity significance is not claimed and multiplicity across the 40
  paired tests is not corrected.
- **Sign-test p can disagree with the mean-difference interval** (see the DWA
  and slope rows above). Both summaries are reported as produced.
- **Metric proxies.** SPL is conservative; `time_s` and `energy_j` are
  simulated; collisions/tipped are simulator counts/rates.
- **Interface limits** on baselines and the ablation (scalar LiDAR, noisy tilt,
  symmetric sector minima, action-interface re-clip), so gaps are not
  attributable to one design choice.
- **Hazard provenance.** Real PEND-GDIS events → severity prior → scaled
  procedural terrain; sensor windows are synthetic and the severity weights
  are modelling choices. `hazard = 0.0` is not the legacy no-hazard recipe.
- **TFLite.** Single synthetic window, single warm CPU thread; timing excludes
  model load and dataset generation; deployment-only, not in the rover loop.

## Reproduce (PowerShell, from the repository root)

Hazard benchmark — writes `runs/benchmark_hazard/benchmark_report.json` and
`.md` (generated and gitignored):

```powershell
python -m adaptive_robot benchmark --out runs/benchmark_hazard --families hills rubble soil --seeds 101 102 103 104 105 --hazards 0 0.5 1 --episodes 5 --max-steps 1800
```

Finite out-of-range `--hazards` values are clamped to [0, 1]; non-finite values are
rejected with `ValueError`. Inspect
`aggregates.fair` (pooled), `aggregates.by_hazard` (per severity),
`paired_tests` (pooled) and `per_episode` (315 rows) in the JSON.

TFLite inference measurement — uses the dedicated Python 3.13 venv that carries
TensorFlow 2.21; it regenerates `runs/tf_training/inference_report.json` from
the existing synthetic windows and saved artifacts:

```powershell
# Option A: activate the recorded venv
.\.venv-tf\Scripts\Activate.ps1
python runs\tf_training\measure_inference.py
deactivate

# Option B: call the venv interpreter directly
.\.venv-tf\Scripts\python.exe runs\tf_training\measure_inference.py
```

Dataset generation and training provenance are reproduced in
[`HAZARD_PRIOR.md`](HAZARD_PRIOR.md); exact artifact bytes and timing decimals
depend on the TensorFlow version and platform.

## Links

- Protocol and metric definitions: [`BENCHMARK.md`](BENCHMARK.md)
- Earlier no-hazard benchmark interpretation: [`RESULTS.md`](RESULTS.md) — a
  different run, not to be pooled with this one
- Hazard provenance and TFLite artifact training: [`HAZARD_PRIOR.md`](HAZARD_PRIOR.md)
- Machine-readable source: `runs/benchmark_hazard/benchmark_report.json` / `.md`,
  `runs/tf_training/inference_report.json`, `training_summary.json`
- Task register: [`SWARM_DRIFT_REGISTER.md`](SWARM_DRIFT_REGISTER.md) (D-060 through D-063)
