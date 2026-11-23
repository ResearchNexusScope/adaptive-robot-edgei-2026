# Terrain-adaptive benchmark protocol

**Status: simulated, not experimental.** Every number written by
`src/adaptive_robot/bench/` is produced by driving the deterministic
`TerrainGym` simulator in this repository. It is not hardware data, not field
data, not the published paper's measurements, and not the legacy six-scenario
emulation in `docs/PAPER_RESULTS.md`. Machine-readable output carries
`status: "simulated"` and `not_experimental_data: true`.

## Actual results

The interpretation of the fair 3 families x 5 paired seeds x 7 methods x
1800-step run is in [`RESULTS.md`](RESULTS.md). Those simulated numbers are
distinct from both this protocol and the legacy paper-target emulation in
`docs/PAPER_RESULTS.md`.

Two interpretation caveats (full discussion in `RESULTS.md`):

- The report's paired tests are computed per comparison and are **not corrected
  for multiplicity** across methods, families, metrics or stress analyses. The
  report contains 40 such tests, so a nominally significant p-value is expected
  by chance alone.
- A **sign-test p-value can disagree with the paired mean-difference 95%
  interval**. For example, DWA SPL has 10 positive and 4 negative nonzero
  paired differences with p = 0.1796 (not significant), yet its mean difference
  is negative with an interval that excludes zero. Both summaries are reported
  as produced; neither is silently preferred.

## Scope

The benchmark compares the proposed terrain-adaptive controller with named
baselines and with one-factor ablations under a paired protocol. The code owns
three layers:

- `bench/runner.py` (D-031): paired comparison, aggregates, paired statistics,
  JSON and Markdown writers.
- `bench/report.py` (D-031): report formatting only; it never adds measurements.
- `bench/ablate.py` (D-032): controlled ablations, the mid-episode change probe,
  the additional-family probe, the noise sweep and a study bundle writer.

Declarative configuration lives in `experiments/*.yaml`. Those files are plain
ASCII YAML with no external dependencies and contain configuration only, never
results. `bench.ablate.load_experiment_yaml` parses the restricted subset they
use.

## Terrain families and parameters

`sim/terrains.py` builds seven seeded families. The field is private: only
local point samples reach the robot's sensors. The planner receives the
occupancy world's start and goal and never the height/soil arrays, the seed,
the gap position or any generation parameter.

| Family | Generation recipe |
| --- | --- |
| `flat` | Featureless firm ground, zero height, uniform traction. |
| `hills` | Low-frequency multi-octave value noise; smooth rolling relief with some gravel. |
| `rubble` | Seeded elliptical debris lumps, abrupt micro-steps and blocked cores. |
| `soil` | Gravel/sand/mud patches with sinking height and reduced friction. |
| `steps` | Smoothstep terraces, sharp ledges and one gentler ramp passage. |
| `mixed` | Designated additional-evaluation seeded blend of hills, rubble, soil and steps in disjoint zones. |
| `gate` | Collapsed-wall ridge with one passage of `narrow_gap` metres (0.60 m default). |

Relevant `SimConfig` fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `seed` | 42 | Base episode seed; paired seeds derive from it when not explicit. |
| `terrain_seed` | 7 | Independent generator offset for terrain families. |
| `terrain_family` | `flat` | Family selected at reset. |
| `terrain_amplitude` | 0.35 m | Height modulation scale for rough families. |
| `terrain_patch_size` | 0.60 m | Patch scale for lumps, soil regions and ledges. |
| `grid_size` | 24.0 m | World side length. |
| `resolution` | 0.10 m | Occupancy/terrain cell size. |
| `narrow_gap` | 0.60 m | Tightest gate aperture. |
| `unknown_terrain` | False | Compatibility flag; privacy is enforced structurally in all cases. |
| `lidar_noise` | 0.05 m | LiDAR range noise standard deviation. |
| `odom_noise` | 0.035 m | Declared but currently unconsumed by the simulator. |
| `imu_noise` | 0.01 rad | IMU tilt noise standard deviation. |
| `slip_gain` | 1.60 | Traction loss per slope times (1 - friction). |
| `rollover_tilt` | 0.60 rad | Tip threshold for roll/pitch. |

## Paired protocol

For each `(family, seed)` cell a `TerrainGym` is constructed and reset with the
identical seed before every method acts. All controllers consume the same
19-float observation and the same whitelisted info keys. The proposed method
uses `gym.step(action=None)`, i.e. the real `NumpyLTCNet` plus
`DriveController` plus the online `OnlineTerrainAdapter`. Fair baselines act
through `gym.step(action=(target_speed, steering))`. The privileged oracle is
bound to the same gym but reported on a separate track; it never enters a fair
mean, win or test.

The ablation runner creates one fresh gym per `(cell, variant)` so each variant
can inject its own model. Every gym is reset with the identical seed, so the
terrain, sensor and robot RNG streams stay paired and only the documented factor
differs.

## Ablations and what each isolates

| Variant | Changed factor | What it isolates |
| --- | --- | --- |
| `full` | none | Selected LTC, real self-supervised ID, active adapter, real controller. |
| `w/o online adaptation` | adapter removed from the control loop | The online RLS update. This is the D-030 `static_ltc_no_adaptation` control reused honestly; the same `DriveController.compute` path runs with `condition=None` and `adapter=None`. |
| `w/o SHMS` | `ModelConfig()` default instead of the SHMS-selected sizes | Architecture selection by SHMS. |
| `w/o LTC` | real two-hidden-layer ReLU MLP instead of the recurrent layer | The recurrent LTC layer. The MLP is matched on trainable parameter count (recurrent `U` included in the count). |
| `w/o self-supervised ID` | constant zero `TerrainCondition` instead of live interaction evidence | The self-supervised identifier. The adapter still runs on every step but receives no real terrain evidence. |

Suite boundary: the D-031 `BenchmarkRunner`'s proposed method uses the gym's
default `ModelConfig`, while the D-032 `full` variant injects the SHMS-selected
architecture. This is a deliberate difference that makes the `w/o SHMS` control
identifiable. Numbers from the two suites must not be pooled or compared as if
they used the same network.

`w/o LTC` is implemented for real in `bench/ablate.py` as `NumpyFeedForwardNet`;
it is not a placeholder. Its two hidden widths are chosen by an exhaustive
search (8 to 384 neurons per layer) over the LTC net's total trainable scalar
count, including the recurrent `U` matrix. The search covers every searchable
`ModelConfig` combination, up to 7297 parameters for `ltc_units=64`; the worst
absolute mismatch is `MLP_PARAMETER_TOLERANCE = 2` parameters, and a larger gap
raises instead of shipping an under-sized straw man. A gap in measured behaviour
bounds the value of recurrence under this probe, not of LTC networks generally.
The adapter branch is intentionally absent from this MLP: `Beetlebot.step` calls
`model.predict(features)` with one argument and the adapter lives in
`DriveController.compute`.

The SHMS-selected architecture is produced by a real, deterministic short
search (`select_architecture`) that trains fresh `NumpyLTCNet` candidates on the
small synthetic dataset in `data.py` and returns held-out MSE. The default
integer sizes are deliberately excluded from the search dimensions so the
`w/o SHMS` control is always identifiable. This is a controlled experimental
choice, not a claim about every possible SHMS run and not a paper result.

**Governing source for search settings:** the `ARCHITECTURE_SETTINGS` constant in
`bench/ablate.py` governs what is actually executed. The `architecture:` block in
`experiments/ablations.yaml` is a reproducibility manifest that mirrors it, not
an execution input; tests assert that the declared values (`num_snails: 2`,
`iterations: 1`, `seed: 42`, `epochs: 2`, `samples_per_class: [24, 20]`) equal
the executed values and the `select_architecture` defaults.

## Mid-episode terrain-change adaptation

`run_mid_episode_adaptation` drives a real episode with `gym.step(action=None)`
and, at documented steps, assigns a freshly generated `TerrainField` to
`gym._terrain`. The planner's world, start, goal and path are never touched. No
global height/soil array, seed or family label is written into the observation
or the info; the robot perceives the change only through its sensors, and
`sim/terrain_id.py` refreshes the six-field condition from interaction
residuals. The injected family label is recorded by the analysis code only, as
diagnostic metadata.

Recorded per step:

- adapter bias `b` from `info["adapter_bias"]`;
- the self-supervised target `T = speed_bias_target(condition)`;
- tracking error `abs(b - T)`;
- the condition vector norm;
- realized speed `delta(bot.distance_travelled) / dt`.

Recovery evidence is a before/after comparison over a documented settle window
around each change, plus the number of steps until the error stays within the
threshold. A second track feeds a constant condition while the adapter still
runs, showing what the same physical change looks like when the identifier is
blind to it. In that control track the condition, target and adapter bias are
all pinned to zero, so its `abs(bias - target)` error is **structurally zero and
carries no signal**: it is not better tracking. The primary control contrast is
`condition_delta_norm` (a real measured difference between pre- and post-change
conditions), together with the pre/post condition and speed changes. Error rows
for the control are printed only for completeness and labelled as no-signal.
All reported quantities are measured; a threshold crossing that never happens
is reported as `None`, not imputed.

## Additional-family evaluation (`mixed`)

`run_heldout_generalization` uses the unmodified D-031 `BenchmarkRunner` paired
API to evaluate the controller on `mixed`, an additional designated terrain
family. This pipeline performs **no terrain-specific tuning**: architecture
selection uses the terrain-independent synthetic dataset in `data.py`, and the
adapter constants are fixed. The other families covered by the main suite
(`flat`, `hills`, `rubble`, `soil`, `steps`, `gate`) are listed for context only;
they are not a training set, and `mixed` is not a split held back from a fit.
Controller weights are not retrained per family. This is an evaluation probe on
one extra family, not a learning curve, not a generalization claim derived from
training, and not evidence about a training/test split.

## Sensor-noise sweep

`run_noise_sweep` overrides `SimConfig.lidar_noise`, `odom_noise` and
`imu_noise` at each grid point and runs the real paired runner on the same
families and seeds. `lidar_noise` changes LiDAR range readings and therefore
clearance/features; `imu_noise` changes the tilt feature. `odom_noise` is
declared in `SimConfig` but has **no consumer** in this simulator, so its sweep
rows are measured controls that are expected to stay unchanged. No effect is
claimed or imputed for it.

## Baselines and citations

All fair baselines consume only the observation and whitelisted info. A
baseline is a real controller, not a straw man.

| Baseline | Method | Citation |
| --- | --- | --- |
| `pure_pursuit_geometric` | Pure-pursuit curvature toward the planner goal endpoint; the waypoint list is not in the contract | Coulter, R. C. (1992), *Implementation of the Pure Pursuit Path Tracking Algorithm*, CMU-RI-TR-92-01 |
| `dwa_dynamic_window` | Dynamic Window Approach over a (v, omega) grid with arc simulation and clearance/goal/effort scoring | Fox, Burgard & Thrun (1997), *The Dynamic Window Approach to Collision Avoidance*, IEEE Robotics & Automation Magazine 4(1):23-33 |
| `slope_costmap_nav2` | Layered costmap analogue: inflated slope/roughness and obstacle layers over candidate headings | Lu, Hershberger & Smart (2014), *Layered Costmaps for Context-Sensitive Navigation*, IEEE/RSJ IROS; ROS 2 Navigation2 `costmap_2d` inflation layer |
| `terp_elevation_attention` | Risk attention over elevation/condition features producing a least-cost waypoint | Weerakoon, Kim & Kapadia (2022), *TERP: Reliable and Efficient Path Planning in Unknown Terrain*, IEEE ICRA; attention after Bahdanau, Cho & Bengio (2015), ICLR |
| `static_ltc_no_adaptation` | Real `NumpyLTCNet` and unchanged `DriveController` with online update disabled | EDGEI 2026 adaptive robot eq. 8/9/10/11/15/18; see D-030 disclosures below |
| `oracle_terrain_upper_bound` | Privileged local samples of the hidden field | Upper-bound control, not a published fair baseline; excluded from every fair statistic |

Proposed-stack components: the Liquid Time-Constant network follows Hasani et
al., *Liquid Time-Constant Networks*, AAAI 2020 (the repository's
`core/ltc.py` is a NumPy reference of eq. 15). SHMS is the Snail-inspired
Heuristic Meta Search ported verbatim from the original script
`legacy/train.py` (shared-folder original `Support/train.py`).

## Metrics

From `bench/runner.py`, all measured from gym state and the final info dict:

- `success`: reached goal and not tipped.
- `spl`: success-weighted path length, `success * straight_line_start_goal /
  max(commanded_travel, reference)`. The reference is an optimistic lower
  bound (the A* length is private) and travel is cumulative commanded wheel
  motion, so SPL is conservative and is **not** the paper's A* path efficiency.
- `time_s`: executed steps times `config.dt`; simulated control time, not
  wall-clock or embedded timing.
- `energy_j`: cumulative simulated mechanical energy.
- `collisions`, `tipped`/`rollover`: counts/rates from the simulator.
- `adapter_bias`: the bounded online slow-down demand.
- six continuous `final_condition_*` fields from the self-supervised
  identifier.

The identifier publishes a continuous interaction condition, not a terrain
class label. There is no terrain-ID accuracy or confusion matrix in the gym
contract, so none is reported or inferred.

## Paired statistics and their limits

Per `(method, family)`: mean, sample standard error and a 95% Student-t
interval computed in pure Python through the regularised incomplete beta
function. Paired comparisons use per-cell differences (`proposed_minus_baseline`
in D-031, `full_minus_ablation` in D-032) with their own mean, SE and interval.
Significance is an exact two-sided paired sign test, withheld unless at least
five nonzero paired differences exist. `n/a` means **not computed**, never
p = 1. Non-finite measurements are excluded from a statistic and shown as null
per episode; they are never replaced by a guess.

Limits:

- Intervals assume approximately normal sampling error. With small n they are
  wide and descriptive only.
- Sign tests with few nonzero pairs are low power.
- Tests are computed per comparison and are not corrected for multiplicity
  across methods, families, metrics or stress analyses.
- A paired cell shares one terrain instance, but different baselines use
  different sensing and geometry. A gap is not solely attributable to one
  design choice.

## Known interface limitations

- **DWA scalar LiDAR.** The observation exposes one scalar minimum LiDAR range,
  not per-sector minima. `DWABaseline` places its nearest obstacle on the
  forward axis at that measured range, so its clearance term is a conservative
  scalar approximation of DWA, not a full sector-aware window. Part of any gap
  to the proposed method is an observation/interface limit.
- **Static-LTC disclosed residuals.** It sees noisy `imu_tilt` instead of the
  true body tilt, substitutes the same scalar `min_lidar` for front, left and
  right sector minima (symmetric sector minima), and its wheel commands are
  re-clipped by the `(speed, steering)` action interface. A gap to this
  ablation therefore cannot be attributed solely to online adaptation.
- **Oracle is privileged.** It samples the hidden field through the gym's
  private point-query API. It is a ceiling, not a fair comparison, and is
  excluded from every fair statistic.
- **SPL and time** are conservative proxies as described above.
- **Additional-family and noise caveats** are documented in their own sections.

## Runtime guidance

A full 7 x 10 x 7 matrix (7 families, 10 seeds, 7 methods) at
`max_steps=1000` is roughly **490,000 control steps** and is intended for a
dedicated run, not a quick check. For verification use small configurations:
two families, two or three seeds, `max_steps=3` for runner/ablation smoke
tests, and short windows for the adaptation probe. `experiments/*.yaml` carry
the full-matrix settings; tests use their own tiny configs.

## Honest novelty statement

These simulated ablations can bound the contribution of each named factor
inside this controller: the online adapter, the SHMS-selected sizes, the
recurrent LTC layer and the real self-supervised identifier. They do not
establish hardware performance, paper-level novelty, or a causal claim that
any one component explains a gap to a baseline whose sensing and geometry also
differ. The oracle is excluded from every fair comparison, and every p-value
that cannot be computed is withheld.

## Paper discrepancy pointer

The camera-ready PDF's Experimental Results and Conclusion describe a stacked
Random Forest / XGBoost / Gradient Boosting ensemble with a Logistic
Regression meta-learner, while the supplied code and the v3 manuscript
implement an LTC neural network optimised with SHMS. This repository follows
the code and the v3 manuscript. The discrepancy is preserved in
`docs/PAPER_RESULTS.md` rather than silently fixed. No number in `bench/` is a
paper figure; see the provenance section there for the boundary between the
new simulated benchmark output and the legacy six-scenario emulation.
