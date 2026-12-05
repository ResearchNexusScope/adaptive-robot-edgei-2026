# Swarm drift register — Adaptive Robot terrain benchmark

**Authoritative source of truth for D-IDs, expectations and status.** Only the mother may mark a
row `GATED` after VERIFY + CRITIC both pass. Workers may append one-line notes but never flip status.

Status legend: `PENDING` → `IN_PROGRESS` → `REPORTED` → `GATED` (or `FAILED` → `REPORTED`).

## Wave 0 — Infrastructure (mother-owned)

| D-ID | Expectation | Files | Status |
| --- | --- | --- | --- |
| D-000 | Journal created on Drive with research, plan, decisions, work log; repo pointer added | Drive `.journal/`, `paper/.journal/README.md` | GATED (no code; user-requested record) |
| D-001 | Swarm register + board + single serial verifier + shared terrain protocol + SimConfig terrain fields; existing 9 tests and 6-scenario comparison still green | `docs/SWARM_DRIFT_REGISTER.md`, `docs/SWARM_BOARD.md`, `tools/verify_central.ps1`, `src/adaptive_robot/sim/protocol.py`, `src/adaptive_robot/config.py` | GATED (VERIFY `gate_d001_final` GREEN; CRITIC PASS) |

**Critic WARN resolved (2026-11-23):** `gate_d001b.exit=2`, `gate_d001c/d/e/f.exit=1`, `gate_d006.log`
in `%USERPROFILE%` predate this swarm's verifier run (17:21-17:29 vs 17:36) and are from an
unrelated project — their logs reference `src/dhmm/config.py`, `tests/test_hmm.py`,
`tests/test_pipeline.py`, `tests/test_claims.py`, none of which exist in this repo. The old
script also returned exit=2, which the current `exit $overall` (0|1) cannot produce. These are
benign stale home-dir artifacts from another task that reused the log-name convention; no
D-001 evidence depends on them. The two hardening findings were applied: the verifier now deletes
`runs/verifier_<LogName>` before simulating, and the `TerrainCondition` docstring now states that
bounds are a producer contract rather than an enforced invariant.

## Wave 1 — Terrain environment (Phase 1)

| D-ID | Expectation | Files (owned) | Status |
| --- | --- | --- | --- |
| D-010 | `TerrainField` implementation plus seeded generators for flat, rolling hills, rubble, deformable soil, steps/ledges, mixed held-out, and 0.6 m gate. Terrain is hidden from the global planner; only local sampling is exposed. Real code, no placeholders. | `src/adaptive_robot/sim/terrain.py`, `src/adaptive_robot/sim/terrains.py` | GATED (VERIFY `gate_d010` GREEN; CRITIC PASS) |

**D-010 Critic notes (carried forward, not blockers):** no terrain-specific tests yet — D-013 owns
`tests/test_terrain.py` and must cover determinism, bounded/no-NaN outputs, 7-family distinctness
and the 0.6 m gate aperture. Known minor limitation: `_grid` in `terrains.py` uses `max(8, ...)`
while `TerrainField.__init__` uses `max(1, ...)`, so `make_terrain(size=...)` with fewer than 8 cells
raises a shape mismatch; default config is unaffected. Private `__slots__` attributes are
convention-level hiding, not enforced secrecy.
| D-011 | Self-supervised online terrain identifier producing `TerrainCondition` from interaction residuals (slip, IMU tilt variance, odom drift, local slope/roughness). No manual terrain labels. Bounded, deterministic, resettable. | `src/adaptive_robot/sim/terrain_id.py` | GATED (VERIFY `gate_d011` GREEN; CRITIC PASS) |

**D-011 Critic advisory (carried forward):** add `tests/test_terrain_id.py` (D-013) for bounds,
determinism, `reset()` and degenerate inputs; clarify in the docstring that `contact_uncertainty`
uses an uncalibrated nominal work proxy; route `TerrainCondition` into the LTC conditioning path
in a later D so it is actually consumed.
| D-012 | Beetlebot dynamics upgraded with slope-induced slip, roll/pitch, rollover detection, energy accounting, and conditioning features exposed to the sensor reading. Existing `paper_scenario` behaviour must remain regression-green. | `src/adaptive_robot/sim/robot.py`, `src/adaptive_robot/sim/sensors.py`, `tests/test_terrain_path.py` | GATED (remediation VERIFY `gate_d012b` GREEN, 15 tests; fresh CRITIC PASS) |

**D-012 Critic advisory (non-blocking):** the `terrain_sample_failed` flag's positive path is not
unit-tested and only catches raised exceptions, not `None`/invalid sample returns; the
`terrain.height(...)` probes sit outside the try. Real `TerrainField` never returns None, so no
silent-flat risk with the actual API. Optional follow-up test only.
| D-013 | TerrainGym episode wrapper (`reset(seed, family)` / `step(action)`) wiring terrain + sensors + robot, and integration tests for terrain families, unknown-terrain contract, rollover and energy. Carried-forward test duties: `tests/test_terrain.py` must cover determinism, bounded/no-NaN outputs, 7-family distinctness and the 0.6 m gate aperture (D-010 Critic); `tests/test_terrain_id.py` must cover bounds, determinism, reset and degenerate inputs (D-011 Critic). | `src/adaptive_robot/sim/gym.py`, `tests/test_terrain.py`, `tests/test_terrain_id.py`, `tests/test_gym.py` | GATED (remediation VERIFY `gate_d013b` GREEN, 46 tests; CRITIC PASS) |

**D-013 Critic advisory (non-blocking):** no direct steering-direction assertion for the action
override; `config.unknown_terrain` is currently an unused compatibility flag (privacy is enforced
structurally); reset observation's roughness comes from the occupancy world while later steps use
the hidden TerrainField; `gym.__init__` `model` parameter contract is undocumented.

## Wave 2+ (not yet dispatched)

| D-ID | Expectation | Status |
| --- | --- | --- |
| D-020 | Bounded online RLS terrain adapter that consumes `TerrainCondition.as_vector()` and produces a control bias from a self-supervised terrain-safe target; `NumpyLTCNet` accepts an optional adapter without changing the legacy 8-feature predict path; deterministic, bounded, resettable, with runtime tests showing adaptation beats no adaptation. | `src/adaptive_robot/sim/adaptive.py` (new), `src/adaptive_robot/core/model.py`, `tests/test_adaptive.py` (new) | GATED (remediation VERIFY `gate_d020b` GREEN, 59 tests; CRITIC PASS) |

**D-020 Critic advisories (mandatory for D-021):** the adapter emits a POSITIVE slow-down demand
(up to `max_bias`), but `predict` adds its bias to `y_pred` where higher y means higher RPM / a
`right` command. D-021 MUST apply an explicit negative sign or scaled safety factor and add a test
proving risky terrain REDUCES commanded RPM. Also: D-021 must call `update_from_target` (or feed
`innovation = target - bias`) so `speed_bias_target` is used in production; add a covariance/theta
stress test if convenient. Out-of-scope note routed to D-022: `optim/shms.py` passes a raw residual
to `adapter.update`, which expects an innovation — reconcile semantics.
| D-021 | Wire the adapter's terrain-condition bias into `DriveController` and `TerrainGym` so `TerrainCondition` actually changes commands; legacy no-condition path unchanged; runtime tests prove the command differs and stays bounded. | `src/adaptive_robot/sim/controller.py`, `src/adaptive_robot/sim/gym.py`, `tests/test_controller_adaptive.py` (new), `tests/test_gym.py` (info-key whitelist) | GATED (VERIFY `gate_d021` GREEN, 73 tests; CRITIC PASS) |

**D-021 Critic NITs (optional):** stale docstring at `robot.py:74-76` still says the controller does
not consume TerrainCondition (D-012-owned file, not in D-021 scope); the both-wheel RPM reduction
is guaranteed in risky regimes but not mathematically absolute at near-zero risk with maximum
steering correction.

**D-021 additional advisory (from D-022 Critic):** SHMS adapter hyperparameters are SURROGATE-tuned
only and must be re-evaluated with the real innovation signal (`target - bias`) and the mandatory
negative slow-down sign before being treated as production-validated.

**D-020 raw-residual note RESOLVED (2026-11-23):** the earlier `optim/shms.py` "passes a raw residual
to adapter.update" concern is closed by D-022's single `_run_episode()` driver, which computes
`innovation = residual - bias` for both the real and fallback adapters. The fallback is now an exact
6-dim/no-intercept mirror of `OnlineTerrainAdapter` with a parity test at 1e-10.
| D-022 | Extend SHMS to search adapter/conditioning variants (e.g. forgetting factor, regularisation, conditioning on/off) while preserving the legacy search space and determinism; tests cover reproducibility and non-degenerate selection. | `src/adaptive_robot/optim/shms.py`, `tests/test_shms.py`, `src/adaptive_robot/optim/__init__.py` | GATED (remediation VERIFY `gate_d022b` GREEN, 73 tests; fresh CRITIC PASS) |
| D-030 | Competent baseline suite against the SAME TerrainGym sensors/seeds, at least: geometric (A*+pure pursuit + DWA-style), slope-aware costmap (Nav2-style), TERP-style elevation-attention analogue, static LTC (no online adaptation), and oracle-terrain upper bound. Each baseline is a real controller with cited algorithm, no straw men; all consume the same observation contract and expose the same info keys. | `src/adaptive_robot/baselines/__init__.py` (new), `src/adaptive_robot/baselines/classical.py` (new), `src/adaptive_robot/baselines/terrain.py` (new), `src/adaptive_robot/baselines/static_ltc.py` (new), `tests/test_baselines.py` (new) | GATED (CRITIC PASS after confound fix; advisories applied; `gate_d030c` GREEN, 135 tests) |

**D-030 final state:** static LTC runs the identical `DriveController` with adaptation disabled;
admits an injected `SimConfig` (D-031 MUST pass the gym's config). Disclosed residual differences:
19-float contract lacks true body tilt, tilt_rate and sector minima (uses noisy IMU tilt and
symmetric min_lidar), plus action-interface re-clip. These MUST be stated in `docs/BENCHMARK.md`
so gaps are not attributed solely to adaptation. Oracle stays excluded from `FAIR_BASELINES`; DWA's
scalar-LiDAR clearance assumption must also be disclosed.

**D-030 Critic blocker:** the static-LTC baseline bypassed `DriveController` entirely, so a
performance gap could not be attributed to adaptation alone. Remediation must route it through the
IDENTICAL controller with condition/adapter omitted (true ablation), add a directional "rough
terrain lowers speed" assertion, and fix the A*/pure-pursuit naming. D-031 integration requirements:
aggregate ONLY `FAIR_BASELINES`, reset gym before `oracle.act` with identical seed, never include the
oracle in fair statistics; DWA's scalar-LiDAR clearance limitation must be stated in the report.
| D-031 | Benchmark runner with paired seeds/terrain instances: runs the proposed method plus every baseline on each terrain family, records success/SPL/time/energy/collisions/rollover/terrain-ID metrics, mean + 95% CI and paired significance tests; writes a machine-readable report and a Markdown table. No fabricated numbers; synthetic/simulated status explicit. | `src/adaptive_robot/bench/__init__.py` (new), `src/adaptive_robot/bench/runner.py` (new), `src/adaptive_robot/bench/report.py` (new), `tests/test_bench.py` (new) | GATED (VERIFY `gate_d031c` GREEN, 141 tests; CRITIC PASS) |

**D-031 Critic advisories (non-blocking):** add a >=6-seed test exercising computable p-values and
pin `_t_critical_975` (df=1→12.706, df=2→4.303); record full-matrix runtime guidance (7 families x
10 seeds x 7 methods at max_steps=1000 ≈ 490k steps) in D-032's `docs/BENCHMARK.md`; minor cosmetic
`config_injection.injected` metadata when static LTC is excluded from the method list.
| D-032 | Ablations + experiment configs + docs: w/o LTC, w/o SHMS, w/o online adaptation, w/o self-supervised ID; mid-episode terrain-change adaptation test; held-out terrain family generalization; sensor-noise sweep. Update docs/BENCHMARK.md and paper results provenance. | `src/adaptive_robot/bench/ablate.py` (new), `experiments/*.yaml` (new), `docs/BENCHMARK.md` (new), `docs/PAPER_RESULTS.md`, `tests/test_ablate.py` (new) | GATED (remediation VERIFY `gate_d032d` GREEN, 153 tests; fresh CRITIC PASS) |

## Wave 4 — Actually run the comparison (user request, 2026-11-24)

| D-ID | Expectation | Files | Status |
| --- | --- | --- | --- |
| D-040 | Add a `benchmark` CLI subcommand that runs the real paired `BenchmarkRunner` and writes JSON + Markdown reports to a chosen output directory; deterministic, no fabricated values, with runtime tests. | `src/adaptive_robot/cli.py`, `tests/test_cli_bench.py` (new) | GATED (remediation VERIFY `gate_d040b` GREEN, 159 tests; CRITIC PASS) |
| D-041 | MOTHER-RUN experiment: execute the real benchmark (3 terrain families x 5 paired seeds x 7 methods, 1800 steps) and save the machine-readable + Markdown reports under `runs/benchmark/`. Critic audits the produced report for honesty (simulated status, oracle separation, no invented numbers). | `runs/benchmark/*` (generated, gitignored) | GATED (fair re-run after D-043/D-044 remediation; CRITIC PASS on honesty) |

**D-041 final result (IMPORTANT — reported honestly):** proposed 0.667 success / 0.610 SPL;
pure pursuit 1.000 / 0.934; DWA 0.933 / 0.861; slope costmap 0.533 / 0.492; TERP 0.600 / 0.538;
static LTC 0.400 / 0.357; oracle privileged/separate. The proposed method does **NOT** beat the
classical baselines; significant paired differences are in the worse direction (e.g. pure pursuit
SPL −0.324, p=6.1e-5). The only supported benefit is over static LTC (SPL +0.253, p=0.0386).
The earlier invalid run and its p=0.00195 are superseded and must not be quoted.

## Wave 4 remediation — fair comparator path (2026-11-24)

| D-ID | Expectation | Files | Status |
| --- | --- | --- | --- |
| D-043 | Give every external-action comparator the SAME low-level controller and obstacle-avoidance layer as the proposed method: add optional speed/steering overrides to `DriveController.compute`, route `_ActionController`'s action path through it (full safety, no adapter bias), and expose path-following targets as scalar info fields. Legacy `action=None` path unchanged. | `src/adaptive_robot/sim/controller.py`, `src/adaptive_robot/sim/gym.py`, `tests/test_controller_adaptive.py`, `tests/test_gym.py`, `tests/test_bench.py` (info whitelist) | GATED (coupled VERIFY `gate_d043_d044c` GREEN, 176 tests; CRITIC PASS) |
| D-044 | Make all baselines steer toward the exposed A* path waypoint (not directly at the goal) so they can traverse the narrow gate, and add comparator-sanity tests proving each baseline makes real forward progress instead of being pinned. | `src/adaptive_robot/baselines/*.py`, `tests/test_baselines.py` | GATED (VERIFY `gate_d044b` GREEN, 176 tests; fresh CRITIC PASS) |

**Wave 4 remediation outcome:** all comparators now share the identical `DriveController` low-level
safety layer and the same occupancy-grid A* path information (via `obs[1]`); only the high-level
policy differs. The false "steer from info scalars" mechanism claim was removed; the scalars are
honestly documented as lookahead-distance/pose telemetry. Oracle remains privileged via terrain
sampling for speed only and excluded from fair statistics. Fair enough to re-run D-041.
| D-042 | Write `docs/RESULTS.md` interpreting the ACTUAL numbers produced by D-041: what each metric means, what the comparisons support and do not support, limitations, and how to reproduce. No overstated novelty claims. | `docs/RESULTS.md` (new), `README.md` (pointer only), `docs/BENCHMARK.md` (pointer + caveats) | GATED (VERIFY `gate_d042` GREEN, 176 tests; CRITIC PASS) |

## Wave 5 — PEND-GDIS real disaster hazard prior + TensorFlow LTC (2026-11-27)

Source files in `C:\Users\sugee\Downloads`: `pend-gdis-1960-2018-disasterlocations-*.zip`
(39,953 events, 8 types, 1960-2018, lat/lon), `pend-gdis-1960-2018-priogrid-key-csv.zip`
(geo_id -> gid), and `train.py.x-python` (identical to `legacy/train.py`). Extracted CSVs are in
`data/external/` (gitignored). TensorFlow has no 3.14 wheel; Python 3.13 has TF 2.21, so a
dedicated `.venv-tf` (3.13) will run the supplied Keras/SHMS pipeline.

| D-ID | Expectation | Files | Status |
| --- | --- | --- | --- |
| D-050 | Real-data hazard field from PEND-GDIS CSV: parse events, weight disaster types by severity with recency decay, aggregate onto a 0.5-degree lat/lon grid, expose bounded `hazard_at(lat, lon)` and a public summary. No fabricated rows. | `src/adaptive_robot/hazard.py` (new), `tests/test_hazard.py` (new) | GATED (VERIFY `gate_d050_d051` GREEN, 191 tests; CRITIC PASS) |
| D-051 | Generate `X_norm.npy` / `y_norm.npy` from the hazard field using the repo's documented 8-feature rover contract: 8-step windows whose roughness/slip/tilt/lidar reflect real hazard severity, with continuous hazard target in [0,1]. Deterministic; provenance documented. | `scripts/generate_hazard_dataset.py` (new), `tests/test_hazard_dataset.py` (new) | GATED (VERIFY `gate_d050_d051` GREEN, 191 tests; CRITIC PASS) |

**D-051 Critic handoff to D-052 (mandatory):** the supplied `train.py.x-python` loads
`X_norm.npy`/`y_norm.npy` by bare relative name from its CWD. D-052 must copy the generated arrays
into the training directory and propagate `synthetic_sensor_windows=true`, `not_real_robot_data=true`
and the source CSV SHA-256 from `dataset_metadata.json` into the run log/report so no artifact is
characterised as trained on real robot telemetry. Severity weights are a modelling choice, not
PEND-GDIS ground truth — restate this in D-052/D-053 docs.
| D-052 | MOTHER-RUN: install TF 2.21 in `.venv-tf` (Python 3.13), run the supplied `train.py.x-python` on the generated arrays, capture `ltcnn_model.keras`, `model.tflite`, `model_int8.tflite`, loss/pred plots and SHMS log under `runs/tf_training/`. Critic audits artifacts and provenance. | `runs/tf_training/*` (generated, gitignored), board disclosure | GATED (fresh CRITIC PASS after log-derived loss curve and artifact-authorship disclosures) |

**D-052 honest outcome:** supplied script did NOT finish end-to-end (cp1252 emoji crash after float
TFLite export); a disclosed mother-authored `finish_artifacts.py` completed INT8 conversion, the
prediction plot, a loss curve reconstructed from the 70 real per-epoch log values, and a provenance
summary. Test MAE 0.0051 / RMSE 0.0065 on SYNTHETIC windows with real PEND-GDIS hazard targets —
not robot telemetry, not experimental data. EarlyStopping was configured but never triggered.
| D-053 | Wire the hazard prior into the simulator (terrain families seeded from real hazard profiles) and document that the sensor windows are synthetic while hazard originates from real disaster records. | `src/adaptive_robot/sim/terrains.py`, `src/adaptive_robot/sim/gym.py` (hazard propagation), `docs/HAZARD_PRIOR.md` (new), `tests/test_hazard_gym.py` (new) | GATED (VERIFY `gate_d053b` GREEN, 212 tests; CRITIC PASS; wording advisories applied, final `gate_final_wave5` GREEN) |

## Wave 6 — Benchmark the hazard-conditioned system (2026-11-27)

| D-ID | Expectation | Files | Status |
| --- | --- | --- | --- |
| D-060 | Extend the paired benchmark runner + CLI with explicit hazard levels so episodes can be run at hazard 0 / 0.5 / 1.0. Cells become (family, seed, hazard); `hazard_prior` is recorded per episode and aggregates are available per hazard. No-hazard behaviour must remain bit-identical. | `src/adaptive_robot/bench/runner.py`, `src/adaptive_robot/bench/report.py`, `src/adaptive_robot/cli.py`, `tests/test_bench.py`, `tests/test_cli_bench.py` | GATED (VERIFY `gate_d060` GREEN, 220 tests; CRITIC PASS) |

**D-060 advisories carried to D-061/D-063 (mandatory):** paired tests and wins are POOLED across
hazard levels by design — use `aggregates["by_hazard"]` for per-severity means and label pooled
statistics explicitly; hazard is a severity prior, NOT a geographic map; out-of-range CLI hazards
are silently clamped to [0,1]; `hazard=0.0` is NOT the legacy no-hazard recipe.
| D-061 | MOTHER-RUN: execute the hazard benchmark (3 families hills/rubble/soil x 3 hazards 0/0.5/1 x 5 seeds x 6 methods x 1800 steps) and save reports under `runs/benchmark_hazard/`. Critic audits honesty and paired statistics. | `runs/benchmark_hazard/*` (generated, gitignored), `bench/report.py`, `tests/test_bench.py` | GATED (final CRITIC PASS; `gate_d061_final` GREEN, 221 tests) |
| D-062 | MOTHER-RUN: in `.venv-tf`, measure float TFLite and INT8 inference latency and prediction agreement against the Keras model on the generated synthetic windows; write a provenance-tagged JSON under `runs/tf_training/`. Critic audits that no claim of navigation improvement is made. | `runs/tf_training/inference_report.json`, `measure_inference.py` (generated, gitignored) | GATED (CRITIC PASS after p50 timing fix) |

**D-062 result:** float TFLite prediction identical to Keras (delta 0.0); INT8 delta 0.000814;
mean wall-clock per call (3-call warmup, 100 calls): Keras 109.67 ms, float TFLite 0.0214 ms,
INT8 0.0371 ms; p50 102.06 / 0.0209 / 0.0363 ms. These are single-window, single-run,
framework-overhead-inflated wall-clock measurements — NOT pure inference speed, hardware
benchmark, or navigation benefit. Python 3.13.15 / TF 2.21.0 recorded. The first report had an
invalid p50 (median prediction × 1000); corrected and re-audited before gating.
| D-063 | Write `docs/HAZARD_RESULTS.md` interpreting the ACTUAL hazard benchmark and TFLite measurements (support / do-not-support), with reproduce commands. | `docs/HAZARD_RESULTS.md` (new), `README.md` (pointer) | GATED (CRITIC PASS; two text-only nits fixed; final `gate_final_wave6` GREEN, 221 tests) |

## Wave 7 — Real LTC/CfC vs modern RNN controls (2026-11-28)

User asked to abandon the paper's simplified discrete "LTC" and its SHMS bias, implement genuine
continuous-time models to global standards, and compare them. Chosen scope: official `ncps`
LTC + CfC cells, offline prediction AND navigation-in-the-loop, larger CPU-only sweep.

| D-ID | Expectation | Files | Status |
| --- | --- | --- | --- |
| D-070 | MOTHER-RUN: create `.venv-research` (Python 3.13) with CPU PyTorch + `ncps`, verify real `LTCCell` and `CfCCell` forward/backward, record exact versions in a provenance JSON. | `.venv-research/` (gitignored), `runs/model_research/environment.json` | GATED (mother-run verified: torch 2.15.0+cpu, ncps 0.0.2, LTC/CfC forward+backward OK) |
| D-071 | Implement model wrappers around official `ncps` LTC/NCP and CfC cells plus LSTM/GRU/vanilla-RNN controls, with one common `predict_windows` interface and lazy imports so the Python 3.14 test suite stays green. | `src/adaptive_robot/models/research_models.py` (new), `tests/test_research_models.py` (new) | GATED (`gate_d071b` GREEN, 229 tests; `.venv-research` torch tests 8/8; CRITIC PASS) |

**D-071 advisories for D-072:** LTC-NCP capacity comes from `hidden_size`, CfC from `units`,
controls from `hidden_size` — the harness must set BOTH keys deliberately so no grid points
collapse; consider an `isinstance(model.rnn, ncps.torch.LTC/CfC)` guard to prove the continuous
models are genuine in the sweep.
| D-072 | Implement the offline + navigation comparison harness: larger sweep (multiple seeds + hyperparameter grid), standard metrics (test MSE/MAE, params, latency, convergence) and paired TerrainGym navigation runs through the same observation contract; strict JSON/Markdown reports. | `src/adaptive_robot/bench/model_compare.py` (new), `tests/test_model_compare.py` (new) | GATED (`gate_d072d` GREEN 242 passed/1 skipped; `.venv-research` 14 passed; CRITIC PASS after reference/history fairness fixes) |

**D-072 advisories for D-073:** full sweep is large (~45 trainings x 40 epochs + ~292k torch
forwards) — stage it; verify per-config parameter counts differ for LTC (installed ncps uses the
`units` fallback); `checkpoint_seed` is the user seed while the SHA-derived `run_seed` is in
`config.seed` — document this when reporting.
| D-073 | MOTHER-RUN: execute the offline + navigation sweep across all models with multiple seeds, save reports under `runs/model_research/`, Critic audit for honesty and no cross-model bias. | `runs/model_research/*` (generated, gitignored) | GATED (final CRITIC PASS; 45 offline runs, 162 nav episodes, effective cap 1800) |
| D-074 | Write `docs/MODEL_BENCHMARK.md` with the actual results, what they support/refute, and reproduce commands. No claim that synthetic training implies real-world superiority. | `docs/MODEL_BENCHMARK.md` (new), `README.md` (pointer) | GATED (CRITIC PASS; four text-only wording fixes applied; `gate_final_wave7` GREEN 243 tests) |

## Swarm status: Wave 7 COMPLETE — all Ds GATED (D-070 through D-074)

Genuine ODE-based LTC and closed-form CfC from official `ncps` were trained and compared against
LSTM/GRU/RNN and a trained NumPy reference on synthetic PEND-GDIS hazard windows, both offline and
in navigation. Honest conclusion: CfC wins offline prediction, but no model — including real LTC —
shows a navigation advantage; all six are near-tied. See `docs/MODEL_BENCHMARK.md`.

## Swarm status: Wave 6 COMPLETE — all Ds GATED (D-060 through D-063)

The hazard-conditioned system was benchmarked for real (315 episodes) and the TFLite models were
measured. Headline: online adaptation helps versus the static-LTC ablation but does NOT beat pure
pursuit or DWA; all methods degrade at hazard 1.0. TFLite is deployment-only and was not in the
control loop. See `docs/HAZARD_RESULTS.md`. Legacy 9/9 paper checks still pass.

## Swarm status: Wave 5 COMPLETE — all Ds GATED (D-050 through D-053)

Real PEND-GDIS disaster events now drive a bounded hazard severity prior that scales the
simulator's terrain recipe; a TensorFlow LTC model was trained on SYNTHETIC sensor windows whose
targets come from those real events, with Keras/float TFLite/INT8 artifacts and full provenance.
The legacy 9/9 paper-target checks and all 212 tests pass. Nothing here is real robot telemetry or
experimental data; the TFLite model has NOT been benchmarked in the rover control loop.

## Swarm status: Wave 4 COMPLETE — all Ds GATED (D-040 through D-044)

The comparison was actually executed with a fair comparator and reported honestly. Headline: the
proposed method does NOT beat the classical baselines; the only supported benefit is over the
static-LTC ablation. See `docs/RESULTS.md`. The legacy 9/9 paper-target checks remain unchanged.

## Swarm status: Wave 1-3 ALL Ds GATED (D-000 through D-032)

Wave 0 infrastructure, Wave 1 terrain environment, Wave 2 online adaptation, and Wave 3 baselines +
benchmark + ablations are all verified. Every D passed VERIFY and the read-only Critic gate; every
FAIL was remediated and re-audited before being marked GATED. Mother committed each verified
cluster. The legacy paper-target simulation remains bit-identical throughout (9/9 checks PASS in
every gate run).
| D-040 | Experiment configs, figures, ablation tables, docs | PENDING |

## Wave SIM-ROS2: ROS 2-shaped LTC simulation (2026-12-05, IN PROGRESS)

| D-ID | Scope | Files owned by echo | Expectation | Status |
|---|---|---|---|---|
| D-SIM-001 | Fix sim harness untrained/safety semantics | `src/adaptive_robot/sim/ros2_sim.py` ONLY | Add explicit `sim_allow_untrained` option; in sim only, an untrained LTC must still drive so its controller can be compared; `safe` remains a hardware gate and is reported, not silently obeyed as zero motion. No oracle leak, same window contract. No fabricated result. | GATED (Critic PASS-WITH-NOTES, no blocker; `gate_dsim_final` 333 passed/1 skipped) |
| D-SIM-002 | Pull verified VEEROBOT facts | `docs/VEEROBOT_SIM_FACTS.md` ONLY | From `D:\VEEEE\VEEROBOT-DOCS\02-components\*.md`, record code-proven topics/types only (`/cmd_vel_joy`, `/cmd_vel_nav`, `/cmd_vel`, `/wheel_ticks`, `/wheel_rpm`, `/wheel/odom`, `/imu/data_raw`, `/battery_voltage`, `/lyra/armed`); mark inferred `/scan`, `/odom`, `/camera/image_raw`, `/imu/data`, `/odometry/filtered` honestly. No invented fields, no hardware claim. | GATED (mother YAML check closed provenance; Critic PASS-WITH-NOTES) |
| D-SIM-003 | Harness tests | `tests/test_ros2_sim.py` ONLY | Tests for RollingWindow, topic contract, make_backend, one deterministic episode run, untrained semantics + honesty fields. No stubs, no real-robot claim. | GATED (Critic PASS-WITH-NOTES; one optional MINOR: allowed-motion assertion partly tautological, not blocking) |
| D-SIM-004 | ROS 2 sim bridge package | `ros2/lyra_sim_bridge/**` + `tests/test_lyra_sim_bridge.py` ONLY (scope expanded after Critic MAJOR) | Separate package `lyra_sim_bridge`: subscribe `/cmd_vel_nav` (Twist), publish `/odom`, `/wheel_rpm`, `/imu/data_raw`, `/scan`, `/battery_voltage`, `/lyra/armed`; skid-steer 4-wheel contract `[FL,RL,FR,RR]`, `track_width=.377`, `wheel_radius=.065`, `max_wheel_speed=15.7`; no Gazebo/hardware claim; no edits to lyra packages. Critic remediation: soften composition claim, declare launch deps, add pytest coverage for pure helpers in `tests/test_lyra_sim_bridge.py`, keep no-runtime limitation explicit. | GATED (Critic PASS; `gate_dsim004_final` 355 passed/1 skipped) |

Wave status: D-SIM-001/002/003 GATED after `gate_dsim_final` (333 passed, 1 skipped;
`comparison_pass=true`; 9/9 paper checks) and Critic PASS-WITH-NOTES with no BLOCKER/MAJOR.
Optional follow-up: strengthen allowed-motion assertion in `tests/test_ros2_sim.py:237-239`.
D-SIM-004 GATED after `gate_dsim004_final` (355 passed, 1 skipped; `comparison_pass=true`;
9/9 paper checks) and Critic PASS. WAVE SIM-ROS2 COMPLETE. Residual NIT only: README worker-scoped
"no verifier/commit" line predates the gate and is not stale in meaning.

Mother-owned: `scripts/run_ros2_sim.py`, register, board, gates, commits.
Source data for facts: `D:\VEEEE\VEEROBOT-DOCS` (read-only). Do NOT copy the whole folder.

## Gate rules

1. Echo reports D complete → mother runs `powershell -File tools/verify_central.ps1 -LogName gate_<d>` (serial).
2. Mother launches read-only `council-chairman` Critic with D-ID + expectation + exact file paths.
3. Only VERIFY green **and** Critic PASS → mother authorizes next D / commits the cluster.
4. Any FAIL → mother sends the precise file/line findings back to the owning echo. No other worker's files are touched by the mother.
5. Workers never run the verifier and never commit. All workers use `model: opencode/hy4-flash-free`.
