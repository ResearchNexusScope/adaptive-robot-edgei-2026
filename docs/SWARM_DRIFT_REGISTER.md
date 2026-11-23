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
| D-030 | Baseline suite: A*/pure pursuit, DWA, MPC/TEB-style, Nav2-style costmap, TERP-style, PPO/DQN, static LTC, oracle | PENDING |
| D-031 | Benchmark runner: paired seeds, per-terrain-family reports, CIs and paired tests | PENDING |
| D-040 | Experiment configs, figures, ablation tables, docs | PENDING |

## Gate rules

1. Echo reports D complete → mother runs `powershell -File tools/verify_central.ps1 -LogName gate_<d>` (serial).
2. Mother launches read-only `council-chairman` Critic with D-ID + expectation + exact file paths.
3. Only VERIFY green **and** Critic PASS → mother authorizes next D / commits the cluster.
4. Any FAIL → mother sends the precise file/line findings back to the owning echo. No other worker's files are touched by the mother.
5. Workers never run the verifier and never commit. All workers use `model: opencode/hy4-flash-free`.
