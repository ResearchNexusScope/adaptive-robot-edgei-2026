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
| D-010 | `TerrainField` implementation plus seeded generators for flat, rolling hills, rubble, deformable soil, steps/ledges, mixed held-out, and 0.6 m gate. Terrain is hidden from the global planner; only local sampling is exposed. Real code, no placeholders. | `src/adaptive_robot/sim/terrain.py`, `src/adaptive_robot/sim/terrains.py` | PENDING |
| D-011 | Self-supervised online terrain identifier producing `TerrainCondition` from interaction residuals (slip, IMU tilt variance, odom drift, local slope/roughness). No manual terrain labels. Bounded, deterministic, resettable. | `src/adaptive_robot/sim/terrain_id.py` | PENDING |
| D-012 | Beetlebot dynamics upgraded with slope-induced slip, roll/pitch, rollover detection, energy accounting, and conditioning features appended to the sensor feature vector. Existing `paper_scenario` behaviour must remain regression-green. | `src/adaptive_robot/sim/robot.py`, `src/adaptive_robot/sim/sensors.py` | PENDING |
| D-013 | TerrainGym episode wrapper (`reset(seed, family)` / `step(action)`) wiring terrain + sensors + robot, and integration tests for terrain families, unknown-terrain contract, rollover and energy. | `src/adaptive_robot/sim/gym.py`, `tests/test_terrain.py`, `tests/test_gym.py` | PENDING |

## Wave 2+ (not yet dispatched)

| D-ID | Expectation | Status |
| --- | --- | --- |
| D-020 | LTC conditioning input + bounded online RLS terrain adapter | PENDING |
| D-021 | SHMS search extended over conditioning variants | PENDING |
| D-030 | Baseline suite: A*/pure pursuit, DWA, MPC/TEB-style, Nav2-style costmap, TERP-style, PPO/DQN, static LTC, oracle | PENDING |
| D-031 | Benchmark runner: paired seeds, per-terrain-family reports, CIs and paired tests | PENDING |
| D-040 | Experiment configs, figures, ablation tables, docs | PENDING |

## Gate rules

1. Echo reports D complete → mother runs `powershell -File tools/verify_central.ps1 -LogName gate_<d>` (serial).
2. Mother launches read-only `council-chairman` Critic with D-ID + expectation + exact file paths.
3. Only VERIFY green **and** Critic PASS → mother authorizes next D / commits the cluster.
4. Any FAIL → mother sends the precise file/line findings back to the owning echo. No other worker's files are touched by the mother.
5. Workers never run the verifier and never commit. All workers use `model: opencode/hy4-flash-free`.
