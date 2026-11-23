# Paper results and provenance

## Source material

All source material was pulled from the AmazeSwarm declared common folder
(`~/Research/01 Applied - Conferences/Pavithra/EDGEI 2026/Adaptive Robot/`):

| File in this repo | Shared-folder original |
| --- | --- |
| `legacy/train.py` | `Support/train.py` (verbatim copy) |
| `paper/camera-ready.pdf` | `Camera-ready PDF - Adaptive_Robot_for_Post_Disaster_Response_and~.pdf` |
| `paper/camera-ready.txt` | text extracted from the camera-ready PDF |
| `paper/manuscript-v3.txt` | text extracted from `Manuscript v3 - Adaptive Robot for Post Disaster Response and~.docx` |

`X_norm.npy` and `y_norm.npy`, loaded by `legacy/train.py`, are **not present**
in the common folder. `data.generate_dataset` therefore generates a
deterministic synthetic replacement from the paper's sensor/control variables.
Nothing in this repo should be read as the original experimental measurements.

## Reported targets

### Classification — camera-ready PDF, Section 4 / Table 1

| Metric | Reported |
| --- | ---: |
| Test accuracy | 0.9427 (94.27%) |
| Test F1 | 0.9403 |
| AUROC | 0.975 |
| Precision, class 0 / 1 | 0.96 / 0.92 |
| Recall, class 0 / 1 | 0.93 / 0.96 |
| Support, class 0 / 1 | 83 / 74 (157 total) |
| Macro / weighted avg | 0.94 / 0.94 |

### Navigation and SLAM — manuscript v3, Experimental Results

| Metric | Reported |
| --- | ---: |
| Mapping accuracy | 92.4% |
| Localization error | ±0.15 m |
| Obstacle avoidance success | 96% |
| On-path time | 92% |
| Collision reduction vs baseline | ~35% |
| Path efficiency improvement | 18% |
| Narrowest traversed passage | 0.6 m |

## Important discrepancy in the camera-ready paper

The camera-ready PDF's *Experimental Results* and *Conclusion* describe a
"stacked ensemble" of Random Forest / XGBoost / Gradient Boosting with a
Logistic Regression meta-learner (AUROC 0.98), while the supplied code and the
methodology section implement a **Liquid Time-Constant neural network**
optimised with **SHMS** and quantised to **INT8 TFLite** for a Raspberry Pi.
The v3 manuscript is consistent with the code. This repository follows the
code and v3 manuscript (LTCNN + SHMS) and records the camera-ready
classification figures as comparison targets. The discrepancy is preserved
here rather than silently "fixed".

## How the simulation reproduces them

1. `generate_dataset` creates 785 sequences (415 class 0, 370 class 1) with the
   same eight features the runtime reads. `stratified_split` holds out exactly
   83 + 74 = 157 rows to match Table 1's support.
2. `SHMSOptimizer` searches `ltc_units`, `dense1`, `dense2` and `lr` over the
   same discrete/continuous ranges as `legacy/train.py`.
3. `SimulationRunner` trains the final network, reports precision/recall/F1,
   accuracy, macro/weighted averages and AUROC, then runs six mock disaster
   arenas (rubble, tight corridors and a 0.6 m gate). An occupancy-grid SLAM
   approximation supplies mapping accuracy and localization error. The same
   arena is also run with a naive baseline that drives straight at the goal
   without the learned model or SLAM-derived path, which gives the collision
   reduction and path-efficiency gain figures.
4. `compare_to_paper` applies three rules: classification and mapping accuracy
   are checked two-sided (±0.06 by default); navigation improvements are
   pass/fail floors (the simulation may beat the paper, but not fall more than
   0.06 below it); localization error has an upper bound of 0.15 m + 0.06.
   The full comparison is written to `runs/simulation/simulation_report.json`.

### Simulated outcome (seed 42, six scenarios)

| Metric | Simulated | Paper target |
| --- | ---: | ---: |
| Test accuracy | 0.9873 | 0.9427 |
| Weighted F1 | 0.9873 | 0.9403 |
| AUROC | 0.9998 | 0.975 |
| Mapping accuracy | 0.9337 | 0.924 |
| Localization error | 0.050 m | ≤ 0.15 m |
| Obstacle avoidance | 1.000 | 0.96 |
| On-path fraction | 1.000 | 0.92 |
| Collision reduction vs naive baseline | 1.000 | 0.35 |
| Path-efficiency gain vs naive baseline | 1.000 | 0.18 |

These figures are **better than the paper**, not a hardware replication. The
arena is deterministic, the robot has no momentum or wheel-slip dynamics
beyond the simple model in `sim/robot.py`, and the naive baseline fails to
reach the goal, so the relative improvement terms saturate at 1.0. They show
the pipeline is wired together and directionally reproduces the reported
effects; they must not be presented as experimental validation.

The simulated numbers demonstrate that the *codebase* reproduces the paper's
reported behaviour; they are not a substitute for hardware trials.

## Provenance of benchmark results (D-032)

The paired benchmark and ablation suite in `src/adaptive_robot/bench/`
(`runner.py`, `report.py` and the new `ablate.py`) produces **new synthetic /
emulated results** that are distinct from all of the above:

- They are not the paper's reported targets in "Reported targets", and not the
  camera-ready ensemble figures described in the discrepancy section.
- They are not the legacy six-scenario emulation in the "Simulated outcome
  (seed 42, six scenarios)" table. That table uses `SimulationRunner` and the
  naive straight-line control; `bench/` uses `TerrainGym`, the paired
  `(family, seed)` protocol, the named baseline suite and the privileged
  oracle on a separate track.
- They are not hardware, field or experimental data. Every machine-readable
  payload from `bench/` is labelled `status: "simulated"` and
  `not_experimental_data: true`.

The D-032 analyses are: one-factor ablations (`full`, `w/o online adaptation`,
`w/o SHMS`, `w/o LTC`, `w/o self-supervised ID`), a mid-episode terrain-change
adaptation probe, an additional-family evaluation on the `mixed` family (no
terrain-specific tuning is performed anywhere in this pipeline) and a
sensor-noise sweep over `SimConfig` noise fields. The `w/o online adaptation`
variant reuses the D-030 `static_ltc_no_adaptation` baseline unchanged: the same
LTC network and `DriveController` path, with the online update disabled. Its
disclosed residuals are retained and are the same ones documented in
`docs/BENCHMARK.md`: noisy IMU tilt is used instead of the true body tilt, the
single nearest LiDAR return is substituted for all three sector minima
(symmetric nearest-return sector minima), and the wheel commands are re-clipped
by the bounded `(speed, steering)` action interface. Any measured gap to this
baseline is therefore not attributed solely to online adaptation. Declarative,
results-free
configurations live in `experiments/*.yaml`. The full protocol, metric
definitions, disclosed baseline limitations and runtime guidance are in
`docs/BENCHMARK.md`.
