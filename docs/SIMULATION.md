# Simulation guide

## Quick start

```powershell
python -m pip install -e .
python -m adaptive_robot generate-data --out data/dataset.npz
python -m adaptive_robot simulate --out runs/simulation --scenarios 6
python -m adaptive_robot verify runs/simulation/simulation_report.json
```

`simulate` exits with status 0 when every paper target is within tolerance and
status 2 when at least one check fails. The report contains:

* `classification` — precision/recall/F1 per class, accuracy, macro/weighted
  averages, AUROC and support.
* `navigation` — success rate, mapping accuracy, localization error,
  obstacle avoidance, on-path fraction, collision reduction and path
  efficiency gain against the non-adaptive baseline.
* `paper_comparison` — simulated value, paper value, absolute delta, the rule
  used (`near`, `at_least`, `at_most`) and a per-check pass flag. Beating a
  target is a pass; the simulation is deliberately optimistic and is not a
  substitute for hardware trials.
* `scenarios` — per-run telemetry for adaptive and baseline controllers.

Plots: `loss_curve.png`, `pred_vs_actual.png`, `trajectory_00.png` ...

## Reproducibility

All randomness comes from seeded `numpy.random.Generator` instances. Defaults:
data seed 42, SHMS seed 42, simulation seed 42. Changing `--seed` changes the
rubble layouts and sensor noise but keeps the same paper targets.

## Tuning

Edit `SimConfig` in `src/adaptive_robot/config.py` (or pass a modified config
to `SimulationRunner`) to change arena size, LiDAR rays/noise, control period,
thresholds `alpha`/`beta`, gains and tolerance. `PaperTargets` holds the
published numbers; keep it immutable so comparisons stay honest.

## Deployment path

```powershell
python -m pip install -r requirements-tf.txt   # export machine only
python -m adaptive_robot train --search --tflite --out runs/train
```

This writes `ltcnn_model.keras`, `model.tflite` and `model_int8.tflite`. Copy
the INT8 file to the Raspberry Pi and see `ros2/beetlebot_adaptive/README.md`.
