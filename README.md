# Adaptive Robot — EDGEI 2026

A runnable codebase for the paper **"Adaptive Robot for Post Disaster Response
and Survey using SLAM and Dynamic AI Model for Situational Navigation"**: a
ROS 2 Beetlebot with LiDAR/IMU/ultrasonic sensing, an LTC-inspired control
network tuned by SHMS, INT8 TFLite deployment on a Raspberry Pi, and a
deterministic simulator that reproduces the paper's reported figures.

> The original `X_norm.npy` / `y_norm.npy` are missing from the shared folder.
> Training and simulation use a documented synthetic replacement. See
> [`docs/PAPER_RESULTS.md`](docs/PAPER_RESULTS.md) before quoting any number.

## Layout

```
src/adaptive_robot/        Python package (training, metrics, simulator)
ros2/beetlebot_adaptive/   ROS 2 runtime package for the real Beetlebot
legacy/train.py            original paper script, verbatim
paper/                     camera-ready PDF/text and v3 manuscript text
scripts/                   thin CLI wrappers
docs/                      results provenance, architecture, simulation guide
tests/                     unit + integration tests
```

## Install and run

```powershell
cd "Adaptive Robot"
python -m pip install -e .
python -m adaptive_robot generate-data --out data/dataset.npz
python -m adaptive_robot simulate --out runs/simulation
python -m adaptive_robot verify runs/simulation/simulation_report.json
```

`python -m adaptive_robot --help` lists all commands. `simulate` trains with
SHMS, evaluates the held-out set, runs six mock disaster arenas with and
without the adaptive controller, and writes `simulation_report.json` plus
training/trajectory plots into the output directory.

## Hardware deployment

On the export machine (TensorFlow required):

```powershell
python -m pip install -r requirements-tf.txt
python -m adaptive_robot train --search --tflite --out runs/train
```

On the Beetlebot (Raspberry Pi 5, ROS 2 Humble, RPLidar, IMU) install the core
package, build `ros2/beetlebot_adaptive` with `colcon`, then:

```bash
ros2 launch beetlebot_adaptive beetlebot_adaptive.launch.py \
  model_path:=$HOME/runs/train/model.npz
```

Full topic map and prerequisites are in
[`ros2/beetlebot_adaptive/README.md`](ros2/beetlebot_adaptive/README.md).

## Results tracked

| Metric (paper) | Target |
| --- | ---: |
| Test accuracy | 0.9427 |
| Test F1 | 0.9403 |
| AUROC | 0.975 |
| Mapping accuracy | 0.924 |
| Localization error | ≤ 0.15 m |
| Obstacle avoidance | 0.96 |
| On-path fraction | 0.92 |
| Collision reduction vs baseline | 0.35 |
| Path efficiency gain | 0.18 |
| Narrow passage | 0.60 m |

The simulated figures exceed these targets because the arena is idealised and
the naive baseline cannot reach the goal; `paper_comparison` therefore uses
`at_least` / `at_most` rules for navigation figures. See
`docs/PAPER_RESULTS.md` for the full caveat and the camera-ready paper's
stacked-ensemble/LTCNN discrepancy.

For the new simulated terrain benchmark (a separate run, not these paper targets), see [`docs/RESULTS.md`](docs/RESULTS.md).
For the hazard-conditioned simulated benchmark and TFLite deployment measurements, see [`docs/HAZARD_RESULTS.md`](docs/HAZARD_RESULTS.md).
For the official-`ncps` LTC/CfC research-model comparison on synthetic hazard windows, see [`docs/MODEL_BENCHMARK.md`](docs/MODEL_BENCHMARK.md).

## Tests

```powershell
python -m pip install pytest
python -m pytest -q
```

## AmazeSwarm

Source materials come from the declared Drive-backed research folder; program
code lives in this git repo. Task: `task_adaptive_robot_codebase`.

Hosted at `https://github.com/ResearchNexusScope/adaptive-robot-edgei-2026`
(private). Local folder name `Adaptive Robot` is kept for compatibility with the
existing journal pointers.
