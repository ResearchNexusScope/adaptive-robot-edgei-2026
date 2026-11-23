# Architecture

```
sensor windows (8 x 8)
  -> LTC layer            h_t = tanh(W x_t + U h_{t-1} + b)      [Eq. 15]
  -> Dense(relu) -> Dense(relu) -> Dense(1)  = continuous y
  -> CommandMapper         y < a: left | a <= y < b: forward | y >= b: right  [Eq. 18]
  -> wheel RPM correction + LQR-style balance -> /cmd_vel
```

## Packages

| Path | Responsibility |
| --- | --- |
| `src/adaptive_robot/config.py` | One source of truth for model, data, training, SHMS, simulation and paper targets |
| `src/adaptive_robot/data.py` | Deterministic synthetic dataset, normalized NPZ/NPY IO |
| `src/adaptive_robot/core/ltc.py` | Vectorised LTC layer with analytic BPTT gradients |
| `src/adaptive_robot/core/model.py` | NumPy LTCNN training, early stopping, save/load |
| `src/adaptive_robot/core/metrics.py` | Classification report incl. AUROC without sklearn |
| `src/adaptive_robot/models/keras_model.py` | Optional Keras twin used for TFLite export |
| `src/adaptive_robot/optim/shms.py` | Seeded SHMS meta-search |
| `src/adaptive_robot/deploy/` | Command mapping + TFLite float/INT8 export |
| `src/adaptive_robot/sim/` | Grid world, sensors, A*, SLAM, drive/balance controller, Beetlebot, metrics, runner |
| `ros2/beetlebot_adaptive/` | ROS 2 nodes, launch file and parameters for the real robot |
| `legacy/train.py` | Original script, kept verbatim as provenance |
| `paper/` | Camera-ready PDF/text and v3 manuscript text |

## Why two model implementations?

Training and simulation must run on machines without TensorFlow (including
this build environment), so `NumpyLTCNet` is the executable reference. The
Keras implementation exists to produce `model.tflite` / `model_int8.tflite`
for the Raspberry Pi; `keras_from_numpy` copies trained weights into it so the
two paths stay numerically equivalent. The simulator consumes the same feature
order (`FEATURE_NAMES`) as the ROS node, avoiding train/serve skew.

## Control modes

* **ground**: four-wheel differential drive, A* waypoint tracking.
* **balance**: two-wheel inverted-pendulum mode engaged above `roughness > 0.55`,
  using `balance_gain` state feedback (paper Eq. 11).
* **adaptive**: the LTCNN output modulates wheel RPM (`rpm_gain`) and adds a
  steering correction; the baseline disables both.
