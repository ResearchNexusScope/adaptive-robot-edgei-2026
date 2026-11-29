# lyra_terrain_adaptive (ROS 2 Jazzy, experimental)

Terrain-aware **speed AND direction** governor for VEEROBOT BeetleBot.
**Not hardware-tested. Not a claim of superiority over stock Nav2.**

## What it does

- Frozen **DINOv2-small** visual terrain classifier (your own labelled images) -> probabilities.
- Motion residual from **commanded vs measured** `v`/`omega` (IMU gyro + odom + wheel feedback).
- Combined, hysteresis-smoothed **linear speed AND angular velocity** ceilings.
- Publishes capped `Twist` plus Nav2 `SpeedLimit`.

## Preserved manufacturer pipeline

```
Nav2 controller (/cmd_vel, REMAP to /cmd_vel_nav_raw)
    -> /terrain_adaptive_governor_node
    -> /cmd_vel_nav
    -> lyra_cmd_vel_gate (joystick override, arm/disarm)
    -> /cmd_vel
    -> lyra_bridge (CMD_SET_WHEEL_VEL, 4 wheels, timeout)
    -> STM32 -> 4 skid-steer motors
```

**Do NOT publish directly to `/cmd_vel`**: that bypasses `lyra_cmd_vel_gate`.
**Never replace `CMD_ARM/DISARM/EMERGENCY_STOP`, `cmd_vel_timeout`, or safety stop.**

## Topics

In: `/cmd_vel_nav_raw` (Twist), `/terrain/probabilities` (Float32MultiArray),
`/terrain/perception_stale` (Bool), `/terrain/motion_disturbance` (Float32),
`/terrain/motion_fresh` (Bool), `/scan` (LaserScan), `/odom`, `/imu/data_raw`,
`/wheel_rpm`, camera topic. 
Out: `/cmd_vel_nav` (Twist), `/speed_limit` (nav2_msgs/SpeedLimit), `/terrain/decision` (String).

## Nav2 notes (verified)

- Shipped `lyra_nav2/config/nav2_params.yaml`: `FollowPath` =
  **`nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController`**,
  **not MPPI**. `speed_limit_topic` is **not set** in shipped config — verify on
  the robot with `ros2 param get /controller_server speed_limit_topic`.
- `SpeedLimit.speed_limit = 0.0` means **NO restriction**, not stop. Stop is a
  zero `Twist` through the gate. Angular rate is capped on `/cmd_vel_nav`,
  not via `SpeedLimit`.
- Four-wheel skid-steer: `(v, omega)` -> `v_left=v-wz*track_width/2`,
  `v_right=v+wz*track_width/2`; `[FL,RL,FR,RR]` rad/s. `track_width=0.377`,
  `wheel_radius=0.065`, `max_wheel_speed=15.7`. `SpeedLimit` doesn't compensate
  skid-steer slip.

## Train terrain classifier (on dev laptop)

```bash
pip install torch transformers scikit-learn joblib pillow numpy
```

Then from Python:

```python
from adaptive_robot.deploy.terrain_vision import train_terrain_classifier
train_terrain_classifier("dataset", "terrain_artifacts")
```

`dataset_dir/{train,test}/<label>/*.jpg` with split by **session/location**,
not random neighbouring frames. Labels should match `labels` param order,
e.g. `tiles,grass,gravel,rough`. Save artifacts: `classifier.joblib`,
`labels.json`, `config.json`, `report.json`. Inspect **macro-F1**, confusion
matrix, unseen location, Pi 5 latency. ~100–200 images/class is a starting
target, not a guarantee. DINOv2 is **not** pretrained for your terrain classes.

## Build / run

```bash
colcon build --packages-select lyra_terrain_adaptive --symlink-install
ros2 launch lyra_terrain_adaptive terrain_adaptive.launch.py
```

Remap Nav2 controller `cmd_vel` to `/cmd_vel_nav_raw` in your launch/config;
otherwise our node will not see commands. Verify with
`ros2 topic list -t`, `ros2 topic echo /cmd_vel_nav_raw`,
`ros2 topic echo /cmd_vel_nav`, `ros2 topic echo /terrain/decision`.

## Honest limits

No real-robot validation; no manufacturer-certified speed table; disturbance is
**not proven slip**; wheel odometry is not independent ground truth; no claim
DINOv2 speed-governor beats baseline; no Nav2 MPPI claim; no hardware latency
measured. `status=simulated`, `not_experimental_data`.
