# Terrain-adaptive speed + direction (implemented)

Branch `feature/adaptive-mpc-terrain`. **ROS-neutral core + separate ROS 2 Jazzy
package. Simulator/synthetic only; no hardware or superiority claim.**

## Why this exists

The earlier plan focused on Nav2 `SpeedLimit` (linear only). The aim here is
**both speed and direction**: skid-steer slip changes where the robot goes, so
the angular command must also be capped/adapted. Verified VEEROBOT facts:

- `lyra_cmd_vel_gate` subscribes `/cmd_vel_nav` + `/cmd_vel_joy`, publishes
  `/cmd_vel`; joystick override + arm/disarm preserved.
- `lyra_bridge` `/cmd_vel` -> 4 wheels `[FL,RL,FR,RR]` rad/s, `track_width=0.377`,
  `wheel_radius=0.065`, `max_wheel_speed=15.7`, `cmd_vel_timeout_s=0.5`.
- Shipped `lyra_nav2` `FollowPath` = `RegulatedPurePursuitController`, **not MPPI**;
  `speed_limit_topic` **not set** in shipped config — verify on robot.
- `SpeedLimit.speed_limit=0.0` means **NO restriction**, never a stop command.

## Implemented

**ROS-neutral core** `src/adaptive_robot/deploy/terrain_governor.py`:
- `GovernorConfig` conservative starting ceilings per terrain for **v AND omega**;
  `tiles .30/1.20`, `grass .18/.80`, `gravel .12/.55`, `rough .15/.70`, `unknown .10/.50`.
- `TerrainPerception.from_array(...)`: probabilities -> label/confidence; low
  confidence or stale -> `unknown`; no invented terrain.
- `MotionResidual`, `compute_motion_residual(...)`: commanded vs measured; missing
  values stay None; records `source`; wheel odom not treated as slip ground truth.
- `combine_limits(...)`: `v_limit=min(v_terrain,v_motion,v_safety)` AND omega analog;
  disturbance reduces both; unsafe -> safe stop.
- `HysteresisLimiter`: reduce promptly, increase slowly; no class chatter.
- `limit_twist(...)`: caps **linear.x and angular.z**, rate-limits increases,
  safe stop -> zero `Twist`; `speed_limit_for_nav2()` never emits `0.0`.

**Frozen DINOv2 terrain classifier** `src/adaptive_robot/deploy/terrain_vision.py`:
- `facebook/dinov2-small` (~22M, 384-d CLS) frozen + logistic regression head.
- `train_terrain_classifier(dataset_dir, out_dir)` saves `classifier.joblib`,
  `labels.json`, `config.json`, `report.json` with classification report +
  confusion matrix. Split by session/location; no claimed accuracy; no real data.
- `TerrainClassifier.top(image)` -> label, confidence, probabilities.

**ROS 2 package** `ros2/lyra_terrain_adaptive/`:
- `terrain_perception_node.py`: camera ROI -> `/terrain/probabilities`,
  `/terrain/label`, `/terrain/perception_stale`; 2–5 Hz; stale -> unknown.
- `motion_monitor_node.py`: `/cmd_vel_nav_raw`, `/odom`, `/imu/data_raw`,
  `/wheel_rpm` -> `/terrain/motion_disturbance`, residuals, freshness.
- `terrain_adaptive_governor_node.py`: fuses both, publishes capped
  **`/cmd_vel_nav`** (gate input), `/speed_limit`, `/terrain/decision`.
- launch + config + README. `py_compile` clean. **No colcon/hardware test.**

Flow: Nav2 `/cmd_vel` **remap** -> `/cmd_vel_nav_raw` -> governor -> `/cmd_vel_nav`
-> `lyra_cmd_vel_gate` -> `/cmd_vel` -> `lyra_bridge` -> STM32 -> 4 wheels.

## Tests

`tests/test_terrain_governor.py`: 10 tests. Full suite **317 passed, 1 skipped**.

## Honest limits

No pretrained terrain classifier exists here until you collect images + train.
DINOv2 is not terrain-specific. Disturbance is not proven slip. Wheel odometry
is not independent ground truth. No real robot, no hardware latency, no Nav2
MPPI claim, no superiority over stock RegulatedPurePursuit. `status=simulated`.
