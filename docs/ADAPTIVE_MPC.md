# Adaptive MPC + terrain + sensor fusion (experimental, honest)

Branch: `feature/adaptive-mpc-terrain`. **Not hardware-tested. Not merged into
VEEROBOT/BeetleBot. No claim it beats Nav2 RegulatedPurePursuit or the existing
Adaptive Robot benchmarks.**

## What this implements

- `src/adaptive_robot/deploy/adaptive_mpc.py`
  - **`AdaptiveMPCController`**: real **constrained finite-horizon MPC** `(v,omega)`
    over `horizon` steps; cost = path tracking + heading + terminal + control
    effort + smoothness + terrain slip/motion-error + clearance; **hard
    constraints** `v_max`, `v_min`, `omega_max`, `v_accel`, `yaw_accel`,
    `safety_distance`, `robot_radius`; **independent safety filter** forcing
    `v=omega=0` (`safe=false`) on obstacle/no-goal/`extra_safe=false`; candidate
    grid (not claimed global optimum). Simple kinematic model; no dynamic
    stability proof.
  - **`SkidSteerKinematics`**: `v_left=v-omega*track_width/2`,
    `v_right=v+omega*track_width/2`; `/wheel_radius`; clamp `max_wheel_speed`;
    **4-wheel `[FL,RL,FR,RR]` = `[wl,wl,wr,wr]` rad/s**. VEEROBOT defaults
    `wheel_radius=0.065`, `track_width=0.377`, `max_wheel_speed=15.7`. Approx;
    skid-steer slip not modeled exactly. Output `Twist`-style `(linear_x,angular_z)`.
  - **`ExtendedKalmanFilter`**: pose `(x,y,theta)` predict + `update_pose` +
    `update_imu_yaw`. **Not SLAM**; no async/bias/outlier rejection. (Sensor
    fusion is separate from terrain learning.)
  - **`TerrainEstimate`**: `slip`,`traction` **None unless known**; `motion_error`,
    `hazard`,`speed_scale`,`trained`. **Nothing invented.**
  - **`ScalarTerrainEstimator`**: wraps a scalar model (`LiquidTimeConstantNetwork`
    / `ncps` CfC/LTC / Govind / DWA-scalar); only `hazard`+`speed_scale`; `slip`/
    `traction` stay None unless explicitly provided. `trained=false` default.
- **`AdaptiveMPCBackend`** hot-swappable `RobotBackend` name `mpc` /
  `adaptive_mpc`; outputs `RobotCommand`; optional `terrain_estimator`. It
  composes with my `LiquidBackend`, `GovindResearchBackend`, `DWABackend`, etc.
- `ros2/lyra_adaptive_mpc/` **separate ROS 2 Jazzy package** `lyra_adaptive_mpc`.
  `/cmd_vel` `Twist`, `/odom`, `/scan`, `/imu`, `/plan`; publishes `/cmd_vel`.
  **Preserves** `lyra_bridge` `/cmd_vel -> CMD_SET_WHEEL_VEL`, `cmd_vel_timeout`,
  `CMD_ARM/CMD_DISARM/CMD_EMERGENCY_STOP`, `CMD_SET_PID`; doesn't publish motor
  frames or arm. `slip/traction` unknown; no trained CfC loaded.

## Official VEEROBOT/BeetleBot findings (read-only; verified source, not hardware)

Cloned `https://github.com/VEEROBOT/BeetleBot` read-only. Repo `lyra_ws/`:
`lyra_bringup`,`lyra_control`,`lyra_bridge`,`lyra_cmd_vel_gate`,`lyra_config`,
`lyra_localization`,`lyra_nav2`,`lyra_slam`,`beetlebot_description`, etc; STM32
`STM32F405RGTx`. 

- **Four-wheel skid-steer**, ROS 2 Jazzy, Raspberry Pi 5, STM32F405RGTx, wheel
  encoders, IMU, LiDAR. Not two-wheel balancing. (My `ros2/beetlebot_adaptive`
  says differential-drive; not the official Lyra package.)
- `lyra_bridge/node.py::_inverse_kinematics`: `v_left=vx-wz*half_track`,
  `v_right=vx+wz*half_track`, `w_left=v_left/wheel_radius`, clip `max_wheel_speed`,
  returns `[w_left,w_left,w_right,w_right]`. `lyra_bridge/protocol.py`:
  `CMD_SET_WHEEL_VEL 0x82`, **`[FL,RL,FR,RR]`**, `<4f`; `CMD_ARM 0x80`,
  `CMD_DISARM 0x81`, `CMD_EMERGENCY_STOP 0x89`, `CMD_SET_PID 0x84`, etc. `node.py`
  comment says `[FL,BL,BR,FR]`; protocol says `[FL,RL,FR,RR]`. Values are
  left-left-right-right; **name ordering docs should be reconciled upstream.**
- `lyra_params.yaml`: `wheel_radius_m=0.065`, `track_width_m=0.377`,
  `max_wheel_speed_rad_s=15.7`, `cmd_vel_timeout_s=0.5`, serial `/dev/ttyAMA0`,
  `115200`, `imu_raw` `/imu/data_raw`. (Don't assume; remap.)
- `lyra_nav2/config/nav2_params.yaml`: `controller_plugins=["FollowPath"]`,
  **`plugin=nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController`**,
  planner `nav2_navfn_planner::NavfnPlanner`, costmap `static+obstacle+inflation`.
  **NOT MPPI.** Keep Nav2 baseline; my package is a separate experiment.
- **Phase plan:** baseline Nav2 + EKF + wheel PID; constrained MPC; slip estimation
  (encoder-vs-IMU/SLAM residuals; note localization ambiguity); CfC/LTC predict
  motion residuals + traction; adaptive MPC; compare vs baseline on cross-track
  RMSE, heading RMSE, max deviation, recovery time, energy, **path-tracking RMSE,
  heading error, energy, latency, collisions**; `status=simulated` unless real.

## Slip-aware objective (implemented simplified subset)

`J = sum_k w_p e_p^2 + w_theta e_theta^2 + w_v e_v^2 + w_du ||Δu||^2 + w_s e_slip^2`
The pasted full form adds `w_v e_v` etc; here implemented simplified `w_u`,
`w_du`, `w_slip`, `w_clearance`, `w_terminal`. `slip`/`traction` unknown-safe.

## Terrain + model composition

```python
from adaptive_robot.deploy import default_registry, BackendContext, TerrainEstimate
reg = default_registry()
terrain = TerrainEstimate(slip=None, traction=None, speed_scale=0.5, trained=False)
mpc = reg.swap("mpc", terrain_estimator=my_cfc_terrain_estimator)
cmd = mpc.robot_command(BackendContext(sequence=window, info={...}, obstacle_distance=...))
# OR swap the whole controller: reg.swap("liquid"/"numpy"/"govind_cfc"/"dwa"/"callable"/...)
```

## Push

```bash
git checkout -b feature/adaptive-mpc-terrain
git push -u origin feature/adaptive-mpc-terrain
```
ROS package copy into `lyra_ws/src`; `colcon build --symlink-install`;
`ros2 run lyra_adaptive_mpc lyra_adaptive_mpc_node`. **Not tested on hardware.**

## Honest limits

Kinematic model, not full dynamic skid-steer; no friction cone; no balance; no
raw STM32; no arm logic; `slip/traction` not auto-measured; `ScalarTerrainEstimator`
hazard≠slip; `fit_readout` readout-only on my LTC; Govind branch `e86f37b` merged (his models not validated/claimed best); no
real-robot or superiority claim. `status=simulated`, `not_real_robot_data`.
