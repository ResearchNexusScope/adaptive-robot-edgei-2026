# `beetlebot_adaptive` (ROS 2)

Runtime package for the rear-wheel-driven, self-balancing ROS 2 Beetlebot
described in the EDGEI 2026 paper (Raspberry Pi 5, RPLidar, IMU, ultrasonic).

## Install on the robot

```bash
# On the Raspberry Pi (Ubuntu 22.04 + ROS 2 Humble)
sudo apt install ros-humble-slam-toolbox ros-humble-robot-localization
python3 -m pip install -e /path/to/Adaptive\ Robot          # core numpy package
cd ~/ros2_ws/src
git clone <this-repo> beetlebot_adaptive                    # or copy this folder
cd ~/ros2_ws && colcon build --packages-select beetlebot_adaptive
source install/setup.bash
```

## Run

```bash
# Terminal 1: RPLidar / sllidar driver
ros2 launch sllidar_ros2 view_sllidar_a2_launch.py

# Terminal 2: controller + telemetry
ros2 launch beetlebot_adaptive beetlebot_adaptive.launch.py \
  model_path:=$HOME/adaptive_robot/runs/train/model.npz

# Terminal 3: goal (example)
ros2 topic pub --once /goal geometry_msgs/msg/Point "{x: 12.5, y: 12.0, z: 0.0}"
```

## Interface

| Topic | Direction | Message | Purpose |
| --- | --- | --- | --- |
| `/scan` | in | `LaserScan` | obstacle distances / SLAM |
| `/imu/data` | in | `Imu` | tilt for balance mode |
| `/odom` | in | `Odometry` | wheel odometry |
| `/goal` | in | `Point` | current 2D goal (from RViz / navigator) |
| `/cmd_vel` | out | `Twist` | differential drive base |
| `/adaptive/y_pred` | out | `Float32` | model output for debugging |
| `/adaptive/balance_mode` | out | `Bool` | tilt > 0.25 rad |
| `/slam/map_confidence` | out | `Float32` | observed-cell fraction of `/map` |
| `/slam/localization_error` | out | `Float32` | odom vs `/amcl_pose` distance |

`alpha`/`beta` implement paper Eq. 18 (`left` / `forward` / `right`). For a
TFLite deployment, replace `NumpyLTCNet.predict` in the node with an
`Interpreter` from `model_int8.tflite` produced by `python -m adaptive_robot
train --tflite` on a machine with TensorFlow installed.
