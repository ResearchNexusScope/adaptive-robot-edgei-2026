"""ROS 2 node: LTCNN route adaptation -> /cmd_vel on the Beetlebot.

Topics (defaults; see config/params.yaml):
  /scan        sensor_msgs/LaserScan     RPLidar A2 / sllidar
  /imu/data    sensor_msgs/Imu           MPU6050 / madgwick filter
  /odom        nav_msgs/Odometry        wheel odometry
  /goal        geometry_msgs/Point      current 2D navigation goal
  /cmd_vel     geometry_msgs/Twist      differential-drive base

The model file is produced by ``python -m adaptive_robot train --search``.
Install the core package first: ``pip install -e <repo>``.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional

import numpy as np

import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool, Float32

try:
    from adaptive_robot.config import ModelConfig, SimConfig
    from adaptive_robot.core.model import NumpyLTCNet
    from adaptive_robot.deploy.command_mapper import CommandMapper
except ImportError as exc:  # pragma: no cover - depends on target setup
    raise RuntimeError(
        "adaptive_robot is not importable; install the repo with `pip install -e .`"
    ) from exc


class AdaptiveController(Node):
    def __init__(self) -> None:
        super().__init__("adaptive_controller")
        self.declare_parameter("model_path", "runs/train/model.npz")
        self.declare_parameter("alpha", 0.40)
        self.declare_parameter("beta", 0.60)
        self.declare_parameter("max_speed", 0.55)
        self.declare_parameter("seq_len", 8)
        self.declare_parameter("safety_distance", 0.35)
        # Optional: use the genuine LTC model (`core.liquid`) instead of NumpyLTCNet.
        self.declare_parameter("model_type", "numpy")          # "numpy" | "liquid"
        self.declare_parameter("liquid_units", 16)
        self.declare_parameter("liquid_seed", 0)
        self.declare_parameter("liquid_output_mode", "tanh")   # "linear" | "tanh"
        self.declare_parameter("liquid_unit_mode", "auto")     # see LiquidCommandAdapter
        self.declare_parameter("liquid_trained", False)        # honest: not trained by default

        self.mapper = CommandMapper(
            float(self.get_parameter("alpha").value),
            float(self.get_parameter("beta").value),
        )
        self.model_type = str(self.get_parameter("model_type").value)
        self.liquid_adapter = None

        model_path = Path(str(self.get_parameter("model_path").value)).expanduser()
        if self.model_type == "liquid":
            from adaptive_robot.core.liquid import make_liquid_ltc
            from adaptive_robot.deploy.liquid_command_adapter import LiquidCommandAdapter

            n_features = 8  # public 8-float sensor vector from features()
            self.model = make_liquid_ltc(
                input_dim=n_features,
                units=int(self.get_parameter("liquid_units").value),
                output_dim=1,
                seed=int(self.get_parameter("liquid_seed").value),
                output_mode=str(self.get_parameter("liquid_output_mode").value),
                dt=0.05,
            )
            self.liquid_adapter = LiquidCommandAdapter(
                self.model,
                mapper=self.mapper,
                output_index=0,
                unit_mode=str(self.get_parameter("liquid_unit_mode").value),
                trained=bool(self.get_parameter("liquid_trained").value),
                safety_distance=float(self.get_parameter("safety_distance").value),
                max_speed=float(self.get_parameter("max_speed").value),
            )
            self.get_logger().warning(
                "model_type=liquid: UNTRAINED genuine LTC unless you trained the readout; "
                "safe=false forces /cmd_vel to stop; NOT hardware-validated. "
                "ROS carries the number; LiquidCommandAdapter defines its meaning."
            )
        else:
            self.model_type = "numpy"
            self.model = NumpyLTCNet.load(model_path) if model_path.exists() else NumpyLTCNet(ModelConfig())
            if not model_path.exists():
                self.get_logger().warning("model file not found; using seeded weights")
        self.seq_len = int(self.get_parameter("seq_len").value)
        self.max_speed = float(self.get_parameter("max_speed").value)
        self.safety_distance = float(self.get_parameter("safety_distance").value)
        self.window: Deque[np.ndarray] = deque(maxlen=self.seq_len)

        self.pose = (0.0, 0.0, 0.0)
        self.goal: Optional[Point] = None
        self.tilt = 0.0
        self.lidar_min = float("inf")
        self.rpm_delta = 0.0

        self.create_subscription(LaserScan, "/scan", self.on_scan, 10)
        self.create_subscription(Imu, "/imu/data", self.on_imu, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(Point, "/goal", self.on_goal, 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.debug_pub = self.create_publisher(Float32, "/adaptive/y_pred", 10)
        self.mode_pub = self.create_publisher(Bool, "/adaptive/balance_mode", 10)
        self.timer = self.create_timer(0.05, self.tick)

    # ------------------------------------------------------------- callbacks
    def on_scan(self, msg: LaserScan) -> None:
        finite = [r for r in msg.ranges if math.isfinite(r)]
        self.lidar_min = min(finite) if finite else float(msg.range_max)

    def on_imu(self, msg: Imu) -> None:
        self.tilt = float(msg.orientation.y)

    def on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            yaw,
        )
        self.rpm_delta = float(msg.twist.twist.angular.z) * 60.0

    def on_goal(self, msg: Point) -> None:
        self.goal = msg

    # ---------------------------------------------------------------- control
    def features(self) -> np.ndarray:
        cfg = SimConfig()
        if self.goal is None:
            path_error, heading_error = 0.0, 0.0
        else:
            dx, dy = self.goal.x - self.pose[0], self.goal.y - self.pose[1]
            desired = math.atan2(dy, dx)
            path_error = math.hypot(dx, dy)
            heading_error = math.atan2(math.sin(desired - self.pose[2]), math.cos(desired - self.pose[2]))
        vector = np.array([
            path_error / 1.5,
            heading_error / 1.5,
            0.0,  # roughness from the SLAM map; set by the mapper bridge
            0.0,  # slip from wheel encoders
            min(self.lidar_min, cfg.lidar_range) / 2.5,
            0.5,
            self.tilt / 0.3,
            self.rpm_delta / 2.0,
        ], dtype=float)
        self.window.append(vector)
        while len(self.window) < self.seq_len:
            self.window.append(np.zeros_like(vector))
        return np.stack(list(self.window))

    def tick(self) -> None:
        if self.model_type == "liquid" and self.liquid_adapter is not None:
            self._tick_liquid()
            return
        x = self.features()[None, ...]
        y_pred = float(self.model.predict(x)[0])
        command = self.mapper.map(y_pred)
        steer = self.mapper.steering(y_pred)

        if self.goal is None:
            linear, angular = 0.0, 0.0
        else:
            dx, dy = self.goal.x - self.pose[0], self.goal.y - self.pose[1]
            desired = math.atan2(dy, dx)
            err = math.atan2(math.sin(desired - self.pose[2]), math.cos(desired - self.pose[2]))
            angular = float(np.clip(1.6 * err + 0.4 * steer, -1.2, 1.2))
            speed_scale = 1.0 if self.lidar_min > self.safety_distance else 0.25
            linear = self.max_speed * speed_scale * max(0.2, 1.0 - abs(angular) * 0.4)

        twist = Twist()
        twist.linear.x = linear
        twist.angular.z = angular
        self.cmd_pub.publish(twist)
        self.debug_pub.publish(Float32(data=y_pred))
        self.mode_pub.publish(Bool(data=abs(self.tilt) > 0.25))
        self.get_logger().debug(f"y={y_pred:.3f} command={command} v={linear:.2f} w={angular:.2f}")

    def _tick_liquid(self) -> None:
        """Genuine-LTC path: raw float -> explicit semantics -> safe Twist."""

        assert self.liquid_adapter is not None
        window = self.features()
        err = 0.0
        if self.goal is not None:
            dx, dy = self.goal.x - self.pose[0], self.goal.y - self.pose[1]
            desired = math.atan2(dy, dx)
            err = math.atan2(math.sin(desired - self.pose[2]), math.cos(desired - self.pose[2]))
        speed_scale = 1.0 if self.lidar_min > self.safety_distance else 0.25
        rc = self.liquid_adapter.robot_command(
            window,
            obstacle_distance=self.lidar_min,
            safety_distance=self.safety_distance,
            max_speed=self.max_speed,
            speed_scale=speed_scale,
            heading_correction=1.6 * err,
            goal_active=self.goal is not None,
        )
        twist = Twist()
        twist.linear.x = rc.linear_x
        twist.angular.z = rc.angular_z
        self.cmd_pub.publish(twist)
        self.debug_pub.publish(Float32(data=rc.y_unit))   # explicit y_unit semantic
        self.mode_pub.publish(Bool(data=abs(self.tilt) > 0.25))
        self.get_logger().debug(
            f"y_raw={rc.y_raw:.3f} y_unit={rc.y_unit:.3f} command={rc.command} "
            f"safe={rc.safe} v={rc.linear_x:.2f} w={rc.angular_z:.2f}"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AdaptiveController()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
