"""ROS 2 Jazzy node: slip-aware adaptive MPC -> `/cmd_vel` (Twist).

Separate package; preserves VEEROBOT `lyra_bridge` interface. Publishes
`geometry_msgs/Twist` `/cmd_vel`; `lyra_bridge` converts to 4-wheel rad/s +
`CMD_SET_WHEEL_VEL`. Does NOT publish raw motor frames. Does NOT arm/disarm;
`lyra_bridge` `CMD_ARM/CMD_DISARM/CMD_EMERGENCY_STOP` + `cmd_vel_timeout_s=0.5`
remain. NOT hardware-tested; NOT claimed to beat Nav2 RegulatedPurePursuit.

Terrain `slip/traction` unknown (None); `speed_scale` conservative. No CfC
trained model loaded here; plug `ScalarTerrainEstimator`/your model in code.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import Odometry, Path
    from rclpy.node import Node
    from sensor_msgs.msg import Imu, LaserScan
except Exception:  # pragma: no cover - ROS not installed in core test env
    rclpy = None  # type: ignore
    Node = object  # type: ignore

from adaptive_robot.deploy.adaptive_mpc import (
    AdaptiveMPCController,
    ExtendedKalmanFilter,
    MPCConfig,
    TerrainEstimate,
)


def _yaw_from_quat(q) -> float:
    return float(math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))


class AdaptiveMPCNode(Node):  # type: ignore[misc]
    def __init__(self) -> None:
        if rclpy is None:  # pragma: no cover
            raise RuntimeError("rclpy not available; run inside ROS 2 Jazzy")
        super().__init__("lyra_adaptive_mpc")
        self.declare_parameter("horizon", 8)
        self.declare_parameter("dt", 0.1)
        self.declare_parameter("v_max", 0.5)
        self.declare_parameter("omega_max", 1.2)
        self.declare_parameter("safety_distance", 0.35)
        self.declare_parameter("track_width", 0.377)      # VEEROBOT default
        self.declare_parameter("wheel_radius", 0.065)
        self.declare_parameter("max_wheel_speed", 15.7)
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("imu_topic", "/imu")
        self.declare_parameter("path_topic", "/plan")
        self.declare_parameter("control_rate_hz", 20.0)

        cfg = MPCConfig(
            horizon=int(self.get_parameter("horizon").value),
            dt=float(self.get_parameter("dt").value),
            v_max=float(self.get_parameter("v_max").value),
            omega_max=float(self.get_parameter("omega_max").value),
            safety_distance=float(self.get_parameter("safety_distance").value),
            track_width=float(self.get_parameter("track_width").value),
            wheel_radius=float(self.get_parameter("wheel_radius").value),
            max_wheel_speed=float(self.get_parameter("max_wheel_speed").value),
        )
        self.mpc = AdaptiveMPCController(cfg)
        self.ekf = ExtendedKalmanFilter()
        self.pose = (0.0, 0.0, 0.0)
        self.v = 0.0; self.omega = 0.0
        self.min_lidar = float("inf")
        self.path: List[Tuple[float, float]] = [(1.0, 0.0)]
        self.have_path = False

        self.create_subscription(Odometry, str(self.get_parameter("odom_topic").value), self.on_odom, 10)
        self.create_subscription(LaserScan, str(self.get_parameter("scan_topic").value), self.on_scan, 10)
        self.create_subscription(Imu, str(self.get_parameter("imu_topic").value), self.on_imu, 10)
        self.create_subscription(Path, str(self.get_parameter("path_topic").value), self.on_path, 10)
        self.cmd_pub = self.create_publisher(Twist, str(self.get_parameter("cmd_vel_topic").value), 10)
        rate = max(1.0, float(self.get_parameter("control_rate_hz").value))
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().warning(
            "lyra_adaptive_mpc: experimental adaptive MPC; slip/traction unknown; "
            "NOT hardware-tested; retain lyra_bridge arm/timeout/emergency-stop; "
            "official Nav2 FollowPath is RegulatedPurePursuit (not claimed beaten)."
        )

    def on_odom(self, msg) -> None:
        p = msg.pose.pose
        q = p.orientation
        yaw = _yaw_from_quat(q)
        self.pose = (float(p.position.x), float(p.position.y), yaw)
        self.v = float(msg.twist.twist.linear.x); self.omega = float(msg.twist.twist.angular.z)
        self.ekf.update_pose(self.pose)

    def on_imu(self, msg) -> None:
        self.ekf.update_imu_yaw(_yaw_from_quat(msg.orientation))

    def on_scan(self, msg) -> None:
        ranges = [r for r in msg.ranges if math.isfinite(r)]
        self.min_lidar = min(ranges) if ranges else float(msg.range_max)

    def on_path(self, msg) -> None:
        self.path = [(float(p.pose.position.x), float(p.pose.position.y)) for p in msg.poses] or self.path
        self.have_path = bool(msg.poses)

    def tick(self) -> None:
        pose = self.pose
        obstacle_distance = self.min_lidar if math.isfinite(self.min_lidar) else None
        r = self.mpc.plan(
            pose, self.path, obstacle_distance=obstacle_distance, terrain=TerrainEstimate(),
            goal_active=self.have_path, extra_safe=True, max_speed=self.mpc.cfg.v_max,
        )
        twist = Twist()
        twist.linear.x = float(r.linear_x); twist.angular.z = float(r.angular_z)
        self.cmd_pub.publish(twist)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AdaptiveMPCNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
