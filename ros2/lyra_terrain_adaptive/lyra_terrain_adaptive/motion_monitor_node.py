"""Motion disturbance from ROS 2 sensors (commanded vs measured).

Subscribes the real topics:
  /cmd_vel_nav_raw (Twist)   commanded v, omega from Nav2
  /odom            (Odometry) measured velocity (may be wheel-derived)
  /imu/data_raw    (Imu)      independent gyro yaw rate (rad/s)
  /wheel_rpm       (Float32MultiArray) 4 measured wheel rad/s (optional)

Publishes /terrain/motion_disturbance (Float32, normalized 0..1) and debug
residuals. Wheel odometry is NOT independent ground truth for slip; `source`
records what was actually used. Stop uses gate, not SpeedLimit.
"""

from __future__ import annotations

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Bool, Float32, Float32MultiArray
except Exception:  # pragma: no cover
    rclpy = None  # type: ignore
    Node = object  # type: ignore

from adaptive_robot.deploy.terrain_governor import compute_motion_residual, finite


class MotionMonitorNode(Node):  # type: ignore[misc]
    def __init__(self) -> None:
        if rclpy is None:  # pragma: no cover
            raise RuntimeError("rclpy not available; run inside ROS 2 Jazzy")
        super().__init__("terrain_motion_monitor")
        self.declare_parameter("cmd_topic", "/cmd_vel_nav_raw")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("imu_topic", "/imu/data_raw")
        self.declare_parameter("wheel_rpm_topic", "/wheel_rpm")
        self.declare_parameter("full_scale_v", 0.15)     # m/s residual -> disturbance 1
        self.declare_parameter("full_scale_w", 0.35)     # rad/s residual -> disturbance 1
        self.declare_parameter("nav_timeout_s", 1.0)
        self.track_width = 0.377
        self.wheel_radius = 0.065

        self.cmd_v = 0.0; self.cmd_w = 0.0
        self.odom_v: float | None = None
        self.imu_w: float | None = None
        self.wheel_rpm: list[float] | None = None
        self.last_cmd_ns = -10**18

        self.create_subscription(Twist, str(self.get_parameter("cmd_topic").value), self.on_cmd, 10)
        self.create_subscription(Odometry, str(self.get_parameter("odom_topic").value), self.on_odom, 10)
        self.create_subscription(Imu, str(self.get_parameter("imu_topic").value), self.on_imu, 10)
        self.create_subscription(Float32MultiArray, str(self.get_parameter("wheel_rpm_topic").value), self.on_wheel, 10)
        self.dist_pub = self.create_publisher(Float32, "/terrain/motion_disturbance", 5)
        self.rv_pub = self.create_publisher(Float32, "/terrain/speed_residual", 5)
        self.rw_pub = self.create_publisher(Float32, "/terrain/omega_residual", 5)
        self.fresh_pub = self.create_publisher(Bool, "/terrain/motion_fresh", 5)
        self.create_timer(0.05, self.tick)
        self.get_logger().warning(
            "motion_monitor: odom may be wheel-derived; IMU gyro used for omega; "
            "disturbance != proven slip; not real-robot validated"
        )

    def on_cmd(self, msg) -> None:
        self.cmd_v = float(msg.linear.x); self.cmd_w = float(msg.angular.z)
        self.last_cmd_ns = self.get_clock().now().nanoseconds

    def on_odom(self, msg) -> None:
        self.odom_v = float(msg.twist.twist.linear.x)

    def on_imu(self, msg) -> None:
        self.imu_w = float(msg.angular_velocity.z)

    def on_wheel(self, msg) -> None:
        if len(msg.data) >= 4 and all(finite(x) for x in msg.data[:4]):
            self.wheel_rpm = [float(x) for x in msg.data[:4]]

    def tick(self) -> None:
        now = self.get_clock().now().nanoseconds
        fresh = (now - self.last_cmd_ns) / 1e9 < float(self.get_parameter("nav_timeout_s").value)
        rv_raw = None if self.odom_v is None else self.odom_v - self.cmd_v
        rw_raw = None if self.imu_w is None else self.imu_w - self.cmd_w
        res = compute_motion_residual(
            commanded_v=self.cmd_v, commanded_w=self.cmd_w,
            measured_v=self.odom_v if rv_raw is not None else None,
            measured_w=self.imu_w if rw_raw is not None else None,
            source="odom_linear+imu_gyro (odom may be wheel-derived)",
        )
        scale_v = max(1e-6, float(self.get_parameter("full_scale_v").value))
        scale_w = max(1e-6, float(self.get_parameter("full_scale_w").value))
        parts = []
        if res.speed_residual is not None:
            parts.append(abs(res.speed_residual) / scale_v)
        if res.omega_residual is not None:
            parts.append(abs(res.omega_residual) / scale_w)
        disturbance = min(1.0, max(parts)) if parts and fresh else 0.0

        self.dist_pub.publish(Float32(data=float(disturbance)))
        self.rv_pub.publish(Float32(data=float(rv_raw) if rv_raw is not None else 0.0))
        self.rw_pub.publish(Float32(data=float(rw_raw) if rw_raw is not None else 0.0))
        self.fresh_pub.publish(Bool(data=bool(fresh and res.valid)))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MotionMonitorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
