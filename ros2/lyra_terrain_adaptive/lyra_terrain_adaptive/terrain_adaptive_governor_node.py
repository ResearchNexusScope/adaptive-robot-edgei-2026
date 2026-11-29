"""Terrain-aware LINEAR + ANGULAR governor -> /cmd_vel_nav (gate input).

Preserves the manufacturer pipeline:
  Nav2 cmd_vel -> `/cmd_vel_nav_raw` -> THIS NODE -> `/cmd_vel_nav` ->
  `lyra_cmd_vel_gate` -> `/cmd_vel` -> `lyra_bridge` -> STM32 -> 4 wheels.

Joystick override, arm/disarm, `cmd_vel_timeout`, `CMD_EMERGENCY_STOP` remain.
Also publishes `nav2_msgs/SpeedLimit` `/speed_limit` for linear speed ONLY —
verify `speed_limit_topic` on robot (not set in shipped VEEROBOT config).
`SpeedLimit.speed_limit=0.0` means NO restriction, never used as stop.
Direction is enforced by capping `Twist.angular.z` in `/cmd_vel_nav`.

Honest: synthetic/simulator guidance; no hardware test; not Nav2 MPPI claim.
"""

from __future__ import annotations

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from nav2_msgs.msg import SpeedLimit
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Bool, Float32, Float32MultiArray, String
except Exception:  # pragma: no cover
    rclpy = None  # type: ignore
    Node = object  # type: ignore

from adaptive_robot.deploy.terrain_governor import (
    GovernorConfig, HysteresisLimiter, MotionResidual, TerrainPerception,
    combine_limits, limit_twist, speed_limit_for_nav2,
)


class TerrainAdaptiveGovernorNode(Node):  # type: ignore[misc]
    def __init__(self) -> None:
        if rclpy is None:  # pragma: no cover
            raise RuntimeError("rclpy not available; run inside ROS 2 Jazzy")
        super().__init__("terrain_adaptive_governor")
        labels = str(self.get_parameter("labels").value) if self.has_parameter("labels") else "tiles,grass,gravel,rough"
        self.labels = [x.strip() for x in labels.split(",") if x.strip()]
        self.declare_parameter("labels", labels)
        self.declare_parameter("nav_raw_topic", "/cmd_vel_nav_raw")
        self.declare_parameter("cmd_out_topic", "/cmd_vel_nav")
        self.declare_parameter("speed_limit_topic", "/speed_limit")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("safety_distance", 0.35)
        self.declare_parameter("nav_timeout_s", 0.5)
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("extra_safe", True)

        cfg = GovernorConfig()
        cfg.safety_distance = float(self.get_parameter("safety_distance").value)  # type: ignore[attr-defined]
        self.cfg = cfg
        self.limiter = HysteresisLimiter(cfg)
        self.probs = [0.0] * len(self.labels)
        self.perception_stale = True
        self.disturbance = 0.0
        self.motion_fresh = False
        self.obstacle_clear = True
        self.min_lidar = float("inf")
        self.cmd_v = 0.0; self.cmd_w = 0.0
        self.prev_v = 0.0; self.prev_w = 0.0
        self.last_nav_ns = -10**18

        self.create_subscription(Twist, str(self.get_parameter("nav_raw_topic").value), self.on_nav, 10)
        self.create_subscription(Float32MultiArray, "/terrain/probabilities", self.on_probs, 5)
        self.create_subscription(Bool, "/terrain/perception_stale", self.on_stale, 5)
        self.create_subscription(Float32, "/terrain/motion_disturbance", self.on_dist, 5)
        self.create_subscription(Bool, "/terrain/motion_fresh", self.on_fresh, 5)
        self.create_subscription(LaserScan, str(self.get_parameter("scan_topic").value), self.on_scan, 5)
        self.cmd_pub = self.create_publisher(Twist, str(self.get_parameter("cmd_out_topic").value), 10)
        self.speed_pub = self.create_publisher(SpeedLimit, str(self.get_parameter("speed_limit_topic").value), 5)
        self.debug_pub = self.create_publisher(String, "/terrain/decision", 5)
        rate = max(1.0, float(self.get_parameter("rate_hz").value))
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().warning(
            "terrain governor: Nav2 SpeedLimit is LINEAR only; angular capped on /cmd_vel_nav; "
            "no /speed_limit config shipped by VEEROBOT; NOT hardware tested; SpeedLimit 0.0 != stop"
        )

    def on_nav(self, msg) -> None:
        self.cmd_v = float(msg.linear.x); self.cmd_w = float(msg.angular.z)
        self.last_nav_ns = self.get_clock().now().nanoseconds

    def on_probs(self, msg) -> None:
        self.probs = [float(x) for x in msg.data[:len(self.labels)]]
        while len(self.probs) < len(self.labels):
            self.probs.append(0.0)

    def on_stale(self, msg) -> None:
        self.perception_stale = bool(msg.data)

    def on_dist(self, msg) -> None:
        self.disturbance = float(msg.data)

    def on_fresh(self, msg) -> None:
        self.motion_fresh = bool(msg.data)

    def on_scan(self, msg) -> None:
        ranges = [r for r in msg.ranges if r == r and abs(r) != float("inf")]
        self.min_lidar = min(ranges) if ranges else float(msg.range_max)
        self.obstacle_clear = self.min_lidar >= self.cfg.safety_distance  # type: ignore[attr-defined]

    def tick(self) -> None:
        now = self.get_clock().now().nanoseconds
        nav_fresh = (now - self.last_nav_ns) / 1e9 < float(self.get_parameter("nav_timeout_s").value)
        perception = TerrainPerception.from_array(self.labels, self.probs,
                                                  stale=self.perception_stale, config=self.cfg)
        use_dist = self.disturbance if self.motion_fresh else 0.0
        motion = MotionResidual(
            speed_residual=use_dist * self.cfg.disturbance_full_scale,  # type: ignore[attr-defined]
            valid=self.motion_fresh, source="motion_monitor(normalized)",
        )
        extra_safe = bool(self.get_parameter("extra_safe").value)
        limits = combine_limits(perception, motion, self.cfg,
                                obstacle_clear=self.obstacle_clear and nav_fresh,
                                extra_safe=extra_safe)
        v_cap, w_cap = self.limiter.update(limits, dt=1.0 / max(1.0, float(self.get_parameter("rate_hz").value)))
        cmd = limit_twist(
            self.cmd_v if nav_fresh else 0.0, self.cmd_w if nav_fresh else 0.0,
            v_cap=v_cap, w_cap=w_cap, prev_v=self.prev_v, prev_w=self.prev_w,
            dt=1.0 / max(1.0, float(self.get_parameter("rate_hz").value)),
            safe_stop=limits.safe_stop or not nav_fresh, reason=limits.reason, config=self.cfg,
        )
        self.prev_v, self.prev_w = cmd.linear_x, cmd.angular_z
        twist = Twist(); twist.linear.x = cmd.linear_x; twist.angular.z = cmd.angular_z
        self.cmd_pub.publish(twist)

        limit_msg = SpeedLimit()
        limit_msg.header.stamp = self.get_clock().now().to_msg()
        limit_msg.percentage = False
        limit_msg.speed_limit = speed_limit_for_nav2(cmd.speed_ceiling, self.cfg)
        self.speed_pub.publish(limit_msg)
        self.debug_pub.publish(String(data=(
            f"label={perception.label} conf={perception.confidence:.2f} "
            f"dist={limits.disturbance:.2f} v={cmd.linear_x:.3f}/{v_cap:.3f} "
            f"w={cmd.angular_z:.3f}/{w_cap:.3f} stop={cmd.safe_stop}"
        )))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TerrainAdaptiveGovernorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
