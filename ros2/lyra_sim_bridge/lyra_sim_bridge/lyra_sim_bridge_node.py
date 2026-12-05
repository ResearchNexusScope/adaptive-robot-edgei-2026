"""Synthetic ROS 2 Jazzy skid-steer simulator bridge (D-SIM-004).

This node is a *simulator*, not a robot driver. It subscribes to the same
command topic Lyra's governor publishes to (``/cmd_vel_nav``), integrates a
trivial four-wheel skid-steer plant inside a rectangular arena, and publishes
synthetic telemetry on the real Lyra topic names:
``/odom``, ``/imu/data_raw``, ``/wheel_rpm``, ``/scan``, ``/battery_voltage``
and ``/lyra/armed``.

Hard scope limits (honest, not marketing):
  * No Gazebo, no physics engine, no real robot, no hardware actuation.
  * Never publishes ``/cmd_vel``; never arms or disarms real hardware.
  * ``/lyra/armed`` is a synthetic telemetry bit only (not a hardware command).
  * ``/scan`` and ``/odom`` are simulated substitutes. Lyra's live ``/scan``
    is unverified; no LiDAR motion test is claimed here.
  * Geometry constants (track 0.377 m, wheel radius 0.065 m, max wheel speed
    15.7 rad/s) are borrowed from docs/VEEROBOT_SIM_FACTS.md; the wheel order
    ``[FL, RL, FR, RR]`` is the stated protocol.py docstring order, whose
    physical assignment is not documented in the source.
  * Composition loading is NOT demonstrated. The constructor has no
    rclpy.init/shutdown side effects, but this package has NO pluginlib
    component export or registration; main() and the launch file run the node
    as a standalone executable only.
  * Slip bookkeeping: ``/wheel_rpm`` carries PRE-traction wheel speeds
    (post-clamp, rad/s converted to rpm), while the ``/odom`` twist is the
    POST-traction body velocity (vx, wz after the terrain multiplier). They
    are intentionally different quantities.

The rclpy/message imports are wrapped in try/except so this file remains
py_compile-able in the core test environment without ROS installed.
"""

from __future__ import annotations

import math

try:  # pragma: no cover - exercised only inside ROS 2 Jazzy
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, LaserScan
    from std_msgs.msg import Bool, Float32, Float32MultiArray
except Exception:  # pragma: no cover
    rclpy = None  # type: ignore[assignment]
    Node = object  # type: ignore[assignment,misc]
    Twist = None  # type: ignore[assignment]
    Odometry = None  # type: ignore[assignment]
    Imu = None  # type: ignore[assignment]
    LaserScan = None  # type: ignore[assignment]
    Bool = None  # type: ignore[assignment]
    Float32 = None  # type: ignore[assignment]
    Float32MultiArray = None  # type: ignore[assignment]


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` into ``[lo, hi]``."""
    return max(lo, min(hi, value))


def yaw_to_quaternion(yaw: float) -> tuple:
    """Return (x, y, z, w) for a rotation about the Z axis only."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def wrap_angle(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi]``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def skid_steer_wheel_rad_s(
    vx: float,
    wz: float,
    track_width: float,
    wheel_radius: float,
    max_wheel_speed: float,
) -> tuple:
    """Map (vx, wz) to four clamped wheel speeds in ``[FL, RL, FR, RR]``.

    Left wheels share one speed, right wheels share another; skid-steer slip is
    deliberately *not* modelled by an inverse kinematics solve here.
    """
    radius = max(abs(wheel_radius), 1e-9)
    v_left = vx - 0.5 * wz * track_width
    v_right = vx + 0.5 * wz * track_width
    omega_left = clamp(v_left / radius, -max_wheel_speed, max_wheel_speed)
    omega_right = clamp(v_right / radius, -max_wheel_speed, max_wheel_speed)
    return (omega_left, omega_left, omega_right, omega_right)


def wheel_speeds_to_body(
    wheels: tuple,
    track_width: float,
    wheel_radius: float,
) -> tuple:
    """Reconstruct the *post-clamp* body (vx, wz) from the four wheel speeds."""
    v_left = wheels[0] * wheel_radius
    v_right = wheels[2] * wheel_radius
    vx = 0.5 * (v_left + v_right)
    wz = (v_right - v_left) / max(abs(track_width), 1e-9)
    return vx, wz


def ray_wall(
    ox: float, oy: float, dx: float, dy: float,
    xmin: float, xmax: float, ymin: float, ymax: float,
) -> float:
    """Distance from (ox, oy) along unit ray (dx, dy) to the arena wall."""
    best = float("inf")
    if dx > 1e-9:
        t = (xmax - ox) / dx
        if t >= 0.0:
            best = min(best, t)
    elif dx < -1e-9:
        t = (xmin - ox) / dx
        if t >= 0.0:
            best = min(best, t)
    if dy > 1e-9:
        t = (ymax - oy) / dy
        if t >= 0.0:
            best = min(best, t)
    elif dy < -1e-9:
        t = (ymin - oy) / dy
        if t >= 0.0:
            best = min(best, t)
    return best


def ray_circle(
    ox: float, oy: float, dx: float, dy: float,
    cx: float, cy: float, radius: float,
) -> float:
    """Distance from (ox, oy) along unit ray to a circular obstacle (or inf)."""
    fx = ox - cx
    fy = oy - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4.0 * c  # ray direction is a unit vector, so a == 1
    if disc < 0.0:
        return float("inf")
    root = math.sqrt(disc)
    t_near = 0.5 * (-b - root)
    t_far = 0.5 * (-b + root)
    if t_near >= 0.0:
        return t_near
    if t_far >= 0.0:
        return t_far
    return float("inf")


def scan_ranges(
    x: float,
    y: float,
    yaw: float,
    arena: tuple,
    obstacles: tuple,
    angle_min: float,
    angle_increment: float,
    count: int,
    range_min: float,
    range_max: float,
) -> list:
    """Build synthetic LaserScan ranges from arena walls and circle obstacles."""
    xmin, xmax, ymin, ymax = arena
    out: list = []
    for index in range(count):
        heading = yaw + angle_min + index * angle_increment
        dx = math.cos(heading)
        dy = math.sin(heading)
        best = ray_wall(x, y, dx, dy, xmin, xmax, ymin, ymax)
        for (cx, cy, radius) in obstacles:
            best = min(best, ray_circle(x, y, dx, dy, cx, cy, radius))
        if not math.isfinite(best):
            best = range_max
        out.append(clamp(best, range_min, range_max))
    return out


class LyraSimBridgeNode(Node):  # type: ignore[misc]
    """20 Hz synthetic skid-steer plant with Lyra-shaped telemetry topics."""

    def __init__(self) -> None:
        if rclpy is None:  # pragma: no cover
            raise RuntimeError("rclpy not available; run inside ROS 2 Jazzy")
        super().__init__("lyra_sim_bridge")

        # Command / telemetry topic names (mirrors the real Lyra ledger).
        self.declare_parameter("cmd_vel_topic", "/cmd_vel_nav")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("imu_topic", "/imu/data_raw")
        self.declare_parameter("wheel_rpm_topic", "/wheel_rpm")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("battery_topic", "/battery_voltage")
        self.declare_parameter("armed_topic", "/lyra/armed")

        # Plant / rate / safety.
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("cmd_vel_timeout_s", 0.5)
        self.declare_parameter("track_width", 0.377)
        self.declare_parameter("wheel_radius", 0.065)
        self.declare_parameter("max_wheel_speed", 15.7)

        # Terrain: slip/roughness reduce the effective plant velocity.
        self.declare_parameter("terrain_traction", 1.0)
        self.declare_parameter("terrain_roughness", 0.0)
        self.declare_parameter("wheel_slip", 0.0)
        self.declare_parameter("min_traction", 0.1)

        # Synthetic arena / obstacles / laser geometry.
        self.declare_parameter("arena_x_min", -5.0)
        self.declare_parameter("arena_x_max", 5.0)
        self.declare_parameter("arena_y_min", -5.0)
        self.declare_parameter("arena_y_max", 5.0)
        # Flat triple list [x, y, radius, ...] (rclpy handles scalar arrays).
        self.declare_parameter("obstacles", [2.0, 0.0, 0.4, -1.5, 2.0, 0.5, 0.5, -2.5, 0.3])
        self.declare_parameter("scan_angle_min", -math.pi)
        self.declare_parameter("scan_angle_max", math.pi)
        self.declare_parameter("scan_angle_increment", math.pi / 180.0)
        self.declare_parameter("scan_range_min", 0.05)
        self.declare_parameter("scan_range_max", 10.0)

        # Frames and synthetic telemetry values.
        self.declare_parameter("odom_frame_id", "odom")
        self.declare_parameter("base_frame_id", "base_footprint")
        self.declare_parameter("imu_frame_id", "imu_link")
        self.declare_parameter("laser_frame_id", "laser")
        self.declare_parameter("battery_voltage", 12.0)
        self.declare_parameter("sim_armed", True)

        def param(name: str):
            return self.get_parameter(name).value

        self.rate_hz = max(1.0, float(param("rate_hz")))
        self.timeout_s = max(0.0, float(param("cmd_vel_timeout_s")))
        self.track = float(param("track_width"))
        self.radius = float(param("wheel_radius"))
        self.max_wheel_speed = float(param("max_wheel_speed"))
        self.terrain_traction = float(param("terrain_traction"))
        self.roughness = clamp(float(param("terrain_roughness")), 0.0, 1.0)
        self.slip = clamp(float(param("wheel_slip")), 0.0, 1.0)
        self.min_traction = clamp(float(param("min_traction")), 0.0, 1.0)
        self.arena = (
            float(param("arena_x_min")), float(param("arena_x_max")),
            float(param("arena_y_min")), float(param("arena_y_max")),
        )
        flat = [float(v) for v in param("obstacles")]
        self.obstacles = tuple(
            (flat[i], flat[i + 1], flat[i + 2])
            for i in range(0, len(flat) - 2, 3)
        )
        self.angle_min = float(param("scan_angle_min"))
        self.angle_max = float(param("scan_angle_max"))
        self.angle_increment = float(param("scan_angle_increment"))
        self.range_min = float(param("scan_range_min"))
        self.range_max = float(param("scan_range_max"))
        if self.angle_increment <= 0.0:
            self.angle_increment = math.pi / 180.0
        self.scan_count = max(
            1, int((self.angle_max - self.angle_min) / self.angle_increment) + 1
        )
        self.battery_v = float(param("battery_voltage"))
        self.sim_armed = bool(param("sim_armed"))

        # Plant state (simulation only).
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.prev_vx = 0.0
        self.prev_wz = 0.0
        self.cmd_vx = 0.0
        self.cmd_wz = 0.0
        self.last_cmd_ns = -10 ** 18
        self.last_tick_ns = None

        self.create_subscription(
            Twist, str(param("cmd_vel_topic")), self.on_cmd_vel, 10
        )
        self.odom_pub = self.create_publisher(Odometry, str(param("odom_topic")), 10)
        self.imu_pub = self.create_publisher(Imu, str(param("imu_topic")), 10)
        self.rpm_pub = self.create_publisher(
            Float32MultiArray, str(param("wheel_rpm_topic")), 10
        )
        self.scan_pub = self.create_publisher(LaserScan, str(param("scan_topic")), 10)
        self.battery_pub = self.create_publisher(
            Float32, str(param("battery_topic")), 5
        )
        self.armed_pub = self.create_publisher(
            Bool, str(param("armed_topic")), 5
        )
        self.create_timer(1.0 / self.rate_hz, self.tick)
        self.get_logger().warning(
            "lyra_sim_bridge: SYNTHETIC simulator (no Gazebo, no real robot, no "
            "hardware actuation). Never publishes /cmd_vel; /lyra/armed is a "
            "simulated telemetry bit. /scan and /odom are simulated substitutes; "
            "Lyra live /scan is unverified and no LiDAR motion test is claimed."
        )

    def on_cmd_vel(self, msg) -> None:
        """Record the latest /cmd_vel_nav command; never republish /cmd_vel."""
        self.cmd_vx = float(msg.linear.x)
        self.cmd_wz = float(msg.angular.z)
        self.last_cmd_ns = self.get_clock().now().nanoseconds

    def tick(self) -> None:
        """Integrate one plant step and publish all synthetic telemetry."""
        now = self.get_clock().now().nanoseconds
        if self.last_tick_ns is None:
            dt = 1.0 / self.rate_hz
        else:
            dt = clamp((now - self.last_tick_ns) / 1e9, 1e-4, 0.1)
        self.last_tick_ns = now

        fresh = (now - self.last_cmd_ns) / 1e9 <= self.timeout_s
        vx_cmd = self.cmd_vx if fresh else 0.0
        wz_cmd = self.cmd_wz if fresh else 0.0

        wheels = skid_steer_wheel_rad_s(
            vx_cmd, wz_cmd, self.track, self.radius, self.max_wheel_speed
        )
        vx, wz = wheel_speeds_to_body(wheels, self.track, self.radius)

        # Rough terrain / slip reduce the effective plant velocity.
        traction = clamp(
            self.terrain_traction * (1.0 - self.slip * self.roughness),
            self.min_traction, 1.0,
        )
        vx *= traction
        wz *= traction

        self.x += vx * math.cos(self.yaw) * dt
        self.y += vx * math.sin(self.yaw) * dt
        self.yaw = wrap_angle(self.yaw + wz * dt)
        xmin, xmax, ymin, ymax = self.arena
        self.x = clamp(self.x, xmin, xmax)
        self.y = clamp(self.y, ymin, ymax)

        stamp = self.get_clock().now().to_msg()
        self._publish_odom(stamp, vx, wz)
        self._publish_imu(stamp, vx, wz, dt)
        self._publish_wheel_rpm(wheels)
        self._publish_scan(stamp)
        self.battery_pub.publish(Float32(data=self.battery_v))
        self.armed_pub.publish(Bool(data=self.sim_armed))

        self.prev_vx = vx
        self.prev_wz = wz

    def _publish_odom(self, stamp, vx: float, wz: float) -> None:
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = str(self.get_parameter("odom_frame_id").value)
        msg.child_frame_id = str(self.get_parameter("base_frame_id").value)
        msg.pose.pose.position.x = self.x
        msg.pose.pose.position.y = self.y
        qx, qy, qz, qw = yaw_to_quaternion(self.yaw)
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        msg.pose.covariance = [1e-3 * (1 if i % 7 == 0 else 0) for i in range(36)]
        msg.twist.twist.linear.x = vx
        msg.twist.twist.angular.z = wz
        msg.twist.covariance = [1e-3 * (1 if i % 7 == 0 else 0) for i in range(36)]
        self.odom_pub.publish(msg)

    def _publish_imu(self, stamp, vx: float, wz: float, dt: float) -> None:
        msg = Imu()
        msg.header.stamp = stamp
        msg.header.frame_id = str(self.get_parameter("imu_frame_id").value)
        qx, qy, qz, qw = yaw_to_quaternion(self.yaw)
        msg.orientation.x = qx
        msg.orientation.y = qy
        msg.orientation.z = qz
        msg.orientation.w = qw
        msg.orientation_covariance = [1e-2, 0.0, 0.0, 0.0, 1e-2, 0.0, 0.0, 0.0, 1e-2]
        msg.angular_velocity.z = wz
        msg.angular_velocity_covariance = [0.0] * 9
        msg.angular_velocity_covariance[8] = 1e-2
        msg.linear_acceleration.x = (vx - self.prev_vx) / max(dt, 1e-6)
        msg.linear_acceleration_covariance = [0.0] * 9
        msg.linear_acceleration_covariance[0] = 1e-2
        self.imu_pub.publish(msg)

    def _publish_wheel_rpm(self, wheels: tuple) -> None:
        # rad/s -> rpm; order stays [FL, RL, FR, RR].
        rpm = float(60.0 / (2.0 * math.pi))
        msg = Float32MultiArray()
        msg.data = [float(w) * rpm for w in wheels]
        self.rpm_pub.publish(msg)

    def _publish_scan(self, stamp) -> None:
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = str(self.get_parameter("laser_frame_id").value)
        msg.angle_min = self.angle_min
        msg.angle_max = self.angle_max
        msg.angle_increment = self.angle_increment
        msg.time_increment = 0.0
        msg.scan_time = 1.0 / self.rate_hz
        msg.range_min = self.range_min
        msg.range_max = self.range_max
        msg.ranges = scan_ranges(
            self.x, self.y, self.yaw, self.arena, self.obstacles,
            self.angle_min, self.angle_increment, self.scan_count,
            self.range_min, self.range_max,
        )
        self.scan_pub.publish(msg)


def main(args=None) -> None:  # pragma: no cover
    """Standalone entry point; composition loads the class directly instead."""
    if rclpy is None:
        raise RuntimeError("rclpy not available; run inside ROS 2 Jazzy")
    rclpy.init(args=args)
    node = LyraSimBridgeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
