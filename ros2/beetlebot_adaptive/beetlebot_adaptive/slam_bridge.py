"""ROS 2 node: publish SLAM map quality and localization error telemetry.

Works with ``slam_toolbox`` occupancy grids and ``/amcl_pose`` or the SLAM
pose topic.  It does not replace SLAM; it reports the figures the paper uses
(mapping accuracy proxy and localization drift).
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from std_msgs.msg import Float32


class SLAMBridge(Node):
    def __init__(self) -> None:
        super().__init__("slam_bridge")
        self.map: Optional[OccupancyGrid] = None
        self.errors: Deque[float] = deque(maxlen=500)
        self.odom_xy = np.zeros(2)
        self.map_xy: Optional[np.ndarray] = None
        self.create_subscription(OccupancyGrid, "/map", self.on_map, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self.on_amcl, 10)
        self.accuracy_pub = self.create_publisher(Float32, "/slam/map_confidence", 10)
        self.error_pub = self.create_publisher(Float32, "/slam/localization_error", 10)
        self.timer = self.create_timer(1.0, self.tick)

    def on_map(self, msg: OccupancyGrid) -> None:
        self.map = msg

    def on_odom(self, msg: Odometry) -> None:
        self.odom_xy = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        self._record_error()

    def on_amcl(self, msg: PoseWithCovarianceStamped) -> None:
        self.map_xy = np.array([
            msg.pose.pose.pose.position.x,
            msg.pose.pose.pose.position.y,
        ])
        self._record_error()

    def _record_error(self) -> None:
        if self.map_xy is not None and self.odom_xy.any():
            self.errors.append(float(np.linalg.norm(self.map_xy - self.odom_xy)))

    def tick(self) -> None:
        confidence = 0.0
        if self.map is not None and self.map.data:
            cells = np.asarray(self.map.data, dtype=float)
            confidence = float(np.mean(cells >= 0) / 100.0)
        self.accuracy_pub.publish(Float32(data=confidence))
        self.error_pub.publish(Float32(data=float(np.mean(self.errors)) if self.errors else 0.0))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SLAMBridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
