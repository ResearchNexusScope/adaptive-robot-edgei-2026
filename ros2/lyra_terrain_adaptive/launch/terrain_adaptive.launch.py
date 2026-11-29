"""Launch terrain perception + motion monitor + speed/direction governor."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="lyra_terrain_adaptive", executable="terrain_perception_node",
             name="terrain_perception", output="screen"),
        Node(package="lyra_terrain_adaptive", executable="motion_monitor_node",
             name="terrain_motion_monitor", output="screen"),
        Node(package="lyra_terrain_adaptive", executable="terrain_adaptive_governor_node",
             name="terrain_adaptive_governor", output="screen"),
    ])
