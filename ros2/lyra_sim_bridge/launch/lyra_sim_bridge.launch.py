"""Launch the synthetic skid-steer simulator node (no Gazebo, no hardware).

Composition note: the node constructor has no rclpy.init/shutdown side
effects, but this package has NO pluginlib component export/registration.
Composition loading is NOT demonstrated; this launch file runs the node as a
standalone executable only.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    package_share = get_package_share_directory("lyra_sim_bridge")
    default_config = os.path.join(package_share, "config", "lyra_sim_bridge.yaml")

    config_arg = DeclareLaunchArgument(
        "config_path",
        default_value=default_config,
        description="Path to the simulator YAML parameters file",
    )
    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="Use simulated clock (independent of this synthetic plant)",
    )

    sim_node = Node(
        package="lyra_sim_bridge",
        executable="lyra_sim_bridge_node",
        name="lyra_sim_bridge",
        output="screen",
        parameters=[
            LaunchConfiguration("config_path"),
            {
                "use_sim_time": ParameterValue(
                    LaunchConfiguration("use_sim_time"), value_type=bool
                )
            },
        ],
    )

    return LaunchDescription([config_arg, use_sim_time_arg, sim_node])
