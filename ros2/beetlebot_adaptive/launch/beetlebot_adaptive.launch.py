from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    share = get_package_share_directory("beetlebot_adaptive")
    params = Path(share) / "config" / "params.yaml"

    model_arg = DeclareLaunchArgument(
        "model_path",
        default_value=str(Path.home() / "adaptive_robot" / "runs" / "train" / "model.npz"),
        description="Trained LTCNN model produced by `python -m adaptive_robot train --search`",
    )

    controller = Node(
        package="beetlebot_adaptive",
        executable="adaptive_controller",
        name="adaptive_controller",
        parameters=[str(params), {"model_path": LaunchConfiguration("model_path")}],
        output="screen",
    )
    slam_bridge = Node(
        package="beetlebot_adaptive",
        executable="slam_bridge",
        name="slam_bridge",
        output="screen",
    )
    return LaunchDescription([model_arg, controller, slam_bridge])
