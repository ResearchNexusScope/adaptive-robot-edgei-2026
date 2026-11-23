"""Beetlebot simulation: world, sensors, SLAM, planning, control, metrics."""

from .controller import DriveController
from .metrics import NavigationResult, aggregate, compare_to_paper
from .planner import cross_track_error, plan_path
from .robot import Beetlebot
from .sensors import SensorSuite
from .slam import SLAMMapper
from .world import GridWorld, Pose, paper_scenario

__all__ = [
    "GridWorld", "Pose", "paper_scenario", "plan_path", "cross_track_error",
    "SensorSuite", "SLAMMapper", "DriveController", "Beetlebot",
    "NavigationResult", "aggregate", "compare_to_paper",
]
