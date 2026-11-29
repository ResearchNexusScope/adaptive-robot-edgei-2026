"""Deployment helpers for the onboard Raspberry Pi."""

from .command_mapper import CommandMapper
from .export import ExportResult, export_tflite
from .liquid_command_adapter import LiquidCommandAdapter, RobotCommand
from .hot_swap import (
    BackendContext,
    BackendRegistry,
    RobotBackend,
    default_registry,
)
from .adaptive_mpc import (
    AdaptiveMPCController,
    AdaptiveMPCBackend,
    MPCConfig,
    MPCResult,
    TerrainEstimate,
    TerrainEstimator,
    ScalarTerrainEstimator,
    ConstantTerrainEstimator,
    ExtendedKalmanFilter,
    SkidSteerKinematics,
)

__all__ = [
    "CommandMapper", "ExportResult", "export_tflite",
    "LiquidCommandAdapter", "RobotCommand",
    "BackendContext", "BackendRegistry", "RobotBackend", "default_registry",
    "AdaptiveMPCController", "AdaptiveMPCBackend", "MPCConfig", "MPCResult",
    "TerrainEstimate", "TerrainEstimator", "ScalarTerrainEstimator",
    "ConstantTerrainEstimator", "ExtendedKalmanFilter", "SkidSteerKinematics",
]
from .terrain_governor import (
    GovernorConfig,
    TerrainPerception,
    MotionResidual,
    CommandLimits,
    HysteresisLimiter,
    LimitedCommand,
    combine_limits,
    compute_motion_residual,
    limit_twist,
    speed_limit_for_nav2,
)
__all__ += [
    "GovernorConfig", "TerrainPerception", "MotionResidual", "CommandLimits",
    "HysteresisLimiter", "LimitedCommand", "combine_limits",
    "compute_motion_residual", "limit_twist", "speed_limit_for_nav2",
]
