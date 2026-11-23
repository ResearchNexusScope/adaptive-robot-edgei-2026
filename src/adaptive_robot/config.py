"""Central configuration for the Adaptive Robot codebase.

All tunable values live here so the training pipeline, simulator and ROS 2
runtime can share one source of truth.  Defaults follow the EDGEI 2026 paper
and the original ``legacy/train.py`` script.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple


FEATURE_NAMES: Tuple[str, ...] = (
    "path_error",       # cross-track error from the planned path (m, signed)
    "heading_error",    # heading error to the path tangent (rad, signed)
    "roughness",        # terrain roughness estimate (0..1)
    "slip",             # wheel slip estimate (0..1)
    "lidar_min",        # closest LiDAR return (m)
    "ultrasonic",       # rear/ground clearance (m)
    "imu_tilt",         # body tilt from IMU (rad)
    "rpm_delta",        # left-right wheel RPM difference (normalized)
)

COMMANDS: Tuple[str, ...] = ("left", "forward", "right")


@dataclass(frozen=True)
class ModelConfig:
    """Architecture of the LTC-inspired control network (paper eq. 15)."""

    ltc_units: int = 32
    dense1: int = 16
    dense2: int = 8
    seq_len: int = 8
    n_features: int = len(FEATURE_NAMES)
    lr: float = 3e-3

    def as_search_space(self) -> Dict[str, Sequence[Any]]:
        return {
            "ltc_units": (16, 32, 64),
            "dense1": (8, 16, 32),
            "dense2": (4, 8, 16),
            "lr": (1e-4, 5e-3),
        }

    @classmethod
    def from_params(cls, params: Dict[str, Any], **overrides: Any) -> "ModelConfig":
        allowed = {f for f in cls.__dataclass_fields__}
        values = {k: v for k, v in params.items() if k in allowed}
        values.update(overrides)
        return cls(**values)


@dataclass(frozen=True)
class TrainConfig:
    """Offline training settings (paper SHMS + final training)."""

    epochs: int = 70
    batch_size: int = 32
    validation_split: float = 0.2
    search_epochs: int = 12
    early_stopping_patience: int = 10
    seed: int = 42
    output_dir: Path = Path("runs/train")


@dataclass(frozen=True)
class SHMSConfig:
    """Snail-inspired Heuristic Meta Search settings from legacy/train.py."""

    num_snails: int = 5
    iterations: int = 5
    seed: int = 42
    relocation_probability: float = 0.30  # legacy: `if random.random() > 0.7`
    perturbation_scale: float = 1e-3


@dataclass(frozen=True)
class DataConfig:
    """Deterministic synthetic replacement for the missing X_norm/y_norm arrays."""

    samples_per_class: Tuple[int, int] = (415, 370)  # 785 total -> 157 test
    seq_len: int = 8
    seed: int = 42
    noise: float = 0.15
    positive_mean: float = 1.00
    negative_mean: float = -1.00
    latent_std: float = 0.40
    test_size: int = 157


@dataclass(frozen=True)
class SimConfig:
    """Simulated Beetlebot, sensors and SLAM parameters."""

    seed: int = 42
    scenarios: int = 6
    grid_size: float = 24.0          # metres per side
    resolution: float = 0.10         # metres per occupancy cell
    dt: float = 0.10                 # control period (s)
    max_steps: int = 1000
    max_speed: float = 0.55          # m/s ground mode
    wheel_base: float = 0.32         # m
    wheel_radius: float = 0.07       # m
    lidar_rays: int = 18
    lidar_range: float = 4.0
    lidar_step: float = 0.20         # m per raycast sample
    lidar_noise: float = 0.05        # m (std)
    slam_update_every: int = 2       # SLAM at 5 Hz, control at 10 Hz
    odom_noise: float = 0.035        # m per step (std)
    imu_noise: float = 0.01          # rad (std)
    localization_noise: float = 0.04 # m (std) for SLAM pose estimate
    map_log_odds_free: float = -0.35
    map_log_odds_occ: float = 0.90
    narrow_gap: float = 0.60         # m, paper's tightest passage
    alpha: float = 0.40              # paper eq. 18: y < alpha -> left
    beta: float = 0.60               # paper eq. 18: y >= beta -> right
    balance_gain: Tuple[float, float, float, float] = (2.4, 0.9, 0.05, 0.35)
    rpm_gain: float = 140.0          # RPM per unit model output deviation
    safety_distance: float = 0.50    # m; slow down and steer away below this
    lookahead: int = 4               # path waypoints for heading target

    # --- Terrain-adaptive benchmark (swarm Phase 1+) -----------------------
    # Defaults preserve the legacy two-dimensional paper_scenario behaviour.
    terrain_family: str = "flat"     # flat|hills|rubble|soil|steps|mixed|gate
    terrain_amplitude: float = 0.35  # m; height modulation scale for rough families
    terrain_seed: int = 7            # seed offset for procedural terrain generation
    terrain_patch_size: float = 0.6  # m; scale of roughness/soil patches
    unknown_terrain: bool = False    # True hides terrain parameters from the planner
    robot_mass: float = 12.0         # kg, Beetlebot-class four-wheel rover
    gravity: float = 9.81            # m/s^2
    rollover_tilt: float = 0.60      # rad (~34 deg); tip/rollover threshold
    slip_gain: float = 1.60          # traction loss per unit slope x (1 - friction)
    energy_scale: float = 1.00       # multiplier on the per-step energy model
    condition_window: int = 8        # rolling window for self-supervised terrain ID


@dataclass(frozen=True)
class PaperTargets:
    """Reported results used as simulation acceptance targets.

    Source: camera-ready PDF (classification) and manuscript v3 (navigation).
    These are *targets to emulate*, not measured data from this repository.
    """

    test_accuracy: float = 0.9427
    test_f1: float = 0.9403
    auroc: float = 0.975
    mapping_accuracy: float = 0.924
    localization_error_m: float = 0.15
    obstacle_avoidance: float = 0.96
    on_path_fraction: float = 0.92
    collision_reduction: float = 0.35
    path_efficiency_gain: float = 0.18
    narrow_gap_m: float = 0.60
    tolerance: float = 0.06          # absolute tolerance for "near paper" checks


DEFAULT_MODEL = ModelConfig()
DEFAULT_TRAIN = TrainConfig()
DEFAULT_SHMS = SHMSConfig()
DEFAULT_DATA = DataConfig()
DEFAULT_SIM = SimConfig()
DEFAULT_TARGETS = PaperTargets()


def to_dict(obj: Any) -> Dict[str, Any]:
    """Recursively convert dataclasses/paths to JSON-friendly values."""

    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    return obj


def with_overrides(obj: Any, **overrides: Any) -> Any:
    """Return a copy of a frozen config with selected fields replaced."""

    valid = {k: v for k, v in overrides.items() if hasattr(obj, k) and v is not None}
    return replace(obj, **valid)
