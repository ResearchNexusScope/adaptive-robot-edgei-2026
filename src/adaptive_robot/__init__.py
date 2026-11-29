"""Adaptive Robot: LTCNN control and Beetlebot simulation for EDGEI 2026."""

from .config import (
    COMMANDS,
    FEATURE_NAMES,
    DataConfig,
    ModelConfig,
    PaperTargets,
    SHMSConfig,
    SimConfig,
    TrainConfig,
)
from .core.metrics import classification_report
from .core.model import NumpyLTCNet
from .data import Dataset, SplitDataset, generate_closed_loop_dataset, generate_dataset, stratified_split
from .deploy.command_mapper import CommandMapper
from .optim.shms import SHMSOptimizer
from .sim.runner import SimulationReport, SimulationRunner

__version__ = "1.0.0"
__all__ = [
    "COMMANDS", "FEATURE_NAMES",
    "DataConfig", "ModelConfig", "PaperTargets", "SHMSConfig", "SimConfig", "TrainConfig",
    "Dataset", "SplitDataset", "generate_dataset", "generate_closed_loop_dataset", "stratified_split",
    "NumpyLTCNet", "classification_report", "CommandMapper", "SHMSOptimizer",
    "SimulationRunner", "SimulationReport",
]
