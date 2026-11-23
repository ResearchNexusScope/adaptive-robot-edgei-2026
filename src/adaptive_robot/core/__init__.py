"""Core training primitives (NumPy, TensorFlow-free)."""

from .ltc import LTCLayer
from .model import EpochStats, NumpyLTCNet, TrainingHistory
from .metrics import classification_report, roc_auc_score

__all__ = [
    "LTCLayer", "NumpyLTCNet", "EpochStats", "TrainingHistory",
    "classification_report", "roc_auc_score",
]
