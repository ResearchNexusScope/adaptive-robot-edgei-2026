"""Offline + navigation comparison harness for research sequence models (D-072/D-073).

This module implements the *measurement harness*, not a table of results. Every
number it emits is obtained by training a real model from
:mod:`adaptive_robot.models.research_models` on the generated windows, or by
driving the real :class:`~adaptive_robot.sim.gym.TerrainGym`.

Offline protocol
----------------
``run_offline(X, y, seeds, configs)`` makes the documented deterministic
hold-out split (``test_size=0.2``, ``random_state=42``), then trains every model
at every supplied capacity/learning-rate grid point for every seed with Adam on
mean-squared error.  Per-epoch train/test MSE and MAE, best/last hold-out
metrics, the epoch at which test MSE comes within a fixed factor of the run's
best test MSE, the real torch parameter count, and per-window prediction latency
are recorded for each individual run.  There is no SHMS optimisation and no
paper target anywhere in this file.

Both capacity keys are set deliberately in every grid point: LTC-NCP consumes
``hidden_size``, CfC consumes ``units``, and the plain torch controls consume
``hidden_size``.  Supplying both keys prevents different points of the grid
from collapsing onto the same effective architecture.

Navigation protocol
-------------------
``run_navigation`` selects each model's best configuration by mean hold-out MSE,
then drives real ``TerrainGym`` episodes with ``action=None``.  A
:class:`RollingWindowPredictor` wraps the trained torch model: it keeps the last
eight 8-float sensor feature vectors from the gym's public observation and
returns a continuous value clipped to ``[0, 1]`` through
``research_models.predict_windows``.  The reference column is the repository's
own NumPy adaptive controller, clearly labelled: it is FITTED on the same train
windows with the same epoch budget and receives the SAME 8-step rolling history
through :class:`NumpyRollingPredictor` (calling ``NumpyLTCNet.predict`` directly,
not the torch-only wrapper).  It is injected through ``gym.model_factory``,
never a fresh untrained ``NumpyLTCNet`` from the gym's default path.  For every
``(family, hazard, seed)`` cell one gym is built and reset for each method, so
all methods see identical seeded terrain at an identical severity.  No terrain
array, generation seed or privileged field is ever passed to a model.

Lazy imports
------------
Torch and ncps are never imported at module import time.  ``TORCH_AVAILABLE``
and ``NCPS_AVAILABLE`` mirror the D-071 registry flags.  Torch-dependent calls
fail with an actionable ``.venv-research`` message in environments without the
research dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .runner import MIN_SIGN_TEST_NONZERO, compute_spl, hazard_key
from ..config import FEATURE_NAMES, ModelConfig, SimConfig, to_dict
from ..core.model import NumpyLTCNet
from ..models import research_models
from ..sim.gym import TerrainGym
from ..sim.terrains import TERRAIN_FAMILIES, clamp_hazard

__all__ = [
    "TORCH_AVAILABLE", "NCPS_AVAILABLE", "MODEL_NAMES", "REFERENCE_METHOD",
    "SCHEMA_VERSION", "ModelComparison", "RollingWindowPredictor",
    "NumpyRollingPredictor", "HISTORY_CONTRACT",
    "default_grid", "train_test_split", "validate_seeds", "validate_grid",
    "validate_dataset", "validate_best_models", "validate_reference_descriptor",
    "select_best_models",
    "merge_reports", "write_json", "write_markdown", "report_skeleton",
    "effective_navigation_config",
]

SCHEMA_VERSION = 1
TORCH_AVAILABLE = research_models.TORCH_AVAILABLE
NCPS_AVAILABLE = research_models.NCPS_AVAILABLE
MODEL_NAMES: Tuple[str, ...] = tuple(sorted(research_models.RESEARCH_MODELS))
REFERENCE_METHOD = "numpy_adaptive_reference"
METHOD_ORDER: Tuple[str, ...] = (REFERENCE_METHOD,) + MODEL_NAMES

DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 3.0e-4
DEFAULT_LATENCY_WINDOWS = 64
DEFAULT_CONVERGENCE_FACTOR = 1.05
DEFAULT_WINDOW_LENGTH = 8
DEFAULT_MIN_SEEDS = 3
DEFAULT_MIN_CONFIGS = 3
HISTORY_CONTRACT = "rolling_8_sensor_vectors"
_EPS = 1.0e-12

_TORCH_HINT = (
    "Model comparison requires the research environment: activate .venv-research "
    "(Python 3.13 with CPU torch 2.15.0+cpu and official ncps 0.0.2). "
    "The default Python 3.14 environment does not carry the research dependencies."
)

_LIMITATIONS: Tuple[str, ...] = (
    "Training targets are PEND-GDIS event hazards attached to SYNTHETIC 8-step "
    "sensor windows; they are not real robot telemetry or experimental data.",
    "All navigation numbers come from the deterministic TerrainGym simulator on "
    "a CPU. No physical robot, real terrain, field trial or paper measurement "
    "is involved.",
    "TFLite artifacts are offline deployment outputs and are NOT in the "
    "navigation loop. No TFLite latency or navigation figure is reported here.",
    "The hold-out is one deterministic shuffled split (test_size=0.2, "
    "random_state=42). There is no cross-validation and no external test set.",
    "Prediction latency is per-call wall clock on the training CPU, measured "
    "outside the gym; it is not embedded-platform or real-time timing.",
    "The rolling predictor pads its first window by repeating the first "
    "observed sensor vector. It receives only the public 8-float feature slice; "
    "no terrain array, field sample, seed or privileged information is given "
    "to any model.",
    "Capacity is compared only at the supplied grid points. Nothing here "
    "claims those architectures are optimal.",
    "Paired sign-test p-values are withheld below five nonzero differences and "
    "are not corrected for multiple comparisons.",
    "All methods now receive the same 8-step rolling sensor history, so history "
    "length is not confounded with model family. The remaining asymmetries are "
    "the optimiser (NumPy analytic-gradient fit versus torch Adam) and selection "
    "(the NumPy reference is one default-config run, while each torch model uses "
    "its best-of-grid config by mean hold-out MSE over seeds); a gap cannot be "
    "attributed to architecture alone.",
    "Selection used the held-out test set: the best config is chosen by mean "
    "test MSE over seeds and the reported best MSE is the minimum over epochs "
    "on that same test set. Headline MSE is therefore optimistically biased and "
    "is NOT an unbiased generalization estimate.",
)

_NAV_METRICS: Tuple[str, ...] = (
    "success", "spl", "steps", "time_s", "energy_j", "collisions", "tipped",
)


# ---------------------------------------------------------------------------
# Pure helpers (no torch, no simulator)
# ---------------------------------------------------------------------------
def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("%s must be a positive integer" % label)
    result = int(value)
    if result < 1:
        raise ValueError("%s must be a positive integer" % label)
    return result


def _derive_seed(*parts: Any) -> int:
    """Stable 31-bit seed derived from a run's full identity."""

    text = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big") % (2**31 - 1)


def _json_safe(value: Any) -> Any:
    """Recursively replace non-finite numbers with null for strict JSON."""

    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _describe(values: Sequence[Any]) -> Dict[str, Any]:
    """Mean, sample standard error, min and max over finite values only."""

    finite = []
    for value in values:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            finite.append(number)
    n = len(finite)
    result: Dict[str, Any] = {
        "n": n, "mean": None, "se": None, "min": None, "max": None,
        "note": None,
    }
    if n == 0:
        result["note"] = "no finite samples available"
        return result
    array = np.asarray(finite, dtype=float)
    result["mean"] = float(np.mean(array))
    result["min"] = float(np.min(array))
    result["max"] = float(np.max(array))
    if n > 1:
        result["se"] = float(np.std(array, ddof=1) / math.sqrt(n))
    else:
        result["note"] = "n=1: standard error withheld"
    return result


def _sign_p_value(positive: int, negative: int) -> Optional[float]:
    """Exact two-sided binomial sign-test p-value under p = 0.5."""

    n = positive + negative
    if n <= 0:
        return None
    k = min(positive, negative)
    return float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n)))


def _mse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((np.asarray(prediction, dtype=float)
                          - np.asarray(target, dtype=float)) ** 2))


def _mae(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(prediction, dtype=float)
                                - np.asarray(target, dtype=float))))


def _require_research_env() -> None:
    """Fail early when torch/ncps are absent, with an actionable message."""

    if not (TORCH_AVAILABLE and research_models.TORCH_AVAILABLE):
        raise RuntimeError(_TORCH_HINT)
    if not (NCPS_AVAILABLE and research_models.NCPS_AVAILABLE):
        raise RuntimeError(_TORCH_HINT + " The official 'ncps' package is missing.")


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce sklearn's default shuffled hold-out split with NumPy only.

    ``n_test = ceil(n * test_size)`` and the permutation comes from
    ``RandomState(random_state).permutation(n)``, matching
    ``sklearn.model_selection.train_test_split`` with its defaults. Keeping the
    implementation local means the split is identical in the default and the
    research environments without importing sklearn at module import time.
    """

    features = np.asarray(X)
    targets = np.asarray(y)
    if features.ndim < 1 or targets.ndim < 1:
        raise ValueError("X and y must be at least one-dimensional")
    if features.shape[0] != targets.shape[0]:
        raise ValueError("X and y must have the same number of samples")
    size = float(test_size)
    if not math.isfinite(size) or not 0.0 < size < 1.0:
        raise ValueError("test_size must be a finite float in (0, 1)")
    n = int(features.shape[0])
    n_test = int(math.ceil(n * size))
    if n_test < 1 or n_test >= n:
        raise ValueError("test_size leaves an invalid split for %d samples" % n)
    order = np.random.RandomState(int(random_state)).permutation(n)
    test_index, train_index = order[:n_test], order[n_test:]
    return (features[train_index], features[test_index],
            targets[train_index], targets[test_index])


def validate_dataset(
    X: np.ndarray,
    y: np.ndarray,
    window_length: int = DEFAULT_WINDOW_LENGTH,
    n_features: int = len(FEATURE_NAMES),
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate the window array and target vector, returning clean copies."""

    features = np.asarray(X)
    if features.ndim != 3:
        raise ValueError("X must have shape (N, T, F), got %s" % (features.shape,))
    if features.shape[1] != int(window_length):
        raise ValueError(
            "X window length must be %d, got %d" % (window_length, features.shape[1])
        )
    if features.shape[2] != int(n_features):
        raise ValueError(
            "X feature count must be %d (gym sensor contract), got %d"
            % (n_features, features.shape[2])
        )
    if features.shape[0] < 10:
        raise ValueError("at least 10 windows are required for a train/test split")
    if not np.all(np.isfinite(features)):
        raise ValueError("X must contain only finite values")
    targets = np.asarray(y)
    if targets.ndim != 1 or targets.shape[0] != features.shape[0]:
        raise ValueError("y must be one-dimensional with len(y) == len(X)")
    if not np.all(np.isfinite(targets)):
        raise ValueError("y must contain only finite values")
    if np.any(targets < 0.0) or np.any(targets > 1.0):
        raise ValueError("y must lie in [0, 1] (continuous hazard target)")
    return (np.ascontiguousarray(features, dtype=np.float32),
            np.ascontiguousarray(targets, dtype=np.float64))


def validate_seeds(
    seeds: Iterable[int],
    minimum: int = DEFAULT_MIN_SEEDS,
    label: str = "seeds",
) -> Tuple[int, ...]:
    """Require at least ``minimum`` distinct integer seeds."""

    if isinstance(seeds, (str, bytes)) or isinstance(seeds, (int, np.integer)):
        raise TypeError("%s must be an iterable of distinct integers" % label)
    try:
        values = tuple(seeds)
    except TypeError as exc:
        raise TypeError("%s must be an iterable of distinct integers" % label) from exc
    if len(values) < int(minimum):
        raise ValueError(
            "%s: expected at least %d distinct seeds, got %d"
            % (label, int(minimum), len(values))
        )
    result: List[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("%s must contain only integers" % label)
        result.append(int(value))
    if len(set(result)) != len(result):
        raise ValueError("%s must be distinct" % label)
    return tuple(result)


def validate_grid(
    configs: Any,
    input_size: int = len(FEATURE_NAMES),
    min_configs: int = DEFAULT_MIN_CONFIGS,
    default_lr: float = DEFAULT_LEARNING_RATE,
) -> Dict[str, List[Dict[str, Any]]]:
    """Normalise and validate the capacity/learning-rate grid.

    A mapping must contain all five model names; a plain list is applied to
    every model. Every point must set BOTH ``hidden_size`` and ``units`` so no
    grid point collapses in a model that only reads one of the two keys.
    """

    if isinstance(configs, Mapping):
        missing = sorted(set(MODEL_NAMES) - set(configs))
        if missing:
            raise ValueError("grid is missing models: %s" % ", ".join(missing))
        raw: Dict[str, List[Any]] = {
            name: list(configs[name]) for name in MODEL_NAMES
        }
    elif isinstance(configs, (list, tuple)):
        raw = {name: list(configs) for name in MODEL_NAMES}
    else:
        raise TypeError("configs must be a mapping of model names to lists, or a list")

    expected_features = _positive_int(input_size, "input_size")
    grid: Dict[str, List[Dict[str, Any]]] = {}
    for name in MODEL_NAMES:
        entries = raw[name]
        if len(entries) < int(min_configs):
            raise ValueError(
                "%s: expected at least %d capacity configs, got %d"
                % (name, int(min_configs), len(entries))
            )
        points: List[Dict[str, Any]] = []
        seen: set = set()
        for index, entry in enumerate(entries):
            label = "%s.config[%d]" % (name, index)
            if not isinstance(entry, Mapping):
                raise TypeError("%s must be a dict" % label)
            for key in ("hidden_size", "units"):
                if key not in entry:
                    raise ValueError("%s is missing required capacity key %r" % (label, key))
            hidden = _positive_int(entry["hidden_size"], label + ".hidden_size")
            units = _positive_int(entry["units"], label + ".units")
            if (hidden, units) in seen:
                raise ValueError("%s repeats capacity (%d, %d)" % (label, hidden, units))
            seen.add((hidden, units))
            if "input_size" in entry:
                given = _positive_int(entry["input_size"], label + ".input_size")
                if given != expected_features:
                    raise ValueError(
                        "%s input_size=%d does not match the dataset feature count %d"
                        % (label, given, expected_features)
                    )
            learning_rate = float(entry.get("lr", default_lr))
            if not math.isfinite(learning_rate) or learning_rate <= 0.0:
                raise ValueError("%s lr must be a finite positive float" % label)
            seed = int(entry.get("seed", 0))
            model_config = {
                "input_size": expected_features,
                "hidden_size": hidden,
                "units": units,
                "seed": seed,
                "return_sequences": False,
            }
            points.append({
                "label": "g%d" % index,
                "grid_index": index,
                "config": model_config,
                "learning_rate": learning_rate,
            })
        grid[name] = points
    return grid


def default_grid() -> Dict[str, List[Dict[str, Any]]]:
    """Three distinct capacity points, with a learning-rate variation as well."""

    entries = [
        {"hidden_size": 8, "units": 6, "lr": DEFAULT_LEARNING_RATE},
        {"hidden_size": 16, "units": 12, "lr": DEFAULT_LEARNING_RATE},
        {"hidden_size": 32, "units": 24, "lr": 1.0e-3},
    ]
    return {name: [dict(entry) for entry in entries] for name in MODEL_NAMES}


def validate_best_models(best_models: Any) -> Dict[str, Dict[str, Any]]:
    """Validate the per-model winner mapping used by navigation."""

    if not isinstance(best_models, Mapping):
        raise TypeError("best_models must be a mapping of model name to selection record")
    missing = sorted(set(MODEL_NAMES) - set(best_models))
    if missing:
        raise ValueError("best_models is missing models: %s" % ", ".join(missing))
    checked: Dict[str, Dict[str, Any]] = {}
    for name in MODEL_NAMES:
        entry = best_models[name]
        if not isinstance(entry, Mapping):
            raise TypeError("best_models[%r] must be a dict" % name)
        config = entry.get("config", entry)
        if not isinstance(config, Mapping):
            raise TypeError("best_models[%r]['config'] must be a dict" % name)
        for key in ("hidden_size", "units"):
            if key not in config:
                raise ValueError("best_models[%r] config is missing %r" % (name, key))
            _positive_int(config[key], "best_models[%r].%s" % (name, key))
        checked[name] = dict(entry)
    return checked


def validate_reference_descriptor(descriptor: Any) -> Dict[str, Any]:
    """Require an explicit descriptor for a TRAINED NumPy reference model.

    A fresh, untrained ``NumpyLTCNet`` is never an acceptable control: the
    torch models are compared against trained weights, so the reference must
    have been fitted on the same windows. This validator is pure NumPy/stdlib
    and runs in every environment.
    """

    if not isinstance(descriptor, Mapping):
        raise RuntimeError(
            "no trained NumPy reference descriptor: call run_offline first "
            "(the reference is fitted on the same train windows as the torch models)"
        )
    if descriptor.get("method") != REFERENCE_METHOD:
        raise ValueError("reference descriptor has the wrong method name")
    if descriptor.get("framework") != "numpy" or descriptor.get("model_kind") != "NumpyLTCNet":
        raise ValueError("reference descriptor must describe a NumpyLTCNet model")
    if not bool(descriptor.get("trained")):
        raise RuntimeError("the NumPy reference model is not marked as trained")
    if descriptor.get("same_windows_as_torch_models") is not True:
        raise ValueError("the NumPy reference must be trained on the same windows")
    if descriptor.get("history_contract", HISTORY_CONTRACT) != HISTORY_CONTRACT:
        raise ValueError("reference must use the shared 8-step rolling history contract")
    changed = bool(descriptor.get("weights_changed_from_init"))
    best_epoch = descriptor.get("best_epoch")
    best_ok = isinstance(best_epoch, (int, np.integer)) and int(best_epoch) >= 1
    if not changed and not best_ok:
        raise RuntimeError(
            "the NumPy reference descriptor shows no evidence of fitting "
            "(weights unchanged and no best epoch)"
        )
    return dict(descriptor)


def _normalize_families(families: Any) -> Tuple[str, ...]:
    if isinstance(families, str):
        families = (families,)
    try:
        values = tuple(str(family) for family in families)
    except TypeError as exc:
        raise TypeError("families must be an iterable of terrain family names") from exc
    if not values:
        raise ValueError("at least one terrain family is required")
    unknown = [family for family in values if family not in TERRAIN_FAMILIES]
    if unknown:
        raise ValueError("unknown terrain families: %s" % ", ".join(unknown))
    return tuple(dict.fromkeys(values))


def _normalize_hazards(hazards: Any) -> Optional[Tuple[float, ...]]:
    if hazards is None:
        return None
    if isinstance(hazards, (int, float, np.integer, np.floating)) and not isinstance(hazards, bool):
        hazards = (hazards,)
    try:
        values = tuple(clamp_hazard(hazard) for hazard in hazards)
    except TypeError as exc:
        raise TypeError("hazards must be an iterable of finite floats") from exc
    if not values:
        raise ValueError("at least one hazard is required when hazards is supplied")
    return tuple(dict.fromkeys(values))


def effective_navigation_config(config: SimConfig, max_steps: int) -> SimConfig:
    """Return the actual config used by navigation with the requested cap.

    ``TerrainGym`` reads ``config.max_steps`` for truncation, so passing the
    constructor's default config would silently ignore a larger requested cap.
    """

    return replace(config, max_steps=_positive_int(max_steps, "max_steps"))


# ---------------------------------------------------------------------------
# Rolling-window adapter used by the gym
# ---------------------------------------------------------------------------
class RollingWindowPredictor:
    """Expose a trained torch sequence model as the gym's 8-float interface.

    ``Beetlebot.step`` calls ``model.predict(reading.features[None, :])``. This
    adapter keeps the last ``window_length`` feature vectors, pads the first
    window with the first observed vector, and asks the real torch model for a
    prediction through ``research_models.predict_windows``. The returned value
    is clipped to ``[0, 1]``. No terrain data reaches this object.
    """

    def __init__(self, model: Any, window_length: int = DEFAULT_WINDOW_LENGTH) -> None:
        self.model = model
        self.window_length = _positive_int(window_length, "window_length")
        self._features: deque = deque(maxlen=self.window_length)

    def reset(self) -> None:
        """Start a new episode with an empty rolling window."""

        self._features.clear()

    def _predict_window(self, window: np.ndarray) -> float:
        """Torch path: predict one (1, T, F) window via the D-071 wrapper."""

        return float(research_models.predict_windows(self.model, window)[0])

    def predict(self, features: Any) -> np.ndarray:
        array = np.asarray(features, dtype=np.float32)
        if array.ndim == 2:
            if array.shape[0] != 1:
                raise ValueError("gym model interface expects one feature vector")
            array = array[0]
        if array.ndim != 1 or array.shape[0] != len(FEATURE_NAMES):
            raise ValueError(
                "expected %d sensor features, got shape %s"
                % (len(FEATURE_NAMES), (array.shape,))
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("sensor features must be finite")
        self._features.append(np.ascontiguousarray(array))
        while len(self._features) < self.window_length:
            self._features.appendleft(np.array(self._features[0], copy=True))
        window = np.stack(list(self._features), axis=0)[None, :, :]
        value = self._predict_window(window)
        if not math.isfinite(value):
            raise RuntimeError("model returned a non-finite navigation prediction")
        return np.array([min(1.0, max(0.0, value))], dtype=np.float64)


class NumpyRollingPredictor(RollingWindowPredictor):
    """Same 8-step history contract for the trained NumPy control.

    The trained ``NumpyLTCNet`` has a recurrent ``U`` matrix that is only used
    when it receives a multi-step window. ``Beetlebot.step`` supplies one 8-float
    vector, so this adapter assembles the identical ``(1, 8, 8)`` window that
    the torch models receive and calls ``NumpyLTCNet.predict`` directly. It does
    NOT touch ``research_models.predict_windows`` (which is torch-only).
    """

    def _predict_window(self, window: np.ndarray) -> float:
        values = np.asarray(self.model.predict(window), dtype=np.float64).reshape(-1)
        if values.size != 1:
            raise RuntimeError(
                "NumpyLTCNet returned %d values for one window" % values.size
            )
        value = float(values[0])
        if not math.isfinite(value):
            raise RuntimeError("NumPy reference returned a non-finite prediction")
        return value


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
class ModelComparison:
    """Run the offline sweep and the paired navigation comparison."""

    def __init__(
        self,
        config: Optional[SimConfig] = None,
        *,
        root: Optional[Path | str] = None,
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        latency_windows: int = DEFAULT_LATENCY_WINDOWS,
        convergence_factor: float = DEFAULT_CONVERGENCE_FACTOR,
        window_length: int = DEFAULT_WINDOW_LENGTH,
        checkpoint_dir: Optional[Path | str] = None,
    ) -> None:
        self.config = config or SimConfig()
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
        self.epochs = _positive_int(epochs, "epochs")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.latency_windows = _positive_int(latency_windows, "latency_windows")
        if self.latency_windows < 50:
            raise ValueError("latency_windows must be at least 50")
        self.window_length = _positive_int(window_length, "window_length")
        self.learning_rate = float(learning_rate)
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be a finite positive float")
        self.convergence_factor = float(convergence_factor)
        if not math.isfinite(self.convergence_factor) or self.convergence_factor < 1.0:
            raise ValueError("convergence_factor must be finite and >= 1.0")
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        # Trained torch modules are held in memory when offline and navigation
        # run in one process; disk checkpoints allow a two-process sweep.
        self._checkpoints: Dict[str, Dict[str, Any]] = {}
        self._reference_model: Optional[NumpyLTCNet] = None
        self._last_offline: Optional[Dict[str, Any]] = None

    # --------------------------------------------------------------- provenance
    def _provenance(self) -> Dict[str, Any]:
        metadata_path = self.root / "runs" / "tf_training" / "dataset_metadata.json"
        environment_path = self.root / "runs" / "model_research" / "environment.json"
        if not metadata_path.is_file():
            raise FileNotFoundError("missing dataset provenance: %s" % metadata_path)
        if not environment_path.is_file():
            raise FileNotFoundError("missing environment provenance: %s" % environment_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        source = metadata.get("source_csv")
        if not isinstance(source, Mapping) or not source.get("sha256"):
            raise ValueError("dataset_metadata.json has no source_csv.sha256")
        return {
            "dataset_metadata_path": str(metadata_path),
            "dataset_schema_version": metadata.get("schema_version"),
            "dataset_shapes": metadata.get("shapes"),
            "window_length": metadata.get("window_length"),
            "synthetic_sensor_windows": bool(metadata.get("synthetic_sensor_windows")),
            "not_real_robot_data": bool(metadata.get("not_real_robot_data")),
            "source_csv": dict(source),
            "source_csv_sha256": str(source["sha256"]),
            "environment_path": str(environment_path),
            "environment": environment,
        }

    def _base_report(self) -> Dict[str, Any]:
        provenance = self._provenance()
        return {
            "schema_version": SCHEMA_VERSION,
            "d_id": "D-072/D-073",
            "status": "simulated",
            "not_experimental_data": True,
            "synthetic_sensor_windows": True,
            "not_real_robot_data": True,
            "provenance": provenance,
            "design": {
                "d_id": "D-072/D-073",
                "offline_protocol": (
                    "Deterministic hold-out (test_size=0.2, random_state=42); every "
                    "model x capacity/LR grid point x seed trains with Adam on MSE "
                    "for a fixed epoch budget. No SHMS and no paper targets."
                ),
                "navigation_protocol": (
                    "Real TerrainGym episodes with action=None for every method. One "
                    "gym per (family, hazard) cell, reset with the identical seed for "
                    "each method, so all methods see the same terrain and severity. "
                    "EVERY method receives the same 8-step rolling history of the "
                    "public 8-float sensor features: torch models through "
                    "RollingWindowPredictor/predict_windows and the trained NumPy "
                    "control through NumpyRollingPredictor/NumpyLTCNet.predict. The "
                    "reference is fitted on the SAME train windows with the same epoch "
                    "budget and injected through gym.model_factory. No untrained/fresh "
                    "NumpyLTCNet is ever used as a control."
                ),
                "history_contract": HISTORY_CONTRACT,
                "max_steps_contract": (
                    "Navigation builds the gym from dataclasses.replace(config, "
                    "max_steps=requested_steps), so the requested cap is the real "
                    "truncation limit rather than the SimConfig default."
                ),
                "remaining_asymmetry": (
                    "History length and training windows are now matched. The remaining "
                    "asymmetries are the optimiser (NumpyLTCNet analytic-gradient "
                    "mini-batch fit versus torch Adam) and model selection (the NumPy "
                    "reference is ONE default-config run; each torch model uses its "
                    "best-of-grid config selected by mean hold-out MSE over seeds). "
                    "These are disclosed confounds, not evidence of architecture alone."
                ),
                "reference_training": (
                    "NumpyLTCNet(ModelConfig(), seed=reference_seed).fit(train_x, "
                    "train_y, validation_data=(test_x, test_y), epochs=epoch_budget, "
                    "batch_size=batch_size, lr=learning_rate). The fitted model is "
                    "either held in memory (same-process sweep) or restored from its "
                    "saved checkpoint (two-process sweep) before being injected into "
                    "the gym through NumpyRollingPredictor."
                ),
                "capacity_keys": (
                    "Every grid point sets both hidden_size and units. LTC-NCP reads "
                    "hidden_size, CfC reads units, controls read hidden_size, so no "
                    "grid points collapse across model families."
                ),
                "convergence_definition": (
                    "epochs_to_best_threshold is the first 1-based epoch whose "
                    "hold-out MSE is <= convergence_factor times the run's best "
                    "hold-out MSE; None means the threshold was never reached."
                ),
                "latency_definition": (
                    "Per-call wall clock of predict_windows over one window, after "
                    "two unmeasured warmup calls; mean/median/p95 over at least 50 "
                    "windows. Excludes gym simulation and model construction."
                ),
                "reference_method": REFERENCE_METHOD,
                "no_tflite_in_loop": True,
                "sim_config": to_dict(self.config),
                "status": "simulated",
            },
            "limitations": list(_LIMITATIONS),
        }

    # ------------------------------------------------------------------ offline
    def _measure_latency(self, model: Any, windows: np.ndarray) -> Dict[str, Any]:
        research_models._import_torch()  # validates the lazy environment first
        samples = []
        total = int(windows.shape[0])
        for _ in range(2):
            research_models.predict_windows(model, windows[:1])
        for index in range(self.latency_windows):
            window = windows[index % total][None, :, :]
            start = time.perf_counter()
            research_models.predict_windows(model, window)
            samples.append((time.perf_counter() - start) * 1000.0)
        if not all(math.isfinite(value) for value in samples):
            raise RuntimeError("prediction latency produced non-finite samples")
        ordered = sorted(samples)
        return {
            "n_windows": len(samples),
            "mean_ms_per_window": float(np.mean(samples)),
            "median_ms_per_window": float(np.median(samples)),
            "p95_ms_per_window": float(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]),
            "total_ms": float(np.sum(samples)),
            "method": "predict_windows single-window wall clock, 2-call warmup",
        }

    def _train_one(
        self,
        name: str,
        model_config: Mapping[str, Any],
        learning_rate: float,
        train_x: np.ndarray,
        train_y: np.ndarray,
        test_x: np.ndarray,
        test_y: np.ndarray,
        run_seed: int,
    ) -> Tuple[Dict[str, Any], Any]:
        torch = research_models._import_torch()
        model = research_models.build_model(name, dict(model_config))
        cell_type: Optional[str] = None
        cell_module: Optional[str] = None
        guard_passed: Optional[bool] = None
        if name in ("ltc_ncp", "cfc"):
            # Prove the continuous-time models really come from official ncps
            # rather than the repository's simplified discrete LTC layer. The
            # full module path and the pass flag are persisted in the run row
            # so the report carries the evidence, not just a class name.
            rnn = getattr(model, "rnn", None)
            cell_type = type(rnn).__name__ if rnn is not None else None
            module_name = type(rnn).__module__ if rnn is not None else ""
            expected = "LTC" if name == "ltc_ncp" else "CfC"
            cell_module = "%s.%s" % (module_name, cell_type)
            guard_passed = bool(module_name.startswith("ncps") and cell_type == expected)
            if not guard_passed:
                raise RuntimeError(
                    "%s is not backed by ncps.torch.%s (got %s)"
                    % (name, expected, cell_module)
                )
        optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
        n_train = int(train_x.shape[0])
        history: List[Dict[str, Any]] = []
        last_batch_loss: Optional[float] = None

        for epoch in range(1, self.epochs + 1):
            model.train()
            order = np.random.default_rng((run_seed + epoch) % (2**32)).permutation(n_train)
            for start in range(0, n_train, self.batch_size):
                index = order[start:start + self.batch_size]
                xb = torch.from_numpy(np.ascontiguousarray(train_x[index]))
                yb = torch.from_numpy(
                    np.ascontiguousarray(train_y[index].astype(np.float32))
                )
                optimizer.zero_grad()
                prediction = model(xb)
                if isinstance(prediction, (tuple, list)):
                    prediction = prediction[0]
                loss = torch.nn.functional.mse_loss(prediction.reshape(-1), yb)
                loss.backward()
                optimizer.step()
                last_batch_loss = float(loss.detach().cpu().numpy())

            train_prediction = research_models.predict_windows(model, train_x)
            test_prediction = research_models.predict_windows(model, test_x)
            history.append({
                "epoch": epoch,
                "train_mse": _mse(train_prediction, train_y),
                "train_mae": _mae(train_prediction, train_y),
                "test_mse": _mse(test_prediction, test_y),
                "test_mae": _mae(test_prediction, test_y),
                "last_batch_loss": last_batch_loss,
            })

        best_index = int(np.argmin([row["test_mse"] for row in history]))
        best = history[best_index]
        last = history[-1]
        threshold = float(self.convergence_factor) * float(best["test_mse"])
        reached = [
            row["epoch"] for row in history
            if row["test_mse"] <= threshold
        ]
        parameters = research_models.parameter_count(model)
        latency = self._measure_latency(model, test_x)
        row: Dict[str, Any] = {
            "model": name,
            "cell_type": cell_type,
            "cell_module": cell_module,
            "guard_passed": guard_passed,
            "best_epoch": best["epoch"],
            "best_test_mse": float(best["test_mse"]),
            "best_test_mae": float(best["test_mae"]),
            "last_test_mse": float(last["test_mse"]),
            "last_test_mae": float(last["test_mae"]),
            "epochs_to_best_threshold": int(reached[0]) if reached else None,
            "convergence_factor": float(self.convergence_factor),
            "parameters": int(parameters),
            "latency": latency,
            "epochs_recorded": len(history),
            "history": history,
        }
        return row, model

    def _save_checkpoint(self, name: str, record: Dict[str, Any]) -> None:
        if self.checkpoint_dir is None:
            return
        torch = research_models._import_torch()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / (
            "%s_g%d_s%d.pt" % (name, record["grid_index"], record["seed"])
        )
        torch.save(record["model"].state_dict(), str(path))
        record["checkpoint_path"] = str(path)

    def _train_reference(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        test_x: np.ndarray,
        test_y: np.ndarray,
        seed_values: Sequence[int],
    ) -> Tuple[Dict[str, Any], NumpyLTCNet]:
        """Fit the NumPy control on the exact same windows as the torch models."""

        reference_seed = _derive_seed("offline-reference", tuple(seed_values), self.epochs)
        model = NumpyLTCNet(ModelConfig(), seed=reference_seed)
        initial_weights = model._weights()
        history = model.fit(
            train_x, train_y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.learning_rate,
            validation_data=(test_x, test_y),
            seed=reference_seed,
        )
        trained_weights = model._weights()
        weights_changed = any(
            not np.array_equal(initial_weights[key], trained_weights[key])
            for key in initial_weights
        )
        if not weights_changed and int(history.best_epoch) < 1:
            raise RuntimeError(
                "NumPy reference training did not change weights or record a best epoch"
            )
        # Bind the in-memory model to its descriptor so a mismatched/stale
        # instance can never be silently substituted at navigation time.
        model._model_compare_seed = reference_seed
        model._model_compare_config = dict(model.config.__dict__)
        train_prediction = model.predict(train_x)
        test_prediction = model.predict(test_x)
        checkpoint_path: Optional[str] = None
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            target = self.checkpoint_dir / "reference.npz"
            model.save(target)
            checkpoint_path = str(target)
        descriptor: Dict[str, Any] = {
            "method": REFERENCE_METHOD,
            "framework": "numpy",
            "model_kind": "NumpyLTCNet",
            "trained": True,
            "same_windows_as_torch_models": True,
            "seed": reference_seed,
            "checkpoint_seed": reference_seed,
            "run_seed": reference_seed,
            "user_seeds": list(seed_values),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "n_train": int(train_x.shape[0]),
            "n_test": int(test_x.shape[0]),
            "train_mse": _mse(train_prediction, train_y),
            "train_mae": _mae(train_prediction, train_y),
            "test_mse": _mse(test_prediction, test_y),
            "test_mae": _mae(test_prediction, test_y),
            "best_epoch": int(history.best_epoch),
            "weights_changed_from_init": bool(weights_changed),
            "model_config": dict(model.config.__dict__),
            "checkpoint_path": checkpoint_path,
            "history": history.as_dict()["epochs"],
            "history_contract": HISTORY_CONTRACT,
            "prediction_source": "trained_8step_numpy_ltc_reference",
        }
        validate_reference_descriptor(descriptor)
        return descriptor, model

    def run_offline(
        self,
        X: np.ndarray,
        y: np.ndarray,
        seeds: Iterable[int],
        configs: Any,
    ) -> Dict[str, Any]:
        """Train the full model x grid x seed sweep and return a report dict."""

        features, targets = validate_dataset(
            X, y, self.window_length, len(FEATURE_NAMES)
        )
        seed_values = validate_seeds(seeds, DEFAULT_MIN_SEEDS, "offline seeds")
        grid = validate_grid(
            configs, features.shape[2], DEFAULT_MIN_CONFIGS, self.learning_rate
        )
        _require_research_env()

        train_x, test_x, train_y, test_y = train_test_split(
            features, targets, test_size=0.2, random_state=42
        )
        # The reference is fitted on these exact windows before any torch model
        # is trained, so no navigation method can fall back to random weights.
        reference_descriptor, reference_model = self._train_reference(
            train_x, train_y, test_x, test_y, seed_values
        )
        self._reference_model = reference_model
        runs: List[Dict[str, Any]] = []
        trained: Dict[Tuple[str, int, int], Any] = {}
        self._checkpoints = {}
        for name in MODEL_NAMES:
            for point in grid[name]:
                for seed in seed_values:
                    run_seed = _derive_seed("offline", name, point["grid_index"], seed)
                    effective = dict(point["config"])
                    effective["seed"] = run_seed
                    row, model = self._train_one(
                        name, effective, point["learning_rate"],
                        train_x, train_y, test_x, test_y, run_seed,
                    )
                    row.update({
                        "label": point["label"],
                        "grid_index": point["grid_index"],
                        "seed": int(seed),
                        "run_seed": run_seed,
                        "config": effective,
                        "learning_rate": float(point["learning_rate"]),
                        "learning_rate_note": (
                            "fit() uses learning_rate (Adam); any model-config/default "
                            "lr field is informational only and is not used by this harness."
                        ),
                        "n_train": int(train_x.shape[0]),
                        "n_test": int(test_x.shape[0]),
                    })
                    runs.append(row)
                    trained[(name, row["grid_index"], row["seed"])] = model

        aggregates = self._aggregate_offline(runs)
        best_models = self._select_best_models(runs)
        for name in MODEL_NAMES:
            selected = best_models[name]
            key = (name, selected["grid_index"], selected["seed"])
            matching = next(
                row for row in runs
                if row["model"] == name
                and row["grid_index"] == selected["grid_index"]
                and row["seed"] == selected["seed"]
            )
            record = {
                "model": trained[key],
                "config": matching["config"],
                "grid_index": selected["grid_index"],
                "seed": selected["seed"],
                "label": selected["label"],
                "test_mse": matching["best_test_mse"],
                "checkpoint_path": None,
            }
            self._checkpoints[name] = record
            self._save_checkpoint(name, record)
            best_models[name]["checkpoint_path"] = record["checkpoint_path"]
            # checkpoint_seed is the ACTUAL seed used to initialise/train this
            # checkpoint (the SHA-derived run_seed), not the user-level seed.
            best_models[name]["checkpoint_seed"] = matching["run_seed"]
            best_models[name]["run_seed"] = matching["run_seed"]
            best_models[name]["user_seed"] = matching["seed"]

        report = self._base_report()
        report["section"] = "offline"
        report["offline"] = {
            "seeds": list(seed_values),
            "grid": grid,
            "n_train": int(train_x.shape[0]),
            "n_test": int(test_x.shape[0]),
            "epoch_budget": self.epochs,
            "batch_size": self.batch_size,
            "runs": runs,
            "aggregates": aggregates,
            "best_models": best_models,
            "reference": reference_descriptor,
        }
        self._last_offline = report
        return report

    @staticmethod
    def _aggregate_offline(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        metrics = (
            "best_test_mse", "best_test_mae", "last_test_mse", "last_test_mae",
            "parameters", "epochs_to_best_threshold", "best_epoch",
        )
        by_model: Dict[str, Any] = {}
        for name in MODEL_NAMES:
            model_runs = [row for row in runs if row["model"] == name]
            by_config: Dict[str, Any] = {}
            for row in model_runs:
                label = row["label"]
                group = [item for item in model_runs if item["label"] == label]
                if label in by_config:
                    continue
                by_config[label] = {
                    "grid_index": row["grid_index"],
                    "config": row["config"],
                    "learning_rate": row["learning_rate"],
                    "n_seeds": len(group),
                    "selection_metric": "mean_best_test_mse",
                    "mean_best_test_mse": _describe(
                        [item["best_test_mse"] for item in group]
                    )["mean"],
                }
            by_model[name] = {
                "n_runs": len(model_runs),
                "overall": {
                    metric: _describe([row.get(metric) for row in model_runs])
                    for metric in metrics
                },
                "latency_mean_ms_per_window": _describe(
                    [row["latency"]["mean_ms_per_window"] for row in model_runs]
                ),
                "by_config": by_config,
            }
        return {"by_model": by_model}

    @staticmethod
    def _select_best_models(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        selected: Dict[str, Any] = {}
        for name in MODEL_NAMES:
            model_runs = [row for row in runs if row["model"] == name]
            if not model_runs:
                raise ValueError("no offline runs for %s" % name)
            # Select the CONFIG by mean hold-out MSE over seeds, then choose the
            # seed with the lowest single-run hold-out MSE inside that config as
            # the checkpoint used by navigation (ties broken deterministically).
            groups: Dict[int, List[Mapping[str, Any]]] = {}
            for row in model_runs:
                groups.setdefault(row["grid_index"], []).append(row)
            best_index = min(
                groups,
                key=lambda index: (
                    float(np.mean([row["best_test_mse"] for row in groups[index]])),
                    index,
                ),
            )
            group = groups[best_index]
            winner = sorted(
                group,
                key=lambda row: (row["best_test_mse"], row["seed"]),
            )[0]
            selected[name] = {
                "config": winner["config"],
                "grid_index": winner["grid_index"],
                "label": winner["label"],
                "learning_rate": winner["learning_rate"],
                "seed": winner["seed"],
                "selection_metric": "mean_best_test_mse_over_seeds",
                "selection_value": _describe(
                    [row["best_test_mse"] for row in group]
                )["mean"],
                "n_seeds": len(group),
                "checkpoint_path": None,
                "user_seed": winner["seed"],
                "run_seed": winner["run_seed"],
                "checkpoint_seed": winner["run_seed"],
            }
        return selected

    # -------------------------------------------------------------- navigation
    def _resolve_checkpoints(
        self, best_models: Mapping[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        research_models._import_torch()
        checked = validate_best_models(best_models)
        resolved: Dict[str, Dict[str, Any]] = {}
        for name in MODEL_NAMES:
            wanted = checked[name].get("config", checked[name])
            cached = self._checkpoints.get(name)
            if cached is not None:
                model = cached["model"]
                effective = cached["config"]
            else:
                model = self._load_checkpoint(name, best_models)
                effective = dict(wanted)
                effective["seed"] = int(
                    best_models[name].get("run_seed",
                                         best_models[name].get("checkpoint_seed", 0))
                )
            for key in ("hidden_size", "units", "input_size"):
                if int(effective.get(key, -1)) != int(wanted[key]):
                    raise ValueError(
                        "%s checkpoint %s=%s disagrees with best_models"
                        % (name, key, effective.get(key))
                    )
            model.eval()
            resolved[name] = {"model": model, "config": effective}
        return resolved

    @staticmethod
    def _navigation_row(
        gym: TerrainGym,
        family: str,
        hazard: Optional[float],
        seed: int,
        method: str,
        config: SimConfig,
        model_config: Optional[Mapping[str, Any]],
        info: Mapping[str, Any],
    ) -> Dict[str, Any]:
        reached = bool(info.get("reached_goal", False))
        tipped = bool(info.get("tipped", False))
        success = bool(reached and not tipped)
        travelled = float(getattr(gym.bot, "distance_travelled", 0.0))
        steps = int(info.get("steps", 0))
        row: Dict[str, Any] = {
            "family": str(family),
            "seed": int(seed),
            "hazard": None if hazard is None else float(hazard),
            "hazard_key": "none" if hazard is None else hazard_key(float(hazard)),
            "method": method,
            "reference": bool(method == REFERENCE_METHOD),
            "model": None if method == REFERENCE_METHOD else method,
            "config": None if model_config is None else dict(model_config),
            "model_kind": (
                "NumpyLTCNet" if method == REFERENCE_METHOD else "research_torch_model"
            ),
            "trained_model": True,
            "history_contract": HISTORY_CONTRACT,
            "prediction_source": (
                "trained_8step_numpy_ltc_reference" if method == REFERENCE_METHOD
                else "trained_research_model_rolling_window"
            ),
            "action": "TerrainGym.step(action=None)",
            "success": success,
            "reached_goal": reached,
            "spl": compute_spl(gym.start, gym.goal, travelled, success),
            "steps": steps,
            "time_s": float(steps) * float(config.dt),
            "energy_j": float(info.get("energy_j", 0.0)),
            "collisions": int(info.get("collisions", 0)),
            "tipped": tipped,
            "path_length_m": travelled,
        }
        return row

    @staticmethod
    def _aggregate_navigation(
        episodes: Sequence[Mapping[str, Any]],
        families: Sequence[str],
        hazards: Optional[Sequence[float]],
    ) -> Dict[str, Any]:
        by_method: Dict[str, Any] = {}
        for method in METHOD_ORDER:
            rows = [row for row in episodes if row["method"] == method]
            scopes: Dict[str, Any] = {
                "overall": {
                    metric: _describe([row[metric] for row in rows])
                    for metric in _NAV_METRICS
                }
            }
            by_family: Dict[str, Any] = {}
            for family in families:
                group = [row for row in rows if row["family"] == family]
                by_family[family] = {
                    metric: _describe([row[metric] for row in group])
                    for metric in _NAV_METRICS
                }
            scopes["by_family"] = by_family
            if hazards:
                by_hazard: Dict[str, Any] = {}
                for hazard in hazards:
                    key = hazard_key(float(hazard))
                    group = [row for row in rows if row["hazard_key"] == key]
                    by_hazard[key] = {
                        metric: _describe([row[metric] for row in group])
                        for metric in _NAV_METRICS
                    }
                scopes["by_hazard"] = by_hazard
            by_method[method] = scopes
        return {"by_method": by_method}

    @staticmethod
    def _paired_vs_reference(
        episodes: Sequence[Mapping[str, Any]]
    ) -> Dict[str, Any]:
        reference = {
            (row["family"], row["hazard_key"], row["seed"]): row
            for row in episodes if row["method"] == REFERENCE_METHOD
        }
        paired: Dict[str, Any] = {}
        for name in MODEL_NAMES:
            metrics: Dict[str, Any] = {}
            for metric in _NAV_METRICS:
                diffs: List[float] = []
                for row in episodes:
                    if row["method"] != name:
                        continue
                    key = (row["family"], row["hazard_key"], row["seed"])
                    other = reference.get(key)
                    if other is not None:
                        diffs.append(float(row[metric]) - float(other[metric]))
                stats = _describe(diffs)
                nonzero = [value for value in diffs if abs(value) > _EPS]
                positive = sum(1 for value in nonzero if value > 0.0)
                negative = sum(1 for value in nonzero if value < 0.0)
                p_value = _sign_p_value(positive, negative)
                computable = (
                    p_value is not None and len(nonzero) >= MIN_SIGN_TEST_NONZERO
                )
                if p_value is None:
                    note = "no nonzero paired differences: p-value withheld"
                elif not computable:
                    note = (
                        "only %d nonzero pairs (< %d): p-value withheld"
                        % (len(nonzero), MIN_SIGN_TEST_NONZERO)
                    )
                else:
                    note = "exact two-sided sign test, model minus reference"
                metrics[metric] = {
                    "n_pairs": stats["n"],
                    "mean_difference": stats["mean"],
                    "se": stats["se"],
                    "n_positive": positive,
                    "n_negative": negative,
                    "n_nonzero": len(nonzero),
                    "sign_test_p": float(p_value) if computable else None,
                    "computable": bool(computable),
                    "note": note,
                }
            paired[name] = metrics
        return paired

    def _load_checkpoint(self, name: str, best_models: Mapping[str, Any]) -> Any:
        torch = research_models._import_torch()
        path = best_models[name].get("checkpoint_path")
        if not path or not Path(path).is_file():
            raise RuntimeError(
                "no trained checkpoint for %s: call run_offline first or supply a "
                "valid checkpoint_path" % name
            )
        entry = validate_best_models(best_models)[name]
        config = dict(entry.get("config", entry))
        config["seed"] = int(entry.get("run_seed", entry.get("checkpoint_seed", 0)))
        model = research_models.build_model(name, config)
        model.load_state_dict(
            torch.load(str(path), map_location="cpu", weights_only=True)
        )
        return model

    def resolve_reference(
        self,
        descriptor: Any,
        in_memory_model: Optional[NumpyLTCNet] = None,
    ) -> NumpyLTCNet:
        """Return the TRAINED NumPy reference; never fabricate fresh weights."""

        checked = validate_reference_descriptor(descriptor)
        if in_memory_model is not None:
            bound_seed = getattr(in_memory_model, "_model_compare_seed", None)
            bound_config = getattr(in_memory_model, "_model_compare_config", None)
            if bound_seed is None or bound_config is None:
                raise RuntimeError(
                    "in-memory NumPy reference is not bound to a descriptor; "
                    "call run_offline first"
                )
            if int(bound_seed) != int(checked["seed"]):
                raise ValueError(
                    "in-memory NumPy reference seed %s does not match descriptor seed %s"
                    % (bound_seed, checked["seed"])
                )
            expected_config = checked.get("model_config")
            if expected_config is not None and dict(bound_config) != dict(expected_config):
                raise ValueError("in-memory NumPy reference config does not match descriptor")
            return in_memory_model
        path = checked.get("checkpoint_path")
        if not path or not Path(path).is_file():
            raise RuntimeError(
                "no trained NumPy reference checkpoint at %r: call run_offline "
                "first, or supply the offline report's 'reference' descriptor "
                "with an existing checkpoint_path" % path
            )
        loaded = NumpyLTCNet.load(path)
        expected_config = checked.get("model_config")
        if expected_config is not None and dict(loaded.config.__dict__) != dict(expected_config):
            raise ValueError("NumPy reference checkpoint config does not match descriptor")
        return loaded

    def run_navigation(
        self,
        best_models: Optional[Mapping[str, Any]],
        families: Any,
        hazards: Any,
        seeds: Iterable[int],
        max_steps: int,
        reference_checkpoint: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Drive paired TerrainGym episodes for every model and the reference."""

        if best_models is None:
            if self._last_offline is None:
                raise RuntimeError(
                    "best_models is None and no offline run is cached in this "
                    "harness; call run_offline first"
                )
            best_models = self._last_offline["offline"]["best_models"]
        checked = validate_best_models(best_models)
        family_values = _normalize_families(families)
        hazard_values = _normalize_hazards(hazards)
        seed_values = validate_seeds(seeds, 2, "navigation seeds")
        steps = _positive_int(max_steps, "max_steps")
        _require_research_env()

        descriptor = reference_checkpoint
        if descriptor is None and self._last_offline is not None:
            descriptor = self._last_offline["offline"].get("reference")
        reference_model = self.resolve_reference(descriptor, self._reference_model)
        checkpoints = self._resolve_checkpoints(checked)
        effective_config = effective_navigation_config(self.config, steps)
        episodes: List[Dict[str, Any]] = []
        cell_hazards = hazard_values if hazard_values is not None else (None,)
        for family in family_values:
            for hazard in cell_hazards:
                # One gym per cell, reused for every method and seed. Terrain is
                # a pure function of config/family/seed/hazard, so this is the
                # same paired protocol used by BenchmarkRunner.
                gym = TerrainGym(effective_config, family, hazard=hazard)
                for method in METHOD_ORDER:
                    model_config = None
                    predictor: Optional[RollingWindowPredictor] = None
                    if method == REFERENCE_METHOD:
                        # Same 8-step rolling history as every torch model, but the
                        # trained NumPy weights are called directly (no torch import).
                        # Passing None here would make gym.reset() build a FRESH
                        # untrained NumpyLTCNet, which is not a valid control.
                        predictor = NumpyRollingPredictor(
                            reference_model, self.window_length
                        )
                        gym.model_factory = predictor
                    else:
                        record = checkpoints[method]
                        model_config = record["config"]
                        predictor = RollingWindowPredictor(
                            record["model"], self.window_length
                        )
                        gym.model_factory = predictor
                    for seed in seed_values:
                        if predictor is not None:
                            predictor.reset()
                        gym.reset(seed=seed, family=family, hazard=hazard)
                        info: Mapping[str, Any] = {}
                        for _ in range(steps):
                            _obs, _reward, terminated, truncated, info = gym.step(
                                action=None
                            )
                            if terminated or truncated:
                                break
                        row = self._navigation_row(
                            gym, family, hazard, seed, method, effective_config,
                            model_config, info,
                        )
                        if int(row["steps"]) > int(effective_config.max_steps):
                            raise RuntimeError(
                                "episode exceeded effective max_steps=%d"
                                % int(effective_config.max_steps)
                            )
                        episodes.append(row)

        report = self._base_report()
        report["section"] = "navigation"
        report["navigation"] = {
            "families": list(family_values),
            "hazards": None if hazard_values is None else list(hazard_values),
            "seeds": list(seed_values),
            "max_steps": steps,
            "effective_max_steps": int(effective_config.max_steps),
            "methods": list(METHOD_ORDER),
            "reference_method": REFERENCE_METHOD,
            "reference": validate_reference_descriptor(descriptor),
            "episodes": episodes,
            "aggregates": self._aggregate_navigation(
                episodes, family_values, hazard_values
            ),
            "paired_vs_reference": self._paired_vs_reference(episodes),
        }
        return report


# ---------------------------------------------------------------------------
# Report helpers and writers
# ---------------------------------------------------------------------------
def report_skeleton(root: Optional[Path | str] = None) -> Dict[str, Any]:
    """Return the provenance-tagged report shell with no measurements in it."""

    return ModelComparison(root=root)._base_report()


def select_best_models(offline_report: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the per-model selection records produced by ``run_offline``."""

    offline = offline_report.get("offline")
    if not isinstance(offline, Mapping) or "best_models" not in offline:
        raise ValueError("offline_report has no offline.best_models section")
    validate_best_models(offline["best_models"])
    return dict(offline["best_models"])


def merge_reports(
    offline_report: Mapping[str, Any],
    navigation_report: Mapping[str, Any],
) -> Dict[str, Any]:
    """Merge two section reports into one strict, provenance-checked report."""

    if "offline" not in offline_report or "navigation" not in navigation_report:
        raise ValueError("expected an offline report and a navigation report")
    if offline_report.get("provenance") != navigation_report.get("provenance"):
        raise ValueError("offline and navigation provenance disagree")
    merged = _json_safe(offline_report)
    merged["section"] = "combined"
    merged["navigation"] = _json_safe(navigation_report["navigation"])
    return merged


def write_json(report: Mapping[str, Any], path: Path | str) -> Path:
    """Write a strict JSON report (non-finite numbers become null)."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_safe(report)
    for key in ("status", "not_experimental_data", "synthetic_sensor_windows",
                "not_real_robot_data", "provenance", "limitations"):
        if key not in payload:
            raise ValueError("report is missing required provenance key %r" % key)
    if payload.get("status") != "simulated":
        raise ValueError("report status must be 'simulated'")
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def _fmt(value: Any, digits: int = 5) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return ("%.*f" % (digits, number)) if math.isfinite(number) else "n/a"
    return str(value)


def _fmt_p(value: Any) -> str:
    """Render small p-values in scientific notation instead of 0.00000."""

    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "n/a"
    if 0.0 < number < 1.0e-4:
        return "%.2e" % number
    return _fmt(number, 5)


def _stat(stats: Mapping[str, Any], digits: int = 5) -> str:
    if not isinstance(stats, Mapping) or stats.get("mean") is None:
        return "n/a"
    se = stats.get("se")
    return "%.*f (SE %s, n=%s)" % (
        digits, float(stats["mean"]), _fmt(se, digits), stats.get("n")
    )


def _table(lines: List[str], header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    lines.append("| " + " | ".join(str(item) for item in header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    lines.append("")


def write_markdown(report: Mapping[str, Any], path: Path | str) -> Path:
    """Write the human-readable report: main tables plus honest conclusions."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    provenance = report.get("provenance", {})
    design = report.get("design", {})
    lines: List[str] = [
        "# Research model comparison (D-072/D-073)",
        "",
        "**Status: simulated (not experimental data).** All figures are produced "
        "by the deterministic TerrainGym and by training on synthetic windows; "
        "none come from hardware or the published paper.",
        "",
        "**Synthetic sensor windows: true. Not real robot data: true.**",
        "",
        "## Provenance",
        "",
        "- Source CSV SHA-256: `%s`"
        % provenance.get("source_csv_sha256", "n/a"),
        "- Dataset shapes: `%s`" % json.dumps(
            provenance.get("dataset_shapes", provenance.get("shapes", {})),
            sort_keys=True,
        ),
        "- Dataset schema version: %s" % _fmt(provenance.get("dataset_schema_version")),
        "- Exact research environment: `%s`" % json.dumps(
            provenance.get("environment", {}), sort_keys=True
        ),
        "- TFLite artifacts: offline deployment only, not in the navigation loop.",
        "",
        "## Protocol",
        "",
        design.get("offline_protocol", ""),
        "",
        design.get("navigation_protocol", ""),
        "",
        design.get("capacity_keys", ""),
        "",
        design.get("convergence_definition", ""),
        "",
        design.get("latency_definition", ""),
        "",
    ]

    offline = report.get("offline")
    if isinstance(offline, Mapping):
        lines.extend(["## Offline results (measured)", ""])
        lines.append("Seeds: %s; train windows: %s; test windows: %s; epoch budget: %s."
                     % (", ".join(str(s) for s in offline.get("seeds", [])),
                        offline.get("n_train", "n/a"), offline.get("n_test", "n/a"),
                        offline.get("epoch_budget", "n/a")))
        lines.append("")
        rows = []
        by_model = offline.get("aggregates", {}).get("by_model", {})
        for name in MODEL_NAMES:
            group = by_model.get(name, {})
            overall = group.get("overall", {})
            best_models = offline.get("best_models", {})
            winner = best_models.get(name, {})
            config = winner.get("config", {})
            rows.append([
                name,
                "h=%s/u=%s/lr=%s" % (
                    config.get("hidden_size", "n/a"), config.get("units", "n/a"),
                    _fmt(winner.get("learning_rate"), 6),
                ),
                group.get("n_runs", "n/a"),
                _stat(overall.get("best_test_mse")),
                _stat(overall.get("best_test_mae")),
                _stat(overall.get("last_test_mse")),
                _stat(group.get("latency_mean_ms_per_window")),
                _fmt(overall.get("parameters", {}).get("mean"), 0),
                _fmt(overall.get("epochs_to_best_threshold", {}).get("mean"), 1),
            ])
        _table(lines, ["model", "best config", "runs", "best test MSE",
                       "best test MAE", "last test MSE", "ms/window",
                       "params", "epochs to threshold"], rows)

        guard_runs = [
            row for row in offline.get("runs", [])
            if row.get("model") in ("ltc_ncp", "cfc")
        ]
        guard_passed = [
            row for row in guard_runs if row.get("guard_passed") is True
        ]
        guard_modules = sorted({
            str(row.get("cell_module")) for row in guard_passed
            if row.get("cell_module")
        })
        lines.append(
            "- Official ncps guard: %d/%d continuous-time runs passed "
            "(cell modules: %s)."
            % (len(guard_passed), len(guard_runs),
               ", ".join(guard_modules) if guard_modules else "n/a")
        )
        lines.append("")

        reference = offline.get("reference", {})
        if isinstance(reference, Mapping) and reference.get("test_mse") is not None:
            reference_mse = float(reference["test_mse"])
            means = {}
            for name in MODEL_NAMES:
                stats = by_model.get(name, {}).get("overall", {}).get(
                    "best_test_mse", {}
                )
                if stats.get("mean") is not None:
                    means[name] = float(stats["mean"])
            better = [name for name, value in means.items() if reference_mse < value]
            worse = [name for name, value in means.items() if reference_mse > value]
            lines.append(
                "Trained NumPy reference hold-out MSE: %s." % _fmt(reference_mse)
            )
            if better or worse:
                lines.append(
                    "Against the torch models' mean best test MSE, the trained NumPy "
                    "reference is **LOWER (better)** than %s and **HIGHER (worse)** "
                    "than %s. This is a measured comparison on this sweep, not a "
                    "claim that it is worse than every torch model."
                    % (
                        ", ".join(
                            "%s (%s)" % (name, _fmt(means[name])) for name in better
                        ) or "none",
                        ", ".join(
                            "%s (%s)" % (name, _fmt(means[name])) for name in worse
                        ) or "none",
                    )
                )
            lines.append("")

    navigation = report.get("navigation")
    if isinstance(navigation, Mapping):
        lines.extend(["## Navigation results (measured, paired)", ""])
        lines.append("Families: %s; hazards: %s; seeds: %s; max steps: %s."
                     % (", ".join(str(f) for f in navigation.get("families", [])),
                        ", ".join(_fmt(h) for h in (navigation.get("hazards") or [])),
                        ", ".join(str(s) for s in navigation.get("seeds", [])),
                        navigation.get("max_steps", "n/a")))
        lines.append("")
        reference = navigation.get("reference", {})
        lines.append("`%s` is the repository's NumPy adaptive controller, TRAINED "
                     "on the same train windows with the same epoch budget "
                     "(checkpoint: `%s`, seed %s). EVERY method receives the same "
                     "rolling 8-step sensor history; the NumPy control uses "
                     "`NumpyRollingPredictor`/`NumpyLTCNet.predict` and the torch "
                     "models use `RollingWindowPredictor`/`predict_windows`. Every "
                     "method used `TerrainGym.step(action=None)` on identical cells "
                     "and received no privileged terrain data. No untrained "
                     "gym-default model is used as a control."
                     % (REFERENCE_METHOD,
                        reference.get("checkpoint_path", "in-memory"),
                        reference.get("checkpoint_seed", "n/a")))
        lines.append("")
        lines.append("**Remaining asymmetry (disclosed):** %s"
                     % design.get("remaining_asymmetry", "n/a"))
        lines.append("")
        nav_rows = []
        by_method = navigation.get("aggregates", {}).get("by_method", {})
        for method in METHOD_ORDER:
            scope = by_method.get(method, {}).get("overall", {})
            nav_rows.append([
                method,
                scope.get("success", {}).get("n", "n/a"),
                _stat(scope.get("success")),
                _stat(scope.get("spl")),
                _stat(scope.get("collisions")),
                _stat(scope.get("energy_j")),
                _stat(scope.get("tipped")),
                _stat(scope.get("steps")),
            ])
        _table(lines, ["method", "n", "success", "SPL", "collisions",
                       "energy_j", "tipped", "steps"], nav_rows)

        lines.append("### Paired comparisons: model minus NumPy reference")
        lines.append("")
        pair_rows = []
        for name in MODEL_NAMES:
            paired = navigation.get("paired_vs_reference", {}).get(name, {})
            for metric in ("success", "spl", "collisions", "energy_j"):
                stats = paired.get(metric, {})
                pair_rows.append([
                    name, metric, stats.get("n_pairs", "n/a"),
                    _fmt(stats.get("mean_difference")),
                    "%s / %s" % (stats.get("n_positive", "n/a"),
                                 stats.get("n_negative", "n/a")),
                    _fmt_p(stats.get("sign_test_p")) if stats.get("computable") else "n/a",
                    stats.get("note", ""),
                ])
        _table(lines, ["model", "metric", "pairs", "mean diff", "+/-",
                       "p (sign)", "note"], pair_rows)

    lines.extend([
        "## What these numbers support",
        "",
        "- A reproducible, paired within-simulator comparison of the five "
        "research models and the NumPy reference on the stated cells, with "
        "per-run/per-episode rows from which every aggregate can be recomputed.",
        "- Measured hold-out losses, parameter counts and CPU prediction latency "
        "for the supplied grid points, with the epoch curves included in JSON.",
        "",
        "## What these numbers do not support",
        "",
        "- No claim that synthetic-window accuracy implies real-world or "
        "real-robot superiority; the targets are PEND-GDIS hazards attached "
        "to synthetic sensor windows.",
        "- No hardware, field-trial, experimental or paper-performance claim: "
        "status is `simulated` and the data are explicitly not experimental.",
        "- No TFLite result: those artifacts are not in the control loop, and "
        "no TFLite latency or navigation figure is reported here.",
        "- No significance where `p (sign)` is `n/a`: the test was withheld, "
        "never imputed. Small samples give low power and no multiplicity "
        "correction is applied.",
        "- No attribution of a navigation gap to architecture alone: all "
        "methods share the same controller and sensors, but their trained "
        "weights come from one synthetic hold-out split and one grid point.",
        "- No unbiased generalization estimate from the headline MSE: config "
        "selection used mean test MSE over seeds and the best MSE is the minimum "
        "over epochs on that same held-out set, so it is optimistically biased.",
        "",
        "## Limitations",
        "",
    ])
    for note in report.get("limitations", []):
        lines.append("- %s" % note)
    lines.append("")
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: sweep, select winners, navigate, write strict reports."""

    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--X", default="runs/tf_training/X_norm.npy")
    parser.add_argument("--y", default="runs/tf_training/y_norm.npy")
    parser.add_argument("--out", default="runs/model_research")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seeds", default="11,12,13",
                        help="comma-separated offline seeds (at least three)")
    parser.add_argument("--nav-seeds", default="101,102,103",
                        help="comma-separated navigation seeds (at least two)")
    parser.add_argument("--families", default="hills,rubble,soil")
    parser.add_argument("--hazards", default="0,0.5,1")
    parser.add_argument("--max-steps", type=int, default=1800)
    parser.add_argument("--checkpoints", default=None,
                        help="directory for best-model state_dict files")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[3]
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    X = np.load(str(Path(args.X) if Path(args.X).is_absolute() else root / args.X))
    y = np.load(str(Path(args.y) if Path(args.y).is_absolute() else root / args.y))
    offline_seeds = validate_seeds(
        [int(item) for item in args.seeds.split(",")], DEFAULT_MIN_SEEDS, "offline seeds"
    )
    nav_seeds = validate_seeds(
        [int(item) for item in args.nav_seeds.split(",")], 2, "navigation seeds"
    )
    checkpoint_dir = Path(args.checkpoints) if args.checkpoints else out / "checkpoints"
    harness = ModelComparison(
        epochs=args.epochs, checkpoint_dir=checkpoint_dir, root=root
    )
    offline = harness.run_offline(X, y, offline_seeds, default_grid())
    winners = select_best_models(offline)
    navigation = harness.run_navigation(
        winners,
        families=[item for item in args.families.split(",")],
        hazards=[float(item) for item in args.hazards.split(",")],
        seeds=nav_seeds,
        max_steps=args.max_steps,
        reference_checkpoint=offline["offline"]["reference"],
    )
    combined = merge_reports(offline, navigation)
    out.mkdir(parents=True, exist_ok=True)
    write_json(combined, out / "model_compare.json")
    write_markdown(combined, out / "model_compare.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
