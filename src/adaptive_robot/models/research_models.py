"""Wrappers for genuine continuous-time models from the official ``ncps`` library.

The two continuous-time wrappers are real ``ncps`` models, not reimplementations:

* ``ltc_ncp`` uses ``ncps.torch.LTC`` with a sparse ``ncps.wirings.AutoNCP``
  neural-circuit-policy wiring.  This is the liquid time-constant ODE model
  with input-dependent time constants, integrated by the official cell.
* ``cfc`` uses ``ncps.torch.CfC``, the closed-form continuous-time
  approximation from the same library.

They are NOT the repository's simplified discrete ``adaptive_robot.core.ltc``
layer.  ``lstm``, ``gru`` and ``rnn`` are ordinary PyTorch controls.  No SHMS
optimisation and no paper biases are present in any wrapper here.

PyTorch and ``ncps`` are optional dependencies and are imported lazily.  This
module imports cleanly on Python 3.14 where they are absent; torch-dependent
calls raise a RuntimeError pointing at ``.venv-research`` (Python 3.13, CPU
torch + ncps).
"""

from __future__ import annotations

import importlib
import importlib.util
import random
from functools import lru_cache
from typing import Any, Callable, Dict

import numpy as np

__all__ = [
    "TORCH_AVAILABLE",
    "NCPS_AVAILABLE",
    "DEFAULT_CONFIG",
    "RESEARCH_MODELS",
    "build_model",
    "predict_windows",
    "parameter_count",
]


DEFAULT_CONFIG: Dict[str, Any] = {
    "input_size": 8,
    "hidden_size": 16,
    "units": 8,
    "seed": 0,
    "return_sequences": False,
}


def _has_module(name: str) -> bool:
    """Return True when a top-level module is discoverable, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - defensive for odd hosts
        return False


TORCH_AVAILABLE = _has_module("torch")
"""True when PyTorch can be found; the real import still happens lazily."""

NCPS_AVAILABLE = _has_module("ncps")
"""True when the official ``ncps`` package can be found."""


_TORCH_HINT = (
    "Research models require the research environment: activate .venv-research "
    "(Python 3.13 with CPU torch 2.15.0+cpu and ncps). "
    "The default Python 3.14 test suite intentionally has no torch."
)
_NCPS_HINT = (
    "The official 'ncps' library is required for the LTC/NCP and CfC models: "
    "activate .venv-research (Python 3.13 with CPU torch 2.15.0+cpu and ncps). "
    "This is not adaptive_robot.core.ltc, which is a simplified discrete layer."
)


def _require_torch() -> None:
    """Fail early with an actionable message when torch is unavailable."""
    if not TORCH_AVAILABLE:
        raise RuntimeError(_TORCH_HINT)


def _require_ncps() -> None:
    """Fail early with an actionable message when the official ncps is unavailable."""
    if not NCPS_AVAILABLE:
        raise RuntimeError(_NCPS_HINT)


def _import_torch() -> Any:
    _require_torch()
    return importlib.import_module("torch")


def _ncps_ltc_api() -> tuple[Any, Any]:
    """Import the official LTC sequence wrapper and AutoNCP wiring lazily."""
    _require_ncps()
    from ncps.torch import LTC
    from ncps.wirings import AutoNCP

    return LTC, AutoNCP


def _ncps_cfc_api() -> Any:
    """Import the official CfC sequence wrapper lazily."""
    _require_ncps()
    from ncps.torch import CfC

    return CfC


def _autoncp(AutoNCP: Any, input_size: int, hidden_size: int, seed: int) -> Any:
    """Build a sparse AutoNCP wiring with one motor (output) neuron.

    Published ncps releases expose this class either as ``AutoNCP(sensory,
    motor)`` or as ``AutoNCP(units, output_size)``.  The verified sensory/motor
    form is tried first; the units/output_size form is the compatibility path
    for the release installed in ``.venv-research``.  Both are official ncps
    wirings and both produce a single output neuron, so the LTC sequence
    wrapper returns ``(batch, 1)``.
    """
    try:
        return AutoNCP(sensory=input_size, motor=1, seed=seed)
    except TypeError:
        total_units = max(int(hidden_size), input_size + 2, 4)
        return AutoNCP(units=total_units, output_size=1, seed=seed)


def _seed_everything(seed: int) -> None:
    """Seed torch, NumPy and stdlib RNGs so a config reproduces its weights."""
    torch = _import_torch()
    value = int(seed)
    torch.manual_seed(value)
    np.random.seed(value % (2**32))
    random.seed(value)


def _normalize_config(config: Dict[str, Any] | None) -> Dict[str, Any]:
    """Validate a config dict and fill defaults from ``DEFAULT_CONFIG``."""
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise TypeError("config must be a dict or None")
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config)
    if bool(cfg["return_sequences"]):
        raise ValueError(
            "research_models wrappers always reduce to the last time step and "
            "return (batch, 1); set return_sequences=False"
        )
    for key in ("input_size", "hidden_size", "units"):
        cfg[key] = int(cfg[key])
        if cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    cfg["seed"] = int(cfg["seed"])
    return cfg


@lru_cache(maxsize=1)
def _classes() -> Dict[str, Any]:
    """Create the nn.Module subclasses on first torch-backed use.

    Defining them inside a cached factory keeps ``import research_models`` free
    of any torch import while still giving each model a normal, picklable
    torch module instance after the first call.
    """
    torch = _import_torch()
    nn = torch.nn

    class LTCNCPModel(nn.Module):
        """Official ncps LTC ODE (input-dependent time constants) + sparse AutoNCP.

        This is the genuine continuous-time cell from ``ncps``, NOT the repo's
        simplified discrete ``adaptive_robot.core.ltc`` layer.  No SHMS and no
        paper biases are applied.
        """

        def __init__(self, config: Dict[str, Any] | None = None):
            super().__init__()
            cfg = _normalize_config(config)
            _seed_everything(cfg["seed"])
            LTC, AutoNCP = _ncps_ltc_api()
            wiring = _autoncp(AutoNCP, cfg["input_size"], cfg["hidden_size"], cfg["seed"])
            self.rnn = LTC(
                input_size=cfg["input_size"],
                units=wiring,
                return_sequences=False,
                batch_first=True,
            )
            self.readout = nn.Linear(1, 1)

        def forward(self, x: Any) -> Any:
            # ncps sequence wrappers return (last_output, states).
            output, _ = self.rnn(x)
            return self.readout(output)

    class CfCModel(nn.Module):
        """Official ncps CfC closed-form continuous-time approximation.

        Genuine ``ncps`` model, NOT the repo's simplified discrete
        ``adaptive_robot.core.ltc`` layer.  No SHMS and no paper biases.
        """

        def __init__(self, config: Dict[str, Any] | None = None):
            super().__init__()
            cfg = _normalize_config(config)
            _seed_everything(cfg["seed"])
            CfC = _ncps_cfc_api()
            self.rnn = CfC(
                input_size=cfg["input_size"],
                units=cfg["units"],
                return_sequences=False,
                batch_first=True,
            )
            self.readout = nn.Linear(cfg["units"], 1)

        def forward(self, x: Any) -> Any:
            output, _ = self.rnn(x)
            return self.readout(output)

    class LSTMModel(nn.Module):
        """Standard torch LSTM control with a last-step linear readout."""

        def __init__(self, config: Dict[str, Any] | None = None):
            super().__init__()
            cfg = _normalize_config(config)
            _seed_everything(cfg["seed"])
            self.rnn = nn.LSTM(
                input_size=cfg["input_size"],
                hidden_size=cfg["hidden_size"],
                batch_first=True,
            )
            self.readout = nn.Linear(cfg["hidden_size"], 1)

        def forward(self, x: Any) -> Any:
            sequence, _ = self.rnn(x)
            return self.readout(sequence[:, -1, :])

    class GRUModel(nn.Module):
        """Standard torch GRU control with a last-step linear readout."""

        def __init__(self, config: Dict[str, Any] | None = None):
            super().__init__()
            cfg = _normalize_config(config)
            _seed_everything(cfg["seed"])
            self.rnn = nn.GRU(
                input_size=cfg["input_size"],
                hidden_size=cfg["hidden_size"],
                batch_first=True,
            )
            self.readout = nn.Linear(cfg["hidden_size"], 1)

        def forward(self, x: Any) -> Any:
            sequence, _ = self.rnn(x)
            return self.readout(sequence[:, -1, :])

    class RNNModel(nn.Module):
        """Standard torch vanilla tanh RNN control with a last-step readout."""

        def __init__(self, config: Dict[str, Any] | None = None):
            super().__init__()
            cfg = _normalize_config(config)
            _seed_everything(cfg["seed"])
            self.rnn = nn.RNN(
                input_size=cfg["input_size"],
                hidden_size=cfg["hidden_size"],
                batch_first=True,
            )
            self.readout = nn.Linear(cfg["hidden_size"], 1)

        def forward(self, x: Any) -> Any:
            sequence, _ = self.rnn(x)
            return self.readout(sequence[:, -1, :])

    return {
        "ltc_ncp": LTCNCPModel,
        "cfc": CfCModel,
        "lstm": LSTMModel,
        "gru": GRUModel,
        "rnn": RNNModel,
    }


def _build_ltc_ncp(config: Dict[str, Any] | None = None) -> Any:
    """Build the official ncps LTC + AutoNCP model."""
    return _classes()["ltc_ncp"](config)


def _build_cfc(config: Dict[str, Any] | None = None) -> Any:
    """Build the official ncps CfC model."""
    return _classes()["cfc"](config)


def _build_lstm(config: Dict[str, Any] | None = None) -> Any:
    """Build the torch LSTM control."""
    return _classes()["lstm"](config)


def _build_gru(config: Dict[str, Any] | None = None) -> Any:
    """Build the torch GRU control."""
    return _classes()["gru"](config)


def _build_rnn(config: Dict[str, Any] | None = None) -> Any:
    """Build the torch vanilla RNN control."""
    return _classes()["rnn"](config)


RESEARCH_MODELS: Dict[str, Callable[[Dict[str, Any] | None], Any]] = {
    "ltc_ncp": _build_ltc_ncp,
    "cfc": _build_cfc,
    "lstm": _build_lstm,
    "gru": _build_gru,
    "rnn": _build_rnn,
}
"""The five research models, keyed by the names used by the comparison harness."""


def build_model(name: str, config: Dict[str, Any] | None = None) -> Any:
    """Build one research model by name from a config dict.

    Supported config keys are ``input_size``, ``hidden_size``, ``units``,
    ``seed`` and ``return_sequences`` (only False is supported because every
    wrapper returns ``(batch, 1)``).  Configs are seeded deterministically.

    The continuous-time models come from the official ``ncps`` library (LTC
    ODE with input-dependent time constants and an AutoNCP wiring; CfC closed
    form approximation), not from ``adaptive_robot.core.ltc``.  ``lstm``,
    ``gru`` and ``rnn`` are standard controls.  No SHMS and no paper biases.
    """
    if name not in RESEARCH_MODELS:
        raise ValueError(
            f"Unknown research model {name!r}; expected one of {sorted(RESEARCH_MODELS)}"
        )
    _require_torch()
    if name in ("ltc_ncp", "cfc"):
        _require_ncps()
    return RESEARCH_MODELS[name](config)


def predict_windows(model: Any, X: np.ndarray) -> np.ndarray:
    """Predict from a NumPy array of shape ``(N, T, F)`` and return shape ``(N,)``.

    Inference runs under ``torch.no_grad()`` and the result is a finite NumPy
    array.  The model is restored to its original training mode afterwards.
    Requires the ``.venv-research`` environment when torch is absent.
    """
    torch = _import_torch()
    array = np.asarray(X, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError(f"X must have shape (N, T, F), got {array.shape}")
    if array.shape[1] < 1:
        raise ValueError("X must contain at least one time step")
    if array.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(array))
            result = model(tensor)
            if isinstance(result, (tuple, list)):
                result = result[0]
            values = result.detach().cpu().numpy()
    finally:
        if was_training:
            model.train()

    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.shape[0] != array.shape[0]:
        raise RuntimeError(
            f"model returned {values.shape[0]} predictions for {array.shape[0]} windows"
        )
    if not np.all(np.isfinite(values)):
        raise RuntimeError("model returned non-finite predictions")
    return values


def parameter_count(model: Any) -> int:
    """Return the real number of trainable-plus-buffer-independent parameters.

    Uses ``sum(p.numel() for p in model.parameters())`` on the torch module.
    Requires the ``.venv-research`` environment when torch is absent.
    """
    torch = _import_torch()
    if not isinstance(model, torch.nn.Module):
        raise TypeError("parameter_count expects a torch.nn.Module")
    return sum(int(p.numel()) for p in model.parameters())
