"""Hot-swappable model programs with one explicit output contract.

"Model program" here = anything that, given context, returns a `RobotCommand`.
It can be a scalar neural model, a classical controller, Govind's pushed model,
or your own callable — as long as it fills the same fields. **ROS does not
understand meaning; this contract defines it once, in code, for every backend.**

Hot-swappable means: pick a backend by NAME at runtime (`registry.create(...)`),
no rewiring. Default registry ships:

  * `liquid`   — my genuine LTC (`core.liquid.LiquidTimeConstantNetwork`)
                 via `LiquidCommandAdapter`.
  * `numpy`    — `NumpyLTCNet` (this repo) scalar -> `CommandMapper`.
  * `govind`   — honest alias for Govind's PUSHED work. Govind pushed MULTIPLE
                 models; `govind` alone is NOT sufficient. On
                 `feature/ltc-performance-improvement` @ e86f37b (MERGED on
                 `feature/adaptive-mpc-terrain`; model changes from a13e8e2 +
                 generated paper images e86f37b; not a claim he endorses this
                 MPC layer) you get: `NumpyLTCNet` + FIXED-TAU `LTCLayer`
                 (`b3=0.50`, stateful; NOT genuine LTC; scalar `.predict`;
                 `govind`/`govind_numpy`), Keras `LTCLayer` + `.keras`/TFLite
                 (NOT updated on his branch; `govind_keras`), `StaticLTCBaseline`
                 (`static_ltc_no_adaptation`; `govind_static_ltc`), AND his
                 branch inherits Wave-7 `models.research_models.RESEARCH_MODELS`:
                 `ltc_ncp` (OFFICIAL ncps ODE-LTC + AutoNCP; genuinely liquid,
                 NOT his fixed-tau layer), `cfc`, `lstm`, `gru`, `rnn`
                 (`govind_ltc_ncp`,`govind_cfc`,`govind_lstm`,`govind_gru`,
                 `govind_rnn`; need torch+ncps `.venv-research`, his branch).
                 NOT hardware-validated; NOT claimed to outperform.
  * `dwa`      — `baselines.classical.DWABaseline` (Fox/Burgard/Thrun 1997,
                 `dwa_dynamic_window`); classical, NOT trained; emits
                 (speed, steering), not a [0,1] scalar (`y_*=None`); needs
                 `ctx.obs` (19-float) + `ctx.info`.
  * `callable` — any `fn(sequence) -> float` scalar model.

Every backend outputs the SAME `RobotCommand`. Safety is independent of the
model number: `safe` can always be forced false; nothing here certifies hardware
or implies `status=simulated`-cleared operation. NOT a claim of superiority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from ..baselines import DEFAULT_MAX_SPEED, DEFAULT_OMEGA_MAX
from ..baselines.classical import DWABaseline
from ..core.model import NumpyLTCNet
from .command_mapper import CommandMapper
from .liquid_command_adapter import LiquidCommandAdapter, RobotCommand
from .adaptive_mpc import AdaptiveMPCBackend

__all__ = [
    "BackendContext", "RobotBackend", "BackendRegistry", "default_registry",
    "LiquidBackend", "NumpyLTCBackend", "GovindLTCBackend", "CallableBackend",
    "BaselineBackend", "DWABackend", "ScalarFn",
    "TorchScalarBackend", "GovindResearchBackend", "KerasScalarBackend",
    "GOVIND_BRANCH", "GOVIND_RESEARCH_MODELS", "GOVIND_BRANCH_MODELS",
]

ScalarFn = Callable[[np.ndarray], float]

GOVIND_BRANCH = "feature/ltc-performance-improvement@e86f37b"
GOVIND_RESEARCH_MODELS = ("ltc_ncp", "cfc", "lstm", "gru", "rnn")  # models.research_models.RESEARCH_MODELS
GOVIND_BRANCH_MODELS = GOVIND_RESEARCH_MODELS + (
    "numpy_ltc_fixed_tau", "keras_ltc", "static_ltc_no_adaptation", "tflite",
)
DWA_CITATION = "Fox, Burgard & Thrun 1997, IEEE RAM 4(1):23-33 (dwa_dynamic_window)"


@dataclass
class BackendContext:
    """Inputs a backend may use. Scalar models use `sequence`; DWA uses obs/info."""

    sequence: Optional[np.ndarray] = None        # (T, input_dim) rolling window
    obs: Optional[np.ndarray] = None             # e.g. 19-float TerrainGym obs for DWA
    info: Optional[Mapping[str, Any]] = None     # whitelisted info for baselines
    obstacle_distance: Optional[float] = None
    safety_distance: float = 0.35
    max_speed: float = 0.55
    speed_scale: float = 1.0
    heading_correction: float = 0.0
    goal_active: bool = True
    extra_safe: bool = True
    kwargs: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RobotBackend(Protocol):
    """Uniform hot-swappable program."""

    name: str

    def reset(self, *args: Any, **kwargs: Any) -> None: ...
    def robot_command(self, ctx: BackendContext) -> RobotCommand: ...


def _unit_command_mapper(mapper: CommandMapper, y: float) -> Tuple[str, float]:
    return mapper.map(y), mapper.steering(y)


def _obstacle_clear(ctx: BackendContext) -> bool:
    return ctx.obstacle_distance is None or float(ctx.obstacle_distance) >= ctx.safety_distance


# --- scalar-model backends -------------------------------------------------

@dataclass
class LiquidBackend:
    """My genuine LTC + `LiquidCommandAdapter`."""

    adapter: LiquidCommandAdapter
    name: str = "liquid"
    kind: str = "genuine_liquid_time_constant"

    def reset(self, *args: Any, **kwargs: Any) -> None:
        self.adapter.model.reset()

    def robot_command(self, ctx: BackendContext) -> RobotCommand:
        assert ctx.sequence is not None, "LiquidBackend needs ctx.sequence (T, input_dim)"
        return self.adapter.robot_command(
            ctx.sequence,
            obstacle_distance=ctx.obstacle_distance,
            safety_distance=ctx.safety_distance,
            max_speed=ctx.max_speed,
            speed_scale=ctx.speed_scale,
            heading_correction=ctx.heading_correction,
            goal_active=ctx.goal_active,
            extra_safe=ctx.extra_safe,
        )

    @classmethod
    def build(cls, input_dim: int = 8, units: int = 16, seed: int = 0,
              output_mode: str = "tanh", trained: bool = False,
              unit_mode: str = "auto", safety_distance: float = 0.35,
              max_speed: float = 0.55, dt: float = 0.1, reversal: float = 1.0) -> "LiquidBackend":
        from ..core.liquid import make_liquid_ltc
        model = make_liquid_ltc(input_dim, units, 1, seed=seed, output_mode=output_mode,
                                dt=dt, reversal=reversal)
        adapter = LiquidCommandAdapter(model, trained=trained, unit_mode=unit_mode,
                                       safety_distance=safety_distance, max_speed=max_speed)
        return cls(adapter=adapter)


@dataclass
class NumpyLTCBackend:
    """Scalar `NumpyLTCNet` (`.predict`) -> `CommandMapper`, independent safety."""

    model: Any
    mapper: CommandMapper = field(default_factory=CommandMapper)
    name: str = "numpy"
    kind: str = "numpy_ltc_scalar"
    trained: bool = False
    output_clip01: bool = True

    def reset(self, *args: Any, **kwargs: Any) -> None:
        if hasattr(self.model, "reset"):
            self.model.reset(*args, **kwargs)
        if hasattr(self.model, "hidden_state"):
            self.model.hidden_state = None

    def robot_command(self, ctx: BackendContext) -> RobotCommand:
        assert ctx.sequence is not None, f"{self.name} needs ctx.sequence"
        raw = float(np.asarray(self.model.predict(np.asarray(ctx.sequence, dtype=float))).reshape(-1)[0])
        if not np.isfinite(raw):
            raise ValueError("model produced non-finite output")
        y = float(np.clip(raw, 0.0, 1.0)) if self.output_clip01 else raw
        y = float(np.clip(y, 0.0, 1.0))
        command, steer = _unit_command_mapper(self.mapper, y)
        safe = bool(ctx.extra_safe and ctx.goal_active and _obstacle_clear(ctx))
        angular = float(np.clip(ctx.heading_correction + 0.4 * steer, -1.2, 1.2))
        linear = ctx.max_speed * ctx.speed_scale * max(0.2, 1.0 - abs(angular) * 0.4)
        if not safe:
            linear, angular = 0.0, 0.0
        return RobotCommand(
            command=command, steering=steer, y_unit=y, y_raw=raw,
            safe=safe, trained=self.trained, speed_scale=ctx.speed_scale,
            linear_x=float(linear), angular_z=float(angular),
        )


@dataclass
class GovindLTCBackend(NumpyLTCBackend):
    """Govind's PUSHED model, hot-swappable. NOT genuine LTC. Branch merged.

    Govind pushed `feature/ltc-performance-improvement` @ e86f37b (model changes
    a13e8e2 + paper images e86f37b). On his branch `NumpyLTCNet` keeps `.predict`
    (scalar) but uses a FIXED-TAU leaky tanh `LTCLayer`, `b3=0.50`, and adds
    stateful stepping; `LTCLayer` itself is not a [0,1] model. This wrapper only
    needs `.predict`. This does not mean he endorses my MPC; not hardware; no
    claim his models beat mine/DWA. Construct `model=<NumpyLTCNet or compatible>`.
    """

    name: str = "govind"
    kind: str = "govind_fixed_tau_numpy_ltc_NOT_genuine_liquid"
    source: str = GOVIND_BRANCH


def _scalar_rc(raw: float, mapper: CommandMapper, ctx: BackendContext, *, name: str,
               trained: bool, clip01: bool = True) -> RobotCommand:
    if not np.isfinite(raw):
        raise ValueError(f"{name} produced non-finite output")
    y = float(np.clip(raw, 0.0, 1.0)) if clip01 else float(raw)
    y = float(np.clip(y, 0.0, 1.0))
    command, steer = _unit_command_mapper(mapper, y)
    safe = bool(ctx.extra_safe and ctx.goal_active and _obstacle_clear(ctx))
    angular = float(np.clip(ctx.heading_correction + 0.4 * steer, -1.2, 1.2))
    linear = ctx.max_speed * ctx.speed_scale * max(0.2, 1.0 - abs(angular) * 0.4)
    if not safe:
        linear, angular = 0.0, 0.0
    return RobotCommand(command=command, steering=steer, y_unit=y, y_raw=float(raw),
                        safe=safe, trained=trained, speed_scale=ctx.speed_scale,
                        linear_x=float(linear), angular_z=float(angular))


@dataclass
class TorchScalarBackend:
    """torch/ncps research model -> scalar `RobotCommand` via `predict_windows`."""

    model: Any
    name: str = "torch_scalar"
    kind: str = "torch_scalar_research_model"
    trained: bool = False
    source: str = ""
    predict_windows_fn: Optional[Callable[[Any, np.ndarray], np.ndarray]] = None
    mapper: CommandMapper = field(default_factory=CommandMapper)

    def reset(self, *args: Any, **kwargs: Any) -> None:
        if hasattr(self.model, "reset"):
            self.model.reset(*args, **kwargs)

    def robot_command(self, ctx: BackendContext) -> RobotCommand:
        assert ctx.sequence is not None, f"{self.name} needs ctx.sequence (T,F)"
        seq = np.asarray(ctx.sequence, dtype=float)
        arr = seq[None, ...]                                   # (1, T, F) for predict_windows
        if self.predict_windows_fn is not None:
            out = self.predict_windows_fn(self.model, arr.astype(np.float32))
        else:
            from ..models.research_models import predict_windows  # lazy; needs torch+ncps
            out = predict_windows(self.model, arr.astype(np.float32))
        raw = float(np.asarray(out, dtype=float).reshape(-1)[0])
        return _scalar_rc(raw, self.mapper, ctx, name=self.name, trained=self.trained)


@dataclass
class GovindResearchBackend(TorchScalarBackend):
    """Govind's Wave-7 research models, hot-swappable. Branch merged; NOT claimed best.

    On `feature/ltc-performance-improvement`, `models.research_models` exposes
    `RESEARCH_MODELS` = `ltc_ncp`, `cfc`, `lstm`, `gru`, `rnn`. `ltc_ncp` is
    OFFICIAL `ncps.torch.LTC` ODE + AutoNCP (GENUINELY liquid; NOT Govind's
    fixed-tau `LTCLayer`); `cfc` official `ncps.torch.CfC`; `lstm/gru/rnn`
    ordinary PyTorch. Requires torch+ncps `.venv-research` on his branch. Pass
    an already-built `model`; not vendored; `trained=False` honest default.
    """

    name: str = "govind_research"
    kind: str = "govind_wave7_research_model"
    source: str = GOVIND_BRANCH


@dataclass
class KerasScalarBackend:
    """Keras `.predict` scalar model (e.g. Govind's `keras_model.LTCLayer` LTCNN).

    NOTE: on Govind's branch Keras `LTCLayer` is NOT updated to his new
    fixed-tau/`b3=0.50` NumPy dynamics (train/serve mismatch; issue #2). Batches
    `(1, T, F)`. `kind` honest.
    """

    model: Any
    name: str = "keras_scalar"
    kind: str = "keras_scalar_NOT_verified_train_serve_match"
    trained: bool = False
    source: str = ""
    mapper: CommandMapper = field(default_factory=CommandMapper)

    def reset(self, *args: Any, **kwargs: Any) -> None:
        pass

    def robot_command(self, ctx: BackendContext) -> RobotCommand:
        assert ctx.sequence is not None, f"{self.name} needs ctx.sequence"
        seq = np.asarray(ctx.sequence, dtype=float)[None, ...]
        out = self.model.predict(seq, verbose=0) if self._accepts_verbose() else self.model.predict(seq)
        raw = float(np.asarray(out, dtype=float).reshape(-1)[0])
        return _scalar_rc(raw, self.mapper, ctx, name=self.name, trained=self.trained)

    def _accepts_verbose(self) -> bool:
        return True


@dataclass
class CallableBackend:
    """Wrap any `fn(sequence) -> float` scalar model program."""

    fn: ScalarFn
    mapper: CommandMapper = field(default_factory=CommandMapper)
    name: str = "callable"
    kind: str = "scalar_callable"
    trained: bool = False

    def reset(self, *args: Any, **kwargs: Any) -> None:
        reset = getattr(self.fn, "reset", None)
        if callable(reset):
            reset(*args, **kwargs)

    def robot_command(self, ctx: BackendContext) -> RobotCommand:
        assert ctx.sequence is not None, "CallableBackend needs ctx.sequence"
        raw = float(self.fn(np.asarray(ctx.sequence, dtype=float)))
        if not np.isfinite(raw):
            raise ValueError("callable produced non-finite output")
        y = float(np.clip(raw, 0.0, 1.0))
        command, steer = _unit_command_mapper(self.mapper, y)
        safe = bool(ctx.extra_safe and ctx.goal_active and _obstacle_clear(ctx))
        angular = float(np.clip(ctx.heading_correction + 0.4 * steer, -1.2, 1.2))
        linear = ctx.max_speed * ctx.speed_scale * max(0.2, 1.0 - abs(angular) * 0.4)
        if not safe:
            linear, angular = 0.0, 0.0
        return RobotCommand(command=command, steering=steer, y_unit=y, y_raw=raw,
                            safe=safe, trained=self.trained, speed_scale=ctx.speed_scale,
                            linear_x=float(linear), angular_z=float(angular))


# --- classical controller backend (DWA) -----------------------------------

@dataclass
class BaselineBackend:
    """Wrap `baselines.Baseline.act(obs, info) -> (speed, steering)`."""

    baseline: Any
    name: str = "baseline"
    kind: str = "classical_baseline"
    trained: bool = False
    omega_max: float = DEFAULT_OMEGA_MAX
    max_speed: float = DEFAULT_MAX_SPEED

    def reset(self, *args: Any, **kwargs: Any) -> None:
        self.baseline.reset(*args, **kwargs)

    def robot_command(self, ctx: BackendContext) -> RobotCommand:
        obs = ctx.obs if ctx.obs is not None else ctx.sequence
        speed, steering = self.baseline.act(obs, ctx.info)
        speed = float(speed); steering = float(steering)
        if steering < -0.1:
            command = "left"
        elif steering > 0.1:
            command = "right"
        else:
            command = "forward"
        safe = bool(ctx.extra_safe and ctx.goal_active and _obstacle_clear(ctx))
        angular = float(np.clip(steering * self.omega_max, -1.2, 1.2))
        linear = speed * ctx.speed_scale
        if not safe:
            linear, angular = 0.0, 0.0
        return RobotCommand(
            command=command, steering=steering, y_unit=None, y_raw=None,
            safe=safe, trained=self.trained, speed_scale=ctx.speed_scale,
            linear_x=float(linear), angular_z=float(angular),
        )


class DWABackend(BaselineBackend):
    """Dynamic Window Approach (`DWABaseline`, `dwa_dynamic_window`)."""

    kind: str = "classical_dynamic_window_NOT_trained"
    citation: str = DWA_CITATION

    def __init__(self, max_speed: float = DEFAULT_MAX_SPEED, **kw):
        omega_max = kw.pop("omega_max", DEFAULT_OMEGA_MAX)
        super().__init__(
            baseline=DWABaseline(max_speed=max_speed, omega_max=omega_max, **kw),
            name="dwa",
            kind=self.kind,
            trained=False,
            omega_max=omega_max,
            max_speed=max_speed,
        )


# --- registry: hot-swappable by name --------------------------------------

@dataclass
class BackendRegistry:
    factories: Dict[str, Callable[..., RobotBackend]] = field(default_factory=dict)

    def register(self, name: str, factory: Callable[..., RobotBackend]) -> None:
        if not name:
            raise ValueError("name required")
        self.factories[name] = factory

    def names(self) -> Tuple[str, ...]:
        return tuple(sorted(self.factories))

    def create(self, name: str, **kwargs: Any) -> RobotBackend:
        if name not in self.factories:
            raise KeyError(f"unknown backend {name!r}; known={self.names()}")
        return self.factories[name](**kwargs)

    def swap(self, name: str, **kwargs: Any) -> RobotBackend:
        """Alias for create() — explicit hot-swap."""

        return self.create(name, **kwargs)


def default_registry() -> BackendRegistry:
    reg = BackendRegistry()
    reg.register("liquid", LiquidBackend.build)
    reg.register("numpy", NumpyLTCBackend)
    reg.register("dwa", DWABackend)
    reg.register("callable", CallableBackend)
    reg.register("mpc", AdaptiveMPCBackend)             # slip-aware adaptive MPC
    reg.register("adaptive_mpc", AdaptiveMPCBackend)

    # Govind pushed MULTIPLE models; `govind` alone is not sufficient.
    reg.register("govind", GovindLTCBackend)                 # alias: his NumpyLTCNet `.predict`
    reg.register("govind_numpy", GovindLTCBackend)
    reg.register("govind_keras", KerasScalarBackend)         # keras LTCLayer; not updated on his branch
    reg.register("govind_research", GovindResearchBackend)   # one of Wave-7 research models
    for _m in GOVIND_RESEARCH_MODELS:                        # ltc_ncp, cfc, lstm, gru, rnn
        _name = _m
        reg.register(
            f"govind_{_name}",
            (lambda name: (lambda **kw: GovindResearchBackend(name=f"govind_{name}", **kw)))(_name),
        )

    def _static_ltc(**kw):
        from ..baselines.static_ltc import StaticLTCBaseline
        return BaselineBackend(baseline=StaticLTCBaseline(), name="govind_static_ltc",
                               kind="govind_static_ltc_no_adaptation_NOT_trained", **kw)

    reg.register("govind_static_ltc", _static_ltc)           # static_ltc_no_adaptation
    return reg


def make_scalar_callable(fn: ScalarFn, *, name: str = "callable", **kw) -> CallableBackend:
    return CallableBackend(fn=fn, name=name, **kw)
