"""Make a genuine LTC's raw output *meaningful* to robot software — in code.

Important honesty point: **ROS 2 does not "understand" a number.** A `Float32`
topic carries bits; it has no semantics. What this module does is DEFINE the
semantics in code so nothing downstream has to guess:

  * WHAT the scalar is: `output_index`, `use_last_step`, `unit_mode`, `clamp`.
  * WHAT output range robot control needs: a `y_unit` in [0,1] (Eq.18 input).
  * WHAT it maps to: `left` / `forward` / `right` via `CommandMapper`
    (alpha=0.40, beta=0.60 by default), plus continuous `steering` in [-1,1].
  * WHAT safety does: independent `safe` flag + stop + speed scaling; safety is
    NOT derived from the model number and can always force a safe stop.

This adapter does **not** train the model, does **not** certify it, and does
**not** make a real robot safe. `trained=False` by default and is recorded on
every `RobotCommand`; an untrained random liquid reservoir must not drive
hardware. The repo's ROS2 node uses `NumpyLTCNet`; this class lets you use my
`LiquidTimeConstantNetwork` (`core.liquid`) instead, but you must train the
output to a real target in [0,1] and validate safety separately. Nothing here
is `status=simulated`-cleared for real hardware.

ROS-neutral on purpose: no `rclpy` import. The ROS node converts `RobotCommand`
to `geometry_msgs/Twist`, `std_msgs/Float32`, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..core.liquid import LiquidTimeConstantNetwork
from .command_mapper import CommandMapper

# Explicit semantic of the scalar produced on the ROS `/adaptive/y_pred` topic.
Y_UNIT_SEMANTIC = "y_unit in [0,1]; 0.4/0.6 -> left/forward/right (paper Eq.18)"

UNIT_MODES = {"auto", "clip01", "tanh01", "sigmoid", "raw"}


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))


@dataclass(frozen=True)
class RobotCommand:
    """ROS-neutral, fully-specified command derived from the LTC scalar."""

    command: str            # "left" | "forward" | "right"   (COMMANDS)
    steering: float         # continuous steering in [-1,1]
    y_unit: Optional[float]      # scalar in [0,1] fed to CommandMapper (Eq.18); None for non-scalar programs (e.g. DWA)
    y_raw: Optional[float]       # raw model output (unbounded; NOT itself a command); None for non-scalar programs
    safe: bool              # independent safety verdict; model cannot set this
    trained: bool           # honest flag: was the readout trained?
    speed_scale: float      # 1.0 normally, <1.0 near obstacles
    linear_x: float         # suggested Twist.linear.x  (0.0 if not safe)
    angular_z: float        # suggested Twist.angular.z (0.0 if not safe)
    semantic: str = Y_UNIT_SEMANTIC


@dataclass
class LiquidCommandAdapter:
    """Bridge `LiquidTimeConstantNetwork` output -> explicit robot semantics."""

    model: LiquidTimeConstantNetwork
    mapper: CommandMapper = None  # type: ignore[assignment]
    output_index: int = 0
    use_last_step: bool = True
    unit_mode: str = "auto"        # auto|clip01|tanh01|sigmoid|raw
    clamp: bool = True
    trained: bool = False          # honest default; user sets True only if actually trained
    safety_distance: float = 0.35
    max_speed: float = 0.55

    def __post_init__(self) -> None:
        if self.mapper is None:
            self.mapper = CommandMapper()
        if self.unit_mode not in UNIT_MODES:
            raise ValueError(f"unknown unit_mode {self.unit_mode!r}")
        if self.output_index < 0 or self.output_index >= self.model.output_dim:
            raise ValueError("output_index out of range for model.output_dim")
        if self.safety_distance < 0.0:
            raise ValueError("safety_distance must be >= 0")
        if self.max_speed < 0.0:
            raise ValueError("max_speed must be >= 0")

    # -- scalar extraction --------------------------------------------------
    def raw(self, sequence: np.ndarray) -> float:
        """Raw float from the model; take last step (or first) and output_index."""

        seq = np.asarray(sequence, dtype=float)
        if seq.ndim != 2 or seq.shape[1] != self.model.cell.input_dim:
            raise ValueError(f"expected (T, {self.model.cell.input_dim}), got {seq.shape}")
        out = self.model.forward(seq, reset=True)            # (T, output_dim)
        if out.shape[0] == 0:
            raise ValueError("empty sequence")
        row = out[-1] if self.use_last_step else out[0]
        value = float(row[self.output_index])
        if not np.isfinite(value):
            raise ValueError("model produced non-finite output")
        return value

    # -- explicit semantics: raw float -> [0,1] robot control scalar ---------
    def to_unit_interval(self, raw: float) -> float:
        """Map raw LTC float to the [0,1] range `CommandMapper` expects."""

        r = float(raw)
        mode = self.unit_mode
        if mode == "auto":
            mode = "tanh01" if self.model.output_mode == "tanh" else "clip01"
        if mode == "tanh01":
            y = 0.5 * (r + 1.0)                 # tanh output [-1,1] -> [0,1]
        elif mode == "sigmoid":
            y = _sigmoid(r)                     # raw logit -> [0,1]
        elif mode == "raw":
            y = r                               # no remap
        else:                                   # clip01
            y = r                               # already-scaled [0,1]; clip below
        if self.clamp:
            y = float(np.clip(y, 0.0, 1.0))
        return y

    def y_unit(self, sequence: np.ndarray) -> float:
        return self.to_unit_interval(self.raw(sequence))

    # -- CommandMapper (paper Eq.18) ---------------------------------------
    def command(self, sequence: np.ndarray) -> str:
        return self.mapper.map(self.y_unit(sequence))

    def steering(self, sequence: np.ndarray) -> float:
        return self.mapper.steering(self.y_unit(sequence))

    # -- full ROS-neutral command with independent safety -------------------
    def robot_command(
        self,
        sequence: np.ndarray,
        *,
        obstacle_distance: Optional[float] = None,
        safety_distance: Optional[float] = None,
        max_speed: Optional[float] = None,
        speed_scale: float = 1.0,
        heading_correction: float = 0.0,
        goal_active: bool = True,
        extra_safe: bool = True,
    ) -> RobotCommand:
        """Produce a fully-specified, safe command.

        The model number NEVER sets `safe`. `extra_safe=False`, no goal, or an
        obstacle closer than `safety_distance` forces a safe stop. `safe` also
        requires `trained=True` for honest hardware use.
        """

        raw = self.raw(sequence)
        y = self.to_unit_interval(raw)
        command = self.mapper.map(y)
        steer = self.mapper.steering(y)

        sd = self.safety_distance if safety_distance is None else float(safety_distance)
        ms = self.max_speed if max_speed is None else float(max_speed)
        obstacle_clear = obstacle_distance is None or float(obstacle_distance) >= sd
        eff_speed_scale = float(speed_scale)
        if not obstacle_clear:
            eff_speed_scale = min(eff_speed_scale, 0.25)
        safe = bool(extra_safe and goal_active and obstacle_clear and self.trained)

        angular = float(np.clip(heading_correction + 0.4 * steer, -1.2, 1.2))
        linear = ms * eff_speed_scale * max(0.2, 1.0 - abs(angular) * 0.4)
        if not safe:
            linear, angular = 0.0, 0.0
        return RobotCommand(
            command=command,
            steering=steer,
            y_unit=y,
            y_raw=raw,
            safe=safe,
            trained=self.trained,
            speed_scale=eff_speed_scale,
            linear_x=float(linear),
            angular_z=float(angular),
        )
