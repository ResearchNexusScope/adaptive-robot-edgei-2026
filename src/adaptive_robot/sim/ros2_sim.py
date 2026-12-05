"""ROS 2-topic-shaped simulation harness for comparing controllers/LTC.

This is a **deterministic in-process simulator** wired to the same topic
contract used by the ROS 2 packages in `ros2/`. It reuses the repo's validated
`TerrainGym` (robot, sensors, terrain, A* path, safety layer) and the hot-swappable
`RobotBackend`s in `deploy.hot_swap`. It does **not** require Gazebo/rclpy and is
**not** a real robot. Every method receives the same 8-step rolling sensor
history and the same public observation/info; no oracle terrain is leaked.

Purpose: A/B test whether a model (LTC/CfC/GRU/LSTM/mpca/...) helps **path
tracking** (speed AND direction), not just offline prediction.

Official VEEROBOT facts are in the ROS 2 bridge docstring; the deterministic gym
uses the repo's legacy `wheel_base=0.32`, `SimConfig.max_speed=0.55`. Do not
claim this is the real robot geometry.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..baselines import APurePursuitBaseline, DWABaseline, StaticLTCBaseline, decode_observation
from ..config import ModelConfig, SimConfig
from ..core.model import NumpyLTCNet
from ..deploy.hot_swap import BackendContext, BaselineBackend, RobotBackend, default_registry
from .gym import TerrainGym

__all__ = [
    "TopicContract", "SimEvent", "SimBus", "RollingWindow", "SimScenario",
    "SimResult", "make_backend", "LtcSimHarness", "summarize",
]

# Topic names mirrored from `ros2/lyra_terrain_adaptive` and VEEROBOT Lyra.
TOPIC_CONTRACT: Dict[str, str] = {
    "nav_cmd_raw": "/cmd_vel_nav_raw",
    "nav_cmd": "/cmd_vel_nav",
    "final_cmd": "/cmd_vel",
    "odom": "/odom",
    "imu": "/imu/data_raw",
    "scan": "/scan",
    "wheel_rpm": "/wheel_rpm",
    "speed_limit": "/speed_limit",
    "terrain_prob": "/terrain/probabilities",
    "decision": "/terrain/decision",
}


@dataclass(frozen=True)
class TopicContract:
    topics: Mapping[str, str] = field(default_factory=lambda: TOPIC_CONTRACT)

    def topic(self, key: str) -> str:
        return self.topics[key]


@dataclass(frozen=True)
class SimEvent:
    step: int
    topic: str
    payload: Dict[str, Any]


class SimBus:
    """In-process pub/sub used by the harness; optional rclpy bridge elsewhere."""

    def __init__(self, contract: Optional[TopicContract] = None) -> None:
        self.contract = contract or TopicContract()
        self.events: List[SimEvent] = []

    def publish(self, topic_key: str, step: int, **payload: Any) -> None:
        self.events.append(SimEvent(step, self.contract.topic(topic_key), dict(payload)))

    def clear(self) -> None:
        self.events.clear()


class RollingWindow:
    """Rolling K-step sensor window; pad early steps by repeating first vector."""

    def __init__(self, k: int = 8, input_dim: int = 8) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = int(k)
        self.input_dim = int(input_dim)
        self._buf: List[np.ndarray] = []

    def reset(self) -> None:
        self._buf = []

    def push(self, vector: np.ndarray) -> np.ndarray:
        v = np.asarray(vector, dtype=float).reshape(-1)
        if v.size != self.input_dim:
            raise ValueError(f"expected {self.input_dim}, got {v.size}")
        self._buf.append(v.copy())
        if len(self._buf) > self.k:
            self._buf.pop(0)
        return self.window()

    def window(self) -> np.ndarray:
        if not self._buf:
            return np.zeros((self.k, self.input_dim), dtype=float)
        pad = [self._buf[0]] * (self.k - len(self._buf))
        return np.stack(pad + self._buf, axis=0)


@dataclass(frozen=True)
class SimScenario:
    """Deterministic in-process simulation settings (never hardware settings).

    `sim_allow_untrained` is a **simulation-only** switch. When True, backends
    whose hardware safety gate would zero motion for `trained=False` are instead
    constructed with `trained=True`, so an untrained LTC still emits commands
    whose path tracking can be measured. This does NOT train or certify any
    model and makes NO real-world safety claim. On hardware, `safe=False` must
    still stop the robot regardless of this flag; it never reaches a real
    controller. When False, backends keep their honest `trained=False` default
    and the previous safe-gate (zero-motion) behavior is preserved.
    """

    name: str = "default"
    families: Tuple[str, ...] = ("hills", "rubble", "soil")
    hazards: Tuple[Optional[float], ...] = (None,)
    seeds: Tuple[int, ...] = (101, 102, 103)
    methods: Tuple[str, ...] = (
        "pure_pursuit", "dwa", "numpy", "liquid", "mpc", "static_ltc",
    )
    max_steps: int = 600
    history: int = 8
    sim_allow_untrained: bool = True

    def cases(self) -> List[Tuple[str, Optional[float], int]]:
        return [(f, h, s) for f in self.families for h in self.hazards for s in self.seeds]


@dataclass
class SimResult:
    method: str
    family: str
    hazard: Optional[float]
    seed: int
    success: bool
    steps: int
    path_rmse_m: float
    heading_rmse_rad: float
    max_deviation_m: float
    progress_efficiency: float
    collisions: int
    energy_j: float
    tipped: bool
    latency_ms_per_step: float
    safe_stops: int
    reason: str = "deterministic_gym_no_hardware"
    # How the action was obtained: records whether the sim-only untrained gate
    # override was used, so results are interpretable without implying hardware
    # safety. Not used by summarize(); flows into the CLI JSON via asdict().
    command_source: str = "backend_robot_command"


def make_backend(name: str, *, seed: int, max_speed: float = 0.55,
                 omega_max: float = 3.4375, trained: bool = False,
                 trained_fluid: bool = False) -> RobotBackend:
    """Create a hot-swappable backend by name (registry + classic baselines).

    ``trained`` is forwarded to backends that expose it (liquid, numpy,
    govind/govind_numpy, callable). The sim harness may set it True via
    ``SimScenario.sim_allow_untrained`` purely to avoid the untrained
    zero-motion gate; that is a measurement override, not a hardware claim.
    ``trained_fluid`` is retained for call-site compatibility (currently unused).
    """

    reg = default_registry()
    if name in reg.names():
        if name == "numpy":
            return reg.create(name, model=NumpyLTCNet(ModelConfig(), seed=int(seed)),
                              trained=trained)
        if name == "liquid":
            return reg.create(name, seed=int(seed), trained=trained)
        if name in {"govind", "govind_numpy"}:
            return reg.create(name, model=NumpyLTCNet(ModelConfig(), seed=int(seed)),
                              trained=trained)
        if name == "callable":
            return reg.create(name, fn=lambda seq: 0.5, trained=trained)
        if name == "mpc":
            return reg.create(name)
        if name == "dwa":
            return reg.create(name)
        if name.startswith("govind_"):  # research models need built torch model
            raise ValueError(
                f"{name} needs an already-built torch/ncps model; pass it via a custom "
                "backend or register a factory. Use .venv-research."
            )
        if name == "govind_keras":
            raise ValueError(f"{name} needs a loaded Keras model; not auto-built here")
        return reg.create(name)

    if name == "pure_pursuit":
        return BaselineBackend(baseline=APurePursuitBaseline(max_speed=max_speed),
                               name="pure_pursuit", kind="classical_pure_pursuit",
                               max_speed=max_speed, omega_max=omega_max)
    if name == "dwa_baseline":
        return BaselineBackend(baseline=DWABaseline(max_speed=max_speed),
                               name="dwa_baseline", kind="classical_dwa",
                               max_speed=max_speed, omega_max=omega_max)
    if name == "static_ltc":
        return BaselineBackend(baseline=StaticLTCBaseline(max_speed=max_speed),
                               name="static_ltc", kind="untrained_static_ltc",
                               max_speed=max_speed, omega_max=omega_max)
    raise KeyError(f"unknown method {name!r}; known={sorted(set(reg.names()) | {'pure_pursuit','dwa_baseline','static_ltc'})}")


class LtcSimHarness:
    """Run one method on one TerrainGym episode with one rolling window.

    Simulation-only policy (``SimScenario.sim_allow_untrained``): when enabled,
    gated backends are constructed with ``trained=True`` so an untrained LTC
    still produces measurable commands. This does not train/certify the model
    and makes no real-world safety claim; on hardware ``safe=False`` must still
    stop the robot. The harness itself never turns ``safe=False`` into zero
    speed/steer: ``safe`` is only a diagnostic counted in ``safe_stops``.
    Backend-internal safety (e.g. obstacle proximity) is left untouched.
    """

    def __init__(self, scenario: Optional[SimScenario] = None,
                 contract: Optional[TopicContract] = None) -> None:
        self.scenario = scenario or SimScenario()
        self.bus = SimBus(contract)
        self.cfg = SimConfig(max_steps=int(self.scenario.max_steps))

    def run_case(self, method: str, family: str, hazard: Optional[float],
                 seed: int) -> SimResult:
        gym = TerrainGym(self.cfg, family=family, hazard=hazard)
        obs = gym.reset(seed=int(seed), family=family, hazard=hazard)
        # Sim-only override of the hardware "untrained => zero motion" gate.
        # Passing trained=True keeps gated backends (liquid, numpy,
        # govind/govind_numpy, callable) moving so their tracking can be
        # measured; it does NOT train or certify them and implies no real-world
        # safety. With sim_allow_untrained=False the backends keep their honest
        # trained=False default and the previous safe gate applies unchanged.
        sim_allow_untrained = bool(self.scenario.sim_allow_untrained)
        backend = make_backend(
            method, seed=int(seed), max_speed=self.cfg.max_speed,
            trained=sim_allow_untrained,
        )
        omega_max = 2.0 * self.cfg.max_speed / max(self.cfg.wheel_base, 1e-6)
        try:
            backend.reset(seed=int(seed), family=family)
        except TypeError:
            backend.reset()
        window = RollingWindow(self.scenario.history, input_dim=8)
        first_info: Mapping[str, Any] = {}
        last_info: Mapping[str, Any] = {}
        path_sq: List[float] = []
        head_sq: List[float] = []
        max_dev = 0.0
        latencies: List[float] = []
        safe_stops = 0
        d0 = None
        terminated = truncated = False
        steps = 0

        for t in range(int(self.scenario.max_steps)):
            decoded = decode_observation(obs)
            path_err = float(decoded["path_error"])
            head_err = float(decoded["heading_error_path"])
            path_sq.append(path_err ** 2); head_sq.append(head_err ** 2)
            max_dev = max(max_dev, abs(path_err))
            win = window.push(obs[:8])
            info_for_ctrl = dict(last_info) if last_info else {}
            ctx = BackendContext(
                sequence=win,
                obs=np.asarray(obs, dtype=float),
                info=info_for_ctrl,
                obstacle_distance=float(decoded["min_lidar"]) if math.isfinite(decoded["min_lidar"]) else None,
                safety_distance=self.cfg.safety_distance,
                max_speed=self.cfg.max_speed,
                speed_scale=1.0,
                heading_correction=0.7 * float(head_err) + 0.2 * float(path_err),
                goal_active=True,
                extra_safe=True,
            )
            start = time.perf_counter()
            rc = backend.robot_command(ctx)
            latencies.append((time.perf_counter() - start) * 1000.0)
            if not getattr(rc, "safe", True):
                safe_stops += 1
            speed = float(np.clip(getattr(rc, "linear_x", 0.0), 0.0, self.cfg.max_speed))
            steer = float(np.clip(getattr(rc, "steering", 0.0), -1.0, 1.0))
            self.bus.publish("nav_cmd_raw", t, linear_x=speed, angular_z=steer * omega_max)
            self.bus.publish("nav_cmd", t, linear_x=speed, angular_z=steer * omega_max,
                             method=method, safe=bool(getattr(rc, "safe", True)))
            self.bus.publish("terrain_prob", t, data=[], stale=True)  # no vision in core harness
            self.bus.publish("decision", t, method=method,
                             label="no_vision", note="deterministic_gym_no_camera")
            obs, _reward, terminated, truncated, info = gym.step(action=(speed, steer))
            if not first_info and info:
                first_info = dict(info)
            if info:
                last_info = dict(info)
            steps = t + 1
            if terminated or truncated:
                break

        success = bool(last_info.get("reached_goal", False))
        d_start = float(first_info.get("goal_distance", 0.0) or 0.0)
        d_final = float(last_info.get("goal_distance", d_start) or d_start)
        progress = float(np.clip((d_start - d_final) / max(d_start, 1e-6), 0.0, 1.0))
        return SimResult(
            method=method, family=family, hazard=hazard, seed=int(seed),
            success=success, steps=steps,
            path_rmse_m=float(np.sqrt(np.mean(path_sq))) if path_sq else 0.0,
            heading_rmse_rad=float(np.sqrt(np.mean(head_sq))) if head_sq else 0.0,
            max_deviation_m=float(max_dev),
            progress_efficiency=progress * (1.0 if success else 0.0),
            collisions=int(last_info.get("collisions", 0) or 0),
            energy_j=float(last_info.get("energy_j", 0.0) or 0.0),
            tipped=bool(last_info.get("tipped", False)),
            latency_ms_per_step=float(np.mean(latencies)) if latencies else 0.0,
            safe_stops=int(safe_stops),
            command_source=(
                "backend_robot_command(sim_untrained_override)"
                if sim_allow_untrained else "backend_robot_command(safe_gate_honored)"
            ),
        )

    def run_all(self, scenario: Optional[SimScenario] = None) -> List[SimResult]:
        sc = scenario or self.scenario
        results: List[SimResult] = []
        for method in sc.methods:
            for family, hazard, seed in sc.cases():
                results.append(self.run_case(method, family, hazard, seed))
        return results


def summarize(results: Sequence[SimResult]) -> Dict[str, Any]:
    """Mean per method; no inference, no superiority claim."""

    out: Dict[str, Any] = {}
    for r in results:
        d = out.setdefault(r.method, {
            "episodes": 0, "success": 0.0, "path_rmse_m": 0.0,
            "heading_rmse_rad": 0.0, "max_deviation_m": 0.0,
            "progress_efficiency": 0.0, "collisions": 0.0,
            "energy_j": 0.0, "latency_ms_per_step": 0.0, "safe_stops": 0.0,
        })
        d["episodes"] += 1
        for key in ("success", "path_rmse_m", "heading_rmse_rad", "max_deviation_m",
                    "progress_efficiency", "collisions", "energy_j",
                    "latency_ms_per_step", "safe_stops"):
            d[key] += float(getattr(r, key))
    for d in out.values():
        n = max(1, d["episodes"])
        for key in list(d):
            if key != "episodes":
                d[key] /= n
    return out
