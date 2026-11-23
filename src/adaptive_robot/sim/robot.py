"""Beetlebot simulator: sensors -> LTCNN -> controller -> differential drive."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..config import SimConfig
from ..deploy.command_mapper import CommandMapper
from .controller import DriveController
from .sensors import SensorReading, SensorSuite
from .world import GridWorld, Pose


@dataclass
class Beetlebot:
    """ROS2 Beetlebot analogue with rear-wheel drive and self-balancing mode."""

    config: SimConfig
    pose: Pose = field(default=Pose(0.0, 0.0, 0.0))
    path_index: int = 0
    distance_travelled: float = 0.0
    collisions: int = 0
    on_path_steps: int = 0
    steps: int = 0
    tilt: float = 0.0
    tilt_rate: float = 0.0
    rpm_delta: float = 0.0
    last_reading: SensorReading | None = None
    reached_goal: bool = False
    min_clearance: float = float("inf")
    history: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def spawn(cls, world: GridWorld, config: SimConfig | None = None) -> "Beetlebot":
        cfg = config or SimConfig()
        return cls(config=cfg, pose=Pose(world.start[0], world.start[1], 0.0))

    def step(
        self,
        world: GridWorld,
        path: Sequence[Tuple[float, float]],
        *,
        model: Any,
        sensors: SensorSuite,
        controller: DriveController,
        rng: np.random.Generator,
        adaptive: bool = True,
    ) -> Dict[str, Any]:
        """Advance one control period; returns a compact telemetry record."""

        if self.reached_goal or self.steps >= self.config.max_steps:
            return {"done": True, "command": "hold", "reached_goal": self.reached_goal}

        cfg = self.config
        # Re-anchor to the closest waypoint behind us: collisions can push the
        # bot backwards, and a stale index makes the heading target cut corners.
        lo = max(0, self.path_index - 15)
        hi = min(len(path), self.path_index + 6)
        if hi > lo:
            distances = [
                np.hypot(p[0] - self.pose.x, p[1] - self.pose.y)
                for p in path[lo:hi]
            ]
            self.path_index = lo + int(np.argmin(distances))
        roughness = world.roughness_at(self.pose.x, self.pose.y)
        slip = float(np.clip(0.25 * roughness + 0.15 * abs(self.rpm_delta) / 100.0, 0.0, 1.0))
        reading = sensors.read(
            world, self.pose, path, self.path_index,
            roughness=roughness,
            slip=slip,
            tilt=self.tilt,
            rpm_delta=self.rpm_delta,
            rng=rng,
            goal_point=None if adaptive else world.goal,
        )
        self.last_reading = reading

        y_pred = float(model.predict(reading.features[None, :])[0]) if adaptive else 0.5
        wheels = controller.compute(
            heading_error=reading.heading_error,
            path_error=reading.path_error,
            roughness=roughness,
            slip=slip,
            tilt=self.tilt,
            tilt_rate=self.tilt_rate,
            y_pred=y_pred,
            adaptive=adaptive,
            front_min=reading.front_min if adaptive else float("inf"),
            left_min=reading.left_min if adaptive else float("inf"),
            right_min=reading.right_min if adaptive else float("inf"),
        )

        # Wheel RPM -> linear/angular velocity (paper eq. 3/4/10).
        rad_per_s = 2.0 * np.pi / 60.0
        v_left = wheels.left_rpm * rad_per_s * cfg.wheel_radius
        v_right = wheels.right_rpm * rad_per_s * cfg.wheel_radius
        linear = 0.5 * (v_left + v_right) * (1.0 - 0.45 * slip)
        angular = (v_right - v_left) / cfg.wheel_base * (1.0 - 0.30 * slip)

        old_pose = self.pose
        theta = old_pose.theta + angular * cfg.dt + rng.normal(0, 0.02)
        x = old_pose.x + linear * np.cos(theta) * cfg.dt
        y = old_pose.y + linear * np.sin(theta) * cfg.dt

        clearance = reading.min_lidar
        self.min_clearance = min(self.min_clearance, clearance)
        if world.is_free(x, y, radius=0.08):
            self.pose = Pose(x, y, theta)
            self.distance_travelled += abs(linear) * cfg.dt
        else:
            self.collisions += 1
            # Rotate toward the path's desired heading when blocked. LiDAR
            # sectors can flip while wedged against a wall and cause a deadlock.
            escape = float(np.clip(reading.heading_error, -0.25, 0.25))
            self.pose = Pose(old_pose.x, old_pose.y, theta + escape)

        # Tilt evolves with terrain and balance actuation.
        balance_input = 0.2 * (wheels.right_rpm - wheels.left_rpm) / 100.0
        target_tilt = 0.25 * roughness * np.sin(self.steps * 0.08) - balance_input
        self.tilt_rate = (target_tilt - self.tilt) / cfg.dt * 0.25
        self.tilt = float(np.clip(self.tilt + self.tilt_rate * cfg.dt, -0.6, 0.6))
        self.rpm_delta = float(wheels.right_rpm - wheels.left_rpm)

        # Advance the pursued waypoint.
        while (self.path_index + 1 < len(path)
               and np.hypot(path[self.path_index][0] - self.pose.x,
                            path[self.path_index][1] - self.pose.y) < 0.45):
            self.path_index += 1

        on_path = abs(reading.path_error) <= 0.28
        self.on_path_steps += int(on_path)
        self.steps += 1
        goal_distance = np.hypot(self.pose.x - world.goal[0], self.pose.y - world.goal[1])
        if goal_distance < 0.5:
            self.reached_goal = True

        record = {
            "step": self.steps,
            "x": self.pose.x, "y": self.pose.y, "theta": self.pose.theta,
            "y_pred": y_pred,
            "command": wheels.command,
            "mode": wheels.mode,
            "on_path": on_path,
            "path_error": reading.path_error,
            "min_lidar": clearance,
            "collisions": self.collisions,
            "done": self.reached_goal,
        }
        self.history.append(record)
        return record
