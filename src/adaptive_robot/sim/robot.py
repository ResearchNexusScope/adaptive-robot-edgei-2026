"""Beetlebot simulator: sensors -> LTCNN -> controller -> differential drive."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..config import SimConfig
from ..deploy.command_mapper import CommandMapper
from .controller import DriveController
from .protocol import InteractionObservation, TerrainCondition, TerrainSample
from .sensors import SensorReading, SensorSuite
from .terrain import TerrainField
from .terrain_id import TerrainIdentifier
from .world import GridWorld, Pose


# Central difference offset for the body-frame attitude estimate (metres).
_GRADIENT_STEP = 0.05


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
    # --- optional terrain interaction state (D-012) ------------------------
    tipped: bool = False
    roll: float = 0.0
    pitch: float = 0.0
    energy_j: float = 0.0
    last_interaction: InteractionObservation | None = None
    condition: TerrainCondition | None = None
    terrain_sample_failed: bool = False
    _sensor_window: List[np.ndarray] = field(default_factory=list)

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
        terrain: TerrainField | None = None,
        terrain_id: TerrainIdentifier | None = None,
    ) -> Dict[str, Any]:
        """Advance one control period; returns a compact telemetry record.

        ``terrain`` and ``terrain_id`` are optional. When both are omitted the
        original 2D paper_scenario control path runs unchanged. The identifier
        is fed the *previous* step's observation (an at-rest observation on the
        first step, since motion has not happened yet); the resulting
        TerrainCondition is carried on SensorReading.condition only. The
        controller does not consume it yet: LTC conditioning is a later D-ID.
        """

        if self.reached_goal or self.steps >= self.config.max_steps or self.tipped:
            record = {"done": True, "command": "hold", "reached_goal": self.reached_goal}
            if self.tipped:
                record["tipped"] = True
            return record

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

        # ---- optional terrain interaction ---------------------------------
        sample: TerrainSample | None = None
        slope = 0.0
        friction = 1.0
        roll = 0.0
        pitch = 0.0
        terrain_slip = 0.0
        condition: TerrainCondition | None = None
        tipping = False
        pose_x = float(self.pose.x)
        pose_y = float(self.pose.y)
        if terrain is not None:
            try:
                sample = terrain.sample(pose_x, pose_y)
            except (AttributeError, TypeError, ValueError, OverflowError):
                # Never silently treat a failed probe as flat ground: callers
                # can read bot.terrain_sample_failed / the record flag.
                self.terrain_sample_failed = True
                sample = None
            if sample is not None:
                self.terrain_sample_failed = False
                roughness = float(np.clip(sample.roughness, 0.0, 1.0))
                friction = float(np.clip(sample.friction, 0.0, 1.0))
                slope = float(np.clip(abs(sample.slope), 0.0, np.pi / 2.0))
                # Height gradient of the real field, not a guessed interface.
                h = _GRADIENT_STEP
                gx = (terrain.height(pose_x + h, pose_y)
                      - terrain.height(pose_x - h, pose_y)) / (2.0 * h)
                gy = (terrain.height(pose_x, pose_y + h)
                      - terrain.height(pose_x, pose_y - h)) / (2.0 * h)
                if not np.isfinite(slope) or slope <= 0.0:
                    slope = float(np.clip(np.hypot(gx, gy), 0.0, np.pi / 2.0))
                # Rotate the height gradient into the body frame: the fore/aft
                # component is pitch, the lateral component is roll.
                fx, fy = float(np.cos(self.pose.theta)), float(np.sin(self.pose.theta))
                rx, ry = fy, -fx
                pitch = float(np.arctan(gx * fx + gy * fy))
                roll = float(np.arctan(gx * rx + gy * ry))
                self.roll, self.pitch = roll, pitch
                terrain_slip = float(np.clip(
                    cfg.slip_gain * slope * (1.0 - friction), 0.0, 1.0
                ))
                tipping = bool(np.hypot(roll, pitch) > cfg.rollover_tilt)

        # Computed after the optional sample so terrain roughness feeds the
        # slip estimate; with no terrain this is the original expression.
        slip = float(np.clip(0.25 * roughness + 0.15 * abs(self.rpm_delta) / 100.0, 0.0, 1.0))

        if terrain_id is not None:
            observation = self.last_interaction
            if observation is None:
                # First control step: the robot is at rest, but the surface
                # slope/roughness and body attitude are already measurable.
                observation = InteractionObservation(
                    commanded_speed=0.0, actual_speed=0.0,
                    commanded_yaw_rate=0.0, actual_yaw_rate=0.0,
                    roll=roll, pitch=pitch, odom_residual=0.0,
                    local_slope=slope, local_roughness=roughness,
                    energy_j=0.0, dt=cfg.dt,
                )
            terrain_id.update(observation)
            condition = terrain_id.condition
            self.condition = condition

        reading = sensors.read(
            world, self.pose, path, self.path_index,
            roughness=roughness,
            slip=slip,
            tilt=self.tilt,
            rpm_delta=self.rpm_delta,
            rng=rng,
            goal_point=None if adaptive else world.goal,
            condition=condition,
        )
        self.last_reading = reading

        # Maintain 8-step rolling sensor history window for recurrent temporal models
        features = np.asarray(reading.features, dtype=float)
        self._sensor_window.append(features.copy())
        if len(self._sensor_window) > 8:
            self._sensor_window.pop(0)

        history = list(self._sensor_window)
        if len(history) < 8:
            history = [history[0]] * (8 - len(history)) + history
        window = np.stack(history, axis=0)[None, :, :]

        if adaptive and model is not None:
            is_feedforward = (
                type(model).__name__ == "NumpyFeedForwardNet"
                or getattr(model, "is_feedforward", False)
                or not hasattr(model, "ltc")
            )
            if is_feedforward:
                y_pred = float(model.predict(reading.features[None, :])[0])
            else:
                y_pred = float(model.predict(window)[0])
        else:
            y_pred = 0.5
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
        linear_wheel = 0.5 * (v_left + v_right) * (1.0 - 0.45 * slip)
        linear = linear_wheel
        if terrain_slip:
            linear = linear_wheel * (1.0 - terrain_slip)
        angular = (v_right - v_left) / cfg.wheel_base * (1.0 - 0.30 * slip)

        clearance = reading.min_lidar
        old_pose = self.pose
        if tipping:
            # A tipped rover does not execute the commanded motion, but the
            # record still carries the full standard telemetry shape.
            self.tipped = True
        else:
            theta = old_pose.theta + angular * cfg.dt + rng.normal(0, 0.02)
            x = old_pose.x + linear * np.cos(theta) * cfg.dt
            y = old_pose.y + linear * np.sin(theta) * cfg.dt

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
            if terrain is not None and sample is not None:
                target_tilt = float(target_tilt) + pitch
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
        if goal_distance < 0.5 and not self.tipped:
            self.reached_goal = True

        # Proprioceptive evidence: every value below comes from this step's
        # actual wheel commands and the measured pose change, never a constant.
        commanded_speed = abs(0.5 * (v_left + v_right))
        commanded_yaw_rate = float(angular)
        dx = float(self.pose.x - old_pose.x)
        dy = float(self.pose.y - old_pose.y)
        travelled = float(np.hypot(dx, dy))
        actual_speed = travelled / cfg.dt
        dtheta = float(np.arctan2(
            np.sin(self.pose.theta - old_pose.theta),
            np.cos(self.pose.theta - old_pose.theta),
        ))
        actual_yaw_rate = dtheta / cfg.dt
        odom_increment = abs(linear_wheel) * cfg.dt
        step_energy = 0.0
        if terrain is not None:
            # Work against the slope plus rolling/roughness resistance.
            climb_m = travelled * slope
            resistance_m = travelled * (0.05 * roughness + 0.02)
            step_energy = float(
                cfg.energy_scale * cfg.robot_mass * cfg.gravity * (climb_m + resistance_m)
            )
            self.energy_j += step_energy

        if terrain is not None or terrain_id is not None:
            self.last_interaction = InteractionObservation(
                commanded_speed=commanded_speed,
                actual_speed=actual_speed,
                commanded_yaw_rate=commanded_yaw_rate,
                actual_yaw_rate=actual_yaw_rate,
                roll=roll, pitch=pitch,
                odom_residual=abs(odom_increment - travelled),
                local_slope=slope,
                local_roughness=roughness,
                energy_j=step_energy,
                dt=cfg.dt,
            )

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
            "done": self.reached_goal or self.tipped,
        }
        if terrain is not None or terrain_id is not None:
            record["tipped"] = self.tipped
            record["roll"] = roll
            record["pitch"] = pitch
            record["slope"] = slope
            record["terrain_slip"] = terrain_slip
            record["energy_j"] = self.energy_j
            record["step_energy_j"] = step_energy
            record["terrain_sample_failed"] = self.terrain_sample_failed
            if condition is not None:
                record["condition"] = asdict(condition)
        self.history.append(record)
        return record
