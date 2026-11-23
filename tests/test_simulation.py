import numpy as np

from adaptive_robot.config import SimConfig
from adaptive_robot.deploy.command_mapper import CommandMapper
from adaptive_robot.sim.controller import DriveController
from adaptive_robot.sim.planner import path_length, plan_path
from adaptive_robot.sim.sensors import SensorSuite
from adaptive_robot.sim.slam import SLAMMapper
from adaptive_robot.sim.world import paper_scenario


def test_paper_scenario_has_a_plannable_route_through_the_gate():
    cfg = SimConfig()
    world = paper_scenario(cfg, 0)
    path = plan_path(world)
    assert len(path) >= 2
    assert path_length(path) > 0
    assert world.is_free(*world.start)
    assert world.is_free(*world.goal)


def test_slam_and_sensor_pipeline_updates_without_errors():
    cfg = SimConfig(lidar_rays=12)
    world = paper_scenario(cfg, 1)
    path = plan_path(world)
    sensors = SensorSuite(cfg)
    slam = SLAMMapper(cfg)
    controller = DriveController(cfg, CommandMapper(cfg.alpha, cfg.beta))
    rng = np.random.default_rng(0)

    from adaptive_robot.sim.world import Pose
    pose = Pose(world.start[0], world.start[1], 0.0)
    reading = sensors.read(
        world, pose, path, 0,
        roughness=world.roughness_at(pose.x, pose.y),
        slip=0.1, tilt=0.0, rpm_delta=0.0, rng=rng,
    )
    assert reading.features.shape == (8,)
    assert np.isfinite(reading.features).all()

    slam.update(world, pose, reading.lidar_ranges, reading.angles, rng)
    assert 0.0 <= slam.mapping_accuracy(world) <= 1.0
    assert slam.mean_localization_error() >= 0.0

    wheels = controller.compute(
        heading_error=0.2, path_error=0.1, roughness=0.2,
        slip=0.1, tilt=0.0, tilt_rate=0.0, y_pred=0.7,
    )
    assert wheels.right_rpm > wheels.left_rpm
