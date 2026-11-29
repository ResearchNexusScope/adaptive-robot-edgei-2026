from setuptools import setup

package_name = "lyra_terrain_adaptive"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/terrain_adaptive.launch.py"]),
        ("share/" + package_name + "/config", ["config/terrain_adaptive.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="adaptive-robot",
    maintainer_email="noreply@example.invalid",
    description="Honest terrain-aware speed+direction governor; /cmd_vel_nav -> lyra_cmd_vel_gate",
    license="MIT",
    entry_points={
        "console_scripts": [
            "terrain_perception_node = lyra_terrain_adaptive.terrain_perception_node:main",
            "motion_monitor_node = lyra_terrain_adaptive.motion_monitor_node:main",
            "terrain_adaptive_governor_node = lyra_terrain_adaptive.terrain_adaptive_governor_node:main",
        ],
    },
)
