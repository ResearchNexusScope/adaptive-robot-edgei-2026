from setuptools import setup

package_name = "lyra_sim_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/lyra_sim_bridge.launch.py"]),
        ("share/" + package_name + "/config", ["config/lyra_sim_bridge.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="adaptive-robot",
    maintainer_email="noreply@example.invalid",
    description="Synthetic skid-steer simulator: /cmd_vel_nav in, Lyra-shaped telemetry out",
    license="MIT",
    entry_points={
        "console_scripts": [
            "lyra_sim_bridge_node = lyra_sim_bridge.lyra_sim_bridge_node:main",
        ],
    },
)
