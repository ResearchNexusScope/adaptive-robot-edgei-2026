from setuptools import setup

package_name = "lyra_adaptive_mpc"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="adaptive-robot",
    maintainer_email="noreply@example.invalid",
    description="Honest adaptive MPC scaffold for VEEROBOT BeetleBot/Lyra; /cmd_vel -> lyra_bridge; not hardware-tested",
    license="MIT",
    entry_points={
        "console_scripts": [
            "lyra_adaptive_mpc_node = lyra_adaptive_mpc.adaptive_mpc_node:main",
        ],
    },
)
