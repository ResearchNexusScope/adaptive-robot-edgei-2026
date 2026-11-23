from setuptools import find_packages, setup

setup(
    name="beetlebot_adaptive",
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/beetlebot_adaptive"]),
        ("share/beetlebot_adaptive", ["package.xml"]),
        ("share/beetlebot_adaptive/launch", ["launch/beetlebot_adaptive.launch.py"]),
        ("share/beetlebot_adaptive/config", ["config/params.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "adaptive_controller = beetlebot_adaptive.adaptive_controller:main",
            "slam_bridge = beetlebot_adaptive.slam_bridge:main",
        ],
    },
)
