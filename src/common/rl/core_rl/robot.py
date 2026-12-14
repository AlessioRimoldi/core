"""Robot configuration resolution.

Given a robot name (e.g. "parol6"), resolves the URDF, gains, joint info, and
produces a RobotConfig.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from xml.etree import ElementTree

import yaml
from ament_index_python.packages import get_package_share_directory


@dataclass
class JointGains:
    kp: float = 0.0
    kd: float = 0.0
    kp_min: float = 0.0
    kp_max: float = 500.0
    kd_min: float = 0.0
    kd_max: float = 50.0


@dataclass
class RobotConfig:
    """Resolved robot configuration ready for RL training."""

    name: str
    urdf_path: str
    fix_base: bool
    actuator_groups: dict[str, list[str]]
    gains: dict[str, JointGains] = field(default_factory=dict)
    ee_body: str | None = None
    default_joint_pos: dict[str, float] = field(default_factory=dict)

    @property
    def num_joints(self):
        return len(self.joint_names)

    @property
    def joint_names(self) -> list[str]:
        return [name for joints in self.actuator_groups.values() for name in joints]


# ---------------------------------------------------------------------------
# Registry: each robot provides an rl_config.yaml in its description package.
# ---------------------------------------------------------------------------


def _find_rl_config(robot_name: str) -> str:
    """Locate the rl_config.yaml for a robot."""
    share = get_package_share_directory(f"{robot_name}_description")
    path = os.path.join(share, "config", "rl_config.yaml")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found - is rl_config.yaml installed by {robot_name}_description?")
    return path


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------


def _load_gains(gains_path: str, joint_names: list[str], section: str = "sim") -> dict[str, JointGains]:
    """Load PD gains from a YAML file."""
    with open(gains_path) as f:
        gains_yaml = yaml.safe_load(f)
    gains: dict[str, JointGains] = {}

    if section not in gains_yaml:
        raise KeyError(f"{section} not found in gains_yaml!")

    for joint_name in joint_names:
        if joint_name in gains_yaml[section]:
            jg = gains_yaml[section][joint_name]
            gains[joint_name] = JointGains(
                kp=float(jg.get("kp", 0.0)),
                kd=float(jg.get("kd", 0.0)),
                kp_min=float(jg.get("kp_min", 0.0)),
                kp_max=float(jg.get("kp_max", 500.0)),
                kd_min=float(jg.get("kd_min", 0.0)),
                kd_max=float(jg.get("kd_max", 50.0)),
            )
        else:
            raise KeyError(f"{joint_name} not found in gains_yaml[{section}]!")
    return gains


def _validate_joints(urdf_path: str, joint_names: list[str], ee_body: str | None) -> None:
    """Fail early if configured joints or the EE body don't match the URDF."""
    root = ElementTree.parse(urdf_path).getroot()
    urdf_joints = {j.get("name") for j in root.findall("joint")}
    movable_joints = {j.get("name") for j in root.findall("joint") if j.get("type") != "fixed"}
    urdf_links = {link.get("name") for link in root.findall("link")}
    if missing := [j for j in joint_names if j not in urdf_joints]:
        raise ValueError(f"Joints {missing} not in urdf. Available: {sorted(urdf_joints)}")
    if uncovered := sorted(movable_joints - set(joint_names)):
        raise ValueError(f"Movable URDF joints {uncovered} are not in any actuator group of rl_config.yaml")
    if ee_body and ee_body not in urdf_links:
        raise ValueError(f"ee_body '{ee_body}' not in {urdf_path}. Available: {sorted(urdf_links)}")


def resolve_robot(robot_name: str) -> RobotConfig:
    """Resolve a robot name into a fully-configured RobotConfig.

    Reads the robot's ``rl_config.yaml`` from its installed description package,
    resolves paths relative to it, validates joints against the URDF, and loads gains.
    """

    rl_config_path = _find_rl_config(robot_name)
    with open(rl_config_path) as f:
        rl_config = yaml.safe_load(f)

    # Resolve paths relative to rl_config.yaml location
    config_dir = os.path.dirname(rl_config_path)

    def _resolve(p: str) -> str:
        if os.path.isabs(p):
            return p
        return os.path.normpath(os.path.join(config_dir, p))

    robot = RobotConfig(
        name=robot_name,
        urdf_path=_resolve(rl_config["urdf_path"]),
        fix_base=rl_config["fix_base"],
        actuator_groups=rl_config["actuator_groups"],
        ee_body=rl_config.get("ee_body"),
        default_joint_pos=rl_config.get("default_joint_pos", {}),
    )
    _validate_joints(robot.urdf_path, robot.joint_names, robot.ee_body)

    # Load gains
    robot.gains = _load_gains(_resolve(rl_config["gains_path"]), robot.joint_names)
    return robot
