"""Isaac Lab asset configs built from a RobotConfig.

Only cfg classes are imported here, so this module is safe to import before the simulator starts.
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from core_rl.robot import RobotConfig

# Converted USD are cached here; /ros2_ws/core/models
USD_CACHE_DIR = os.environ.get("CORE_USD_CACHE", "/ros2_ws/core/models/usd_cache")


def make_articulation_cfg(robot: RobotConfig) -> ArticulationCfg:
    """Articulation spawned from the robot's URDF, one PD actuator group per rl_config actuator group."""
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=robot.urdf_path,
            fix_base=robot.fix_base,
            merge_fixed_joints=True,
            usd_dir=os.path.join(USD_CACHE_DIR, robot.name),
            force_usd_conversion=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=robot.default_joint_pos or {".*": 0.0}),
        joint_ordering=robot.joint_names,
        actuators={
            group: ImplicitActuatorCfg(
                joint_names_expr=joints,
                stiffness={j: robot.gains[j].kp for j in joints},
                damping={j: robot.gains[j].kd for j in joints},
            )
            for group, joints in robot.actuator_groups.items()
        },
    )
