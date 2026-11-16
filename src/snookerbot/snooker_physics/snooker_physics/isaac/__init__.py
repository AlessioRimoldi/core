"""Isaac Lab (Newton backend) integration of the ball simulator.

Importing this package imports Isaac Lab; the rest of snooker_physics does not need it.
"""

from .rig_env import RigEnv, RigEnvCfg

__all__ = ["RigEnv", "RigEnvCfg"]
