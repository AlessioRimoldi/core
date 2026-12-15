"""Environment construction: registered task -> Isaac Lab env -> rsl_rl VecEnv"""

import gymnasium as gym
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg

import core_rl.tasks  # noqa: F401 -- runs gym.register for our tasks
from core_rl.assets import make_articulation_cfg
from core_rl.robot import RobotConfig


def make_env(
    task_id: str,
    robot: RobotConfig,
    num_envs: int,
    device: str,
    seed: int,
    video_dir: str | None = None,
    video_interval=0,
    video_length: int = 200,
):
    env_cfg = parse_env_cfg(task_id, device=device, num_envs=num_envs)
    env_cfg.seed = seed
    env_cfg.bind_robot(robot, make_articulation_cfg(robot))

    env = gym.make(task_id, cfg=env_cfg, render_mode="rgb_array" if video_dir else None)
    if video_dir:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_dir,
            step_trigger=lambda step: step % video_interval == 0,
            video_length=video_length,
            disable_logger=True,
        )
    return RslRlVecEnvWrapper(env), env_cfg
