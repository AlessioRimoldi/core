from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.scene import InteractiveScene

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import Timer, configclass, instantiate
from isaaclab_physx.physics import PhysxCfg

from core_rl.assets import make_articulation_cfg
from core_rl.robot import resolve_robot

parser = argparse.ArgumentParser(conflict_handler="resolve", description="Small script to test Applauncher and loading robot")
parser.add_argument("--physics", default="isaacsim_physx")
parser.add_argument("--max-steps", type = int, default = 1000)
add_launcher_args(parser)
args_cli = parser.parse_args()

parol6 = resolve_robot("parol6")
articulationcfg = make_articulation_cfg(parol6)
dt = 1/60

@configclass
class SimpleScene(InteractiveSceneCfg):

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    robot: ArticulationCfg = articulationcfg

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0)
    )

def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()
    count = 0
    step_count = 0
    robot: Articulation = scene["robot"]
    # Start in the default pose and hold it with the PD position targets, with no effort.
    default_q = robot.data.default_joint_pos.torch
    robot.write_joint_position_to_sim_index(position=default_q)
    robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch)

    while sim.is_running() and (args_cli.max_steps < 0 or step_count < args_cli.max_steps):

        if count % 10 == 0:
            count = 0
            joint_pos = robot.data.joint_pos.torch
            joint_vel = robot.data.joint_vel.torch
            print("="*30)
            print(f"JOINT POSITIONS: {joint_pos}\n")
            print(f"JOINT VELOCITIES: {joint_vel}\n")
            print("="*30)

        robot.actuators.target_command.set_position_index(value=default_q)
        robot.write_data_to_sim()
        sim.step()
        step_count += 1
        count += 1
        scene.update(sim_dt)


def main():

    with launch_simulation(cfg=PhysxCfg(), launcher_args=args_cli) as physics_cfg:
        sim_cfg = sim_utils.SimulationCfg(dt=dt, physics=physics_cfg)
        sim = sim_utils.SimulationContext(sim_cfg)

        scene_cfg = SimpleScene(num_envs=4, env_spacing=1.0, replicate_physics=False)
        with Timer("[INFO] Time to create scene: "):
            scene = instantiate(scene_cfg)
        sim.reset()
        print("[INFO] Setup complete")
        run_simulator(sim, scene)

if __name__ == "__main__":
    main()
