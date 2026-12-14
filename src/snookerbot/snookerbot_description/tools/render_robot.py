"""Render the SnookerBot model with Isaac Lab RTX: stills for slides, plus where named links land in each image.

    xacro src/snookerbot/snookerbot_description/urdf/snookerbot.urdf.xacro > /tmp/snookerbot.urdf   # ROS shell
    pixi run python src/snookerbot/snookerbot_description/tools/render_robot.py --urdf /tmp/snookerbot.urdf --out DIR

Writes DIR/robot_<pose>_<view>.png and DIR/anchors.json (pixel position of each link origin in ANCHORS, per image).
The robot stands on a light floor; gravity is off and the joints are written directly, so the pose is exact.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[3]
ARM = ["ur_shoulder_pan_joint", "ur_shoulder_lift_joint", "ur_elbow_joint", "ur_wrist_1_joint", "ur_wrist_2_joint",
       "ur_wrist_3_joint"]
POSES = {  # UR joint angles [rad]; cue_joint at 0 (home)
    # shot: cue tip at (0.24, 0.74, 0.88) m, pointing to the robot's left (+y) and 10 deg down, flange facing down
    "shot": [1.558, -0.788, 1.258, -1.858, -1.576, -1.561],
}
VIEWS = {  # camera eye and target [m], MiR base_footprint frame (x forward, z up); high enough to hide the horizon
    "front_left": ([2.5, 1.55, 2.05], [0.05, 0.2, 0.55]),
}
ANCHORS = ["base_link", "base_plate", "mount_box", "control_box", "inverter_box", "linmot_control_box",
           "ur_upper_arm_link", "ur_forearm_link", "linmot_stator", "cue"]


def absolute_mesh_paths(urdf: Path, out: Path):
    """Copy of the URDF with package:// URIs as file paths: our packages from the source tree, the rest from the
    ROS installs."""
    def find(m):
        pkg, rel = m.group(1), m.group(2)
        for root in (SRC / "snookerbot" / pkg, Path("/ros2_ws/install") / pkg / "share" / pkg,
                     Path("/opt/ros/jazzy/share") / pkg):
            if (root / rel).exists():
                return str(root / rel)
        raise FileNotFoundError(m.group(0))
    out.write_text(re.sub(r"package://([^/]+)/([^\"']+)", find, urdf.read_text()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--urdf", type=Path, required=True, help="expanded snookerbot.urdf.xacro")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", type=int, nargs=2, default=[1200, 1000], help="width height [px]")
    p.add_argument("--focal", type=float, default=30.0, help="focal length [mm] on a 20.955 mm wide aperture")
    p.add_argument("--steps", type=int, default=30, help="renderer steps before each capture")
    p.add_argument("--frames", type=int, default=48, help="frames averaged per image (no denoiser: noisy frames)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    urdf = args.out / "snookerbot_abs.urdf"
    absolute_mesh_paths(args.urdf, urdf)

    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab.sim import SimulationCfg

    sim_cfg = SimulationCfg(dt=0.01, gravity=(0.0, 0.0, 0.0), device="cpu")  # GPU memory left for the renderer
    with launch_simulation(sim_cfg, {"require_kit": True, "headless": True, "enable_cameras": True}):
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab_physx.renderers import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg
        from PIL import Image
        from scipy.spatial.transform import Rotation

        def arr(a):  # Isaac Lab data fields are ProxyArrays (warp) or tensors
            return (a.torch if hasattr(a, "torch") else a).cpu().numpy()

        sim = sim_utils.SimulationContext(sim_cfg)
        floor = sim_utils.CuboidCfg(size=(30.0, 30.0, 0.02),
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.92, 0.92),
                                                                                roughness=0.9))
        floor.func("/World/Floor", floor, translation=(0.0, 0.0, -0.0101))
        dome = sim_utils.DomeLightCfg(intensity=450.0)
        dome.func("/World/Lights/Dome", dome)
        sun = sim_utils.DistantLightCfg(intensity=1600.0, angle=8.0)  # shines along its -z: from front-left, above
        down = Rotation.align_vectors([[-0.8, -0.5, -1.6]], [[0.0, 0.0, -1.0]])[0]
        sun.func("/World/Lights/Sun", sun, orientation=tuple(down.as_quat()))
        robot = Articulation(ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UrdfFileCfg(asset_path=str(urdf), fix_base=True, merge_fixed_joints=False,
                                        usd_dir=str(args.out / "usd"), force_usd_conversion=True),
            actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=1e6, damping=1e4)},
        ))
        w, h = args.size
        settings = IsaacRtxRendererGlobalSettingsCfg(antialiasing_mode="FXAA", enable_ambient_occlusion=True)
        camera = Camera(CameraCfg(prim_path="/World/Camera", width=w, height=h, data_types=["rgb"],
                                  update_latest_camera_pose=True,
                                  renderer_cfg=IsaacRtxRendererCfg(global_settings=settings),
                                  spawn=sim_utils.PinholeCameraCfg(focal_length=args.focal, clipping_range=(0.05, 60.0))))
        sim.reset()

        anchors = {}
        for pose, q_arm in POSES.items():
            q = torch.tensor(arr(robot.data.default_joint_pos), device=sim.device)
            for name, v in zip(ARM, q_arm, strict=True):
                q[0, robot.joint_names.index(name)] = v
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            robot.set_joint_position_target(q)
            robot.write_data_to_sim()
            for view, (eye, target) in VIEWS.items():
                camera.set_world_poses_from_view(torch.tensor([eye], device=sim.device),
                                                 torch.tensor([target], device=sim.device))
                for _ in range(args.steps):
                    sim.step()
                robot.update(sim.get_physics_dt())
                acc = 0.0
                for _ in range(args.frames):
                    sim.step()
                    camera.update(sim.get_physics_dt())
                    acc = acc + arr(camera.data.output["rgb"])[0, ..., :3].astype(np.float32)
                img = np.clip(acc / args.frames + 0.5, 0, 255).astype(np.uint8)
                if img.max() == 0:  # RTX returns black images without an error when out of memory
                    raise RuntimeError("black render (out of GPU memory?)")
                name = f"robot_{pose}_{view}"
                Image.fromarray(img).save(args.out / f"{name}.png")
                # link origins -> pixels (OpenCV convention: camera z forward, y down)
                K = arr(camera.data.intrinsic_matrices)[0]
                c = arr(camera.data.pos_w)[0]
                Rwc = Rotation.from_quat(arr(camera.data.quat_w_ros)[0]).as_matrix()  # camera-to-world, (x, y, z, w)
                pos = arr(robot.data.body_pos_w)[0]
                px = {}
                for link in ANCHORS:
                    Xc = Rwc.T @ (pos[robot.body_names.index(link)] - c)
                    u = K @ (Xc / Xc[2])
                    px[link] = [round(float(u[0]), 1), round(float(u[1]), 1)]
                anchors[name] = px
                print(name, px, flush=True)
        (args.out / "anchors.json").write_text(json.dumps(anchors, indent=1))


if __name__ == "__main__":
    main()
