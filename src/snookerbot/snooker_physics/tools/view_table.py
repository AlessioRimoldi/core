"""Show the table's USD model with the balls of a new frame, in Isaac Sim (RTX renderer).

    pixi run python src/snookerbot/snooker_physics/tools/view_table.py                 # window
    pixi run python src/snookerbot/snooker_physics/tools/view_table.py --render out/   # top and corner PNGs, no window
    pixi run python src/snookerbot/snooker_physics/tools/view_table.py --collision     # + the collision primitives

The model (snooker_table_description/usd, made by tools/convert_table_mesh.py) is in the table
frame of table.py, so the balls are placed straight from standard_layout. Two extra blue balls
touch the noses of the top cushion and of a side cushion: they show whether the model's cushions
and table.py's agree. --collision overlays the collision primitives of
snooker_table_description/config/collision.yaml (tools/fit_table_collision.py), half transparent.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snooker_physics.table import TableSpec, standard_layout  # noqa: E402

TABLE_USD = Path(__file__).resolve().parents[2] / "snooker_table_description/usd/snooker_table.usd"
TABLE_COLLISION = Path(__file__).resolve().parents[2] / "snooker_table_description/config/collision.yaml"
R = 0.02625
BALL_COLOURS = (
    [(0.95, 0.95, 0.9)]
    + [(0.75, 0.05, 0.05)] * 15
    + [(0.95, 0.85, 0.1), (0.05, 0.5, 0.15), (0.45, 0.25, 0.1), (0.1, 0.2, 0.8), (0.95, 0.5, 0.6), (0.03, 0.03, 0.03)]
    + [(0.2, 0.5, 1.0)] * 2
)
VIEWS = {  # eye, target, focal length [mm]
    "top": ((0.0, 0.0, 6.3), (0.0, 0.001, 0.0), 18.0),
    "corner": ((0.55, 1.35, 0.55), (0.88, 1.75, 0.0), 24.0),
    "side": ((2.6, -2.6, 0.2), (0.0, 0.0, -0.35), 18.0),
}


def build_scene(collision: bool):
    import isaaclab.sim as sim_utils

    table = sim_utils.UsdFileCfg(usd_path=str(TABLE_USD))
    table.func("/World/Table", table)
    light = sim_utils.DomeLightCfg(intensity=1500.0)
    light.func("/World/Light", light)
    spec = TableSpec()
    touching = [[0.3, spec.length / 2 - R], [spec.width / 2 - R, 1.0]]
    for i, (p, c) in enumerate(zip(np.vstack([standard_layout(spec, R), touching]), BALL_COLOURS, strict=True)):
        ball = sim_utils.SphereCfg(radius=R, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=c))
        ball.func(f"/World/Ball{i}", ball, translation=(float(p[0]), float(p[1]), R))
    if collision:
        import yaml

        look = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.3, 0.0), opacity=0.35)
        for p in yaml.safe_load(TABLE_COLLISION.read_text())["primitives"]:
            if p["type"] == "box":
                shape = sim_utils.CuboidCfg(size=tuple(p["size"]), visual_material=look)
            else:
                shape = sim_utils.CylinderCfg(radius=p["radius"], height=p["length"], axis="Z", visual_material=look)
            shape.func(f"/World/Collision/{p['name']}", shape, translation=tuple(p["xyz"]))


def render(sim, out: Path):
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.sensors import Camera, CameraCfg
    from PIL import Image

    cameras = {}
    for name, (_, _, focal) in VIEWS.items():
        spawn = sim_utils.PinholeCameraCfg(focal_length=focal, clipping_range=(0.05, 20.0))
        cfg = CameraCfg(prim_path=f"/World/Cam_{name}", height=720, width=1280, data_types=["rgb"], spawn=spawn)
        cameras[name] = Camera(cfg)
    sim.reset()
    for name, (eye, target, _) in VIEWS.items():
        eye, target = torch.tensor([eye], device=sim.device), torch.tensor([target], device=sim.device)
        cameras[name].set_world_poses_from_view(eye, target)
    for _ in range(30):  # let the renderer converge
        sim.step()
    out.mkdir(parents=True, exist_ok=True)
    for name, camera in cameras.items():
        camera.update(sim.get_physics_dt())
        Image.fromarray(camera.data.output["rgb"][0, ..., :3].cpu().numpy()).save(out / f"table_{name}.png")
        print(f"saved {out / f'table_{name}.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--render", type=Path, metavar="DIR", help="save a top, a corner and a side view to DIR instead"
    )
    parser.add_argument("--collision", action="store_true", help="overlay the collision primitives")
    args = parser.parse_args()
    if not TABLE_USD.exists():
        sys.exit(f"{TABLE_USD} is missing: run tools/convert_table_mesh.py, or `git lfs pull` if it is a pointer file")

    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab.sim import SimulationCfg

    headless = args.render is not None
    sim_cfg = SimulationCfg(dt=0.01)
    if not headless:
        # Isaac Lab opens a window only for a Kit visualizer; without one it runs headless
        from isaaclab_visualizers.kit import KitVisualizerCfg

        sim_cfg.visualizer_cfgs = KitVisualizerCfg(eye=(0.0, -3.2, 2.6), lookat=(0.0, 0.3, 0.0))
    with launch_simulation(sim_cfg, {"require_kit": True, "headless": headless, "enable_cameras": headless}):
        import isaaclab.sim as sim_utils

        sim = sim_utils.SimulationContext(sim_cfg)
        build_scene(args.collision)
        if headless:
            render(sim, args.render)
            return
        import omni.kit.app

        sim.reset()
        app = omni.kit.app.get_app()
        while app.is_running():
            sim.step()


if __name__ == "__main__":
    main()
