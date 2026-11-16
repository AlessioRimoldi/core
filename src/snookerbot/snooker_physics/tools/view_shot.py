"""Watch a shot in Isaac Lab: the cue test rig and the ball simulator in the Newton GL viewer.

    pixi run python src/snookerbot/snooker_physics/tools/view_shot.py              # cue ball into a red
    pixi run python src/snookerbot/snooker_physics/tools/view_shot.py --full-rack  # up the table into the pack

The rig pushes its cue with a constant force, the cue strikes the cue ball, and the shot plays
out in real time. When every ball is at rest the episode resets and the same shot runs again.
Close the window to quit. The table (bed, cushions, pockets) is drawn for orientation only;
the ball simulator has its own geometry (table.py). The cue rig is not the robot (see isaac/rig_env.py).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--full-rack", action="store_true", help="all 22 balls; the shot goes up the table into the pack")
parser.add_argument("--force", type=float, default=0.5, help="cue push as a fraction of the rig's 20 N")
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--seconds", type=float, default=0.0, help="quit after this much simulated time (0: never)")
parser.add_argument("--speed", type=float, default=1.0, help="playback speed relative to real time")
args = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
from isaaclab.app.sim_launcher import launch_simulation  # noqa: E402
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg  # noqa: E402

from snooker_physics.isaac.rig_env import RigEnv, RigEnvCfg  # noqa: E402
from snooker_physics.table import TableSpec, build_geometry  # noqa: E402

BALL_COLORS = (
    [(0.95, 0.95, 0.9)]
    + [(0.75, 0.05, 0.05)] * 15
    + [(0.95, 0.85, 0.1), (0.05, 0.5, 0.15), (0.45, 0.25, 0.1), (0.1, 0.2, 0.8), (0.95, 0.5, 0.6), (0.03, 0.03, 0.03)]
)


class ViewRigEnv(RigEnv):
    """RigEnv with a visual-only table and snooker ball colours in every world."""

    def _add_world(self, builder, world_index, world_pos, world_quat):
        first_body = builder.body_count
        super()._add_world(builder, world_index, world_pos, world_quat)
        for s, body in enumerate(builder.shape_body):
            label = builder.body_label[body] if body >= first_body else ""
            if label.split("/")[-1].startswith("ball_"):
                builder.shape_color[s] = BALL_COLORS[int(label.split("ball_")[-1])]
        add_table_visual(builder)


def add_table_visual(builder):
    """Bed, cushions along the nose lines and pocket openings, in the table frame (bed top at z = 0)."""
    spec, geo = TableSpec(), build_geometry()
    cfg = builder.ShapeConfig(has_shape_collision=False, density=0.0)
    cw, height = spec.cushion_width, 0.04
    rim = cw + 0.08
    builder.add_shape_box(
        -1, xform=wp.transform((0.0, 0.0, -0.032), wp.quat_identity()), hx=spec.width / 2 + rim, hy=spec.length / 2 + rim,
        hz=0.03, cfg=cfg, color=(0.36, 0.2, 0.08),
    )  # fmt: skip
    builder.add_shape_box(
        -1, xform=wp.transform((0.0, 0.0, -0.0005), wp.quat_identity()), hx=spec.width / 2 + cw, hy=spec.length / 2 + cw,
        hz=0.0005, cfg=cfg, color=(0.05, 0.42, 0.15),
    )  # fmt: skip
    for p0, p1, n in zip(geo.line_p0, geo.line_p1, geo.line_n, strict=True):
        mid = (p0 + p1) / 2 + n * cw / 2
        d = p1 - p0
        q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(np.arctan2(d[1], d[0])))
        builder.add_shape_box(
            -1, xform=wp.transform((mid[0], mid[1], height / 2), q), hx=float(np.linalg.norm(d)) / 2, hy=cw / 2,
            hz=height / 2, cfg=cfg, color=(0.04, 0.33, 0.12),
        )  # fmt: skip
    for c, r in zip(geo.pocket_c, geo.pocket_r, strict=True):
        builder.add_shape_cylinder(
            -1, xform=wp.transform((c[0], c[1], 0.0005), wp.quat_identity()), radius=float(r), half_height=0.001, cfg=cfg,
            color=(0.02, 0.02, 0.02),
        )  # fmt: skip


cfg = RigEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.fast_forward = False  # real time, so the viewer sees the balls move
cfg.full_rack = args.full_rack
cfg.episode_length_s = 30.0
eye, lookat = ((0.0, -3.2, 2.6), (0.0, 0.3, 0.0)) if args.full_rack else ((-0.5, -1.1, 0.9), (0.45, 0.0, 0.0))
cfg.sim.visualizer_cfgs = NewtonGLVisualizerCfg(eye=eye, lookat=lookat, background_color=(0.15, 0.15, 0.17))

with launch_simulation(cfg, {"device": "cuda:0"}):
    env = ViewRigEnv(cfg)
    env.reset()
    step_dt = cfg.sim.dt * cfg.decimation
    action = torch.full((env.num_envs, 1), args.force, device=env.device)
    start, steps = time.perf_counter(), 0
    while env.sim.is_running():  # until the viewer window is closed
        _, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        if bool(terminated[0]) or bool(truncated[0]):
            print(f"t={steps * step_dt:6.2f} s  shot finished, cue ball hit a ball: {bool(reward[0])}")
        if args.seconds and steps * step_dt >= args.seconds:
            break
        lag = start + steps * step_dt / args.speed - time.perf_counter()
        if lag > 0:
            time.sleep(lag)
    env.close()
