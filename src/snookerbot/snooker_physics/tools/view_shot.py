"""Watch a shot in Isaac Lab: the cue test rig and the ball simulator in the Newton GL viewer.

    pixi run python src/snookerbot/snooker_physics/tools/view_shot.py              # cue ball into a red
    pixi run python src/snookerbot/snooker_physics/tools/view_shot.py --full-rack  # up the table into the pack
    pixi run python src/snookerbot/snooker_physics/tools/view_shot.py --no-red --force 0.02 --k-nap 0.3   # slow, curving
    pixi run python src/snookerbot/snooker_physics/tools/view_shot.py --seconds 5 --record shot.mp4      # save a video

The rig pushes its cue with a constant force, the cue strikes the cue ball, and the shot plays
out in real time. When every ball is at rest the episode resets and the same shot runs again.
The cue ball leaves a trail. In the two-ball scene it is played across the table, so a slow shot
shows the nap curving it downstream (towards the top cushion, +y).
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
parser.add_argument("--k-nap", type=float, default=None, help="nap strength in [0, 1) (default: the BallParams prior)")
parser.add_argument("--no-red", action="store_true", help="two-ball scene: move the red out of the cue ball's path")
parser.add_argument("--record", default=None, help="write the viewer's frames to this video file (one frame per env step)")
parser.add_argument("--eye", type=float, nargs=3, default=None, help="camera position x y z [m]")
parser.add_argument("--lookat", type=float, nargs=3, default=None, help="camera target x y z [m]")
args = parser.parse_args()

import imageio  # noqa: E402
import newton  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
from isaaclab.app.sim_launcher import launch_simulation  # noqa: E402
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg  # noqa: E402

from snooker_physics import types as T  # noqa: E402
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


# Cushion cross-section from the legacy 3D model of the table (tools/fit_table_mesh.py): (distance
# behind the nose, height above the bed). Undercut from the bed up to the nose band at 31-41 mm; the
# top and the back follow at the cushion's depth.
CUSHION_PROFILE = [(0.012, 0.0), (0.0058, 0.0152), (0.0011, 0.0274), (0.0, 0.0311), (0.0, 0.0408)]


def add_table_visual(builder):
    """Bed, cushions along the nose lines and jaw arcs, and pocket capture circles (table frame, bed top at z = 0)."""
    spec, geo = TableSpec(), build_geometry()
    cfg = builder.ShapeConfig(has_shape_collision=False, density=0.0)
    cw, rim = spec.cushion_width, spec.cushion_width + 0.08
    builder.add_shape_box(
        -1, xform=wp.transform((0.0, 0.0, -0.032), wp.quat_identity()), hx=spec.width / 2 + rim, hy=spec.length / 2 + rim,
        hz=0.03, cfg=cfg, color=(0.36, 0.2, 0.08),
    )  # fmt: skip
    builder.add_shape_box(
        -1, xform=wp.transform((0.0, 0.0, -0.0005), wp.quat_identity()), hx=spec.width / 2 + cw, hy=spec.length / 2 + cw,
        hz=0.0005, cfg=cfg, color=(0.05, 0.42, 0.15),
    )  # fmt: skip
    # Cushions: the profile swept along every nose line and jaw arc, as one mesh. Each piece is a list
    # of stations (nose point, unit normal into the cushion, depth of the cushion behind the nose).
    pieces = [[(p0, n, cw), (p1, n, cw)] for p0, p1, n in zip(geo.line_p0, geo.line_p1, geo.line_n, strict=True)]
    for c, r, d, cos_half in zip(geo.arc_c, geo.arc_r, geo.arc_dir, geo.arc_cos_half, strict=True):
        # the cushion lies on the side of the arc's centre; keep its depth short of the centre
        a = np.arctan2(d[1], d[0]) + np.linspace(-1.0, 1.0, 13) * np.arccos(cos_half)
        u = np.c_[np.cos(a), np.sin(a)]
        pieces.append([(c + r * ui, -ui, min(cw, 0.8 * float(r))) for ui in u])
    vertices, indices = [], []
    for stations in pieces:
        rings = []
        for p, n, depth in stations:
            ring = [(p[0] + s * n[0], p[1] + s * n[1], z) for s, z in CUSHION_PROFILE + [(depth, 0.0408), (depth, 0.0)]]
            rings.append(len(vertices) + np.arange(len(ring)))
            vertices += ring
        m = len(rings[0])
        for ra, rb in zip(rings[:-1], rings[1:], strict=True):
            for k in range(m):
                a0, a1, b0, b1 = ra[k], ra[(k + 1) % m], rb[k], rb[(k + 1) % m]
                indices += [a0, b0, a1, a1, b0, b1]
        for ring in (rings[0], rings[-1]):  # end caps (the profile is convex)
            for k in range(1, m - 1):
                indices += [ring[0], ring[k], ring[k + 1]]
    indices += [i for tri in np.reshape(indices, (-1, 3)) for i in tri[::-1]]  # both sides, whatever the winding
    mesh = newton.Mesh(np.array(vertices), np.array(indices), compute_inertia=False, is_solid=False)
    builder.add_shape_mesh(-1, mesh=mesh, cfg=cfg, color=(0.04, 0.33, 0.12))
    for c, r in zip(geo.pocket_c, geo.pocket_r, strict=True):
        builder.add_shape_cylinder(
            -1, xform=wp.transform((c[0], c[1], 0.0005), wp.quat_identity()), radius=float(r), half_height=0.001, cfg=cfg,
            color=(0.02, 0.02, 0.02),
        )  # fmt: skip


cfg = RigEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.fast_forward = False  # real time, so the viewer sees the balls move
cfg.full_rack = args.full_rack
if args.no_red:
    cfg.red_position = (0.0, 1.2)  # up the table, out of the way of a shot across it
cfg.episode_length_s = 30.0
eye, lookat = ((0.0, -3.2, 2.6), (0.0, 0.3, 0.0)) if args.full_rack else ((-0.5, -1.1, 0.9), (0.45, 0.0, 0.0))
eye, lookat = tuple(args.eye or eye), tuple(args.lookat or lookat)
cfg.sim.visualizer_cfgs = NewtonGLVisualizerCfg(eye=eye, lookat=lookat, background_color=(0.15, 0.15, 0.17))

with launch_simulation(cfg, {"device": "cuda:0"}):
    env = ViewRigEnv(cfg)
    if args.k_nap is not None:
        params = env.balls.params.numpy()
        params[:, T.P_K_NAP] = args.k_nap
        env.balls.set_params(params)  # validated (k_nap must stay below 1)
    env.reset()
    step_dt = cfg.sim.dt * cfg.decimation
    action = torch.full((env.num_envs, 1), args.force, device=env.device)
    viewer = env.sim.visualizers[0]._viewer if env.sim.visualizers else None
    origin, radius = env.coupling.table_origin.numpy()[0], env.balls.params.numpy()[0, T.P_R]
    print(f"k_nap {env.balls.params.numpy()[0, T.P_K_NAP]}")
    trail = []
    writer = imageio.get_writer(args.record, fps=round(1 / step_dt), quality=8) if args.record and viewer else None
    start, steps = time.perf_counter(), 0
    while env.sim.is_running():  # until the viewer window is closed
        _, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        if viewer is not None:  # trail of the cue ball in env 0
            xy = env.balls.pos.numpy()[0, T.CUE_BALL]
            trail.append(origin + np.array([xy[0], xy[1], radius]))
            n_points = len(trail)
            points = wp.array(np.array(trail, dtype=np.float32), dtype=wp.vec3, device=env.device)
            radii = wp.full(n_points, 0.004, dtype=wp.float32, device=env.device)
            colors = wp.full(n_points, wp.vec3(1.0, 0.6, 0.1), dtype=wp.vec3, device=env.device)
            viewer.log_points("/trail/cue_ball", points, radii, colors)
        if writer is not None:
            writer.append_data(viewer.get_frame().numpy())
        if bool(terminated[0]) or bool(truncated[0]):
            # The env has already reset: the last trail point belongs to the next shot.
            rest = trail[-2][:2] - origin[:2] if len(trail) > 1 else np.full(2, np.nan)
            print(f"t={steps * step_dt:6.2f} s  shot finished, cue ball hit a ball: {bool(reward[0])}, rest at {rest.round(3)}")
            trail = []
        if args.seconds and steps * step_dt >= args.seconds:
            break
        if writer is not None:  # recording: as fast as possible, the video plays in real time
            continue
        lag = start + steps * step_dt / args.speed - time.perf_counter()
        if lag > 0:
            time.sleep(lag)
    if writer is not None:
        writer.close()
    env.close()
