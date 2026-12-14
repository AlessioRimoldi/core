"""How high can the arm hold the camera for the planning views?

    pixi run python src/snookerbot/snookerbot_description/tools/camera_height.py --urdf /tmp/snookerbot.urdf \
        [--clearance 0.085]

The planning Monte Carlo (snooker_perception/tools/planning_camera_sim.py) takes its views from
snooker_perception.geometry.views: at every station the camera is CAM_OUT outside the cushion nose, h above the
cloth, looking at the cloth 0.9 m inwards at three yaws. This finds the highest h at which the arm reaches every
view of the base case (12 stations): IK and collisions as in reach_map.py, any base position outside the clearance
ring, and the rolls about the optical axis that reach_map tries.

Assumed: the camera is not in the URDF, so its optical centre is the TCP (on the cue axis under the flange) and it
looks along the cue. The cue is out as for a 0.35 m shot.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reach_map import SRC, Scene  # noqa: E402

sys.path.insert(0, str(SRC / "snookerbot/snooker_perception"))
from snooker_perception.geometry import views  # noqa: E402

N_SIDE = 5  # stations per long side in planning_camera_sim's base case (12 stations)


def camera_poses(scene, c, d, psi):
    """Tool0 poses (N, 4, 4) for cameras at c (N, 3) looking along d (N, 3), rolled psi [rad] about the axis.

    The same TCP frame as reach_map's Scene.tool_poses: x along the cue, z from the flange to the cue axis.
    """
    phi, th = torch.atan2(d[:, 1], d[:, 0]), torch.asin(-d[:, 2])
    z0 = torch.zeros_like(phi)
    up = torch.stack([torch.sin(th) * torch.cos(phi), torch.sin(th) * torch.sin(phi), torch.cos(th)], -1)
    side = torch.stack([-torch.sin(phi), torch.cos(phi), z0], -1)
    z = -(math.cos(psi) * up + math.sin(psi) * side)
    T = torch.zeros(len(c), 4, 4, device=scene.device)
    T[:, :3, 0], T[:, :3, 1], T[:, :3, 2], T[:, :3, 3] = d, torch.linalg.cross(z, d), z, c
    T[:, 3, 3] = 1.0
    return T @ scene.T_tcp_tool0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", required=True, help="expanded snookerbot.urdf.xacro")
    ap.add_argument("--clearance", type=float, default=0.085, help="UR base axis to the table's outer edge [m]")
    ap.add_argument("--rolls", type=float, nargs="+", default=[0, -45, 45, -90, 90], help="[deg], as reach_map")
    ap.add_argument("--heights", type=float, nargs=3, default=[0.2, 1.4, 0.01], help="start stop step [m]")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    scene = Scene(args.urdf, args.clearance, 0.35, 0.005, dev)
    hs = np.arange(*args.heights)
    ok = []
    for h in hs:
        vl, _ = views(h, N_SIDE)
        c = torch.tensor(np.array([v[1] for v in vl]), dtype=torch.float32, device=dev)
        d = torch.tensor(np.array([v[0][2] for v in vl]), dtype=torch.float32, device=dev)  # optical axis
        T = torch.cat([camera_poses(scene, c, d, math.radians(psi)) for psi in args.rolls])
        ok.append(scene.feasible(T).reshape(len(args.rolls), -1).any(0).cpu().numpy())
    ok = np.array(ok)  # (heights, views)
    print(f"UR base {scene.z_base:+.3f} m from the cloth; {ok.shape[1]} views per height")
    for h, row in zip(hs, ok, strict=True):
        if round(h * 100) % 5 == 0:
            print(f"  h {h:.2f} m: {row.mean():6.1%} of views reachable")
    full = hs[ok.all(1)]
    print(f"highest h with every view reachable: {full.max():.2f} m" if full.size else "no h reaches every view")


if __name__ == "__main__":
    main()
