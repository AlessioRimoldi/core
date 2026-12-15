"""Write the cue tip meshes for the robot model: the leather tip with its rounded front.

URDF has no dome shape, so cue_end_effector.xacro draws the tip from a mesh. This writes one binary STL (in metres)
for every cue piece and tip shape in config/cues.yaml: meshes/cues/<cue>_tip_<shape>.stl. Frame: the `cue` link's,
apex at the origin, the tip running back along -x. The front is a spherical cap of the shape's dome radius
(Alciatore TP B-1), the rest a cylinder. Switching `tip.shape` needs no rerun; changing a tip's size or adding a
cue or shape does.

Only numpy and PyYAML are needed:
    python3 tools/make_cue_tip_meshes.py
"""
import struct
from pathlib import Path

import numpy as np
import yaml

PKG = Path(__file__).resolve().parents[1]
SEGMENTS = 64  # around the axis
ARC = 16  # along the dome
STL = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])


def profile(r_dome, radius, length):
    """Profile (x, rho) from the apex over the dome and down the side to the rear rim."""
    if r_dome < radius:
        raise ValueError(f"dome radius {r_dome} m is smaller than the tip radius {radius} m")
    height = r_dome - np.sqrt(r_dome**2 - radius**2)
    if height >= length:
        raise ValueError(f"dome height {height:.4f} m does not fit in the tip length {length} m")
    rho = np.linspace(0.0, radius, ARC + 1)
    x = np.sqrt(r_dome**2 - rho**2) - r_dome
    return np.append(x, -length), np.append(rho, radius)


def revolve(x, rho):
    """Triangles (n, 3, 3) of the profile turned about x, closed by a flat rear face; normals point outwards."""
    phi = np.linspace(0.0, 2 * np.pi, SEGMENTS, endpoint=False)
    rings = np.stack([np.broadcast_to(x[:, None], (len(x), SEGMENTS)), rho[:, None] * np.cos(phi),
                      rho[:, None] * np.sin(phi)], -1)
    nxt = np.roll(np.arange(SEGMENTS), -1)
    tris = [np.stack([rings[0], rings[1], rings[1][nxt]], 1)]  # fan around the apex (rho = 0)
    for a, b in zip(rings[1:-1], rings[2:], strict=True):
        tris += [np.stack([a, b, b[nxt]], 1), np.stack([a, b[nxt], a[nxt]], 1)]
    rim = rings[-1]
    centre = np.broadcast_to([x[-1], 0.0, 0.0], rim.shape)
    tris.append(np.stack([centre, rim[nxt], rim], 1))
    return np.concatenate(tris)


def write_stl(path, tris):
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    data = np.zeros(len(tris), STL)
    data["normal"] = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    data["vertices"] = tris
    path.write_bytes(b"cue tip, tools/make_cue_tip_meshes.py".ljust(80) + struct.pack("<I", len(tris)) + data.tobytes())


cfg = yaml.safe_load((PKG / "config/cues.yaml").read_text())
out = PKG / "meshes/cues"
out.mkdir(exist_ok=True)
for cue, piece in cfg["cues"].items():
    tip = piece["tip"]
    for shape, r_dome in cfg["tip_shapes"].items():
        x, rho = profile(r_dome, tip["diameter"] / 2, tip["length"])
        path = out / f"{cue}_tip_{shape}.stl"
        write_stl(path, revolve(x, rho))
        print(f"{path.relative_to(PKG)}: dome radius {r_dome * 1e3:.2f} mm, dome height {-x[ARC] * 1e3:.3f} mm")
