"""Table-frame geometry shared by the simulations and the pipeline.

Frame (snooker_physics.table): origin at the centre of the playing area, x across the width, y from the
baulk cushion to the top cushion, z up, z = 0 on the cloth.
"""

import numpy as np

from snooker_physics.table import TableSpec

RAIL_TOP = 0.0408  # rail-top height above the cloth in the table model (convert_table_mesh.RAIL_TOP) [m]
TAG_SIZE = 0.04  # AprilTag black square [m]
TAG_OUT = 0.10  # tag centre outside the cushion nose [m]
TAG_STEP = 0.25  # spacing along the rails [m]
TAG_LIFT = 2e-4  # tag surface above the rail top, against z-fighting in renders [m]
CAM_OUT = 0.06  # planning camera this far outside the cushion nose [m]


def tag_centres(spec: TableSpec | None = None) -> np.ndarray:
    """(T, 2) tag centres: every TAG_STEP along all four rails, none at the middle pockets."""
    spec = spec or TableSpec()
    hw, hl = spec.width / 2, spec.length / 2
    c = []
    for y in np.arange(-hl + 0.15, hl - 0.1, TAG_STEP):
        if abs(y) > 0.12:  # middle pockets
            c += [(hw + TAG_OUT, y), (-hw - TAG_OUT, y)]
    for x in np.arange(-hw + 0.15, hw - 0.1, TAG_STEP):
        c += [(x, hl + TAG_OUT), (x, -hl - TAG_OUT)]
    return np.array(c)


def tag_corners(spec: TableSpec | None = None) -> np.ndarray:
    """(T, 4, 3) corners of the black squares in the detector's order (top-left, top-right,
    bottom-right, bottom-left of the marker image). Every tag lies flat with its image top towards +y,
    so seen from above it reads normally with +x to the right."""
    c = tag_centres(spec)
    s = TAG_SIZE / 2
    off = np.array([[-s, s], [s, s], [s, -s], [-s, -s]])
    xy = c[:, None, :] + off
    return np.concatenate([xy, np.full(xy.shape[:2] + (1,), RAIL_TOP + TAG_LIFT)], -1)


def look_at(c, p) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera rotation (OpenCV camera axes) and centre of a camera at c looking at p, z up."""
    c, p = np.asarray(c, float), np.asarray(p, float)
    z = (p - c) / np.linalg.norm(p - c)
    x = np.cross(z, [0, 0, 1.0])
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("look_at: the view direction is vertical, so the image's x axis is undefined")
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z]), c


def stations(n_side: int, spec: TableSpec | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """(position xy, inward unit vector): n_side along each long side and one at each end."""
    spec = spec or TableSpec()
    hw, hl = spec.width / 2, spec.length / 2
    st = [(np.array([s * (hw + CAM_OUT), y]), np.array([-s, 0.0]))
          for y in np.linspace(-hl + 0.4, hl - 0.4, n_side) for s in (1, -1)]
    st += [(np.array([0.0, s * (hl + CAM_OUT)]), np.array([0.0, -s])) for s in (1, -1)]
    return st


def views(h: float, n_side: int, d_look: float = 0.9, yaws=(-35, 0, 35), spec: TableSpec | None = None):
    """Planning views: at every station, one view per yaw aimed at a point d_look inwards on the cloth.

    Returns ([(Rwc, c), ...], number of stations).
    """
    st = stations(n_side, spec)
    out = []
    for pos, inward in st:
        for yaw in np.radians(yaws):
            d = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ inward
            out.append(look_at([*pos, h], [*(pos + d_look * d), 0.0]))
    return out, len(st)


def triangulate(origins: np.ndarray, dirs: np.ndarray, iters: int = 2) -> np.ndarray:
    """Point nearest to rays (origins (N, 3), directions (N, 3)) in least squares, each ray weighted by
    1 / distance^2 (an angular error moves a far ray further)."""
    d = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    P = np.eye(3)[None] - d[:, :, None] * d[:, None, :]  # projectors across each ray
    w = np.ones(len(d))
    for _ in range(iters):
        X = np.linalg.solve((w[:, None, None] * P).sum(0), (w[:, None, None] * P @ origins[:, :, None]).sum(0)[:, 0])
        w = 1 / np.maximum(np.linalg.norm(X - origins, axis=1), 1e-3) ** 2
    return X


def ray_plane(c: np.ndarray, d: np.ndarray, z: float) -> np.ndarray:
    """xy where rays from c along world directions d (N, 3) meet the plane at height z."""
    s = (z - c[2]) / d[:, 2]
    return c[:2] + s[:, None] * d[:, :2]


def backproject(Re: np.ndarray, ce: np.ndarray, K: np.ndarray, uv: np.ndarray, z: float):
    """Pinhole ray-plane intersection at height z, its Jacobian in the pixel (N, 2, 2), and its shift
    per unit of plane height (N, 2)."""

    def hit(u):
        d = np.c_[(u - K[:2, 2]) / [K[0, 0], K[1, 1]], np.ones(len(u))] @ Re
        return ray_plane(ce, d, z), d

    p, d = hit(uv)
    J = np.stack([hit(uv + [1, 0])[0] - p, hit(uv + [0, 1])[0] - p], -1)
    return p, J, d[:, :2] / d[:, 2:]


def view_covariance(J: np.ndarray, g: np.ndarray, sigma_px: float, sigma_z: float) -> np.ndarray:
    """2 x 2 covariance of a per-view ball estimate: pixel noise through J plus plane-height error along g."""
    return sigma_px**2 * J @ J.transpose(0, 2, 1) + sigma_z**2 * g[:, :, None] * g[:, None, :]


def fuse(info: np.ndarray, vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Covariance-weighted mean from accumulated information (N, 2, 2) and vectors (N, 2).

    Returns estimates (N, 2), NaN where a ball has no constraint, and the mask of seen balls."""
    seen = np.linalg.det(info) > 0
    est = np.full(vec.shape, np.nan)
    est[seen] = np.linalg.solve(info[seen], vec[seen][:, :, None])[:, :, 0]
    return est, seen
