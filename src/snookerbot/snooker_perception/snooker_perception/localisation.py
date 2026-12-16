"""Camera pose from the table's own geometry, with or without AprilTags.

The prior is the table's 3D edges (table_model: cushion and rail borders, rail rims, pocket rims at
cloth level, pocket plates). From a start pose (the robot's own guess, MiR odometry + arm):
1. visibility of the model edges by ray casting against the table mesh (warp BVH);
2. coarse search over camera position x, y and heading around the start pose: projected model edges
   scored against a distance map of the image edges (quarter resolution);
3. refinement of all 6 degrees of freedom: each projected model point searches along its normal for
   the image edge; robust Gauss-Newton on the point-to-edge distances, re-searching as the pose
   moves; quarter resolution first, then full resolution with narrow windows. Tag corners, when
   given, enter the same least squares.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
import warp as wp
from scipy.ndimage import gaussian_filter1d

from .camera import CameraModel
from .table_model import TABLE_GLB, TableEdges

wp.config.quiet = True


@wp.kernel
def _first_hit(mesh: wp.uint64, origin: wp.vec3, targets: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    d = targets[i] - origin
    length = wp.length(d)
    q = wp.mesh_query_ray(mesh, origin, d / length, length + 1.0)
    if q.result:
        out[i] = q.t
    else:
        out[i] = 1.0e9


class Occluder:
    """The table mesh above the floor, for line-of-sight tests."""

    def __init__(self, path=TABLE_GLB, z_min: float = -0.15, device: str = "cpu"):
        import trimesh

        s = trimesh.load(path)
        m = trimesh.util.concatenate(list(s.geometry.values()))
        m = m.submesh([np.flatnonzero(m.triangles_center[:, 2] > z_min)], append=True)
        self.device = device
        self._pts = wp.array(m.vertices.astype(np.float32), dtype=wp.vec3, device=device)
        self._idx = wp.array(m.faces.astype(np.int32).ravel(), dtype=int, device=device)
        self.mesh = wp.Mesh(points=self._pts, indices=self._idx)

    def visible(self, c: np.ndarray, X: np.ndarray, tol: float = 0.003) -> np.ndarray:
        """Points X (N, 3) that the camera at c sees, not hidden by the table itself."""
        if len(X) == 0:
            return np.zeros(0, bool)
        tg = wp.array(X.astype(np.float32), dtype=wp.vec3, device=self.device)
        out = wp.zeros(len(X), dtype=float, device=self.device)
        wp.launch(_first_hit, dim=len(X), inputs=[self.mesh.id, wp.vec3(*map(float, c)), tg, out], device=self.device)
        return out.numpy() >= np.linalg.norm(X - c, axis=1) - tol


def scaled_camera(cam: CameraModel, s: int) -> CameraModel:
    """The camera at 1/s resolution (pixel u -> (u + 0.5) / s - 0.5)."""
    import copy

    c = copy.copy(cam)
    c.K = cam.K.copy()
    c.K[:2, :2] /= s
    c.K[:2, 2] = (cam.K[:2, 2] + 0.5) / s - 0.5
    c.f_px = cam.f_px / s
    c.width, c.height = cam.width // s, cam.height // s
    return c


def _project(cam, X, rvec, tvec, jac=False):
    uv, J = cv2.projectPoints(X.reshape(-1, 1, 3), rvec, tvec, cam.K, cam.dist)
    return (uv.reshape(-1, 2), J[:, :6]) if jac else uv.reshape(-1, 2)


def _normals(cam, X, T, rvec, tvec):
    a = _project(cam, X - 0.002 * T, rvec, tvec)
    b = _project(cam, X + 0.002 * T, rvec, tvec)
    t = b - a
    n = np.c_[-t[:, 1], t[:, 0]]
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def search_edges(grey: np.ndarray, uv: np.ndarray, nrm: np.ndarray, window: float, step: float = 0.25,
                 sigma: float = 1.0, min_rel: float = 0.25):
    """Signed distance along each normal to the image edge nearest the projected point (either polarity),
    and which points found one."""
    off = np.arange(-window, window + step / 2, step)
    P = uv[:, None, :] + off[None, :, None] * nrm[:, None, :]
    h, w = grey.shape
    inside = (P[..., 0] >= 1).all(1) & (P[..., 1] >= 1).all(1) & (P[..., 0] < w - 2).all(1) & (P[..., 1] < h - 2).all(1)
    prof = cv2.remap(grey, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    a = np.abs(gaussian_filter1d(prof, sigma / step, axis=1, order=1))
    is_max = np.zeros_like(a, bool)
    is_max[:, 1:-1] = (a[:, 1:-1] >= a[:, :-2]) & (a[:, 1:-1] > a[:, 2:])
    top = np.where(inside, a.max(1), 0)
    if not (top > 0).any():
        return np.zeros(len(uv)), np.zeros(len(uv), bool)
    is_max &= a >= min_rel * np.median(top[top > 0])
    k = np.argmin(np.where(is_max, np.abs(off)[None], np.inf), axis=1)
    ok = inside & is_max[np.arange(len(uv)), k]
    k = np.clip(k, 1, len(off) - 2)
    g0, g1, g2 = (a[np.arange(len(uv)), k + j] for j in (-1, 0, 1))
    den = g0 - 2 * g1 + g2
    o = np.where(np.abs(den) > 1e-12, 0.5 * (g0 - g2) / den, 0.0)
    return off[k] + np.clip(o, -1, 1) * step, ok


def _edge_map(grey: np.ndarray):
    g8 = (255 * np.sqrt(np.clip(grey, 0, None) / max(float(grey.max()), 1e-9))).astype(np.uint8)
    g8 = cv2.GaussianBlur(g8, (0, 0), 1.0)
    med = float(np.median(cv2.magnitude(cv2.Sobel(g8, cv2.CV_32F, 1, 0), cv2.Sobel(g8, cv2.CV_32F, 0, 1))))
    e = cv2.Canny(g8, max(5.0, 0.7 * med), max(15.0, 2.0 * med))
    return cv2.distanceTransform(255 - e, cv2.DIST_L2, 3)


def coarse_search(cam_low: CameraModel, grey_low: np.ndarray, X: np.ndarray, Rwc0, c0, span_xy: float,
                  span_yaw_deg: float, step_xy: float = 0.015, step_yaw_deg: float = 0.5, trunc: float = 8.0,
                  top_k: int = 8):
    """Camera positions (x, y) and headings near the start pose, ranked by the chamfer score of the
    projected model points X (N, 3) on the quarter-resolution image. Returns the top_k distinct
    candidates [(score, Rwc, c)] (more than 3 cm or 1 deg apart): tilt and height are not searched,
    so the best grid point need not be the right one; the candidates are refined and compared."""
    dt = np.minimum(_edge_map(grey_low), trunc)
    h, w = dt.shape
    d = np.arange(-span_xy, span_xy + 1e-9, step_xy)
    dx, dy = (a.ravel() for a in np.meshgrid(d, d))
    shifts = np.c_[dx, dy, np.zeros_like(dx)]
    cands = []  # (score, yaw, shift)
    for yaw in np.radians(np.arange(-span_yaw_deg, span_yaw_deg + 1e-9, step_yaw_deg)):
        cz, sz = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])  # camera turned by yaw about world z
        Rwc = Rwc0 @ Rz.T
        Y = (X - c0) @ Rwc.T  # (N, 3) camera frame at zero shift
        S = shifts @ Rwc.T  # (M, 3)
        for k in range(0, len(S), 128):
            Xc = Y[None] - S[k : k + 128, None]  # (m, N, 3)
            z = Xc[..., 2]
            uv = cam_low.project_camera(Xc.reshape(-1, 3)).reshape(*z.shape, 2)
            ok = (z > 0.05) & (uv[..., 0] >= 0) & (uv[..., 1] >= 0) & (uv[..., 0] < w - 1) & (uv[..., 1] < h - 1)
            ui = np.clip(np.round(uv[..., 0]).astype(int), 0, w - 1)
            vi = np.clip(np.round(uv[..., 1]).astype(int), 0, h - 1)
            score = np.where(ok, dt[vi, ui], trunc).mean(1)
            cands += [(float(s_), yaw, shifts[k + j]) for j, s_ in enumerate(score)]
    cands.sort(key=lambda t: t[0])
    out = []
    for s_, yaw, sh in cands:
        if all(np.linalg.norm(sh - o[2]) > 0.03 or abs(yaw - o[1]) > np.radians(1.0) for o in out):
            out.append((s_, yaw, sh))
        if len(out) == top_k:
            break
    res = []
    for s_, yaw, sh in out:
        cz, sz = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])
        res.append((s_, Rwc0 @ Rz.T, c0 + sh))
    return res


def support(cam: CameraModel, grey: np.ndarray, X: np.ndarray, T: np.ndarray, Rwc, c, tol: float) -> float:
    """Fraction of the model points that sit within tol px of an image edge at this pose."""
    rvec, tvec = cv2.Rodrigues(Rwc)[0], (-Rwc @ c).reshape(3, 1)
    uv = _project(cam, X, rvec, tvec)
    dist, ok = search_edges(grey, uv, _normals(cam, X, T, rvec, tvec), 2 * tol)
    return float(np.mean(ok & (np.abs(dist) <= tol)))


def view_pose(Rwc0, c0, rel):
    """Pose of a view that the arm moved by rel = (Q, d) from view 0: Rwc = Q Rwc0, c = c0 + Rwc0^T d."""
    Q, d = rel
    return Q @ Rwc0, c0 + Rwc0.T @ d


def _nudge(Rwc0, c0, dx):
    """View-0 pose turned by the small world-frame rotation dx[:3] about its centre and moved by dx[3:]."""
    return Rwc0 @ cv2.Rodrigues(np.asarray(dx[:3], float).reshape(3, 1))[0].T, c0 + dx[3:]


def refine_joint(cams, greys, Xs, Ts, rels, Rwc0, c0, windows, iters: int = 3, edge_sigma: float = 0.3):
    """Robust Gauss-Newton for one station: several views whose relative poses (rels) the arm knows,
    sharing the 6 unknowns of view 0. Returns (Rwc0, c0, inliers, robust RMS, (sigma_pos_mm, sigma_rot_deg))."""
    n_in, rms, A = 0, np.nan, np.eye(6)
    for window in windows:
        for _ in range(iters):
            obs = []
            for cam, g, X, T, rel in zip(cams, greys, Xs, Ts, rels, strict=True):
                if len(X) == 0:
                    continue
                Rj, cj = view_pose(Rwc0, c0, rel)
                rvec, tvec = cv2.Rodrigues(Rj)[0], (-Rj @ cj).reshape(3, 1)
                uv = _project(cam, X, rvec, tvec)
                nrm = _normals(cam, X, T, rvec, tvec)
                dist, ok = search_edges(g, uv, nrm, window)
                if ok.sum():
                    obs.append((cam, rel, X[ok], nrm[ok], uv[ok] + dist[ok, None] * nrm[ok]))
            if sum(len(o[2]) for o in obs) < 12:
                return Rwc0, c0, 0, np.nan, (np.inf, np.inf)

            def residuals(R0, cc0):  # called only within this pass, so obs is current
                out = []
                for cam, rel, X, nrm, target in obs:  # noqa: B023
                    Rj, cj = view_pose(R0, cc0, rel)
                    uv = _project(cam, X, cv2.Rodrigues(Rj)[0], (-Rj @ cj).reshape(3, 1))
                    out.append(np.einsum("ni,ni->n", nrm, uv - target))
                return np.concatenate(out)

            r = residuals(Rwc0, c0)
            J = np.stack([(residuals(*_nudge(Rwc0, c0, h)) - r) / 1e-6 for h in np.eye(6) * 1e-6], 1)
            s = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.3 * edge_sigma)
            wgt = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(r), 1e-9))
            wgt[np.abs(r) > 4 * s + 1] = 0
            wv = wgt / edge_sigma**2
            A = J.T @ (wv[:, None] * J)
            dx = np.linalg.solve(A + 1e-6 * np.diag(np.diag(A)) + 1e-9 * np.eye(6), -J.T @ (wv * r))
            Rwc0, c0 = _nudge(Rwc0, c0, dx)
            n_in = int((wgt > 0).sum())
            rms = float(np.sqrt(np.sum(wgt * r**2) / max(wgt.sum(), 1e-9)))
    try:  # here the parameters are the world-frame nudge: rotation [rad] and centre [m] directly
        cov = np.linalg.inv(A) * max(rms / edge_sigma, 1.0) ** 2
        sig = (float(np.sqrt(np.linalg.eigvalsh(cov[3:, 3:]).max()) * 1e3),
               float(np.degrees(np.sqrt(np.linalg.eigvalsh(cov[:3, :3]).max()))))
    except np.linalg.LinAlgError:
        sig = (np.inf, np.inf)
    return Rwc0, c0, n_in, rms, sig


def localise_station(cam: CameraModel, greys, edges: TableEdges, occluder: Occluder | None, rels, Rwc0, c0,
                     span_xy: float = 0.18, span_yaw_deg: float = 6.0, max_points: int = 3000, rng=None,
                     min_support: float = 0.82, max_sigma_pos_mm: float = 2.0, max_sigma_rot_deg: float = 0.03,
                     full_candidates: int = 3):
    """Pose of view 0 of a station from all its views (relative poses rels from the arm). Candidates
    come from each view's coarse search, mapped to view 0, refined on all views together at quarter
    resolution; the best few are refined at full resolution and the best supported one is kept.

    Success needs a support (share of model points on an image edge within 1.5 px) of at least
    min_support: in the renders right stations scored 0.85-0.93 and wrong ones about 0.79 (2026-11-27);
    the covariance is too optimistic to tell them apart. Returns (Result for view 0, [view poses])."""
    rng = rng or np.random.default_rng(0)
    low = scaled_camera(cam, 4)
    lows = [cv2.resize(g, (low.width, low.height), interpolation=cv2.INTER_AREA) for g in greys]

    def visible(Rj, cj):
        uv, z = cam.project(edges.points, Rj, cj)
        m = (z > 0.05) & (uv[:, 0] > 20) & (uv[:, 1] > 20) & (uv[:, 0] < cam.width - 20) & (uv[:, 1] < cam.height - 20)
        idx = np.flatnonzero(m)
        if occluder is not None:
            idx = idx[occluder.visible(cj, edges.points[idx])]
        if len(idx) > max_points:
            idx = np.sort(rng.choice(idx, max_points, replace=False))
        return idx

    def sets(R0, cc0):
        out = [visible(*view_pose(R0, cc0, rel)) for rel in rels]
        return [edges.points[i] for i in out], [edges.tangents[i] for i in out]

    cands = []
    for rel, gl in zip(rels, lows, strict=True):
        Rj, cj = view_pose(Rwc0, c0, rel)
        idx = visible(Rj, cj)
        if len(idx) < 50:
            continue
        for _, Rc, cc in coarse_search(low, gl, edges.points[idx[:: max(1, len(idx) // 1500)]], Rj, cj,
                                       span_xy, span_yaw_deg, top_k=4):
            Q, d = rel  # back to view 0: Rwc0 = Q^T Rj, c0 = cj - Rwc0^T d
            R0 = Q.T @ Rc
            cands.append((R0, cc - R0.T @ d))
    low_ranked = []
    for R0, cc0 in cands:
        Xs, Ts = sets(R0, cc0)
        R0, cc0, _, _, _ = refine_joint([low] * len(rels), lows, Xs, Ts, rels, R0, cc0, [12, 8, 5, 3], iters=3)
        Xs, Ts = sets(R0, cc0)
        sup = np.mean([support(low, gl, X, T, *view_pose(R0, cc0, rel), 1.0) for gl, X, T, rel
                       in zip(lows, Xs, Ts, rels, strict=True) if len(X)] or [0.0])
        low_ranked.append((sup, R0, cc0))
    low_ranked.sort(key=lambda t: -t[0])
    best = None
    for _, R0, cc0 in low_ranked[:full_candidates]:  # the best few, compared again at full resolution
        Xs, Ts = sets(R0, cc0)
        R0, cc0, n_in, rms, sig = refine_joint([cam] * len(rels), greys, Xs, Ts, rels, R0, cc0, [8, 5, 3], iters=3)
        Xs, Ts = sets(R0, cc0)
        sup = float(np.mean([support(cam, g, X, T, *view_pose(R0, cc0, rel), 1.5) for g, X, T, rel
                             in zip(greys, Xs, Ts, rels, strict=True) if len(X)] or [0.0]))
        if best is None or sup > best[0]:
            best = (sup, R0, cc0, n_in, rms, sig)
    if best is None:
        return Result(Rwc0, c0, False), [view_pose(Rwc0, c0, rel) for rel in rels]
    sup, R0, cc0, n_in, rms, sig = best
    ok = n_in >= 100 and np.isfinite(rms) and sup >= min_support and sig[0] < max_sigma_pos_mm and sig[1] < max_sigma_rot_deg
    res = Result(R0, cc0, bool(ok), n_in, rms, dict(support=sup, sigma_pos_mm=sig[0], sigma_rot_deg=sig[1]))
    return res, [view_pose(R0, cc0, rel) for rel in rels]


@dataclass
class Result:
    Rwc: np.ndarray
    c: np.ndarray
    ok: bool
    n_edges: int = 0
    rms_px: float = np.nan
    info: dict = field(default_factory=dict)


def refine(cam: CameraModel, grey: np.ndarray, X: np.ndarray, T: np.ndarray, Rwc, c, windows,
           tags=None, tag_sigma: float = 0.3, edge_sigma: float = 0.3, iters: int = 3):
    """Robust Gauss-Newton on point-to-edge distances (and tag corner residuals). tags: (model (M, 3),
    detected (M, 2)). Returns (Rwc, c, inlier count, robust RMS [px]); the pose sigmas are left in
    ``refine.last_cov`` (infinite when a window finds too few edges)."""
    refine.last_cov = (np.inf, np.inf)
    rvec, tvec = cv2.Rodrigues(Rwc)[0], (-Rwc @ c).reshape(3, 1)
    n_in, rms = 0, np.nan
    for window in windows:
        for _ in range(iters):
            rows_J, rows_r, rows_w = [], [], []
            if X is not None and len(X):
                uv, J = _project(cam, X, rvec, tvec, jac=True)
                nrm = _normals(cam, X, T, rvec, tvec)
                dist, ok = search_edges(grey, uv, nrm, window)
                if ok.sum() >= 12:
                    Jn = np.einsum("ni,nij->nj", nrm[ok], J.reshape(-1, 2, 6)[ok])
                    r = -dist[ok]  # projected point minus observed edge, along the normal
                    s = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.3 * edge_sigma)
                    wgt = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(r), 1e-9))  # Huber
                    wgt[np.abs(r) > 4 * s + 1] = 0  # Tukey-like cut of gross mismatches
                    rows_J.append(Jn)
                    rows_r.append(r)
                    rows_w.append(wgt / edge_sigma**2)
                    n_in = int((wgt > 0).sum())
                    rms = float(np.sqrt(np.sum(wgt * r**2) / max(wgt.sum(), 1e-9)))
            if tags is not None:
                uvt, Jt = _project(cam, tags[0], rvec, tvec, jac=True)
                rows_J.append(Jt)
                rows_r.append((uvt - tags[1]).ravel())
                rows_w.append(np.full(Jt.shape[0], 1 / tag_sigma**2))
            if not rows_J:  # nothing found: the pose reached so far, marked as failed
                R = cv2.Rodrigues(rvec)[0]
                return R, (-R.T @ tvec).ravel(), 0, np.nan
            Jm, rv, wv = np.vstack(rows_J), np.concatenate(rows_r), np.concatenate(rows_w)
            A = Jm.T @ (wv[:, None] * Jm)
            delta = np.linalg.solve(A + 1e-6 * np.diag(np.diag(A)) + 1e-9 * np.eye(6), -Jm.T @ (wv * rv))
            rvec, tvec = rvec + delta[:3, None], tvec + delta[3:, None]
    R = cv2.Rodrigues(rvec)[0]
    c = (-R.T @ tvec).ravel()
    refine.last_cov = _pose_sigmas(A, rvec, tvec, rms / edge_sigma if np.isfinite(rms) else 1.0)
    return R, c, n_in, rms


def _pose_sigmas(A: np.ndarray, rvec, tvec, scale: float) -> tuple[float, float]:
    """Largest 1-sigma of the camera centre [mm] and of the rotation [deg] from the normal matrix A.

    Optimistic: neighbouring edge points along a line are treated as independent. Its use is to spot
    directions the image does not constrain (sliding along straight rails)."""
    try:
        cov = np.linalg.inv(A) * max(scale, 1.0) ** 2
    except np.linalg.LinAlgError:
        return np.inf, np.inf

    def centre(x):
        R = cv2.Rodrigues(x[:3, None])[0]
        return -R.T @ x[3:]

    R0 = cv2.Rodrigues(rvec)[0]

    def turn(x):  # rotation vector of the (small) change from R0: a true angle, whatever R0 is
        d = R0.T @ cv2.Rodrigues(x[:3, None])[0]  # skew part (cv2.Rodrigues rounds angles below 1e-5 to 0)
        return 0.5 * np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])

    x0 = np.r_[rvec.ravel(), tvec.ravel()]
    Jc = np.stack([(centre(x0 + h) - centre(x0 - h)) / 2e-6 for h in np.eye(6) * 1e-6], 1)
    Jr = np.stack([(turn(x0 + h) - turn(x0 - h)) / 2e-6 for h in np.eye(6) * 1e-6], 1)
    s_c = np.sqrt(max(np.linalg.eigvalsh(Jc @ cov @ Jc.T).max(), 0)) * 1e3
    s_r = np.degrees(np.sqrt(max(np.linalg.eigvalsh(Jr @ cov @ Jr.T).max(), 0)))
    return float(s_c), float(s_r)


def localise(cam: CameraModel, grey: np.ndarray, edges: TableEdges | None, occluder: Occluder | None, Rwc0, c0,
             span_xy: float = 0.18, span_yaw_deg: float = 6.0, tags=None, coarse: bool = True,
             max_points: int = 4000, rng=None, min_support: float = 0.4, max_sigma_pos_mm: float = 2.0,
             max_sigma_rot_deg: float = 0.03) -> Result:
    """Pose from the table edges (and tag corners, if given) starting at (Rwc0, c0). grey: full-resolution
    linear grey image. With edges None, only the tags are used (refining from the start pose); the
    result is ok only with the corners of two tags or more."""
    rng = rng or np.random.default_rng(0)
    low = scaled_camera(cam, 4)
    grey_low = cv2.resize(grey, (low.width, low.height), interpolation=cv2.INTER_AREA)
    Rwc, c = Rwc0, c0
    info = {}

    def visible_points(Rwc, c):
        uv, z = cam.project(edges.points, Rwc, c)
        m = (z > 0.05) & (uv[:, 0] > 20) & (uv[:, 1] > 20) & (uv[:, 0] < cam.width - 20) & (uv[:, 1] < cam.height - 20)
        idx = np.flatnonzero(m)
        if occluder is not None:
            idx = idx[occluder.visible(c, edges.points[idx])]
        if len(idx) > max_points:
            idx = np.sort(rng.choice(idx, max_points, replace=False))
        return idx

    if edges is None:  # tags only: needs the corners of two tags or more (6 unknowns)
        R, cc, _, rms = refine(cam, grey, None, None, Rwc, c, [0], tags=tags, iters=10)
        info["sigma_pos_mm"], info["sigma_rot_deg"] = refine.last_cov
        n_corners = 0 if tags is None else len(tags[0])
        return Result(R, cc, bool(n_corners >= 8 and np.isfinite(rms)), 0, rms, info)
    idx = visible_points(Rwc, c)
    info["visible"] = len(idx)
    if len(idx) < 50:
        return Result(Rwc, c, False, 0, np.nan, info)
    starts = [(0.0, Rwc, c)]
    if coarse:
        starts = coarse_search(low, grey_low, edges.points[idx[:: max(1, len(idx) // 1500)]], Rwc, c, span_xy, span_yaw_deg)
    best = None
    for _, Rs, cs in starts:  # refine each candidate at quarter resolution, keep the best supported
        X, T = edges.points[idx], edges.tangents[idx]
        Rr, cr, _, _ = refine(low, grey_low, X, T, Rs, cs, [12, 8, 5, 3], iters=4)
        jdx = visible_points(Rr, cr)
        if len(jdx) < 50:
            continue
        s = support(low, grey_low, edges.points[jdx], edges.tangents[jdx], Rr, cr, 1.0)
        if best is None or s > best[0]:
            best = (s, Rr, cr, jdx)
    if best is None:
        return Result(Rwc, c, False, 0, np.nan, info)
    info["support_low"], Rwc, c, idx = best
    X, T = edges.points[idx], edges.tangents[idx]
    Rwc, c, n_in, rms = refine(cam, grey, X, T, Rwc, c, [8, 5, 3], tags=tags, iters=3)
    info["sigma_pos_mm"], info["sigma_rot_deg"] = refine.last_cov
    info["support"] = support(cam, grey, X, T, Rwc, c, 1.5)
    ok = (n_in >= 100 and np.isfinite(rms) and info["support"] >= min_support
          and info["sigma_pos_mm"] < max_sigma_pos_mm and info["sigma_rot_deg"] < max_sigma_rot_deg)
    info.update(inliers=n_in, points=len(idx))
    return Result(Rwc, c, bool(ok), n_in, rms, info)
