"""Bundle adjustment of one aiming station: the camera's moves between views from the balls themselves.

The robot's base stays still; the arm moves the camera from the aiming view (view 0) to the other
views. Every view sees the same balls, whose directions the camera measures to about 1e-5 rad, so the
moves can be estimated from the images, with the arm's reported moves only as a prior. Everything is
in the aiming camera's frame (view 0 fixed): the frame the aim is needed in.

Unknowns: per view 1..N-1 a correction to the arm's move (rotation, translation); each ball centre;
optionally the cloth plane (all ball centres lie on one plane: "balls stand on the cloth", without
needing the table's pose). Residuals, each divided by its sigma: ball direction (2 components),
apparent-size range, arm-move priors, plane.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from .geometry import triangulate


@dataclass
class Observation:
    ball: int  # index of the ball in the station
    view: int
    axis: np.ndarray  # unit direction of the ball centre in that view's camera frame
    sigma_ang: float  # [rad]
    range_size: float | None = None  # apparent-size range, bias-calibrated [m]


def _rot(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def _tangent(a):
    e1 = np.cross(a, [0, 0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


@dataclass
class Result:
    rels: list  # [(Q, d)] estimated moves (view j: X_j = Q (X_0 - d))
    X: np.ndarray  # (K, 3) ball centres in the aiming frame
    cov: np.ndarray  # covariance of all parameters
    n_view_params: int
    chi2_dof: float  # reduced chi-square of the solution
    success: bool

    def offset(self, k_target: int, k_cue: int):
        """Target minus cue ball along the aiming camera's x (across the cue axis), and its sigma [m]."""
        i, j = self.n_view_params + 3 * k_target, self.n_view_params + 3 * k_cue
        g = np.zeros(len(self.cov))
        g[i], g[j] = 1.0, -1.0
        return float(self.X[k_target, 0] - self.X[k_cue, 0]), float(np.sqrt(max(g @ self.cov @ g, 0.0)))


def adjust(obs: list[Observation], rels_arm: list, n_balls: int, sigma_rot: float, sigma_t: float,
           size_sigma_rel: float | None = 0.003, plane_sigma: float | None = None,
           f_scale: float = 3.0, loss: str = "soft_l1") -> Result:
    """Moves and ball centres from the observations. rels_arm: the arm's moves [(Q, d)] with
    rels_arm[0] the identity; sigma_rot [rad] and sigma_t [m] its error per move. size_sigma_rel None
    leaves out the size ranges; plane_sigma [m] adds the "same plane" constraint. loss: robust loss
    against partly hidden balls ("linear" for none)."""
    V = len(rels_arm)
    nv = 6 * (V - 1)
    # start: ball centres triangulated with the arm's moves (or size range along the ray if seen once)
    X0 = np.zeros((n_balls, 3))
    for k in range(n_balls):
        o = [o_ for o_ in obs if o_.ball == k]
        if len(o) >= 2:
            X0[k] = triangulate(np.array([rels_arm[x.view][1] for x in o]),
                                np.array([rels_arm[x.view][0].T @ x.axis for x in o]))
        elif o:
            Q, d = rels_arm[o[0].view]
            X0[k] = d + Q.T @ o[0].axis * (o[0].range_size or 1.0)
    use_plane = plane_sigma is not None and n_balls >= 3
    if use_plane:
        c0 = X0.mean(0)
        n0 = np.linalg.svd(X0 - c0)[2][2]
        e1, e2 = _tangent(n0)
    x0 = np.r_[np.zeros(nv), X0.ravel(), np.zeros(3) if use_plane else []]
    if use_plane:
        x0[-1] = n0 @ c0
    T = np.array([np.stack(_tangent(o.axis)) for o in obs])  # (N, 2, 3)
    bi = np.array([o.ball for o in obs])
    vi = np.array([o.view for o in obs])
    sa = np.array([o.sigma_ang for o in obs])
    has_size = np.array([o.range_size is not None for o in obs]) & (size_sigma_rel is not None)
    rs = np.array([o.range_size if o.range_size is not None else 1.0 for o in obs])
    Qa = np.stack([Q for Q, _ in rels_arm])
    da = np.stack([d for _, d in rels_arm])

    def unpack(x):
        Q, d = Qa.copy(), da.copy()
        for j in range(1, V):
            p = x[6 * (j - 1) : 6 * j]
            Q[j] = _rot(p[:3]) @ Qa[j]
            d[j] = da[j] + p[3:]
        return Q, d, x[nv : nv + 3 * n_balls].reshape(n_balls, 3)

    def fun(x):
        Q, d, X = unpack(x)
        p = np.einsum("nij,nj->ni", Q[vi], X[bi] - d[vi])
        dist = np.linalg.norm(p, axis=1)
        u = p / dist[:, None]
        r = [(np.einsum("nkj,nj->nk", T, u) / sa[:, None]).ravel()]
        if has_size.any():
            r.append((dist[has_size] - rs[has_size]) / (size_sigma_rel * rs[has_size]))
        pv = x[:nv].reshape(V - 1, 6)
        r += [pv[:, :3].ravel() / sigma_rot, pv[:, 3:].ravel() / sigma_t]
        if use_plane:
            nrm = n0 + x[-3] * e1 + x[-2] * e2
            nrm /= np.linalg.norm(nrm)
            r.append((X @ nrm - x[-1]) / plane_sigma)
        return np.concatenate(r)

    sol = least_squares(fun, x0, loss=loss, f_scale=f_scale, x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    Qs, ds, X = unpack(sol.x)
    rels = list(zip(Qs, ds, strict=True))
    J = sol.jac
    m, n = J.shape
    chi2 = float(np.sum(sol.fun**2) / max(m - n, 1))
    try:
        cov = np.linalg.inv(J.T @ J) * max(chi2, 1.0)
    except np.linalg.LinAlgError:
        cov = np.full((n, n), np.inf)
    return Result(rels, X, cov, nv, chi2, bool(sol.success))
