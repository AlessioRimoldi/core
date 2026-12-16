"""Fit a shot's launch state to tracked ball positions with the ball simulator (TO-DO M5 step 5).

The unknowns are the strike time t0 and the strike (cue speed, azimuth, side, height; the elevation is
the robot's, known). A candidate is played with snooker_physics BallSim, which moves every ball exactly
(closed form between events) to each observation time, so the prediction has no time-step error.
Levenberg-Marquardt on covariance-weighted residuals with a Huber loss (and an optional prior, e.g.
the commanded side and height); the Jacobian is central differences, all candidates in one batch of
2 * 5 + 1 environments (CPU). side and height are cue-axis offsets / R, as in BallSim.strike. The
physics parameters are taken as known, so the fit measures what the cameras allow, not model error.
"""

from dataclasses import dataclass

import numpy as np

from snooker_physics import types as T
from snooker_physics.sim import BallSim

NAMES = ("t0", "speed", "azimuth", "side", "height")
STEPS = np.array([2e-4, 2e-3, 1e-4, 5e-3, 5e-3])  # finite-difference steps (s, relative, rad, R, R)


@dataclass
class Observation:
    t: np.ndarray  # (N,) frame mid-exposure times [s]
    ball: np.ndarray  # (N,) physics slot of each observed ball
    xy: np.ndarray  # (N, 2) measured position [m]
    cov: np.ndarray  # (N, 2, 2) its covariance [m^2]


@dataclass
class LaunchFit:
    theta: np.ndarray  # t0, cue speed, azimuth, side, height
    cov: np.ndarray  # formal covariance (J^T W J)^-1
    chi2_dof: float
    iterations: int
    n_obs: int


def predict(positions, on_table, elevation: float, thetas: np.ndarray, times: np.ndarray, balls: np.ndarray) -> np.ndarray:
    """Positions (E, N, 2) of the given balls at the given times for each candidate theta (E, 5)."""
    E = len(thetas)
    sim = BallSim(E, device="cpu")
    sim.reset(np.repeat(positions[None], E, 0), np.repeat(on_table[None], E, 0))
    out = np.zeros((E, len(times), 2))
    order = np.argsort(times, kind="stable")
    struck = np.zeros(E, bool)
    now = np.zeros(E)  # time since the strike, per candidate
    for idx in _groups(times[order]):
        i = order[idx]
        tau = times[i[0]] - thetas[:, 0]
        hit = (tau >= 0) & ~struck
        if hit.any():
            sim.strike(thetas[:, 1], thetas[:, 2], elevation, thetas[:, 3], thetas[:, 4], mask=hit.astype(np.int32))
            struck |= hit
        budget = np.where(struck, np.maximum(tau - now, 0.0), 0.0)
        if budget.max() > 0:
            sim.budget.assign(budget)
            sim.advance()
            while np.any(sim.status.numpy() & T.ST_EVENT_CAP):  # more events than one launch takes
                sim.launch()
            now = np.where(struck, np.maximum(tau, now), now)
        pos = sim.pos.numpy()
        out[:, i] = pos[:, balls[i]]
    return out


def _groups(sorted_t: np.ndarray):
    """Index arrays of equal consecutive times."""
    start = 0
    for k in range(1, len(sorted_t) + 1):
        if k == len(sorted_t) or sorted_t[k] != sorted_t[start]:
            yield np.arange(start, k)
            start = k


def _huber_cost(r: np.ndarray, k: float) -> float:
    """Huber loss of whitened residuals: r^2 inside k, 2 k |r| - k^2 outside (same slope at k)."""
    a = np.abs(r)
    return float(np.where(a <= k, a * a, 2 * k * a - k * k).sum())


def fit_launch(positions, on_table, elevation: float, obs: Observation, theta0, huber: float = 3.0,
               iters: int = 40, prior=None) -> LaunchFit:
    """Least-squares launch state from observations; positions/on_table are the layout before the shot.

    prior: optional (mean (5,), sigma (5,)) Gaussian prior on theta, e.g. the side and height the robot
    commanded (cue-axis offsets / R); entries with an infinite sigma are free. On a straight track side
    (through squirt) and azimuth trade off, so without a prior on side the fit can stop anywhere along
    that valley. The fit stops once every step is below 0.1 of its formal sigma."""
    L = np.linalg.cholesky(np.linalg.inv(obs.cov))  # whitening: r_w = L^T (pred - xy)
    theta, lam = np.asarray(theta0, float).copy(), 1e-3
    if prior is not None:
        mu = np.asarray(prior[0], float)
        pw = np.where(np.isfinite(np.asarray(prior[1], float)), 1.0 / np.asarray(prior[1], float), 0.0)
    else:
        mu, pw = np.zeros(5), np.zeros(5)

    def candidates(th):
        h = STEPS * np.where(np.arange(5) == 1, th[1], 1.0)
        c = [th]
        for k in range(5):
            for s in (1, -1):
                t = th.copy()
                t[k] += s * h[k]
                c.append(t)
        return np.array(c), h

    def residuals(pred):
        r = np.einsum("nji,nj->ni", L, pred - obs.xy)  # (N, 2) whitened
        a = np.abs(r)
        w = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-12))  # Huber weights (IRLS)
        return r, w

    def cost(r, th):  # the objective the IRLS steps descend: Huber on the data plus the prior
        return _huber_cost(r, huber) + float(np.sum(((th - mu) * pw) ** 2))

    def system(th):
        cand, h = candidates(th)
        pred = predict(positions, on_table, elevation, cand, obs.t, obs.ball)
        r, w = residuals(pred[0])
        J = np.stack([(np.einsum("nji,nj->ni", L, pred[1 + 2 * k] - pred[2 + 2 * k]) / (2 * h[k])).ravel()
                      for k in range(5)], 1)
        sw = np.sqrt(w).ravel()
        Jw = np.vstack([J * sw[:, None], np.diag(pw)])
        rw = np.concatenate([r.ravel() * sw, (th - mu) * pw])
        return r, J, Jw, rw

    it = 0
    for it in range(1, iters + 1):  # noqa: B007 -- it is returned as the iteration count
        r, _, Jw, rw = system(theta)
        c0 = cost(r, theta)
        A, g = Jw.T @ Jw, Jw.T @ rw
        while True:
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            trial = theta + step
            rt, _ = residuals(predict(positions, on_table, elevation, trial[None], obs.t, obs.ball)[0])
            ct = cost(rt, trial)
            if ct < c0 or lam > 1e8:
                break
            lam *= 10
        if ct >= c0:
            break  # no step lowers the cost: a minimum (to the finite-difference accuracy)
        theta, lam = trial, max(lam / 10, 1e-7)
        sigma = np.sqrt(np.maximum(np.diag(np.linalg.pinv(A)), 0.0))
        if np.all(np.abs(step) < 0.1 * sigma):
            break
    r, J, Jw, _ = system(theta)
    cov = np.linalg.pinv(Jw.T @ Jw)
    dof = max(r.size - 5, 1)
    return LaunchFit(theta, cov, float((r**2).sum() / dof), it, len(obs.t))


def rest_positions(positions, on_table, elevation: float, theta: np.ndarray) -> np.ndarray:
    """Positions (22, 2) at rest after the shot theta."""
    sim = BallSim(1, device="cpu")
    sim.reset(positions, on_table)
    sim.strike(theta[1], theta[2], elevation, theta[3], theta[4])
    return sim.rollout().pos[0]


def fit_shot(positions, on_table, elevation: float, obs: Observation, theta0, cue: int = 0,
             extend=(0.1, 0.25, 0.5), prior=None) -> LaunchFit:
    """fit_launch by continuation: first the cue ball alone before any other ball has moved (a smooth
    problem that pins t0, speed and direction), then all balls up to the first contact plus each of
    `extend` seconds, then everything. Collisions make the full problem multimodal a few ms or per cent
    from the truth (spin decides the paths after a contact), so each window starts close to its optimum."""
    moved = (obs.ball != cue) & (np.linalg.norm(obs.xy - positions[obs.ball], axis=1) > 5e-3)
    t_hit = obs.t[moved].min() if moved.any() else np.inf
    windows = [((obs.ball == cue) & (obs.t < t_hit - 0.01))] + [obs.t < t_hit + dt for dt in extend]
    for keep in windows:
        if keep.sum() >= 10 and keep.sum() < len(obs.t):
            sub = Observation(obs.t[keep], obs.ball[keep], obs.xy[keep], obs.cov[keep])
            theta0 = fit_launch(positions, on_table, elevation, sub, theta0, prior=prior).theta
    return fit_launch(positions, on_table, elevation, obs, theta0, prior=prior)
