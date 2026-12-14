import cv2
import numpy as np

from snooker_perception.bundle import Observation, adjust


def station(rng, n_views=6, n_balls=9):
    """True moves (view j: X_j = Q (X_0 - d)) and ball centres in the aiming frame."""
    rels = [(np.eye(3), np.zeros(3))]
    for _ in range(n_views - 1):
        rels.append((cv2.Rodrigues(rng.normal(0, 0.15, (3, 1)))[0], rng.normal(0, 0.12, 3)))
    X = np.c_[rng.uniform(-0.6, 0.6, n_balls), rng.uniform(0.0, 0.25, n_balls), rng.uniform(0.4, 2.5, n_balls)]
    return rels, X


def observe(rng, rels, X, sigma_ang, size_rel):
    obs = []
    for j, (Q, d) in enumerate(rels):
        for k, x in enumerate(X):
            p = Q @ (x - d)
            a = p / np.linalg.norm(p) + rng.normal(0, sigma_ang, 3)
            obs.append(Observation(k, j, a / np.linalg.norm(a), max(sigma_ang, 1e-9),
                                   np.linalg.norm(p) * (1 + rng.normal(0, size_rel))))
    return obs


def perturbed(rng, rels, deg, m):
    return [rels[0]] + [(cv2.Rodrigues(np.radians(rng.normal(0, deg, (3, 1))))[0] @ Q, d + rng.normal(0, m, 3))
                        for Q, d in rels[1:]]


def rot_err_deg(Qa, Qb):
    return np.degrees(np.linalg.norm(cv2.Rodrigues(Qa @ Qb.T)[0]))


def test_exact_directions_recover_the_moves():
    """Exact directions and sizes, sigma 1e-7 rad: the solution sits at the truth up to the arm prior's
    pull, which the tiny sigma makes negligible."""
    rng = np.random.default_rng(0)
    rels, X = station(rng)
    obs = observe(rng, rels, X, 0.0, 0.0)
    for o in obs:
        o.sigma_ang = 1e-7
    res = adjust(obs, perturbed(rng, rels, 0.05, 5e-4), len(X), np.radians(0.05), 5e-4, loss="linear")
    assert max(rot_err_deg(a[0], b[0]) for a, b in zip(res.rels, rels, strict=True)) < 1e-4
    # directions alone leave the scale free; it comes from the (noisy) arm translations and the sizes
    assert (np.linalg.norm(res.X - X, axis=1) / np.linalg.norm(X, axis=1)).max() < 5e-4


def test_noisy_directions_beat_the_arm_prior_and_report_honest_sigmas():
    rng = np.random.default_rng(1)
    z = []
    for _ in range(40):
        rels, X = station(rng)
        obs = observe(rng, rels, X, 1e-5, 0.003)
        arm = perturbed(rng, rels, 0.1, 1e-3)
        res = adjust(obs, arm, len(X), np.radians(0.1), 1e-3)
        prior = np.mean([rot_err_deg(a[0], b[0]) for a, b in zip(arm[1:], rels[1:], strict=True)])
        post = np.mean([rot_err_deg(a[0], b[0]) for a, b in zip(res.rels[1:], rels[1:], strict=True)])
        assert post < 0.1 * prior, (post, prior)
        off, sig = res.offset(1, 0)
        z.append((off - (X[1, 0] - X[0, 0])) / sig)
    z = np.array(z)
    assert 0.5 < np.std(z) < 1.6, np.std(z)
