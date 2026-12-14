"""Closed-form motion per state, checked against numerical integration of the equations of motion."""

import kernels
import numpy as np
import pytest
import warp as wp
from scipy.integrate import solve_ivp

from snooker_physics import BallParams
from snooker_physics import types as T

P = BallParams()


def run_evolve(device, state, r, v, w, tau, params=P):
    n = len(tau)
    arr = lambda x, dt: wp.array(np.asarray(x, dtype=np.float64), dtype=dt, device=device)  # noqa: E731
    out = {
        "r": wp.zeros(n, dtype=T.vec2, device=device),
        "v": wp.zeros(n, dtype=T.vec2, device=device),
        "w": wp.zeros(n, dtype=T.vec3, device=device),
        "t_end": wp.zeros(n, dtype=T.Scalar, device=device),
        "accel": wp.zeros(n, dtype=T.vec2, device=device),
        "cls": wp.zeros(n, dtype=int, device=device),
    }
    wp.launch(
        kernels.evolve_k,
        dim=n,
        inputs=[
            wp.array(np.asarray(state, dtype=np.int32), dtype=int, device=device),
            arr(r, T.vec2),
            arr(v, T.vec2),
            arr(w, T.vec3),
            arr(tau, T.Scalar),
            wp.array(params.to_array(n), dtype=T.Scalar, device=device),
            *out.values(),
        ],
        device=device,
    )
    return {k: a.numpy() for k, a in out.items()}


def slip(v, w, R=P.R):
    return np.array([v[0] - R * w[1], v[1] + R * w[0]])


def sliding_ode(_t, y):
    """Sliding ball with Coulomb friction at the contact point; y = (x, y, vx, vy, wx, wy, wz)."""
    v, w = y[2:4], y[4:7]
    u_hat = slip(v, w) / np.linalg.norm(slip(v, w))
    dv = -P.mu_s * P.g * u_hat
    k = 2.5 * P.mu_s * P.g / P.R
    dw = np.array([-k * u_hat[1], k * u_hat[0], -np.sign(w[2]) * P.alpha_sp * P.k_slide])
    return np.concatenate([v, dv, dw])


@pytest.mark.parametrize(
    "v0, w0",
    [
        ([1.2, 0.3], [40.0, -25.0, 60.0]),  # swerving ball: spin about the travel axis and side spin
        ([2.0, 0.0], [0.0, 0.0, 0.0]),  # stun shot
        ([1.5, 0.0], [0.0, -80.0, -30.0]),  # draw (backspin)
        ([0.4, -0.9], [-60.0, 10.0, 5.0]),
    ],
)
def test_sliding_matches_ode(device, v0, w0):
    r0 = [0.1, -0.2]
    t_slide = 2 * np.linalg.norm(slip(v0, w0)) / (7 * P.mu_s * P.g)
    taus = t_slide * np.array([0.1, 0.5, 0.95])
    out = run_evolve(device, [T.SLIDING] * 3, [r0] * 3, [v0] * 3, [w0] * 3, taus)
    np.testing.assert_allclose(out["t_end"], t_slide, rtol=1e-14)
    sol = solve_ivp(sliding_ode, (0, taus[-1]), [*r0, *v0, *w0], t_eval=taus, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(out["r"], sol.y[0:2].T, atol=1e-9)
    np.testing.assert_allclose(out["v"], sol.y[2:4].T, atol=1e-9)
    np.testing.assert_allclose(out["w"], sol.y[4:7].T, atol=1e-7)


def test_sliding_ends_in_rolling_with_known_velocity(device):
    v0, w0 = np.array([1.2, 0.3]), np.array([40.0, -25.0, 60.0])
    t_slide = 2 * np.linalg.norm(slip(v0, w0)) / (7 * P.mu_s * P.g)
    out = run_evolve(device, [T.SLIDING], [[0.0, 0.0]], [v0], [w0], [t_slide])
    v1, w1 = out["v"][0], out["w"][0]
    # v_roll = (5/7) v0 - (2/7) R (z x w0), independent of the friction coefficient
    z_cross_w = np.array([-w0[1], w0[0]])
    np.testing.assert_allclose(v1, 5 / 7 * v0 - 2 / 7 * P.R * z_cross_w, atol=1e-13)
    np.testing.assert_allclose(slip(v1, w1), 0.0, atol=1e-13)


def test_stun_shot_rolls_at_five_sevenths_and_skids_the_known_distance(device):
    v0 = 2.0
    t_slide = 2 * v0 / (7 * P.mu_s * P.g)
    out = run_evolve(device, [T.SLIDING], [[0.0, 0.0]], [[v0, 0.0]], [[0.0, 0.0, 0.0]], [t_slide])
    np.testing.assert_allclose(out["v"][0], [5 / 7 * v0, 0.0], atol=1e-13)
    np.testing.assert_allclose(out["r"][0, 0], 12 * v0**2 / (49 * P.mu_s * P.g), rtol=1e-13)


def test_rolling_stops_after_known_time_and_distance(device):
    v0 = np.array([0.6, -0.8])  # speed 1 m/s
    w0 = np.array([-v0[1] / P.R, v0[0] / P.R, 12.0])
    t_roll = 1.0 / (P.mu_r * P.g)
    out = run_evolve(device, [T.ROLLING] * 2, [[0.0, 0.0]] * 2, [v0] * 2, [w0] * 2, [0.5 * t_roll, t_roll])
    np.testing.assert_allclose(out["t_end"], t_roll, rtol=1e-14)
    np.testing.assert_allclose(out["v"][1], 0.0, atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(out["r"][1]), 1.0 / (2 * P.mu_r * P.g), rtol=1e-13)
    # rolling keeps the contact point at rest, and side spin decays at alpha_sp
    np.testing.assert_allclose(slip(out["v"][0], out["w"][0]), 0.0, atol=1e-13)
    np.testing.assert_allclose(out["w"][0, 2], max(12.0 - P.alpha_sp * 0.5 * t_roll, 0.0))
    assert out["cls"][0] == T.ROLLING


def test_nap_makes_rolling_resistance_depend_on_heading(device):
    p = BallParams(k_nap=0.2)  # nap along +y
    v = [[0.0, 1.0], [0.0, -1.0], [1.0, 0.0]]
    w = [[-vy / p.R, vx / p.R, 0.0] for vx, vy in v]
    out = run_evolve(device, [T.ROLLING] * 3, [[0.0, 0.0]] * 3, v, w, [0.0] * 3, params=p)
    decel = np.linalg.norm(out["accel"], axis=1)
    np.testing.assert_allclose(decel, p.mu_r * p.g * np.array([0.8, 1.2, 1.0]), rtol=1e-14)


def test_spinning_decays_to_rest(device):
    out = run_evolve(device, [T.SPINNING] * 2, [[0.3, 0.3]] * 2, [[0.0, 0.0]] * 2, [[0.0, 0.0, -20.0]] * 2, [1.0, 5.0])
    np.testing.assert_allclose(out["t_end"], 20.0 / P.alpha_sp)
    np.testing.assert_allclose(out["w"][:, 2], [-20.0 + P.alpha_sp, 0.0])
    np.testing.assert_allclose(out["r"], 0.3)


def test_end_of_segment_snaps_leftovers_to_zero(device):
    n = 4
    state = [T.SLIDING, T.ROLLING, T.ROLLING, T.SPINNING]
    v = [[0.7, 0.1], [1e-17, -1e-17], [1e-17, 0.0], [0.0, 0.0]]
    w = [[1.0, 2.0, 3.0], [1e-15, 1e-15, 4.0], [1e-15, 0.0, 0.0], [0.0, 0.0, 1e-17]]
    out_s = wp.zeros(n, dtype=int, device=device)
    out_v = wp.zeros(n, dtype=T.vec2, device=device)
    out_w = wp.zeros(n, dtype=T.vec3, device=device)
    wp.launch(
        kernels.end_segment_k,
        dim=n,
        inputs=[
            wp.array(np.array(state, dtype=np.int32), dtype=int, device=device),
            wp.array(np.array(v), dtype=T.vec2, device=device),
            wp.array(np.array(w), dtype=T.vec3, device=device),
            wp.array(P.to_array(n), dtype=T.Scalar, device=device),
            out_s,
            out_v,
            out_w,
        ],
        device=device,
    )
    s, v1, w1 = out_s.numpy(), out_v.numpy(), out_w.numpy()
    assert list(s) == [T.ROLLING, T.SPINNING, T.STATIONARY, T.STATIONARY]
    np.testing.assert_allclose(slip(v1[0], w1[0]), 0.0, atol=1e-15)  # sliding -> rolling locks the spin
    assert np.all(v1[1:] == 0.0) and np.all(w1[1:, :2] == 0.0)
    assert w1[1, 2] == 4.0 and w1[3, 2] == 0.0
