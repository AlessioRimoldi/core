"""Closed-form motion per state, checked against numerical integration of the equations of motion."""

import kernels
import numpy as np
import pytest
import warp as wp
from scipy.integrate import solve_ivp

from snooker_physics import BallParams
from snooker_physics import types as T

P = BallParams(k_nap=0.0)  # the nap-free closed forms; the nap tests set their own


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


def rolling_omega(v, R=P.R, wz=0.0):
    return [-v[1] / R, v[0] / R, wz]


def nap_ode(p):
    """Rolling ball under the nap push; y = (x, y, vx, vy). The speed-zero event stops it."""
    b, c = p.mu_r * p.g, p.k_nap * p.mu_r * p.g
    n = np.array([p.nap_x, p.nap_y]) / np.hypot(p.nap_x, p.nap_y)

    def rhs(_t, y):
        v = y[2:4]
        return np.concatenate([v, -b * v / np.linalg.norm(v) + c * n])

    return rhs


def test_nap_push_adds_to_rolling_resistance(device):
    """Along the nap the deceleration is b - c, against it b + c; across it the push turns the ball."""
    p = BallParams(k_nap=0.2)  # nap along +y
    b, c = p.mu_r * p.g, 0.2 * p.mu_r * p.g
    v = [[0.0, 1.0], [0.0, -1.0], [1.0, 0.0]]
    out = run_evolve(device, [T.ROLLING] * 3, [[0.0, 0.0]] * 3, v, [rolling_omega(x, p.R) for x in v], [0.0] * 3, params=p)
    np.testing.assert_allclose(out["accel"], [[0.0, -(b - c)], [0.0, b + c], [-b, c]], rtol=1e-14, atol=1e-18)
    # Straight along or against the nap: uniform deceleration, closed-form stop time.
    np.testing.assert_allclose(out["t_end"][:2], [1.0 / (b - c), 1.0 / (b + c)], rtol=1e-13)


@pytest.mark.parametrize("k_nap", [0.05, 0.3, 0.9])
def test_nap_rolling_matches_ode(device, k_nap):
    """Exact curved path vs ODE integration: every 15 degrees of heading, along the whole roll."""
    p = BallParams(k_nap=k_nap, nap_x=0.3, nap_y=1.0)  # a skewed nap tests the frame rotation
    headings = np.deg2rad(np.arange(0.0, 360.0, 15.0))
    speed = 1.2
    v0 = speed * np.stack([np.cos(headings), np.sin(headings)], 1)
    r0 = np.array([0.1, -0.2])
    n = len(headings)
    t_stop = run_evolve(device, [T.ROLLING] * n, [r0] * n, v0, [rolling_omega(v, p.R) for v in v0], [0.0] * n, params=p)[
        "t_end"
    ]
    fractions = [0.01, 0.3, 0.7, 0.99, 0.9999]
    taus = np.outer(t_stop, fractions).ravel()
    rep = np.repeat(np.arange(n), len(fractions))
    out = run_evolve(
        device, [T.ROLLING] * len(taus), [r0] * len(taus), v0[rep], [rolling_omega(v0[k], p.R, 7.0) for k in rep], taus, params=p
    )
    rhs = nap_ode(p)
    for k in range(n):
        sol = solve_ivp(rhs, (0.0, t_stop[k]), [*r0, *v0[k]], t_eval=t_stop[k] * np.array(fractions), method="DOP853",
                        rtol=1e-13, atol=1e-15)  # fmt: skip
        got = slice(k * len(fractions), (k + 1) * len(fractions))
        np.testing.assert_allclose(out["r"][got], sol.y[:2].T, atol=2e-9)
        np.testing.assert_allclose(out["v"][got], sol.y[2:].T, atol=2e-9)
    # Rolling: the contact point stays at rest; the side spin decays as without nap.
    for k in range(len(taus)):
        np.testing.assert_allclose(slip(out["v"][k], out["w"][k], p.R), 0.0, atol=1e-13)
    np.testing.assert_allclose(out["w"][:, 2], np.maximum(7.0 - p.alpha_sp * taus, 0.0), atol=1e-12)


@pytest.mark.parametrize("k_nap", [0.05, 0.9])
def test_nap_stop_time_and_point(device, k_nap):
    """At the stop time the ball is at rest, where and when the ODE's speed reaches zero."""
    p = BallParams(k_nap=k_nap)  # nap along +y
    b, c = p.mu_r * p.g, k_nap * p.mu_r * p.g
    v0 = [[0.8, -0.3], [-0.5, 0.0], [0.05, 0.02]]
    w0 = [rolling_omega(v, p.R) for v in v0]
    t_stop = run_evolve(device, [T.ROLLING] * 3, [[0.0, 0.0]] * 3, v0, w0, [0.0] * 3, params=p)["t_end"]
    dt = 1e-6 * t_stop
    end = run_evolve(device, [T.ROLLING] * 3, [[0.0, 0.0]] * 3, v0, w0, t_stop, params=p)
    before = run_evolve(device, [T.ROLLING] * 3, [[0.0, 0.0]] * 3, v0, w0, t_stop - dt, params=p)
    np.testing.assert_allclose(end["v"], 0.0, atol=1e-13)
    assert np.all(before["v"][:, 1] > 0.0)  # in the last instants the ball moves downstream
    np.testing.assert_array_less(np.linalg.norm(before["v"], axis=1), (b + c) * dt)
    np.testing.assert_allclose(before["r"], end["r"], atol=1e-9)
    # ODE: stop where the speed reaches zero (within 1e-9 m/s, i.e. within 1e-9 / (b - c) s).
    rhs = nap_ode(p)
    for k in range(3):
        stop = lambda _t, y: np.linalg.norm(y[2:]) - 1e-9  # noqa: E731
        stop.terminal = True
        sol = solve_ivp(rhs, (0.0, 2 * t_stop[k]), [0.0, 0.0, *v0[k]], events=stop, method="DOP853", rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(sol.t_events[0][0], t_stop[k], atol=1e-9 / (b - c) + 1e-9 * t_stop[k])
        np.testing.assert_allclose(sol.y_events[0][0][:2], end["r"][k], atol=1e-9)


def test_nap_paths_near_the_nap_axis_are_continuous(device):
    """Headings within 1e-8 rad of the nap axis: no overflow, and the path tends to the straight one."""
    p = BallParams(k_nap=0.9)  # k close to 1 and an unstable axis: the hardest case
    tiny = np.array([0.0, 1e-12, 1e-8, -1e-8])
    v0 = []
    for along in (1.0, -1.0):  # with and against the nap
        for d in tiny:
            v0.append([np.sin(d), along * np.cos(d)])
    v0 = 0.7 * np.array(v0)
    n = len(v0)
    w0 = [rolling_omega(v, p.R) for v in v0]
    t_stop = run_evolve(device, [T.ROLLING] * n, [[0.0, 0.0]] * n, v0, w0, [0.0] * n, params=p)["t_end"]
    out = run_evolve(device, [T.ROLLING] * n, [[0.0, 0.0]] * n, v0, w0, 0.5 * t_stop, params=p)
    end = run_evolve(device, [T.ROLLING] * n, [[0.0, 0.0]] * n, v0, w0, t_stop, params=p)
    assert np.all(np.isfinite(out["r"])) and np.all(np.isfinite(end["r"]))
    for group in (slice(0, 4), slice(4, 8)):
        np.testing.assert_allclose(t_stop[group], t_stop[group][0], rtol=1e-6)
        np.testing.assert_allclose(out["r"][group], np.broadcast_to(out["r"][group][0], (4, 2)), atol=1e-6)


def test_nap_bends_paths_downstream(device):
    """With the nap a heading error shrinks; against the nap it grows; across, the ball drifts downstream."""
    p = BallParams(k_nap=0.2)  # nap along +y
    d = np.deg2rad(5.0)
    v0 = 0.6 * np.array([[np.sin(d), np.cos(d)], [np.sin(d), -np.cos(d)], [1.0, 0.0]])
    w0 = [rolling_omega(v, p.R) for v in v0]
    t_stop = run_evolve(device, [T.ROLLING] * 3, [[0.0, 0.0]] * 3, v0, w0, [0.0] * 3, params=p)["t_end"]
    mid = run_evolve(device, [T.ROLLING] * 3, [[0.0, 0.0]] * 3, v0, w0, 0.9 * t_stop, params=p)["v"]
    angle_from_axis = np.degrees(np.arctan2(np.abs(mid[:, 0]), np.abs(mid[:, 1])))
    assert angle_from_axis[0] < 5.0  # with the nap: straightens
    assert angle_from_axis[1] > 5.0  # against the nap: turns away
    end = run_evolve(device, [T.ROLLING] * 3, [[0.0, 0.0]] * 3, v0, w0, t_stop, params=p)["r"]
    assert end[2, 1] > 0.0  # across the nap: downstream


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


def test_spin_decay_multipliers_act_in_their_own_state(device):
    """Vertical spin decays at alpha_sp * k_slide while sliding and alpha_sp * k_roll while rolling."""
    params = BallParams(k_slide=0.5, k_roll=2.0)
    tau = 0.1
    v = [[1.0, 0.0], [1.0, 0.0]]
    w = [[0.0, 0.0, 20.0], [0.0, 1.0 / P.R, 20.0]]  # sliding (no spin about y), rolling
    out = run_evolve(device, [T.SLIDING, T.ROLLING], [[0.0, 0.0]] * 2, v, w, [tau, tau], params=params)
    expected = 20.0 - params.alpha_sp * np.array([params.k_slide, params.k_roll]) * tau
    np.testing.assert_allclose(out["w"][:, 2], expected, rtol=1e-12)
