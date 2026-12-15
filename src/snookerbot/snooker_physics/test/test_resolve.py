"""Impact resolvers against conservation laws, published reference numbers and each other."""

import kernels
import numpy as np
import pytest
import warp as wp

from snooker_physics import BallParams
from snooker_physics import types as T

P = BallParams()
R = P.R


def ball_ball(device, vi, wi, vj, wj, n=(1.0, 0.0), params=P, model=T.BB_CLOSED_FORM, steps=1000):
    vi, wi, vj, wj = (np.atleast_2d(np.asarray(x, dtype=np.float64)) for x in (vi, wi, vj, wj))
    k = len(vi)
    n = np.broadcast_to(np.asarray(n, dtype=np.float64), (k, 2))
    ri = np.zeros((k, 2))
    rj = 2 * params.R * n
    a2 = lambda x: wp.array(np.ascontiguousarray(x), dtype=T.vec2, device=device)  # noqa: E731
    a3 = lambda x: wp.array(np.ascontiguousarray(x), dtype=T.vec3, device=device)  # noqa: E731
    out = [wp.zeros(k, dtype=T.vec2, device=device), wp.zeros(k, dtype=T.vec3, device=device)]
    out += [wp.zeros(k, dtype=T.vec2, device=device), wp.zeros(k, dtype=T.vec3, device=device)]
    out += [wp.zeros(k, dtype=T.Scalar, device=device)]
    wp.launch(
        kernels.resolve_ball_ball_k,
        dim=k,
        inputs=[
            a2(ri),
            a2(vi),
            a3(wi),
            a2(rj),
            a2(vj),
            a3(wj),
            wp.array(params.to_array(k), dtype=T.Scalar, device=device),
            model,
            steps,
            *out,
        ],
        device=device,
    )
    return [o.numpy() for o in out]


def cut_shot(speed, cut_deg, spin=(0.0, 0.0, 0.0)):
    """Cue ball moving at the cut angle to the line of centres (+x), object ball at rest."""
    phi = np.deg2rad(cut_deg)
    return [speed * np.cos(phi), speed * np.sin(phi)], list(spin)


def throw_deg(vj1):
    """Angle of the object ball's direction away from the line of centres (+x).

    Positive towards +y, the side the cue ball in ``cut_shot`` is moving across to.
    """
    return np.rad2deg(np.arctan2(vj1[..., 1], vj1[..., 0]))


def kinetic_energy(v, w, p=P):
    inertia = 0.4 * p.m * p.R**2
    return 0.5 * p.m * np.sum(np.asarray(v) ** 2, -1) + 0.5 * inertia * np.sum(np.asarray(w) ** 2, -1)


def test_head_on_stop_shot(device):
    v = 2.0
    vi1, wi1, vj1, wj1, j = ball_ball(device, [v, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0], [0.0, 0.0, 0.0])
    e = P.e_bb
    np.testing.assert_allclose(vi1[0], [(1 - e) / 2 * v, 0.0], atol=1e-14)
    np.testing.assert_allclose(vj1[0], [(1 + e) / 2 * v, 0.0], atol=1e-14)
    np.testing.assert_allclose(j[0], P.m * (1 + e) / 2 * v)
    assert np.all(wi1 == 0) and np.all(wj1 == 0)


@pytest.mark.parametrize("model", [T.BB_CLOSED_FORM])
def test_random_impacts_conserve_momentum_and_lose_energy(device, model):
    rng = np.random.default_rng(3)
    k = 200
    ang = rng.uniform(0, 2 * np.pi, k)
    n = np.stack([np.cos(ang), np.sin(ang)], 1)
    vi = n * rng.uniform(0.2, 4.0, (k, 1)) + rng.normal(0, 0.5, (k, 2))
    vj = rng.normal(0, 0.3, (k, 2))
    wi = rng.normal(0, 60, (k, 3))
    wj = rng.normal(0, 20, (k, 3))
    closing = np.sum((vi - vj) * n, 1) > 0.05
    vi1, wi1, vj1, wj1, _ = ball_ball(device, vi, wi, vj, wj, n=n, model=model)
    np.testing.assert_allclose((vi1 + vj1)[closing], (vi + vj)[closing], atol=1e-12)
    before = kinetic_energy(vi, wi) + kinetic_energy(vj, wj)
    after = kinetic_energy(vi1, wi1) + kinetic_energy(vj1, wj1)
    assert np.all(after[closing] <= before[closing] + 1e-12)
    # the balls separate at e times the closing speed (at least V_SEP_MIN), and spin about the line
    # of centres is untouched
    v_n0 = np.sum((vi - vj) * n, 1)
    e = P.e_bb - P.ke_bb * v_n0
    np.testing.assert_allclose(np.sum((vj1 - vi1) * n, 1)[closing],
                               np.maximum(e * v_n0, T.V_SEP_MIN)[closing], atol=1e-12)
    n3 = np.concatenate([n, np.zeros((k, 1))], 1)
    np.testing.assert_allclose(np.sum(wi1 * n3, 1), np.sum(wi * n3, 1), atol=1e-11)


def test_throw_matches_alciatore_formula(device):
    """Stun shot onto a stationary ball with e = 1: tan(throw) = min(mu(v sin(cut)), tan(cut) / 7).

    This is Alciatore TP A-14 for a cue ball without spin, with his friction fit.
    """
    p = BallParams(e_bb=1.0)
    speeds = [0.447, 1.341, 3.129]
    cuts = np.arange(1.0, 80.0, 0.5)
    for speed in speeds:
        v, w = zip(*[cut_shot(speed, c) for c in cuts], strict=True)
        _, _, vj1, _, _ = ball_ball(device, v, w, np.zeros((len(cuts), 2)), np.zeros((len(cuts), 3)), params=p)
        phi = np.deg2rad(cuts)
        mu = p.mu_bb_a + p.mu_bb_b * np.exp(-p.mu_bb_c * speed * np.sin(phi))
        np.testing.assert_allclose(throw_deg(vj1), np.rad2deg(np.arctan(np.minimum(mu, np.tan(phi) / 7))), atol=1e-9)
    # Spot values: at a small cut the contact sticks, so the throw does not depend on speed ...
    v, w = zip(*[cut_shot(s, 15.0) for s in speeds], strict=True)
    _, _, vj1, _, _ = ball_ball(device, v, w, np.zeros((3, 2)), np.zeros((3, 3)), params=p)
    np.testing.assert_allclose(throw_deg(vj1), 2.19, atol=0.005)
    # ... and slower shots are thrown more.
    v, w = zip(*[cut_shot(s, c) for s, c in zip(speeds, [33.0, 26.0, 18.0], strict=True)], strict=True)
    _, _, vj1, _, _ = ball_ball(device, v, w, np.zeros((3, 2)), np.zeros((3, 3)), params=p)
    np.testing.assert_allclose(throw_deg(vj1), [5.30, 3.83, 2.66], atol=0.005)


def test_gearing_side_spin_gives_no_throw_and_spin_is_transferred(device):
    p = BallParams(e_bb=1.0)
    speed, cut = 1.5, 30.0
    v, _ = cut_shot(speed, cut)
    gearing = -speed * np.sin(np.deg2rad(cut)) / R  # side spin that brings the two surfaces to rest on each other
    _, _, vj1, _, _ = ball_ball(device, v, [0.0, 0.0, gearing], [0.0, 0.0], [0.0, 0.0, 0.0], params=p)
    np.testing.assert_allclose(throw_deg(vj1), 0.0, atol=1e-10)
    # without side spin the object ball is thrown, and picks up side spin 2.5x its thrown speed
    _, _, vj1, wj1, _ = ball_ball(device, v, [0.0, 0.0, 0.0], [0.0, 0.0], [0.0, 0.0, 0.0], params=p)
    np.testing.assert_allclose(abs(R * wj1[0, 2]), 2.5 * abs(vj1[0, 1]), rtol=1e-12)


def test_thirty_degree_rule(device):
    """A rolling cue ball is deflected by tan(theta) = sin*cos/(sin^2 + 2/5); maximum 33.75 deg near 28.1 deg cut."""
    p = BallParams(e_bb=1.0, mu_bb_a=0.0, mu_bb_b=0.0)
    cuts = np.arange(5.0, 85.0, 0.1)
    speed = 1.0
    v = np.array([cut_shot(speed, c)[0] for c in cuts])
    w = np.stack([-v[:, 1] / R, v[:, 0] / R, np.zeros(len(cuts))], 1)  # natural roll
    vi1, wi1, _, _, _ = ball_ball(device, v, w, np.zeros_like(v), np.zeros_like(w), params=p)
    # velocity once the cue ball has stopped sliding (see motion tests)
    v_roll = 5 / 7 * vi1 - 2 / 7 * R * np.stack([-wi1[:, 1], wi1[:, 0]], 1)
    cross = v[:, 0] * v_roll[:, 1] - v[:, 1] * v_roll[:, 0]
    deflection = np.rad2deg(np.arctan2(np.abs(cross), np.sum(v * v_roll, 1)))
    phi = np.deg2rad(cuts)
    expected = np.rad2deg(np.arctan(np.sin(phi) * np.cos(phi) / (np.sin(phi) ** 2 + 0.4)))
    np.testing.assert_allclose(deflection, expected, atol=1e-9)
    assert abs(deflection.max() - 33.75) < 0.01 and abs(cuts[deflection.argmax()] - 28.1) < 0.15


def test_cloth_term_only_acts_with_follow_or_draw(device):
    v, _ = cut_shot(2.0, 20.0)
    no_spin = ball_ball(device, v, [0.0, 0.0, 30.0], [0.0, 0.0], [0.0, 0.0, 0.0], model=T.BB_CLOTH_TERM)
    plain = ball_ball(device, v, [0.0, 0.0, 30.0], [0.0, 0.0], [0.0, 0.0, 0.0], model=T.BB_CLOSED_FORM)
    for a, b in zip(no_spin, plain, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-14)
    # with topspin the friction has a vertical part, so the cloth term changes the result slightly
    w_follow = [-v[1] / R, v[0] / R, 0.0]
    a = ball_ball(device, v, w_follow, [0.0, 0.0], [0.0, 0.0, 0.0], model=T.BB_CLOTH_TERM)
    b = ball_ball(device, v, w_follow, [0.0, 0.0], [0.0, 0.0, 0.0], model=T.BB_CLOSED_FORM)
    diff = max(np.abs(a[0] - b[0]).max(), np.abs(a[2] - b[2]).max())
    assert 1e-6 < diff < 0.02 * 2.0


def test_mathavan_ball_ball_agrees_with_closed_form_without_cloth_friction(device):
    """With no cloth friction the integration must reproduce the closed form.

    Without spin the slip keeps its direction, so the two agree to the integration error. With
    spin the slip direction turns during the impact, which only the integration follows.
    """
    p = BallParams(mu_s=0.0, mu_bb_a=0.05, mu_bb_b=0.0)
    for spin, tol in (((0.0, 0.0, 0.0), 1e-3), ((10.0, -40.0, 15.0), 5e-3)):
        v, w = zip(*[cut_shot(2.0, c, spin) for c in (30.0, 45.0, 60.0)], strict=True)
        ref = ball_ball(device, v, w, np.zeros((3, 2)), np.zeros((3, 3)), params=p, model=T.BB_CLOSED_FORM)
        got = ball_ball(device, v, w, np.zeros((3, 2)), np.zeros((3, 3)), params=p, model=T.BB_MATHAVAN, steps=4000)
        for a, b, scale in zip(got[:4], ref[:4], [2.0, 2.0 / R, 2.0, 2.0 / R], strict=True):
            np.testing.assert_allclose(a, b, atol=tol * scale)


def test_mathavan_ball_ball_stays_close_to_closed_form_with_cloth_friction(device):
    rng = np.random.default_rng(5)
    k = 100
    speed = rng.uniform(0.3, 4.0, k)
    cut = rng.uniform(0.0, 70.0, k)
    v = np.stack([speed * np.cos(np.deg2rad(cut)), speed * np.sin(np.deg2rad(cut))], 1)
    roll = rng.uniform(-1.2, 1.2, (k, 1))  # draw ... follow, as a fraction of natural roll
    side = rng.uniform(-1.0, 1.0, k) * speed / R
    w = np.concatenate([roll * np.stack([-v[:, 1], v[:, 0]], 1) / R, side[:, None]], 1)
    ref = ball_ball(device, v, w, np.zeros((k, 2)), np.zeros((k, 3)))
    got = ball_ball(device, v, w, np.zeros((k, 2)), np.zeros((k, 3)), model=T.BB_MATHAVAN, steps=1000)
    for idx in (0, 2):  # velocities within a few percent of the impact speed
        assert np.max(np.linalg.norm(got[idx] - ref[idx], axis=1) / speed) < 0.03
    for idx in (1, 3):  # surface speeds R*w within several percent
        assert np.max(np.linalg.norm(got[idx] - ref[idx], axis=1) * R / speed) < 0.08


def test_resting_contact_gets_minimum_separation_speed(device):
    for model in (T.BB_CLOSED_FORM, T.BB_CLOTH_TERM, T.BB_MATHAVAN):
        vi1, _, vj1, _, j = ball_ball(device, [0.3, 0.1], [0.0, 0.0, 0.0], [0.3, -0.2], [0.0, 0.0, 0.0], model=model)
        np.testing.assert_allclose(vj1[0, 0] - vi1[0, 0], T.V_SEP_MIN, atol=1e-15)
        np.testing.assert_allclose(vi1[0] + vj1[0], [0.6, -0.1], atol=1e-15)
        assert j[0] == 0.0


# ---------------------------------------------------------------- cushion


def cushion(device, v, w, n=(0.0, 1.0), params=P, model=T.CUSHION_MATHAVAN, steps=128):
    v, w = (np.atleast_2d(np.asarray(x, dtype=np.float64)) for x in (v, w))
    k = len(v)
    n = np.broadcast_to(np.asarray(n, dtype=np.float64), (k, 2))
    out = [
        wp.zeros(k, dtype=T.vec2, device=device),
        wp.zeros(k, dtype=T.vec3, device=device),
        wp.zeros(k, dtype=T.Scalar, device=device),
    ]
    wp.launch(
        kernels.resolve_cushion_k,
        dim=k,
        inputs=[
            wp.array(np.ascontiguousarray(n), dtype=T.vec2, device=device),
            wp.array(v, dtype=T.vec2, device=device),
            wp.array(w, dtype=T.vec3, device=device),
            wp.array(params.to_array(k), dtype=T.Scalar, device=device),
            model,
            steps,
            *out,
        ],
        device=device,
    )
    return [o.numpy() for o in out]


MATHAVAN = BallParams(e_cushion=0.98, ke_cushion=0.0, mu_w=0.14, mu_s=0.212, sin_theta=0.4, m=0.1406)


def rolling_head_on(speed, p):
    return [0.0, speed], [-speed / p.R, 0.0, 0.0]


def test_frictionless_cushion_is_a_plain_bounce(device):
    p = BallParams(mu_w=0.0, mu_s=0.0, e_cushion=0.9, ke_cushion=0.0)
    v, w = [0.7, 1.3], [5.0, -3.0, 20.0]
    v1, w1, j = cushion(device, v, w, params=p)
    np.testing.assert_allclose(v1[0], [0.7, -0.9 * 1.3], atol=1e-9)
    np.testing.assert_allclose(w1[0], w, atol=1e-9)
    np.testing.assert_allclose(j[0], p.m * 1.9 * 1.3 / np.sqrt(1 - p.sin_theta**2), rtol=1e-9)


def test_head_on_rolling_rebound_matches_mathavan(device):
    """Mathavan et al. measured a low-speed rebound ratio of about 0.91 on a snooker table."""
    for speed in (0.3, 1.0, 3.0):
        v, w = rolling_head_on(speed, MATHAVAN)
        v1, _, _ = cushion(device, v, w, params=MATHAVAN, steps=2000)
        assert abs(-v1[0, 1] / speed - 0.911) < 0.002, (speed, v1)
        assert abs(v1[0, 0]) < 1e-9


def test_speed_dependent_restitution_lowers_fast_rebounds(device):
    ratios = []
    for speed in (0.3, 3.0):
        v, w = rolling_head_on(speed, P)
        v1, _, _ = cushion(device, v, w)
        ratios.append(-v1[0, 1] / speed)
    assert ratios[0] > ratios[1] + 0.05
    # averaged over the measured speed range the default parameters reproduce the legacy ratio of about 0.81
    speeds = np.linspace(0.28, 3.5, 30)
    v = np.stack([np.zeros_like(speeds), speeds], 1)
    w = np.stack([-speeds / P.R, np.zeros_like(speeds), np.zeros_like(speeds)], 1)
    v1, _, _ = cushion(device, v, w)
    assert abs(np.mean(-v1[:, 1] / speeds) - 0.81) < 0.03


def test_default_step_count_is_converged(device):
    """Worst-case error of the default 128 steps against a fine integration.

    The scheme is second order while a contact keeps sliding, but only first order when a slip
    comes to rest during the impact. Measured worst cases over 2000 random impacts:
    32 steps: 0.5 % of the speed in v, 1.8 % in R*w; 128 steps: 0.13 % and 0.46 %.
    """
    rng = np.random.default_rng(11)
    k = 500
    speed = rng.uniform(0.2, 3.5, k)
    ang = np.deg2rad(rng.uniform(5.0, 85.0, k))  # angle to the cushion
    v = np.stack([speed * np.cos(ang) * rng.choice([-1, 1], k), speed * np.sin(ang)], 1)
    w = rng.normal(0, 1.0, (k, 3)) * speed[:, None] / P.R
    default = cushion(device, v, w)
    fine = cushion(device, v, w, steps=20000)
    assert np.max(np.linalg.norm(default[0] - fine[0], axis=1) / speed) < 2e-3
    assert np.max(np.linalg.norm(default[1] - fine[1], axis=1) * P.R / speed) < 6e-3


def test_cushion_never_adds_energy_and_always_sends_the_ball_back(device):
    rng = np.random.default_rng(12)
    k = 300
    speed = rng.uniform(0.05, 4.0, k)
    ang = np.deg2rad(rng.uniform(1.0, 89.0, k))
    v = np.stack([speed * np.cos(ang) * rng.choice([-1, 1], k), speed * np.sin(ang)], 1)
    w = rng.normal(0, 1.0, (k, 3)) * speed[:, None] / P.R
    v1, w1, j = cushion(device, v, w)
    assert np.all(v1[:, 1] <= -T.V_SEP_MIN + 1e-15)
    assert np.all(kinetic_energy(v1, w1) <= kinetic_energy(v, w) * (1 + 1e-9) + 0.5 * P.m * T.V_SEP_MIN**2)
    assert np.all(j > 0)


def test_side_spin_changes_the_rebound_direction_and_mirror_symmetry_holds(device):
    v = [0.0, 1.5]
    left = cushion(device, v, [0.0, 0.0, 40.0])  # anticlockwise seen from above
    right = cushion(device, v, [0.0, 0.0, -40.0])
    assert left[0][0, 0] > 0.05 and right[0][0, 0] < -0.05
    np.testing.assert_allclose(left[0][0], right[0][0] * [-1, 1], atol=1e-12)
    # the same impact on a cushion facing another way gives the rotated result
    rot = lambda a: np.array([-a[1], a[0]])  # noqa: E731  (rotate by +90 degrees)
    v, w = np.array([0.6, 1.1]), np.array([12.0, -30.0, 25.0])
    base = cushion(device, v, w)
    turned = cushion(device, rot(v), [*rot(w[:2]), w[2]], n=(-1.0, 0.0))
    np.testing.assert_allclose(turned[0][0], rot(base[0][0]), atol=1e-12)
    np.testing.assert_allclose(turned[1][0], [*rot(base[1][0][:2]), base[1][0][2]], atol=1e-10)


def test_mirror_model_and_minimum_separation(device):
    v1, w1, _ = cushion(device, [0.4, 2.0], [1.0, 2.0, 3.0], model=T.CUSHION_MIRROR)
    np.testing.assert_allclose(v1[0], [0.4, -P.e_mirror * 2.0])
    np.testing.assert_allclose(w1[0], [1.0, 2.0, 3.0])
    # a ball resting against the cushion is sent away at the minimum separation speed
    for model in (T.CUSHION_MATHAVAN, T.CUSHION_MIRROR):
        v1, _, j = cushion(device, [0.4, 0.0], [0.0, 0.0, 0.0], model=model)
        np.testing.assert_allclose(v1[0], [0.4, -T.V_SEP_MIN])
        assert j[0] == 0.0


def test_speed_dependent_ball_ball_restitution(device):
    """e = e_bb - ke_bb * v_n: a head-on stun hit at 2 m/s sends the object ball off at (1 + e) / 2 * v."""
    params = BallParams(ke_bb=0.02)
    _, _, vj1, _, _ = ball_ball(device, [2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0], [0.0, 0.0, 0.0], params=params)
    e = params.e_bb - params.ke_bb * 2.0
    np.testing.assert_allclose(vj1[0], [(1 + e) / 2 * 2.0, 0.0], atol=1e-12)


def test_cloth_friction_stops_the_bed_slip_but_never_reverses_it(device):
    """With a grippy cloth the cloth term is capped at what stops the pressed ball's bed slip: after
    it, that ball rolls on the cloth (zero slip), it does not slide backwards."""
    params = BallParams(mu_s=50.0)  # grippy enough that the cap binds
    v, _ = cut_shot(2.0, 20.0)
    w_follow = [-v[1] / R, v[0] / R, 0.0]
    vi1, wi1, vj1, wj1, _ = ball_ball(device, v, w_follow, [0.0, 0.0], [0.0, 0.0, 0.0], params=params, model=T.BB_CLOTH_TERM)
    slips = [np.linalg.norm([a[0] - R * b[1], a[1] + R * b[0]]) for a, b in ((vi1[0], wi1[0]), (vj1[0], wj1[0]))]
    assert min(slips) < 1e-12
