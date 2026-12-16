"""Event-time functions against analytic cases and brute-force numerical search."""

import kernels
import numpy as np
import warp as wp
from scipy.optimize import brentq

from snooker_physics import types as T

R = 0.02625


def ball_ball(device, ri, vi, ai, rj, vj, aj, t_max):
    n = len(np.atleast_2d(ri))
    out = wp.zeros(n, dtype=T.Scalar, device=device)
    args = [
        wp.array(np.atleast_2d(np.asarray(x, dtype=np.float64)), dtype=T.vec2, device=device)
        for x in (ri, vi, ai, rj, vj, aj)
    ]
    wp.launch(kernels.ball_ball_k, dim=n, inputs=[*args, R, t_max, out], device=device)
    return out.numpy()


def brute_force_entry(dist, t_max, n=20001):
    """First time dist(t) goes from >= 0 to < 0 on [0, t_max], by dense sampling plus Brent."""
    ts = np.linspace(0.0, t_max, n)
    d = np.array([dist(t) for t in ts])
    for k in range(n - 1):
        if d[k] >= 0 and d[k + 1] < 0:
            return brentq(dist, ts[k], ts[k + 1], xtol=1e-15, rtol=1e-15)
    return -1.0


def test_head_on_constant_velocity(device):
    # gap of 1 m between surfaces, closing at 2 m/s
    t = ball_ball(device, [0.0, 0.0], [1.5, 0.0], [0.0, 0.0], [1.0 + 2 * R, 0.0], [-0.5, 0.0], [0.0, 0.0], 5.0)
    np.testing.assert_allclose(t, 0.5, rtol=1e-13)


def test_random_accelerating_pairs_match_brute_force(device):
    rng = np.random.default_rng(7)
    n = 60
    ri = rng.uniform(-0.5, 0.5, (n, 2))
    rj = ri + rng.uniform(0.1, 0.8, (n, 1)) * np.stack([np.cos(a := rng.uniform(0, 2 * np.pi, n)), np.sin(a)], 1)
    aim = (rj - ri) / np.linalg.norm(rj - ri, axis=1, keepdims=True)
    vi = aim * rng.uniform(0.3, 3.0, (n, 1)) + rng.normal(0, 0.15, (n, 2))
    vj = rng.normal(0, 0.3, (n, 2))
    ai = rng.normal(0, 1.0, (n, 2))
    aj = rng.normal(0, 1.0, (n, 2))
    t_max = 1.5
    got = ball_ball(device, ri, vi, ai, rj, vj, aj, t_max)
    hits = 0
    for k in range(n):

        def dist(t, k=k):
            d = (rj[k] - ri[k]) + (vj[k] - vi[k]) * t + 0.5 * (aj[k] - ai[k]) * t * t
            return np.linalg.norm(d) - 2 * R

        ref = brute_force_entry(dist, t_max)
        if ref < 0:
            assert got[k] == -1.0, k
        else:
            hits += 1
            assert abs(got[k] - ref) < 1e-10, (k, got[k], ref)
    assert 10 < hits < n


def test_contact_rules(device):
    touching = [2 * R, 0.0]
    zero = [0.0, 0.0]
    cases = [
        # (rj, vi, vj, ai, aj, expected)
        (touching, [1.0, 0.0], zero, zero, zero, 0.0),  # touching and closing -> now
        (touching, [-1.0, 0.0], zero, zero, zero, -1.0),  # touching and separating -> nothing
        (touching, [0.0, 1.0], zero, zero, zero, -1.0),  # sliding past tangentially -> nothing
        (touching, zero, zero, [1.0, 0.0], zero, 0.0),  # no closing speed but pushed together -> now
        (touching, zero, zero, [-1.0, 0.0], zero, -1.0),  # pulled apart -> nothing
        ([2 * R - 1e-12, 0.0], [1.0, 0.0], zero, zero, zero, 0.0),  # overlapping by rounding, closing -> now
        ([2 * R - 1e-12, 0.0], [-1.0, 0.0], zero, zero, zero, -1.0),  # overlapping by rounding, separating
        # separating now, but ball j is decelerated back onto ball i later
        (touching, zero, [1.0, 0.0], zero, [-4.0, 0.0], 0.5),
    ]
    n = len(cases)
    got = ball_ball(
        device,
        [zero] * n,
        [c[1] for c in cases],
        [c[3] for c in cases],
        [c[0] for c in cases],
        [c[2] for c in cases],
        [c[4] for c in cases],
        3.0,
    )
    np.testing.assert_allclose(got, [c[5] for c in cases], atol=1e-12)


def test_far_pair_is_rejected_cheaply_and_correctly(device):
    t = ball_ball(device, [0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [3.0, 0.0], [0.0, 0.0], [0.0, 0.0], 1.0)
    assert t[0] == -1.0


def ball_line(device, r, v, a, p0, p1, n, offset, t_max):
    k = len(np.atleast_2d(r))
    out = wp.zeros(k, dtype=T.Scalar, device=device)
    args = [wp.array(np.atleast_2d(np.asarray(x, dtype=np.float64)), dtype=T.vec2, device=device) for x in (r, v, a)]
    wp.launch(
        kernels.ball_line_k,
        dim=k,
        inputs=[*args, T.vec2(*p0), T.vec2(*p1), T.vec2(*n), offset, t_max, out],
        device=device,
    )
    return out.numpy()


def test_cushion_line(device):
    # cushion along x at y = 1 from x = 0 to x = 2; the table is below it
    p0, p1, n, off = (0.0, 1.0), (2.0, 1.0), (0.0, 1.0), 0.024
    cases = [
        # (r, v, a, expected)
        ([1.0, 0.0], [0.0, 2.0], [0.0, 0.0], (1.0 - off) / 2.0),  # straight in
        ([1.0, 0.0], [0.0, 2.0], [0.0, -1.0], 2.0 - np.sqrt(4.0 - 2.0 * (1.0 - off))),  # decelerating
        ([1.0, 0.0], [0.0, 1.0], [0.0, -1.0], -1.0),  # stops short: 0.5 m < 0.976 m
        ([1.0, 0.0], [0.0, -2.0], [0.0, 0.0], -1.0),  # moving away
        ([1.0, 0.0], [3.0, 2.0], [0.0, 0.0], -1.0),  # reaches the line beyond the segment end (x = 2.46)
        ([1.0, 1.0 - off], [0.3, 1.0], [0.0, 0.0], 0.0),  # touching and closing
        ([1.0, 1.0 - off], [0.3, -1.0], [0.0, 0.0], -1.0),  # touching and leaving
        ([1.0, 1.0 - off], [0.3, 0.0], [0.0, 0.5], 0.0),  # touching, pressed against the cushion
        ([1.0, 1.0 - off], [0.3, 0.0], [0.0, 0.0], -1.0),  # running along the cushion
        ([3.0, 1.2], [-1.0, 0.0], [0.0, 0.0], -1.0),  # beyond the line outside the segment: legal
        ([3.0, 1.2], [-1.0, -1.0], [0.0, 0.0], -1.0),  # re-enters the table through the gap
        ([2.005, 0.0], [0.0, 2.0], [0.0, 0.0], -1.0),  # crosses the line 5 mm beyond the segment end
        ([1.995, 0.0], [0.0, 2.0], [0.0, 0.0], (1.0 - off) / 2.0),  # 5 mm before the end: a contact
        ([1.0, 1.0 - off + 1e-3], [0.0, 1.0], [0.0, 0.0], 0.0),  # 1 mm inside and closing: a contact now
        ([2.01, 1.0 - off + 1e-3], [0.0, 1.0], [0.0, 0.0], -1.0),  # 1 mm inside, but beyond the segment end
    ]
    got = ball_line(device, [c[0] for c in cases], [c[1] for c in cases], [c[2] for c in cases], p0, p1, n, off, 5.0)
    np.testing.assert_allclose(got, [c[3] for c in cases], atol=1e-12)


def test_jaw_arc(device):
    # quarter-circle jaw centred at the origin covering directions between -x and -y
    radius, off = 0.09, 0.024
    arc_dir = np.array([-1.0, -1.0]) / np.sqrt(2.0)
    cos_half = np.cos(np.pi / 4)
    rho = radius + off
    cases = [
        ([-0.5, -0.5], [1.0, 1.0], (np.sqrt(0.5) - rho) / np.sqrt(2.0)),  # along the arc's mid direction
        ([-0.5, 0.0], [1.0, 0.0], 0.5 - rho),  # at the edge of the arc
        ([0.5, 0.5], [-1.0, -1.0], -1.0),  # hits the circle on the side that is not part of the arc
        ([-0.5, -0.5], [-1.0, 0.0], -1.0),  # misses
        ([-rho, 0.0], [1.0, 0.0], 0.0),  # touching and closing
    ]
    k = len(cases)
    out = wp.zeros(k, dtype=T.Scalar, device=device)
    arr = lambda x: wp.array(np.asarray(x, dtype=np.float64), dtype=T.vec2, device=device)  # noqa: E731
    wp.launch(
        kernels.ball_arc_k,
        dim=k,
        inputs=[
            arr([c[0] for c in cases]),
            arr([c[1] for c in cases]),
            arr(np.zeros((k, 2))),
            T.vec2(0.0, 0.0),
            radius,
            T.vec2(*arc_dir),
            cos_half,
            off,
            5.0,
            out,
        ],
        device=device,
    )
    np.testing.assert_allclose(out.numpy(), [c[2] for c in cases], atol=1e-12)


def test_pocket_capture(device):
    c, rp = (0.0, 0.0), 0.05
    cases = [
        ([0.5, 0.0], [-1.0, 0.0], 0.45),  # rolls in
        ([0.5, 0.0], [-1.0, 0.2], -1.0),  # passes by (closest approach 0.098)
        ([0.01, 0.0], [1.0, 0.0], 0.0),  # already inside -> captured now, whatever its velocity
        ([0.5, 0.0], [0.0, 0.0], -1.0),  # not moving
    ]
    k = len(cases)
    out = wp.zeros(k, dtype=T.Scalar, device=device)
    arr = lambda x: wp.array(np.asarray(x, dtype=np.float64), dtype=T.vec2, device=device)  # noqa: E731
    wp.launch(
        kernels.ball_pocket_k,
        dim=k,
        inputs=[
            arr([c_[0] for c_ in cases]),
            arr([c_[1] for c_ in cases]),
            arr(np.zeros((k, 2))),
            T.vec2(*c),
            rp,
            5.0,
            out,
        ],
        device=device,
    )
    np.testing.assert_allclose(out.numpy(), [c_[2] for c_ in cases], atol=1e-12)
