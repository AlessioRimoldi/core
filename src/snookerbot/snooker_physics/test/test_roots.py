"""The root solver against high-precision references."""

import kernels
import mpmath
import numpy as np
import warp as wp

from snooker_physics import types as T


def crossing(device, coeffs, t_max):
    """coeffs rows are (c0, c1, c2, c3, c4)."""
    coeffs = np.atleast_2d(np.asarray(coeffs, dtype=np.float64))
    t_max = np.broadcast_to(np.asarray(t_max, dtype=np.float64), (len(coeffs),)).copy()
    out = wp.zeros(len(coeffs), dtype=T.Scalar, device=device)
    wp.launch(
        kernels.crossing_k,
        dim=len(coeffs),
        inputs=[wp.array(coeffs, dtype=T.Scalar, device=device), wp.array(t_max, dtype=T.Scalar, device=device), out],
        device=device,
    )
    return out.numpy()


def reference_crossing(c, t_max, digits=60):
    """First t in [0, t_max] where the polynomial goes from >= 0 to < 0, by high-precision root finding.

    Returns (t or -1, well_conditioned). A case is badly conditioned if the answer depends on
    telling apart roots that almost coincide, or a root that almost coincides with an end point.
    """
    mpmath.mp.dps = digits
    c = [mpmath.mpf(float(x)) for x in c]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    if len(c) == 1:
        return -1.0, True
    roots = mpmath.polyroots(list(reversed(c)), maxsteps=500, extraprec=200)
    real = sorted(mpmath.re(r) for r in roots if abs(mpmath.im(r)) < mpmath.mpf(10) ** (-digits // 3))
    inside = [r for r in real if 0 <= r <= t_max]
    dpoly = lambda x: sum(k * ck * x ** (k - 1) for k, ck in enumerate(c) if k > 0)  # noqa: E731
    well = all(abs(a - b) > 1e-6 * t_max for a, b in zip(real, real[1:], strict=False))
    well = well and all(min(abs(r), abs(r - t_max)) > 1e-9 * t_max for r in real)
    for r in inside:
        if dpoly(r) < 0:
            return float(r), well
    return -1.0, well


def test_random_quartics_match_high_precision_reference(device):
    rng = np.random.default_rng(1)
    cases = []
    for _ in range(400):
        # build quartics with a controlled number of real roots near the search interval
        kind = rng.integers(0, 4)
        t_max = float(10.0 ** rng.uniform(-3, 1.5))
        if kind == 0:
            c = rng.normal(size=5) * 10.0 ** rng.uniform(-3, 1, size=5)
        else:
            roots = rng.uniform(-0.5, 1.5, size=4) * t_max
            if kind == 1:  # one complex pair
                re, im = rng.uniform(-0.5, 1.5) * t_max, rng.uniform(0.05, 1.0) * t_max
                poly = np.poly1d([1.0, -2 * re, re * re + im * im]) * np.poly1d(np.poly(roots[:2]))
            else:
                poly = np.poly1d(np.poly(roots))
            c = poly.coeffs[::-1] * rng.choice([-1.0, 1.0]) * 10.0 ** rng.uniform(-2, 2)
        cases.append((c, t_max))
    got = crossing(device, [c for c, _ in cases], [t for _, t in cases])
    checked = 0
    for (c, t_max), g in zip(cases, got, strict=True):
        ref, well = reference_crossing(c, t_max)
        if not well:
            continue
        checked += 1
        if ref < 0:
            assert g == -1.0, (c, t_max, g)
        else:
            assert abs(g - ref) <= 1e-11 * t_max, (c, t_max, g, ref)
    assert checked > 300


def test_lower_degree_polynomials(device):
    # rows are (c0, c1, c2, c3, c4)
    cases = [
        ([1.0, -2.0, 0.0, 0.0, 0.0], 10.0, 0.5),  # linear, decreasing
        ([-1.0, 2.0, 0.0, 0.0, 0.0], 10.0, -1.0),  # linear, increasing: an upward crossing only
        ([1.0, 0.0, -1.0, 0.0, 0.0], 10.0, 1.0),  # 1 - t^2
        ([-1.0, 0.0, 1.0, 0.0, 0.0], 10.0, -1.0),  # t^2 - 1 starts negative and only rises
        ([2.0, -3.0, 1.0, 0.0, 0.0], 10.0, 1.0),  # (t-1)(t-2): down at 1, up at 2
        ([2.0, -3.0, 1.0, 0.0, 0.0], 0.5, -1.0),  # ... but not within [0, 0.5]
        ([-6.0, 11.0, -6.0, 1.0, 0.0], 10.0, 2.0),  # (t-1)(t-2)(t-3): starts negative, down again at 2
        ([5.0, 0.0, 0.0, 0.0, 0.0], 10.0, -1.0),  # constant
        ([0.0, 0.0, 0.0, 0.0, 0.0], 10.0, -1.0),  # identically zero
    ]
    got = crossing(device, [c for c, _, _ in cases], [t for _, t, _ in cases])
    np.testing.assert_allclose(got, [e for _, _, e in cases], atol=1e-13)


def test_grazing_contact_is_not_a_crossing_but_slight_penetration_is(device):
    # (t - 1)^2 + d: touches zero for d = 0, dips below for d < 0
    def quad(d):
        return [1.0 + d, -2.0, 1.0, 0.0, 0.0]

    got = crossing(device, [quad(0.0), quad(1e-12), quad(-1e-10)], 5.0)
    assert got[0] == -1.0 and got[1] == -1.0
    np.testing.assert_allclose(got[2], 1.0 - 1e-5, atol=1e-10)


def test_root_at_start_or_end_of_interval(device):
    # starts exactly at zero and decreases -> crossing at t = 0
    got = crossing(device, [[0.0, -1.0, 0.0, 0.0, 0.0], [0.0, 1.0, -1.0, 0.0, 0.0]], 5.0)
    np.testing.assert_allclose(got, [0.0, 1.0], atol=1e-14)


def test_widely_separated_time_scales(device):
    # a collision 1 microsecond into a 60 s window, and one at the very end of it
    v = 3.0
    gap = v * 1e-6
    got = crossing(device, [[gap, -v, 0.0, 0.0, 0.0], [v * 59.999, -v, 0.0, 0.0, 0.0]], 60.0)
    np.testing.assert_allclose(got, [1e-6, 59.999], rtol=1e-9)
