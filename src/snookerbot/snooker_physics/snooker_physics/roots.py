"""Root finding for event times.

Every event is the first time a "margin" polynomial of degree <= 4 goes from >= 0 to < 0 on
an interval [0, T]: the gap between two balls closing, a ball reaching a cushion, a ball
entering a pocket. Warp ships no polynomial solvers, and closed-form quartic formulas lose
accuracy near grazing contacts, so this uses bracketing only:

1. Scale time to s = t/T in [0, 1].
2. The quartic's turning points are the roots of its derivative (a cubic). The cubic's own
   turning points come from the quadratic formula; between them the cubic is monotone, so each
   of its roots is bracketed and refined.
3. Between consecutive turning points the quartic is monotone. The first piece that starts
   >= 0 and ends < 0 contains the wanted root, which is refined by safeguarded Newton.

Lower-degree polynomials (leading coefficients zero) need no special case: nothing divides by a
leading coefficient except the quadratic formula, which falls back to the linear case.
A grazing contact (double root) stays within rounding error of zero and is not reported.
"""

import warp as wp

from .types import Scalar


@wp.func
def poly4(c4: Scalar, c3: Scalar, c2: Scalar, c1: Scalar, c0: Scalar, x: Scalar) -> Scalar:
    return (((c4 * x + c3) * x + c2) * x + c1) * x + c0


@wp.func
def refine_root(c4: Scalar, c3: Scalar, c2: Scalar, c1: Scalar, c0: Scalar, lo: Scalar, hi: Scalar) -> Scalar:
    """Root in [lo, hi] of a polynomial whose values at lo and hi have opposite signs.

    Newton's method, falling back to bisection whenever a step would leave the bracket or
    converges too slowly (Numerical Recipes' rtsafe).
    """
    f_lo = poly4(c4, c3, c2, c1, c0, lo)
    f_hi = poly4(c4, c3, c2, c1, c0, hi)
    if f_lo == Scalar(0.0):
        return lo
    if f_hi == Scalar(0.0):
        return hi
    x_neg = lo  # end where the polynomial is negative
    x_pos = hi
    if f_lo > Scalar(0.0):
        x_neg = hi
        x_pos = lo
    x = Scalar(0.5) * (lo + hi)
    dx_old = wp.abs(hi - lo)
    dx = dx_old
    f = poly4(c4, c3, c2, c1, c0, x)
    df = poly4(Scalar(0.0), Scalar(4.0) * c4, Scalar(3.0) * c3, Scalar(2.0) * c2, c1, x)
    for _it in range(100):
        newton_leaves_bracket = ((x - x_pos) * df - f) * ((x - x_neg) * df - f) > Scalar(0.0)
        if newton_leaves_bracket or wp.abs(Scalar(2.0) * f) > wp.abs(dx_old * df):
            dx_old = dx
            dx = Scalar(0.5) * (x_pos - x_neg)
            x = x_neg + dx
        else:
            dx_old = dx
            dx = f / df
            x = x - dx
        if wp.abs(dx) < Scalar(1.0e-15):
            break
        f = poly4(c4, c3, c2, c1, c0, x)
        df = poly4(Scalar(0.0), Scalar(4.0) * c4, Scalar(3.0) * c3, Scalar(2.0) * c2, c1, x)
        if f < Scalar(0.0):
            x_neg = x
        else:
            x_pos = x
    return x


@wp.func
def quadratic_roots(a: Scalar, b: Scalar, c: Scalar):
    """Real roots of a*x^2 + b*x + c in increasing order. Returns (count, r1, r2)."""
    zero = Scalar(0.0)
    scale = wp.abs(a) + wp.abs(b) + wp.abs(c)
    if scale == zero:
        return 0, zero, zero
    if wp.abs(a) <= Scalar(1.0e-14) * scale:
        if wp.abs(b) <= Scalar(1.0e-14) * scale:
            return 0, zero, zero
        return 1, -c / b, zero
    disc = b * b - Scalar(4.0) * a * c
    if disc < zero:
        return 0, zero, zero
    q = Scalar(-0.5) * (b + wp.sign(b) * wp.sqrt(disc))
    if b == zero:
        q = Scalar(-0.5) * wp.sqrt(disc)
    r1 = q / a
    r2 = r1
    if q != zero:
        r2 = c / q
    return 2, wp.min(r1, r2), wp.max(r1, r2)


@wp.func
def first_downward_crossing(c4: Scalar, c3: Scalar, c2: Scalar, c1: Scalar, c0: Scalar, T: Scalar) -> Scalar:
    """Smallest t in [0, T] where c4*t^4 + ... + c0 goes from >= 0 to < 0, or -1 if there is none."""
    zero = Scalar(0.0)
    one = Scalar(1.0)
    # Scale time so the search interval is [0, 1].
    b4 = c4 * T * T * T * T
    b3 = c3 * T * T * T
    b2 = c2 * T * T
    b1 = c1 * T
    b0 = c0

    # Derivative (cubic): d(s) = d3 s^3 + d2 s^2 + d1 s + d0
    d3 = Scalar(4.0) * b4
    d2 = Scalar(3.0) * b3
    d1 = Scalar(2.0) * b2
    d0 = b1

    # Turning points of the cubic split [0, 1] into pieces where the cubic is monotone.
    nq, q1, q2 = quadratic_roots(Scalar(3.0) * d3, Scalar(2.0) * d2, d1)
    cuts = wp.zeros(shape=(4,), dtype=Scalar)
    n_cuts = int(1)  # cuts[0] = 0
    if nq >= 1 and q1 > zero and q1 < one:
        cuts[n_cuts] = q1
        n_cuts += 1
    if nq == 2 and q2 > zero and q2 < one and q2 > q1:
        cuts[n_cuts] = q2
        n_cuts += 1
    cuts[n_cuts] = one
    n_cuts += 1

    # Roots of the cubic in (0, 1): the quartic's turning points, in increasing order.
    turns = wp.zeros(shape=(5,), dtype=Scalar)
    n_turns = int(1)  # turns[0] = 0
    for i in range(n_cuts - 1):
        lo = cuts[i]
        hi = cuts[i + 1]
        d_lo = poly4(zero, d3, d2, d1, d0, lo)
        d_hi = poly4(zero, d3, d2, d1, d0, hi)
        if (d_lo < zero and d_hi > zero) or (d_lo > zero and d_hi < zero):
            turns[n_turns] = refine_root(zero, d3, d2, d1, d0, lo, hi)
            n_turns += 1
    turns[n_turns] = one
    n_turns += 1

    # First monotone piece of the quartic that goes from >= 0 to < 0. Values within rounding
    # error of zero count as zero, so an exactly grazing contact is not reported as a crossing.
    scale = wp.max(wp.max(wp.max(wp.abs(b4), wp.abs(b3)), wp.max(wp.abs(b2), wp.abs(b1))), wp.abs(b0))
    tol = Scalar(1.0e-13) * scale
    g_lo = b0
    for i in range(n_turns - 1):
        hi = turns[i + 1]
        g_hi = poly4(b4, b3, b2, b1, b0, hi)
        if g_lo >= -tol and g_hi < -tol:
            if g_lo <= zero:
                return T * turns[i]
            return T * refine_root(b4, b3, b2, b1, b0, turns[i], hi)
        g_lo = g_hi
    return Scalar(-1.0)
