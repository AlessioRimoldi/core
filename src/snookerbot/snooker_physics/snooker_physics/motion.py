"""Closed-form motion of one ball on the cloth, per motion state.

Within a state the ball follows ``r(tau) = r0 + v0*tau + a*tau^2/2`` with a constant
acceleration ``a``, so every event time is a polynomial root (see detect.py).

The exception is a rolling ball on a cloth with nap (``k_nap > 0``). The nap acts like a gentle
slope: a constant push ``f = c * nap_dir`` with ``c = k_nap * mu_r * g`` on top of the rolling
resistance, ``a = -mu_r * g * v_hat + f``. Unless the ball rolls exactly along the nap, its path
curves downstream. This is a particle on an incline with Coulomb friction, which has a closed
form (X. Wang, Am. J. Phys. 82, 764 (2014)); see ``nap_*`` below. Event detection for these
balls uses the quadratic Taylor expansion plus an error bound (``nap_slack``) and refines the
contact on the exact path (step.py).

Sources: Alciatore TP A-4; pooltool ``physics/evolve``; checked against ODE integration in
test/test_motion.py.
"""

import warp as wp

from .types import ROLLING, SLIDING, SPINNING, STATIONARY, T_INF, TOL_SPEED, TOL_SPIN, Params, Scalar, vec2, vec3


@wp.func
def slip(v: vec2, w: vec3, R: Scalar) -> vec2:
    """Velocity of the ball's contact point on the cloth: u = v + R * (z_hat x omega)."""
    return vec2(v[0] - R * w[1], v[1] + R * w[0])


@wp.func
def classify(v: vec2, w: vec3, p: Params) -> int:
    """Motion state implied by a velocity and spin."""
    if wp.length(slip(v, w, p.R)) > Scalar(TOL_SPEED):
        return SLIDING
    if wp.length(v) > Scalar(TOL_SPEED):
        return ROLLING
    if wp.abs(w[2]) > Scalar(TOL_SPIN):
        return SPINNING
    return STATIONARY


# ---------------------------------------------------------------------------- nap (rolling only)
#
# Field frame of a rolling ball: n is the nap direction, ex is perpendicular to it on the side of
# the velocity, so the velocity is u * ex + w * n with u >= 0. Its heading phi (from ex towards n)
# only increases: the ball turns downstream, and with k = mu_r g / c > 1 it stops in finite time.
# Everything is written in terms of
#   P = |v| (1 + sin phi) = |v| + w,   Q = |v| (1 - sin phi) = |v| - w,   P * Q = u^2,
# and of L = ln(S / S0) >= 0 with S = tan(pi/4 + phi/2), which grows from 0 at tau = 0 to infinity
# at the stop. With E(m) = exp(-m L):
#   remaining time  (Q E(k+1)/(k+1) + P E(k-1)/(k-1)) / 2c
#   velocity        u E(k) ex + (P E(k-1) - Q E(k+1))/2 n
#   displacement    u/2c (Q (1-E(2k+1))/(2k+1) + P (1-E(2k-1))/(2k-1)) ex
#                 + 1/4c (P^2 (1-E(2k-2))/(2k-2) - Q^2 (1-E(2k+2))/(2k+2)) n
# Only negative exponents occur, so nothing overflows; 1 - E is evaluated with expm1. A ball rolling
# exactly along the nap (u = 0) has P or Q = 0 and the same formulas give its straight path.

NAP_NEWTON_STEPS = 60


@wp.func
def expm1(x: Scalar) -> Scalar:
    """exp(x) - 1 without cancellation for small x (Kahan's trick)."""
    y = wp.exp(x)
    if y == Scalar(1.0):
        return x
    d = y - Scalar(1.0)
    if d == Scalar(-1.0):
        return d
    return d * x / wp.log(y)


@wp.func
def nap_c(p: Params) -> Scalar:
    """Strength of the nap push [m/s^2]."""
    return p.k_nap * p.mu_r * p.g


@wp.func
def nap_active(state: int, v: vec2, p: Params) -> bool:
    """True when the ball's path is curved: rolling, nap on, not moving exactly along the nap."""
    if state != ROLLING or p.k_nap <= Scalar(0.0):
        return False
    n = wp.normalize(p.nap_dir)
    return v[0] * n[1] - v[1] * n[0] != Scalar(0.0)


@wp.func
def nap_frame(v: vec2, p: Params):
    """(n, ex, u, P, Q) of a rolling ball's velocity, see the comment above."""
    zero = Scalar(0.0)
    n = wp.normalize(p.nap_dir)
    ex = vec2(n[1], -n[0])
    u = wp.dot(v, ex)
    if u < zero:
        ex = -ex
        u = -u
    w = wp.dot(v, n)
    s = wp.length(v)
    P = zero
    Q = zero
    if w >= zero:
        P = s + w
        if zero < P:
            Q = u * u / P
    else:
        Q = s - w
        P = u * u / Q
    return n, ex, u, P, Q


@wp.func
def nap_remaining_time(P: Scalar, Q: Scalar, k: Scalar, c: Scalar, L: Scalar) -> Scalar:
    one = Scalar(1.0)
    return (Q * wp.exp(-(k + one) * L) / (k + one) + P * wp.exp(-(k - one) * L) / (k - one)) / (Scalar(2.0) * c)


@wp.func
def nap_param_after(tau: Scalar, P: Scalar, Q: Scalar, k: Scalar, c: Scalar) -> Scalar:
    """L after rolling for tau (T_INF at or after the stop).

    Solves ln(remaining time(L)) = ln(T_stop - tau). The left side is a log-sum-exp of linear
    functions of L, so it is convex and decreasing: Newton from L = 0 approaches the root from the
    left without overshooting, and converges in a few steps because the function is nearly linear.
    """
    zero = Scalar(0.0)
    one = Scalar(1.0)
    target = nap_remaining_time(P, Q, k, c, zero) - tau
    if target <= zero:
        return Scalar(T_INF)
    if tau <= zero:
        return zero
    log_target = wp.log(target)
    L = zero
    for _it in range(NAP_NEWTON_STEPS):
        a = Q * wp.exp(-(k + one) * L) / (k + one)
        b = P * wp.exp(-(k - one) * L) / (k - one)
        r = (a + b) / (Scalar(2.0) * c)
        g = wp.log(r) - log_target
        if g <= zero:
            break
        step = g * (a + b) / ((k + one) * a + (k - one) * b)
        L = L + step
        if step <= Scalar(1.0e-16) * (one + L):
            break
    return L


@wp.func
def nap_evolve(r: vec2, v: vec2, tau: Scalar, p: Params):
    """Position and velocity of a rolling ball under the nap push after tau (clamped at the stop)."""
    one = Scalar(1.0)
    two = Scalar(2.0)
    c = nap_c(p)
    k = one / p.k_nap
    n, ex, u, P, Q = nap_frame(v, p)
    L = nap_param_after(tau, P, Q, k, c)
    # 1 - E(m) and E(m); at the stop (L = T_INF) E = 0.
    om1 = -expm1(-(two * k + one) * L)
    om2 = -expm1(-(two * k - one) * L)
    om3 = -expm1(-(two * k - two) * L)
    om4 = -expm1(-(two * k + two) * L)
    dx = u / (two * c) * (Q * om1 / (two * k + one) + P * om2 / (two * k - one))
    dy = (P * P * om3 / (two * k - two) - Q * Q * om4 / (two * k + two)) / (Scalar(4.0) * c)
    vx = u * wp.exp(-k * L)
    vy = Scalar(0.5) * (P * wp.exp(-(k - one) * L) - Q * wp.exp(-(k + one) * L))
    return r + dx * ex + dy * n, vx * ex + vy * n


@wp.func
def nap_stop_time(v: vec2, p: Params) -> Scalar:
    n, ex, u, P, Q = nap_frame(v, p)
    return nap_remaining_time(P, Q, Scalar(1.0) / p.k_nap, nap_c(p), Scalar(0.0))


@wp.func
def nap_slack(state: int, v: vec2, T: Scalar, p: Params):
    """(s2, s3) with |exact path - quadratic Taylor expansion| <= s2 t^2 + s3 t^3 for 0 <= t <= T.

    Zero for straight paths. The acceleration -b v_hat + f differs from its initial value by
    b |v_hat - v_hat0| <= b min(2, heading change). Over the window the speed stays above
    v_min = |v| - (b + c) T, so the heading turns at most at c / v_min. Integrating twice:
    b c t^3 / (6 v_min), or b t^2 when the ball may nearly stop (or the cubic bound is the larger).
    """
    zero = Scalar(0.0)
    if not nap_active(state, v, p) or zero >= T:
        return zero, zero
    b = p.mu_r * p.g
    c = nap_c(p)
    v_min = wp.length(v) - (b + c) * T
    if v_min > zero and c * T <= Scalar(6.0) * v_min:
        return zero, b * c / (Scalar(6.0) * v_min) * Scalar(1.000001)
    return b, zero


@wp.func
def nap_piece(v: vec2, slack: Scalar, p: Params) -> Scalar:
    """Look-ahead after which the error bound of a curving ball reaches about ``slack`` (b c T^3 / 6|v|)."""
    b = p.mu_r * p.g
    return wp.pow(Scalar(6.0) * wp.length(v) * slack / (b * nap_c(p)), Scalar(1.0) / Scalar(3.0))


@wp.func
def segment_accel(state: int, v: vec2, w: vec3, p: Params) -> vec2:
    """Constant acceleration of the ball centre for the current segment."""
    if state == SLIDING:
        return -p.mu_s * p.g * wp.normalize(slip(v, w, p.R))
    if state == ROLLING:
        v_hat = wp.normalize(v)
        if p.k_nap > Scalar(0.0):
            # instantaneous: the nap push turns the velocity, so this changes along the path
            return -p.mu_r * p.g * v_hat + nap_c(p) * wp.normalize(p.nap_dir)
        return -p.mu_r * p.g * v_hat
    return vec2(Scalar(0.0), Scalar(0.0))


@wp.func
def transition_time(state: int, v: vec2, w: vec3, p: Params) -> Scalar:
    """Time until the ball's own motion state ends."""
    if state == SLIDING:
        return Scalar(2.0) * wp.length(slip(v, w, p.R)) / (Scalar(7.0) * p.mu_s * p.g)
    if state == ROLLING:
        if p.k_nap > Scalar(0.0):
            return nap_stop_time(v, p)
        return wp.length(v) / (p.mu_r * p.g)
    if state == SPINNING:
        return wp.abs(w[2]) / p.alpha_sp
    return Scalar(T_INF)


@wp.func
def spin_decay(wz: Scalar, rate: Scalar, tau: Scalar) -> Scalar:
    """Vertical-axis spin after decaying at a constant rate, stopping at zero."""
    return wp.sign(wz) * wp.max(wp.abs(wz) - rate * tau, Scalar(0.0))


@wp.func
def evolve(state: int, r: vec2, v: vec2, w: vec3, tau: Scalar, p: Params):
    """Position, velocity and spin after time tau within the current segment."""
    if state == SLIDING:
        u_hat = wp.normalize(slip(v, w, p.R))
        a = -p.mu_s * p.g * u_hat
        k = Scalar(2.5) * p.mu_s * p.g / p.R * tau
        # d(omega_xy)/dt = (5 mu_s g / 2R) * (z_hat x u_hat)
        w1 = vec3(w[0] - k * u_hat[1], w[1] + k * u_hat[0], spin_decay(w[2], p.alpha_sp * p.k_slide, tau))
        return r + v * tau + Scalar(0.5) * tau * tau * a, v + a * tau, w1
    if state == ROLLING:
        w_z = spin_decay(w[2], p.alpha_sp * p.k_roll, tau)
        if p.k_nap > Scalar(0.0):
            r1, v1 = nap_evolve(r, v, tau, p)
            return r1, v1, vec3(-v1[1] / p.R, v1[0] / p.R, w_z)
        v_hat = wp.normalize(v)
        a = -p.mu_r * p.g * v_hat
        v1 = v + a * tau
        w1 = vec3(-v1[1] / p.R, v1[0] / p.R, w_z)
        return r + v * tau + Scalar(0.5) * tau * tau * a, v1, w1
    if state == SPINNING:
        return r, v, vec3(w[0], w[1], spin_decay(w[2], p.alpha_sp, tau))
    return r, v, w


@wp.func
def rest_state(w: vec3) -> int:
    if wp.abs(w[2]) > Scalar(TOL_SPIN):
        return SPINNING
    return STATIONARY


@wp.func
def end_segment(state: int, v: vec2, w: vec3, p: Params):
    """New state, velocity and spin when the ball's own segment ends. Leftovers are set to exactly zero."""
    zero = vec2(Scalar(0.0), Scalar(0.0))
    if state == SLIDING:
        if wp.length(v) > Scalar(TOL_SPEED):
            return ROLLING, v, vec3(-v[1] / p.R, v[0] / p.R, w[2])
        w0 = vec3(Scalar(0.0), Scalar(0.0), w[2])
        return rest_state(w0), zero, w0
    if state == ROLLING:
        w0 = vec3(Scalar(0.0), Scalar(0.0), w[2])
        return rest_state(w0), zero, w0
    return STATIONARY, zero, vec3(Scalar(0.0), Scalar(0.0), Scalar(0.0))
