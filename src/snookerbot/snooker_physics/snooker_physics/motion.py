"""Closed-form motion of one ball on the cloth, per motion state.

Within a state the ball follows ``r(tau) = r0 + v0*tau + a*tau^2/2`` with a constant
acceleration ``a``, so every event time is a polynomial root (see detect.py).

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


@wp.func
def rolling_mu(v_hat: vec2, p: Params) -> Scalar:
    """Rolling resistance for heading v_hat; the nap makes it depend on direction."""
    return p.mu_r * (Scalar(1.0) - p.k_nap * wp.dot(v_hat, p.nap_dir))


@wp.func
def segment_accel(state: int, v: vec2, w: vec3, p: Params) -> vec2:
    """Constant acceleration of the ball centre for the current segment."""
    if state == SLIDING:
        return -p.mu_s * p.g * wp.normalize(slip(v, w, p.R))
    if state == ROLLING:
        v_hat = wp.normalize(v)
        return -rolling_mu(v_hat, p) * p.g * v_hat
    return vec2(Scalar(0.0), Scalar(0.0))


@wp.func
def transition_time(state: int, v: vec2, w: vec3, p: Params) -> Scalar:
    """Time until the ball's own motion state ends."""
    if state == SLIDING:
        return Scalar(2.0) * wp.length(slip(v, w, p.R)) / (Scalar(7.0) * p.mu_s * p.g)
    if state == ROLLING:
        return wp.length(v) / (rolling_mu(wp.normalize(v), p) * p.g)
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
        v_hat = wp.normalize(v)
        a = -rolling_mu(v_hat, p) * p.g * v_hat
        v1 = v + a * tau
        w1 = vec3(-v1[1] / p.R, v1[0] / p.R, spin_decay(w[2], p.alpha_sp * p.k_roll, tau))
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
