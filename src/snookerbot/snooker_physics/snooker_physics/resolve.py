"""Impulse resolution of contacts: ball-ball (three models) and ball-cushion (Mathavan 2010, mirror).

All resolvers are pure functions of the pre-impact velocities and spins. Vertical impulses are
absorbed by the bed (planar model): they change spin but not the ball's height.

Every contact leaves at least ``V_SEP_MIN`` of separation speed; see types.py for why.
"""

import warp as wp

from .motion import slip
from .types import (
    BB_CLOTH_TERM,
    BB_MATHAVAN,
    CUSHION_MIRROR,
    TOL_CLOSING,
    V_SEP_MIN,
    Params,
    Scalar,
    vec2,
    vec3,
)

vec5 = wp.types.vector(length=5, dtype=Scalar)


@wp.func
def ball_ball_friction(s: Scalar, p: Params) -> Scalar:
    """Ball-ball friction coefficient at relative surface speed s (Alciatore TP A-14 fit)."""
    return p.mu_bb_a + p.mu_bb_b * wp.exp(-p.mu_bb_c * s)


@wp.func
def ball_ball_restitution(v_n: Scalar, p: Params) -> Scalar:
    return wp.clamp(p.e_bb - p.ke_bb * v_n, Scalar(0.0), Scalar(1.0))


@wp.func
def _cloth_impulse(v: vec2, w: vec3, press: Scalar, p: Params):
    """Cloth friction impulse on a ball pressed into the bed by a normal impulse ``press``."""
    u = slip(v, w, p.R)
    s = wp.length(u)
    if s < Scalar(1.0e-12):
        return v, w
    # An impulse P at the bed contact changes the slip by 7 P / (2 m).
    mag = wp.min(p.mu_s * press, Scalar(2.0) / Scalar(7.0) * p.m * s)
    px = -mag * u[0] / s
    py = -mag * u[1] / s
    k = Scalar(2.5) / (p.m * p.R)
    return vec2(v[0] + px / p.m, v[1] + py / p.m), vec3(w[0] + k * py, w[1] - k * px, w[2])


@wp.func
def _ball_ball_closed_form(n2: vec2, vi: vec2, wi: vec3, vj: vec2, wj: vec3, cloth_term: int, p: Params):
    """Restitution along the line of centres plus Coulomb friction capped at stick.

    With ``cloth_term`` the ball that the friction impulse presses into the bed also receives
    a cloth friction impulse (an approximation of the coupling Mathavan 2014 integrates).
    Returns (vi, wi, vj, wj, normal impulse).
    """
    zero = Scalar(0.0)
    n = vec3(n2[0], n2[1], zero)
    v1 = vec3(vi[0], vi[1], zero)
    v2 = vec3(vj[0], vj[1], zero)
    v_n = wp.max(wp.dot(v1 - v2, n), zero)
    j_n = p.m * (Scalar(1.0) + ball_ball_restitution(v_n, p)) * Scalar(0.5) * v_n

    # Relative velocity of the two surfaces at the contact point, tangential part.
    c = v1 - v2 + p.R * wp.cross(wi + wj, n)
    u_t = c - wp.dot(c, n) * n
    s = wp.length(u_t)
    j_t = vec3(zero, zero, zero)
    if s > Scalar(1.0e-12):
        # A tangential impulse J changes the slip by 7 J / m, so m s / 7 brings it to rest.
        j_t = -wp.min(ball_ball_friction(s, p) * j_n, p.m * s / Scalar(7.0)) * u_t / s

    spin_gain = Scalar(2.5) / (p.m * p.R)
    dw = spin_gain * wp.cross(n, j_t)
    vi1 = vec2(vi[0] + (-j_n * n[0] + j_t[0]) / p.m, vi[1] + (-j_n * n[1] + j_t[1]) / p.m)
    vj1 = vec2(vj[0] + (j_n * n[0] - j_t[0]) / p.m, vj[1] + (j_n * n[1] - j_t[1]) / p.m)
    wi1 = wi + dw
    wj1 = wj + dw

    if cloth_term == 1 and j_t[2] != zero:
        # Ball i receives +j_t and ball j receives -j_t; the one pushed downwards is pressed into the bed.
        press = wp.abs(j_t[2])
        if j_t[2] < zero:
            vi1, wi1 = _cloth_impulse(vi1, wi1, press, p)
        else:
            vj1, wj1 = _cloth_impulse(vj1, wj1, press, p)
    return vi1, wi1, vj1, wj1, j_n


@wp.func
def _ball_ball_mathavan(n2: vec2, vi: vec2, wi: vec3, vj: vec2, wj: vec3, steps: int, p: Params):
    """Mathavan, Jackson and Parkin (2014): the impact integrated over the normal impulse.

    Ball-ball friction follows the instantaneous slip, the ball pressed into the bed feels cloth
    friction, and restitution is energetic (the impact ends when the restitution work equals
    e^2 times the compression work). Explicit Euler with ``steps`` steps over the nominal impulse,
    as published and as in pooltool's ``frictional_mathavan``.

    Local frame: y along the line of centres (i to j), x = y cross z, z up. The cloth slip is
    u = v + R (z cross w), i.e. (v_x - R w_y, v_y + R w_x); pooltool's code has the opposite
    signs on the spin terms.
    Returns (vi, wi, vj, wj, normal impulse).
    """
    zero = Scalar(0.0)
    tiny = Scalar(1.0e-14)
    xh = vec2(n2[1], -n2[0])
    m = p.m
    R = p.R
    k = Scalar(2.5) / (m * R)

    vix = wp.dot(vi, xh)
    viy = wp.dot(vi, n2)
    vjx = wp.dot(vj, xh)
    vjy = wp.dot(vj, n2)
    wix = wi[0] * xh[0] + wi[1] * xh[1]
    wiy = wi[0] * n2[0] + wi[1] * n2[1]
    wiz = wi[2]
    wjx = wj[0] * xh[0] + wj[1] * xh[1]
    wjy = wj[0] * n2[0] + wj[1] * n2[1]
    wjz = wj[2]

    v_n0 = viy - vjy
    p_total = zero
    if v_n0 > Scalar(TOL_CLOSING):
        e = ball_ball_restitution(v_n0, p)
        dp = (Scalar(1.0) + e) * m * v_n0 / (Scalar(2.0) * Scalar(steps))
        ux = vix - vjx - R * (wiz + wjz)
        uz = R * (wix + wjx)
        mu_b = ball_ball_friction(wp.sqrt(ux * ux + uz * uz), p)
        work = zero
        work_end = Scalar(1.0e300)
        compressing = int(1)
        for _it in range(3 * steps):
            ux = vix - vjx - R * (wiz + wjz)
            uz = R * (wix + wjx)
            un = wp.sqrt(ux * ux + uz * uz)
            dp1 = zero  # friction impulse on ball i along x
            dp2 = zero  # ... and along z
            if un > tiny:
                dp1 = -mu_b * dp * ux / un
                dp2 = -mu_b * dp * uz / un
            # Cloth friction on whichever ball the vertical friction presses into the bed.
            dpix = zero
            dpiy = zero
            dpjx = zero
            dpjy = zero
            if dp2 > zero:  # ball j is pushed down
                sx = vjx - R * wjy
                sy = vjy + R * wjx
                sn = wp.sqrt(sx * sx + sy * sy)
                if sn > tiny:
                    dpjx = -p.mu_s * dp2 * sx / sn
                    dpjy = -p.mu_s * dp2 * sy / sn
            elif dp2 < zero:  # ball i is pushed down
                sx = vix - R * wiy
                sy = viy + R * wix
                sn = wp.sqrt(sx * sx + sy * sy)
                if sn > tiny:
                    dpix = p.mu_s * dp2 * sx / sn
                    dpiy = p.mu_s * dp2 * sy / sn

            v_n_old = viy - vjy
            vix += (dp1 + dpix) / m
            viy += (-dp + dpiy) / m
            vjx += (-dp1 + dpjx) / m
            vjy += (dp + dpjy) / m
            wix += k * (dp2 + dpiy)
            wiy += -k * dpix
            wiz += -k * dp1
            wjx += k * (dp2 + dpjy)
            wjy += -k * dpjx
            wjz += -k * dp1
            v_n_new = viy - vjy
            p_total += dp

            work += Scalar(0.5) * dp * wp.abs(v_n_old + v_n_new)
            if compressing == 1 and v_n_new <= zero:
                compressing = int(0)
                work_end = (Scalar(1.0) + e * e) * work
            if compressing == 0 and work >= work_end:
                break

    vi1 = vix * xh + viy * n2
    vj1 = vjx * xh + vjy * n2
    wi1 = vec3(wix * xh[0] + wiy * n2[0], wix * xh[1] + wiy * n2[1], wiz)
    wj1 = vec3(wjx * xh[0] + wjy * n2[0], wjx * xh[1] + wjy * n2[1], wjz)
    return vi1, wi1, vj1, wj1, p_total


@wp.func
def resolve_ball_ball(ri: vec2, vi: vec2, wi: vec3, rj: vec2, vj: vec2, wj: vec3, model: int, steps: int, p: Params):
    """Velocities and spins of balls i and j after they collide. Returns (vi, wi, vj, wj, normal impulse)."""
    n = wp.normalize(rj - ri)
    vi1 = vi
    wi1 = wi
    vj1 = vj
    wj1 = wj
    j_n = Scalar(0.0)
    if model == BB_MATHAVAN:
        vi1, wi1, vj1, wj1, j_n = _ball_ball_mathavan(n, vi, wi, vj, wj, steps, p)
    elif model == BB_CLOTH_TERM:
        vi1, wi1, vj1, wj1, j_n = _ball_ball_closed_form(n, vi, wi, vj, wj, 1, p)
    else:
        vi1, wi1, vj1, wj1, j_n = _ball_ball_closed_form(n, vi, wi, vj, wj, 0, p)
    # Minimum separation speed, shared equally so momentum is conserved.
    sep = wp.dot(vj1 - vi1, n)
    if sep < Scalar(V_SEP_MIN):
        d = Scalar(0.5) * (Scalar(V_SEP_MIN) - sep)
        vi1 = vi1 - d * n
        vj1 = vj1 + d * n
    return vi1, wi1, vj1, wj1, j_n


@wp.func
def _cushion_rates(y: vec5, eps: Scalar, p: Params) -> vec5:
    """d(vX, vY, wX, wY, wZ)/dP for the Mathavan 2010 cushion impact.

    X is along the cushion, Y into it, Z up; P is the accumulated normal impulse at the cushion.
    The cushion touches the ball at height R sin(theta) above its centre; the bed supplies the
    vertical reaction, and both contacts have sliding friction that follows the current slip.
    """
    st = p.sin_theta
    ct = p.cos_theta
    R = p.R
    # Slip at the cushion contact, in the tangent plane of the contact.
    sx = y[0] + y[3] * R * st - y[4] * R * ct
    sy = -y[1] * st + y[2] * R
    sn = wp.sqrt(sx * sx + sy * sy + eps * eps)
    cos_phi = sx / sn
    sin_phi = sy / sn
    # Slip at the bed contact.
    bx = y[0] - y[3] * R
    by = y[1] + y[2] * R
    bn = wp.sqrt(bx * bx + by * by + eps * eps)
    cos_psi = bx / bn
    sin_psi = by / bn
    # Bed normal impulse per unit cushion impulse; the bed can push but not pull.
    kappa = wp.max(st + p.mu_w * sin_phi * ct, Scalar(0.0))
    inv_m = Scalar(1.0) / p.m
    a = Scalar(2.5) / (p.m * R)
    return vec5(
        -inv_m * (p.mu_w * cos_phi + p.mu_s * cos_psi * kappa),
        -inv_m * (ct - p.mu_w * st * sin_phi + p.mu_s * sin_psi * kappa),
        -a * (p.mu_w * sin_phi + p.mu_s * sin_psi * kappa),
        -a * (p.mu_w * cos_phi * st - p.mu_s * cos_psi * kappa),
        a * p.mu_w * cos_phi * ct,
    )


@wp.func
def _cushion_mathavan(y0: vec5, steps: int, p: Params):
    """Integrate the cushion impact with midpoint (RK2) steps. Returns (state after impact, cushion impulse)."""
    zero = Scalar(0.0)
    one = Scalar(1.0)
    half = Scalar(0.5)
    ct = p.cos_theta
    v_in = y0[1]
    e = wp.clamp(p.e_cushion - p.ke_cushion * v_in, zero, one)
    dp = (one + e) * p.m * v_in / (ct * Scalar(steps))
    # Friction is regularised below this slip speed, so a slip that comes to rest does not chatter.
    eps = Scalar(1.0e-4) * wp.sqrt(y0[0] * y0[0] + v_in * v_in)
    y = y0
    work = zero
    work_target = zero
    compressing = int(1)
    p_total = zero
    for _it in range(4 * steps):
        k1 = _cushion_rates(y, eps, p)
        k2 = _cushion_rates(y + half * dp * k1, eps, p)
        y_new = y + dp * k2
        if compressing == 1:
            if y_new[1] <= zero:
                # Compression ends inside this step: stop where the normal velocity reaches zero.
                frac = y[1] / (y[1] - y_new[1])
                work += ct * dp * frac * half * y[1]
                p_total += dp * frac
                y = y + frac * (y_new - y)
                work_target = work * (one - e * e)
                compressing = int(0)
            else:
                work += ct * dp * half * (y[1] + y_new[1])
                p_total += dp
                y = y_new
        else:
            work_new = work + ct * dp * half * (y[1] + y_new[1])
            if work_new <= work_target:
                # Restitution ends inside this step. With the normal velocity linear in P over the
                # step, the work is quadratic in the step fraction b: qa b^2 + qb b + qc = 0.
                qa = half * (y_new[1] - y[1]) * ct * dp
                qb = y[1] * ct * dp
                qc = work - work_target
                b = one
                if wp.abs(qa) > Scalar(1.0e-300):
                    disc = wp.max(qb * qb - Scalar(4.0) * qa * qc, zero)
                    b = (-qb - wp.sqrt(disc)) / (Scalar(2.0) * qa)
                elif wp.abs(qb) > Scalar(1.0e-300):
                    b = -qc / qb
                b = wp.clamp(b, zero, one)
                p_total += dp * b
                y = y + b * (y_new - y)
                break
            work = work_new
            p_total += dp
            y = y_new
    return y, p_total


@wp.func
def resolve_cushion(n: vec2, v: vec2, w: vec3, model: int, steps: int, p: Params):
    """Velocity and spin after hitting a cushion whose unit normal ``n`` points into the cushion.

    Returns (v, w, normal impulse at the cushion).
    """
    xh = vec2(n[1], -n[0])  # along the cushion: x = y cross z
    y = vec5(wp.dot(v, xh), wp.dot(v, n), w[0] * xh[0] + w[1] * xh[1], w[0] * n[0] + w[1] * n[1], w[2])
    impulse = Scalar(0.0)
    if y[1] > Scalar(TOL_CLOSING):
        if model == CUSHION_MIRROR:
            impulse = p.m * (Scalar(1.0) + p.e_mirror) * y[1]
            y = vec5(y[0], -p.e_mirror * y[1], y[2], y[3], y[4])
        else:
            y, impulse = _cushion_mathavan(y, steps, p)
    v_out = wp.min(y[1], -Scalar(V_SEP_MIN))  # leave the cushion at no less than the minimum speed
    v1 = y[0] * xh + v_out * n
    w1 = vec3(y[2] * xh[0] + y[3] * n[0], y[2] * xh[1] + y[3] * n[1], y[4])
    return v1, w1, impulse
