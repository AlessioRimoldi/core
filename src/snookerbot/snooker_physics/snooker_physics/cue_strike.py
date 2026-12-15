"""Cue-tip impact on the cue ball: one rigid-body impulse solve at the contact point.

The cue is a point at the tip with inverse mass 1/m_cue along its axis d and 1/m_end across it
(the "end-mass" that causes squirt). The ball cannot move vertically (the bed blocks it).
Restitution e_tip acts along the cue axis, and the tip grips the ball sideways:

    u0 = v_ball + w_ball x r - v_tip                 relative velocity at the contact before impact
    P  = -(W_ball + W_cue)^-1 [u0 + e_tip (u0.d) d]  impulse on the ball
    W_ball = (1 - z z^T)/m + (R^2 1 - r r^T)/I,   W_cue = d d^T/m_cue + (1 - d d^T)/m_end

One solve gives the ball's velocity and 3D spin, the squirt (the velocity is not along d), the
recoil -P on the cue and the bed impulse -P_z. Limits: Alciatore TP A-30 (speed and spin with
tip restitution) for m_end -> 0, TP A-31 (squirt), and pooltool's strike for e_tip = 1.

A miscue (tip slips: tangential impulse above mu_tip times the normal impulse, the tip offset
beyond max_offset, or the contact beyond the edge of the tip's dome) sets ST_MISCUE and leaves
the ball untouched. The dome (radius r_tip, tip diameter d_tip) touches the ball at
off_centre * r_tip / R from the tip axis, so it reaches its edge at off_centre = d_tip/2 * R / r_tip;
an edge hit is unreliable and a miscue is likely (Alciatore, Billiards Digest June 2024).
"""

import warp as wp

from .motion import classify
from .types import CUE_BALL, ST_AT_REST, ST_MISCUE, Scalar, load_params, vec2, vec3


@wp.kernel(enable_backward=False)
def shot_to_cue(
    speed: wp.array[Scalar],
    azimuth: wp.array[Scalar],
    elevation: wp.array[Scalar],
    side: wp.array[Scalar],
    height: wp.array[Scalar],
    params: wp.array2d[Scalar],
    tip_vel: wp.array[vec3],
    cue_axis: wp.array[vec3],
    contact: wp.array[vec3],
):
    """Cue state at impact for a shot given as (speed, azimuth, elevation, side offset, height offset).

    Angles in radians; azimuth is measured from +x towards +y; elevation > 0 raises the butt.
    ``side`` (positive = left of the shot direction) and ``height`` (positive = above centre) are
    tip offsets as fractions of the ball radius.
    """
    e = wp.tid()
    p = load_params(params, e)
    ce = wp.cos(elevation[e])
    se = wp.sin(elevation[e])
    ca = wp.cos(azimuth[e])
    sa = wp.sin(azimuth[e])
    d = vec3(ce * ca, ce * sa, -se)
    left = vec3(-sa, ca, Scalar(0.0))
    up = wp.cross(d, left)
    a = side[e] * p.R
    b = height[e] * p.R
    depth = wp.sqrt(wp.max(p.R * p.R - a * a - b * b, Scalar(0.0)))
    tip_vel[e] = speed[e] * d
    cue_axis[e] = d
    contact[e] = a * left + b * up - depth * d


@wp.kernel(enable_backward=False)
def strike(
    mask: wp.array[int],
    tip_vel: wp.array[vec3],
    cue_axis: wp.array[vec3],
    contact: wp.array[vec3],
    params: wp.array2d[Scalar],
    vel: wp.array2d[vec2],
    omega: wp.array2d[vec3],
    state: wp.array2d[int],
    status: wp.array[int],
    recoil: wp.array[vec3],
    bed_impulse: wp.array[Scalar],
    time: wp.array[Scalar],
    ev_count: wp.array[int],
    first_contact: wp.array[int],
    potted_mask: wp.array[int],
    cache_valid: wp.array[int],
    shot_active: wp.array[int],
    shot_done: wp.array[int],
):
    """Apply the cue-tip impact to the cue ball of every environment with ``mask`` set.

    ``contact`` is the contact point relative to the ball centre (length R). ``recoil`` receives
    the impulse on the cue (-P) and ``bed_impulse`` the impulse the bed absorbed.
    A strike starts a new shot in that environment: the shot time, event log, status flags and
    shot summary are cleared and the event cache is invalidated (also on a miscue, as other balls
    may still be moving), ``shot_active`` is set, and ``shot_done`` is set once the balls are at
    rest again (also after a miscue).
    """
    e = wp.tid()
    zero = Scalar(0.0)
    one = Scalar(1.0)
    recoil[e] = vec3(zero, zero, zero)
    bed_impulse[e] = zero
    if mask[e] == 0:
        return
    p = load_params(params, e)
    flags = status[e] & ~(ST_MISCUE | ST_AT_REST)
    d = wp.normalize(cue_axis[e])
    r = contact[e]
    v_b = vel[e, CUE_BALL]
    w_b = omega[e, CUE_BALL]
    u0 = vec3(v_b[0], v_b[1], zero) + wp.cross(w_b, r) - tip_vel[e]
    closing = -wp.dot(u0, d)
    if closing <= zero:
        status[e] = flags
        return  # the tip is not moving into the ball

    time[e] = zero
    ev_count[e] = 0
    first_contact[e] = -1
    potted_mask[e] = 0
    shot_active[e] = 1
    shot_done[e] = 0
    cache_valid[e] = 0  # cached event times are on the old shot clock, also after a miscue
    flags = 0  # every status flag describes one shot

    inertia = Scalar(0.4) * p.m * p.R * p.R
    eye = wp.identity(n=3, dtype=Scalar)
    z = vec3(zero, zero, one)
    w_ball = (eye - wp.outer(z, z)) / p.m + (p.R * p.R * eye - wp.outer(r, r)) / inertia
    impulse = vec3(zero, zero, zero)
    if p.m_end > zero:
        w_cue = wp.outer(d, d) / p.m_cue + (eye - wp.outer(d, d)) / p.m_end
        impulse = -(wp.inverse(w_ball + w_cue) * (u0 + p.e_tip * wp.dot(u0, d) * d))
    else:
        # No lateral tip inertia: the impulse can only act along the cue axis (no squirt).
        impulse = ((one + p.e_tip) * closing / (wp.dot(d, w_ball * d) + one / p.m_cue)) * d

    # Miscue: the tip slips if it needs more friction than it has, strikes too far off centre, or
    # meets the ball with the edge of its dome.
    n_in = -r / wp.length(r)
    p_n = wp.dot(impulse, n_in)
    p_t = wp.length(impulse - p_n * n_in)
    off_centre = wp.length(r - wp.dot(r, d) * d)
    limit = p.max_offset * p.R
    if p.r_tip > zero:
        limit = wp.min(limit, Scalar(0.5) * p.d_tip * p.R / p.r_tip)
    if p_n <= zero or p_t > p.mu_tip * p_n or off_centre > limit:
        status[e] = flags | ST_MISCUE
        return

    v_new = vec2(v_b[0] + impulse[0] / p.m, v_b[1] + impulse[1] / p.m)
    w_new = w_b + wp.cross(r, impulse) / inertia
    vel[e, CUE_BALL] = v_new
    omega[e, CUE_BALL] = w_new
    state[e, CUE_BALL] = classify(v_new, w_new, p)
    recoil[e] = -impulse
    bed_impulse[e] = -impulse[2]
    status[e] = flags
