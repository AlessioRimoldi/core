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

Tip offsets (``side``, ``height`` and ``max_offset``) are offsets of the cue axis from the ball
centre, as fractions of R: what a robot commands. The tip's rounded dome (radius r_tip) touches the
ball where the line from the ball centre to the dome centre meets its surface, so the contact sits
at R / (R + r_tip) of the axis offset (Alciatore TP B-1); the coupling's tip sweep gives the same.

A miscue (tip slips: tangential impulse above mu_tip times the normal impulse, the axis offset
beyond max_offset, or the contact beyond the edge of the tip's dome) sets ST_MISCUE and leaves
the ball untouched. The dome (tip diameter d_tip) touches the ball at axis_offset * r_tip / (R + r_tip)
from the tip axis, so it reaches its edge at axis_offset = d_tip/2 * (R + r_tip) / r_tip; an edge hit
is unreliable and a miscue is likely (Alciatore, Billiards Digest June 2024).

The bed is rigid and frictionless during the strike (not modelled: the bed's friction on a ball
pressed into it by an elevated cue). If the solve would need the bed to pull the ball down, the ball
lifts instead: the strike is solved without the bed, and the vertical velocity is dropped (the
model is planar).
"""

import warp as wp

from .motion import classify
from .types import (
    CUE_BALL,
    POCKETED,
    ST_AT_REST,
    ST_DOUBLE_HIT,
    ST_MISCUE,
    ST_NO_CUE_BALL,
    Params,
    Scalar,
    load_params,
    mat33,
    vec2,
    vec3,
)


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
    offsets of the cue axis as fractions of the ball radius; the contact is where the tip's dome
    touches the ball (see the module docstring).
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
    # The dome's centre is on the cue axis, R + r_tip from the ball centre when the tip touches.
    reach = p.R + p.r_tip
    depth = wp.sqrt(wp.max(reach * reach - a * a - b * b, Scalar(0.0)))
    tip_vel[e] = speed[e] * d
    cue_axis[e] = d
    contact[e] = (a * left + b * up - depth * d) * (p.R / reach)


@wp.func
def _tip_impulse(w_ball: mat33, u0: vec3, d: vec3, closing: Scalar, p: Params) -> vec3:
    """Impulse on the ball for the ball's contact compliance ``w_ball`` (see the module docstring)."""
    one = Scalar(1.0)
    if p.m_end > Scalar(0.0):
        eye = wp.identity(n=3, dtype=Scalar)
        w_cue = wp.outer(d, d) / p.m_cue + (eye - wp.outer(d, d)) / p.m_end
        return -(wp.inverse(w_ball + w_cue) * (u0 + p.e_tip * wp.dot(u0, d) * d))
    # No lateral tip inertia: the impulse can only act along the cue axis (no squirt).
    return ((one + p.e_tip) * closing / (wp.dot(d, w_ball * d) + one / p.m_cue)) * d


@wp.kernel(enable_backward=False)
def strike(
    mask: wp.array[int],
    armed: wp.array[int],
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
    A strike with ``armed`` set starts a new shot in that environment: the shot time, event log,
    status flags and shot summary are cleared and the event cache is invalidated (also on a miscue,
    as other balls may still be moving). Without ``armed`` (a second tip contact within one shot,
    e.g. the cue's follow-through) the impulse is applied but the shot goes on: its clock, events,
    first contact and pots stay, and ST_DOUBLE_HIT is set. Either way ``shot_active`` is set, and
    ``shot_done`` is set once the balls are at rest again (also after a miscue). A potted or absent
    cue ball is not struck: only ST_NO_CUE_BALL is set.
    """
    e = wp.tid()
    zero = Scalar(0.0)
    one = Scalar(1.0)
    recoil[e] = vec3(zero, zero, zero)
    bed_impulse[e] = zero
    if mask[e] == 0:
        return
    if state[e, CUE_BALL] >= POCKETED:
        status[e] = status[e] | ST_NO_CUE_BALL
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

    if armed[e] != 0:
        time[e] = zero
        ev_count[e] = 0
        first_contact[e] = -1
        potted_mask[e] = 0
        flags = 0  # every status flag describes one shot
    else:
        flags = flags | ST_DOUBLE_HIT
    shot_active[e] = 1
    shot_done[e] = 0
    cache_valid[e] = 0  # the cue ball's path changes, and a new shot restarts the clock (also after a miscue)

    inertia = Scalar(0.4) * p.m * p.R * p.R
    eye = wp.identity(n=3, dtype=Scalar)
    z = vec3(zero, zero, one)
    w_spin = (p.R * p.R * eye - wp.outer(r, r)) / inertia
    impulse = _tip_impulse((eye - wp.outer(z, z)) / p.m + w_spin, u0, d, closing, p)
    lifts = impulse[2] > zero  # the bed would have to pull the ball down: it lifts instead
    if lifts:
        impulse = _tip_impulse(eye / p.m + w_spin, u0, d, closing, p)

    # Miscue: the tip slips if it needs more friction than it has, strikes too far off centre, or
    # meets the ball with the edge of its dome. Offsets in cue-axis terms (see the module docstring).
    n_in = -r / wp.length(r)
    p_n = wp.dot(impulse, n_in)
    p_t = wp.length(impulse - p_n * n_in)
    axis_offset = wp.length(r - wp.dot(r, d) * d) * (p.R + p.r_tip) / p.R
    limit = p.max_offset * p.R
    if p.r_tip > zero:
        limit = wp.min(limit, Scalar(0.5) * p.d_tip * (p.R + p.r_tip) / p.r_tip)
    if p_n <= zero or p_t > p.mu_tip * p_n or axis_offset > limit:
        status[e] = flags | ST_MISCUE
        return

    v_new = vec2(v_b[0] + impulse[0] / p.m, v_b[1] + impulse[1] / p.m)
    w_new = w_b + wp.cross(r, impulse) / inertia
    vel[e, CUE_BALL] = v_new
    omega[e, CUE_BALL] = w_new
    state[e, CUE_BALL] = classify(v_new, w_new, p)
    recoil[e] = -impulse
    if not lifts:
        bed_impulse[e] = -impulse[2]
    status[e] = flags
