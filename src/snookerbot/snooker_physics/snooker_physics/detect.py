"""Event-time functions: when does a moving ball next touch another ball, a cushion or a pocket?

Each function returns the time of the event within [0, T], or -1 if there is none.
Trajectories are ``r(t) = r0 + v*t + a*t^2/2`` (see motion.py) and are only valid until the
ball's own segment ends, so callers must pass T no later than that.

Contact rules (they replace the small spacer other simulators insert after each collision):
- touching or overlapping by rounding, and closing        -> event now (t = 0)
- touching with no closing speed but closing acceleration -> event now
- touching and separating                                 -> not an event

``s2`` and ``s3`` widen every contact distance by ``s(t) = s2 t^2 + s3 t^3``. For a ball whose real
path stays within s(t) of the quadratic one (a ball curving under the nap, see motion.nap_slack),
non-negative coefficients give a time no later than the real contact, and non-positive ones a time
by which the real contact has certainly happened. s(0) = 0, so the contact rules above apply to
the real distance. With s2 = s3 = 0 the functions are exact for quadratic paths.
"""

import warp as wp

from .roots import first_downward_crossing
from .types import TOL_CLOSING, TOL_CONTACT, Scalar, vec2


@wp.func
def _reach(v: vec2, a: vec2, T: Scalar) -> Scalar:
    """Upper bound on how far a point with velocity v and acceleration a can travel in time T."""
    return wp.length(v) * T + Scalar(0.5) * wp.length(a) * T * T


@wp.func
def _slack_at(s2: Scalar, s3: Scalar, t: Scalar) -> Scalar:
    return (s2 + s3 * t) * t * t


@wp.func
def circle_entry_time(dr: vec2, dv: vec2, da: vec2, radius: Scalar, s2: Scalar, s3: Scalar, T: Scalar) -> Scalar:
    """First time ``|dr + dv*t + da*t^2/2|`` drops below ``radius + s(t)``, with the contact rules above.

    Widening: (radius + s)^2 <= radius^2 + (2 radius + s(T)) s for 0 <= s <= s(T), which keeps the
    condition a quartic; narrowing: (radius - s)^2 >= radius^2 - 2 radius s.
    """
    zero = Scalar(0.0)
    dist = wp.length(dr)
    s_T = _slack_at(s2, s3, T)
    if dist - radius > _reach(dv, da, T) + wp.max(s_T, zero):
        return Scalar(-1.0)
    c0 = wp.dot(dr, dr) - radius * radius
    c2 = wp.dot(dv, dv) + wp.dot(dr, da)
    if dist - radius <= Scalar(TOL_CONTACT):
        closing = -wp.dot(dr, dv) / dist
        if closing > Scalar(TOL_CLOSING):
            return zero
        if closing > -Scalar(TOL_CLOSING) and c2 < zero:
            return zero
    kappa = Scalar(2.0) * radius
    if s_T > zero:
        kappa = kappa + s_T
    return first_downward_crossing(
        Scalar(0.25) * wp.dot(da, da), wp.dot(dv, da) - kappa * s3, c2 - kappa * s2, Scalar(2.0) * wp.dot(dr, dv), c0, T
    )


@wp.func
def ball_ball_time(
    ri: vec2, vi: vec2, ai: vec2, rj: vec2, vj: vec2, aj: vec2, R: Scalar, s2: Scalar, s3: Scalar, T: Scalar
) -> Scalar:
    """Time until balls i and j touch."""
    return circle_entry_time(rj - ri, vj - vi, aj - ai, Scalar(2.0) * R, s2, s3, T)


@wp.func
def ball_line_time(
    r: vec2, v: vec2, a: vec2, p0: vec2, p1: vec2, n: vec2, offset: Scalar, s2: Scalar, s3: Scalar, T: Scalar
) -> Scalar:
    """Time until the ball centre comes within ``offset`` of the cushion segment p0-p1.

    ``n`` is the segment's unit normal pointing from the table into the cushion.
    """
    zero = Scalar(0.0)
    margin = -wp.dot(n, r - p0) - offset  # >= 0 while the ball is clear of the cushion
    if margin > _reach(v, a, T) + wp.max(_slack_at(s2, s3, T), zero):
        return Scalar(-1.0)
    closing = wp.dot(n, v)
    closing_accel = wp.dot(n, a)
    t = Scalar(-1.0)
    # Touching or overlapping (to any depth, like the circles: a ball that starts or is pushed inside
    # the nose line must still bounce, not tunnel) and closing: a contact now.
    if margin <= Scalar(TOL_CONTACT):
        if closing > Scalar(TOL_CLOSING) or (closing > -Scalar(TOL_CLOSING) and closing_accel > zero):
            t = zero
    if t < zero:
        t = first_downward_crossing(zero, zero - s3, Scalar(-0.5) * closing_accel - s2, -closing, margin, T)
    if t < zero:
        return t
    # On a curved (nap) path this is the crossing of the widened distance, which can lie far before
    # the real contact (for a ball running almost parallel to the rail, over the pocket mouth): the
    # caller tests the extent once it has located the real contact (step._on_element).
    if s2 != zero or s3 != zero:
        return t
    # The contact must lie on the segment, not on its extension. The small overlap with the
    # neighbouring jaw arc makes sure no gap is left between the two.
    along = p1 - p0
    length = wp.length(along)
    s = wp.dot(r + v * t + Scalar(0.5) * t * t * a - p0, along) / length
    tol = Scalar(TOL_CONTACT) + _slack_at(s2, s3, t)
    if s < -tol or s > length + tol:
        return Scalar(-1.0)
    return t


@wp.func
def ball_arc_time(
    r: vec2,
    v: vec2,
    a: vec2,
    c: vec2,
    radius: Scalar,
    arc_dir: vec2,
    cos_half: Scalar,
    offset: Scalar,
    s2: Scalar,
    s3: Scalar,
    T: Scalar,
) -> Scalar:
    """Time until the ball centre comes within ``offset`` of a jaw arc (centre c, given radius)."""
    t = circle_entry_time(r - c, v, a, radius + offset, s2, s3, T)
    if t < Scalar(0.0):
        return t
    # On a curved (nap) path the extent is tested on the exact path, once the contact is located
    # (step._on_element); see ball_line_time.
    if s2 != Scalar(0.0) or s3 != Scalar(0.0):
        return t
    # The contact must lie on the arc, not on the rest of its circle.
    direction = wp.normalize(r + v * t + Scalar(0.5) * t * t * a - c)
    if wp.dot(direction, arc_dir) < cos_half - Scalar(1.0e-12):
        return Scalar(-1.0)
    return t


@wp.func
def ball_pocket_time(r: vec2, v: vec2, a: vec2, c: vec2, radius: Scalar, s2: Scalar, s3: Scalar, T: Scalar) -> Scalar:
    """Time until the ball centre enters a pocket's capture circle."""
    dr = r - c
    if wp.dot(dr, dr) <= radius * radius:
        return Scalar(0.0)
    return circle_entry_time(dr, v, a, radius, s2, s3, T)
