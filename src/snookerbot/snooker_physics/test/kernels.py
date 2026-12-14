"""Thin kernels that expose the package's Warp functions to the tests."""

import warp as wp

from snooker_physics import detect, motion, resolve, roots
from snooker_physics.types import Scalar, load_params, vec2, vec3


@wp.kernel(enable_backward=False)
def evolve_k(
    state: wp.array[int],
    r: wp.array[vec2],
    v: wp.array[vec2],
    w: wp.array[vec3],
    tau: wp.array[Scalar],
    params: wp.array2d[Scalar],
    r1: wp.array[vec2],
    v1: wp.array[vec2],
    w1: wp.array[vec3],
    t_end: wp.array[Scalar],
    accel: wp.array[vec2],
    state_class: wp.array[int],
):
    i = wp.tid()
    p = load_params(params, i)
    a, b, c = motion.evolve(state[i], r[i], v[i], w[i], tau[i], p)
    r1[i] = a
    v1[i] = b
    w1[i] = c
    t_end[i] = motion.transition_time(state[i], v[i], w[i], p)
    accel[i] = motion.segment_accel(state[i], v[i], w[i], p)
    state_class[i] = motion.classify(v[i], w[i], p)


@wp.kernel(enable_backward=False)
def end_segment_k(
    state: wp.array[int],
    v: wp.array[vec2],
    w: wp.array[vec3],
    params: wp.array2d[Scalar],
    state1: wp.array[int],
    v1: wp.array[vec2],
    w1: wp.array[vec3],
):
    i = wp.tid()
    p = load_params(params, i)
    s, a, b = motion.end_segment(state[i], v[i], w[i], p)
    state1[i] = s
    v1[i] = a
    w1[i] = b


@wp.kernel(enable_backward=False)
def crossing_k(coeffs: wp.array2d[Scalar], T: wp.array[Scalar], out: wp.array[Scalar]):
    i = wp.tid()
    out[i] = roots.first_downward_crossing(coeffs[i, 4], coeffs[i, 3], coeffs[i, 2], coeffs[i, 1], coeffs[i, 0], T[i])


@wp.kernel(enable_backward=False)
def ball_ball_k(
    ri: wp.array[vec2],
    vi: wp.array[vec2],
    ai: wp.array[vec2],
    rj: wp.array[vec2],
    vj: wp.array[vec2],
    aj: wp.array[vec2],
    R: Scalar,
    T: Scalar,
    out: wp.array[Scalar],
):
    i = wp.tid()
    out[i] = detect.ball_ball_time(ri[i], vi[i], ai[i], rj[i], vj[i], aj[i], R, Scalar(0.0), Scalar(0.0), T)


@wp.kernel(enable_backward=False)
def ball_line_k(
    r: wp.array[vec2],
    v: wp.array[vec2],
    a: wp.array[vec2],
    p0: vec2,
    p1: vec2,
    n: vec2,
    offset: Scalar,
    T: Scalar,
    out: wp.array[Scalar],
):
    i = wp.tid()
    out[i] = detect.ball_line_time(r[i], v[i], a[i], p0, p1, n, offset, Scalar(0.0), Scalar(0.0), T)


@wp.kernel(enable_backward=False)
def ball_arc_k(
    r: wp.array[vec2],
    v: wp.array[vec2],
    a: wp.array[vec2],
    c: vec2,
    radius: Scalar,
    arc_dir: vec2,
    cos_half: Scalar,
    offset: Scalar,
    T: Scalar,
    out: wp.array[Scalar],
):
    i = wp.tid()
    out[i] = detect.ball_arc_time(r[i], v[i], a[i], c, radius, arc_dir, cos_half, offset, Scalar(0.0), Scalar(0.0), T)


@wp.kernel(enable_backward=False)
def ball_pocket_k(
    r: wp.array[vec2], v: wp.array[vec2], a: wp.array[vec2], c: vec2, radius: Scalar, T: Scalar, out: wp.array[Scalar]
):
    i = wp.tid()
    out[i] = detect.ball_pocket_time(r[i], v[i], a[i], c, radius, Scalar(0.0), Scalar(0.0), T)


@wp.kernel(enable_backward=False)
def resolve_ball_ball_k(
    ri: wp.array[vec2],
    vi: wp.array[vec2],
    wi: wp.array[vec3],
    rj: wp.array[vec2],
    vj: wp.array[vec2],
    wj: wp.array[vec3],
    params: wp.array2d[Scalar],
    model: int,
    steps: int,
    vi1: wp.array[vec2],
    wi1: wp.array[vec3],
    vj1: wp.array[vec2],
    wj1: wp.array[vec3],
    impulse: wp.array[Scalar],
):
    i = wp.tid()
    p = load_params(params, i)
    a, b, c, d, j = resolve.resolve_ball_ball(ri[i], vi[i], wi[i], rj[i], vj[i], wj[i], model, steps, p)
    vi1[i] = a
    wi1[i] = b
    vj1[i] = c
    wj1[i] = d
    impulse[i] = j


@wp.kernel(enable_backward=False)
def resolve_cushion_k(
    n: wp.array[vec2],
    v: wp.array[vec2],
    w: wp.array[vec3],
    params: wp.array2d[Scalar],
    model: int,
    steps: int,
    v1: wp.array[vec2],
    w1: wp.array[vec3],
    impulse: wp.array[Scalar],
):
    i = wp.tid()
    p = load_params(params, i)
    a, b, j = resolve.resolve_cushion(n[i], v[i], w[i], model, steps, p)
    v1[i] = a
    w1[i] = b
    impulse[i] = j
