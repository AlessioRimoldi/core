"""The event loop: advance every environment by its time budget.

One kernel thread runs one environment. It repeats: find the earliest event among all balls,
move every ball to that time in closed form, resolve the event. A whole shot and a single
simulation step are the same loop with a different time budget.

Event cache. Every ball keeps its own earliest predicted event (``next_time``, ``next_kind``,
``next_other``), the end of its current motion segment (``seg_end``) and that segment's
acceleration (``seg_acc``). The next event of the table is the minimum over the balls. After an
event only the balls whose trajectory changed, and the balls whose cached event involved one of
them, are recomputed. This is the standard bookkeeping of event-driven simulation:

- A ball's entry is the earliest of its own segment end, its cushion, jaw and pocket contacts and
  its contacts with every other ball (for a ball at rest: with every moving ball), each searched
  only up to the ball's and the partner's segment ends, because trajectories are only valid until then.
- A changed ball recomputes every pair it is part of, so the minimum over the entries is always
  the earliest event. Entries of unchanged balls can only be too late, never too early, and any
  entry that points at a changed ball is recomputed.
- Searches are kept short, which lets the cheap distance test reject most pairs. A moving ball
  looks ahead at most ``horizon`` seconds and otherwise schedules a re-check (EV_RECHECK, not
  logged). A pair is searched only up to the partner's own next event, because the partner
  re-searches all its pairs there. Any contact that one ball's search stops short of is
  therefore covered by the other ball's search, or by a later recompute of one of them.

The cache persists between launches, so a step in which nothing happens costs 22 comparisons and
22 closed-form moves. ``cache_valid[e] = 0`` (set by reset, strike and any outside write) makes
the next launch rebuild every entry. ``cache_mode = 0`` rebuilds every entry after every event,
as a reference for tests.

Times in the cache are absolute (``time[e]`` plus the time until the event). The search order
is fixed and comparisons are strict, so results are deterministic; events at the same instant
are resolved one per iteration.
"""

import warp as wp

from .detect import ball_arc_time, ball_ball_time, ball_line_time, ball_pocket_time
from .motion import classify, end_segment, evolve, segment_accel, transition_time
from .resolve import resolve_ball_ball, resolve_cushion
from .types import (
    CUE_BALL,
    EV_BALL_BALL,
    EV_CUSHION_ARC,
    EV_CUSHION_LINE,
    EV_NONE,
    EV_POCKET,
    EV_RECHECK,
    EV_ROLL_END,
    EV_SLIDE_TO_ROLL,
    EV_SPIN_END,
    MAX_LOGGED_EVENTS,
    MAX_ZERO_TIME_EVENTS,
    NUM_BALLS,
    POCKETED,
    ROLLING,
    SLIDING,
    SPINNING,
    ST_AT_REST,
    ST_EVENT_CAP,
    ST_LOG_OVERFLOW,
    ST_ZERO_TIME_CASCADE,
    T_INF,
    Params,
    Scalar,
    load_params,
    vec2,
    vec3,
)


@wp.func
def _is_moving(s: int) -> bool:
    return s == SLIDING or s == ROLLING or s == SPINNING


@wp.func
def _refresh_segment(
    e: int,
    i: int,
    now: Scalar,
    vel: wp.array2d[vec2],
    omega: wp.array2d[vec3],
    state: wp.array2d[int],
    seg_acc: wp.array2d[vec2],
    seg_end: wp.array2d[Scalar],
    p: Params,
):
    """Acceleration and absolute end time of ball i's current motion segment."""
    s = state[e, i]
    seg_acc[e, i] = segment_accel(s, vel[e, i], omega[e, i], p)
    if _is_moving(s):
        seg_end[e, i] = now + transition_time(s, vel[e, i], omega[e, i], p)
    else:
        seg_end[e, i] = Scalar(T_INF)


@wp.func
def _ball_entry(
    e: int,
    i: int,
    now: Scalar,
    pos: wp.array2d[vec2],
    vel: wp.array2d[vec2],
    state: wp.array2d[int],
    seg_acc: wp.array2d[vec2],
    seg_end: wp.array2d[Scalar],
    next_time: wp.array2d[Scalar],
    p: Params,
    offset: Scalar,
    horizon: Scalar,
    line_p0: wp.array[vec2],
    line_p1: wp.array[vec2],
    line_n: wp.array[vec2],
    arc_c: wp.array[vec2],
    arc_r: wp.array[Scalar],
    arc_dir: wp.array[vec2],
    arc_cos_half: wp.array[Scalar],
    pocket_c: wp.array[vec2],
    pocket_r: wp.array[Scalar],
):
    """Earliest event of ball i from now on: (time until it, event type, partner index).

    Balls that are not moving still search their pairs with moving balls: when a ball stops,
    its entry is the only one that is recomputed, so it must cover the contacts it can still have.
    """
    zero = Scalar(0.0)
    s = state[e, i]
    best = Scalar(T_INF)
    kind = int(EV_NONE)
    other = int(-1)
    if s >= POCKETED:
        return best, kind, other
    translating = s == SLIDING or s == ROLLING

    # 1. The end of the ball's own segment bounds every other search.
    if _is_moving(s):
        best = wp.max(seg_end[e, i] - now, zero)
        if s == SLIDING:
            kind = EV_SLIDE_TO_ROLL
        elif s == ROLLING:
            kind = EV_ROLL_END
        else:
            kind = EV_SPIN_END

    # Look ahead at most `horizon` seconds: if nothing happens before then, the entry is a
    # re-check at the horizon. Short searches let the cheap distance test reject most pairs.
    if translating and horizon < best:
        best = horizon
        kind = EV_RECHECK

    r = pos[e, i]
    v = vel[e, i]
    a = seg_acc[e, i]

    # 2. Cushions and pockets.
    if translating:
        for k in range(line_p0.shape[0]):
            t = ball_line_time(r, v, a, line_p0[k], line_p1[k], line_n[k], offset, best)
            if t >= zero and t < best:
                best = t
                kind = EV_CUSHION_LINE
                other = k
        for k in range(arc_c.shape[0]):
            t = ball_arc_time(r, v, a, arc_c[k], arc_r[k], arc_dir[k], arc_cos_half[k], offset, best)
            if t >= zero and t < best:
                best = t
                kind = EV_CUSHION_ARC
                other = k
        for k in range(pocket_c.shape[0]):
            t = ball_pocket_time(r, v, a, pocket_c[k], pocket_r[k], best)
            if t >= zero and t < best:
                best = t
                kind = EV_POCKET
                other = k

    # 3. Every other ball in play, up to the earlier of the two segment ends. Pairs are always
    #    evaluated with the lower index first, so both balls of a pair compute the same time.
    for j in range(NUM_BALLS):
        sj = state[e, j]
        if j != i and sj < POCKETED and (translating or sj == SLIDING or sj == ROLLING):
            # Up to the partner's own next event: there the partner recomputes its pairs anyway.
            T = wp.min(best, wp.max(wp.min(seg_end[e, j], next_time[e, j]) - now, zero))
            t = Scalar(-1.0)
            if i < j:
                t = ball_ball_time(r, v, a, pos[e, j], vel[e, j], seg_acc[e, j], p.R, T)
            else:
                t = ball_ball_time(pos[e, j], vel[e, j], seg_acc[e, j], r, v, a, p.R, T)
            if t >= zero and t < best:
                best = t
                kind = EV_BALL_BALL
                other = j
    return best, kind, other


@wp.kernel(enable_backward=False)
def advance(
    pos: wp.array2d[vec2],
    vel: wp.array2d[vec2],
    omega: wp.array2d[vec3],
    state: wp.array2d[int],
    time: wp.array[Scalar],
    budget: wp.array[Scalar],
    status: wp.array[int],
    params: wp.array2d[Scalar],
    line_p0: wp.array[vec2],
    line_p1: wp.array[vec2],
    line_n: wp.array[vec2],
    arc_c: wp.array[vec2],
    arc_r: wp.array[Scalar],
    arc_dir: wp.array[vec2],
    arc_cos_half: wp.array[Scalar],
    pocket_c: wp.array[vec2],
    pocket_r: wp.array[Scalar],
    next_time: wp.array2d[Scalar],
    next_kind: wp.array2d[int],
    next_other: wp.array2d[int],
    seg_end: wp.array2d[Scalar],
    seg_acc: wp.array2d[vec2],
    cache_valid: wp.array[int],
    ev_count: wp.array[int],
    ev_type: wp.array2d[int],
    ev_a: wp.array2d[int],
    ev_b: wp.array2d[int],
    ev_time: wp.array2d[Scalar],
    ev_aux: wp.array2d[Scalar],
    first_contact: wp.array[int],
    potted_mask: wp.array[int],
    shot_active: wp.array[int],
    shot_done: wp.array[int],
    bb_model: int,
    cushion_model: int,
    bb_steps: int,
    cushion_steps: int,
    max_events: int,
    cache_mode: int,
    horizon: Scalar,
):
    e = wp.tid()
    zero = Scalar(0.0)
    t_rem = budget[e]
    if t_rem <= zero:
        return
    p = load_params(params, e)
    offset = p.R * p.cos_theta  # how close a ball centre gets to a cushion nose line
    flags = status[e] & ~(ST_AT_REST | ST_EVENT_CAP)
    now = time[e]
    n_events = int(0)
    n_zero_time = int(0)
    dirty = wp.zeros(shape=(NUM_BALLS,), dtype=int)
    todo = wp.zeros(shape=(NUM_BALLS,), dtype=int)
    rebuild = int(0)
    if cache_valid[e] == 0:
        rebuild = 1

    while t_rem > zero:
        if n_events >= max_events:
            flags = flags | ST_EVENT_CAP
            break

        if rebuild == 1:
            for i in range(NUM_BALLS):
                _refresh_segment(e, i, now, vel, omega, state, seg_acc, seg_end, p)
            for i in range(NUM_BALLS):
                dirty[i] = 1
            rebuild = 0
        # Compact the dirty balls into a list first: the threads of a GPU warp then compute their
        # entries in lockstep (k-th dirty ball of each thread) instead of one ball index at a time.
        n_dirty = int(0)
        for i in range(NUM_BALLS):
            if dirty[i] == 1:
                todo[n_dirty] = i
                n_dirty += 1
                dirty[i] = 0
        for k in range(n_dirty):
            i = todo[k]
            if True:
                t, kind, other = _ball_entry(
                    e,
                    i,
                    now,
                    pos,
                    vel,
                    state,
                    seg_acc,
                    seg_end,
                    next_time,
                    p,
                    offset,
                    horizon,
                    line_p0,
                    line_p1,
                    line_n,
                    arc_c,
                    arc_r,
                    arc_dir,
                    arc_cos_half,
                    pocket_c,
                    pocket_r,
                )
                next_time[e, i] = now + t
                next_kind[e, i] = kind
                next_other[e, i] = other

        # The next event of the table, and whether anything is still moving.
        best_i = int(-1)
        best_abs = Scalar(T_INF)
        moving = int(0)
        for i in range(NUM_BALLS):
            if _is_moving(state[e, i]):
                moving += 1
            if next_time[e, i] < best_abs:
                best_abs = next_time[e, i]
                best_i = i
        if moving == 0:
            flags = flags | ST_AT_REST
            t_rem = zero
            if shot_active[e] == 1:
                shot_active[e] = 0
                shot_done[e] = 1
            break

        dt = wp.max(best_abs - now, zero)
        has_event = int(1)
        if best_i < 0 or dt >= t_rem:
            dt = t_rem  # the budget runs out before the next event
            has_event = 0
        # Move every ball on.
        if dt > zero:
            for i in range(NUM_BALLS):
                s = state[e, i]
                if _is_moving(s):
                    r1, v1, w1 = evolve(s, pos[e, i], vel[e, i], omega[e, i], dt, p)
                    pos[e, i] = r1
                    vel[e, i] = v1
                    omega[e, i] = w1
        t_rem = t_rem - dt
        if has_event == 0:
            now = now + dt
            break
        now = wp.max(now, best_abs)  # exactly the cached event time, so later entries stay consistent

        kind = next_kind[e, best_i]
        if kind == EV_RECHECK:
            dirty[best_i] = 1
            continue

        # Resolve the event. For a pair, a is the lower ball index.
        a_id = best_i
        b_id = next_other[e, best_i]
        if kind == EV_BALL_BALL and b_id < a_id:
            a_id = b_id
            b_id = best_i
        aux = zero
        if kind == EV_BALL_BALL:
            vi, wi, vj, wj, j_n = resolve_ball_ball(
                pos[e, a_id],
                vel[e, a_id],
                omega[e, a_id],
                pos[e, b_id],
                vel[e, b_id],
                omega[e, b_id],
                bb_model,
                bb_steps,
                p,
            )
            vel[e, a_id] = vi
            omega[e, a_id] = wi
            state[e, a_id] = classify(vi, wi, p)
            vel[e, b_id] = vj
            omega[e, b_id] = wj
            state[e, b_id] = classify(vj, wj, p)
            aux = j_n
            if a_id == CUE_BALL and first_contact[e] < 0:
                first_contact[e] = b_id
        elif kind == EV_CUSHION_LINE or kind == EV_CUSHION_ARC:
            n = line_n[0]
            if kind == EV_CUSHION_LINE:
                n = line_n[b_id]
            else:
                n = wp.normalize(arc_c[b_id] - pos[e, a_id])
            vc, wc, j_c = resolve_cushion(n, vel[e, a_id], omega[e, a_id], cushion_model, cushion_steps, p)
            vel[e, a_id] = vc
            omega[e, a_id] = wc
            state[e, a_id] = classify(vc, wc, p)
            aux = j_c
        elif kind == EV_POCKET:
            pos[e, a_id] = pocket_c[b_id]
            vel[e, a_id] = vec2(zero, zero)
            omega[e, a_id] = vec3(zero, zero, zero)
            state[e, a_id] = POCKETED
            potted_mask[e] = potted_mask[e] | (1 << a_id)
        else:
            s_end, v_end, w_end = end_segment(state[e, a_id], vel[e, a_id], omega[e, a_id], p)
            state[e, a_id] = s_end
            vel[e, a_id] = v_end
            omega[e, a_id] = w_end

        # Log it.
        k = ev_count[e]
        if k < MAX_LOGGED_EVENTS:
            ev_type[e, k] = kind
            ev_a[e, k] = a_id
            ev_b[e, k] = -1
            if kind != EV_SLIDE_TO_ROLL and kind != EV_ROLL_END and kind != EV_SPIN_END:
                ev_b[e, k] = b_id
            ev_time[e, k] = now
            ev_aux[e, k] = aux
        else:
            flags = flags | ST_LOG_OVERFLOW
        ev_count[e] = k + 1
        n_events += 1

        # Mark the balls whose entries are now out of date.
        if cache_mode == 0:
            rebuild = 1
        else:
            _refresh_segment(e, a_id, now, vel, omega, state, seg_acc, seg_end, p)
            dirty[a_id] = 1
            if kind == EV_BALL_BALL:
                _refresh_segment(e, b_id, now, vel, omega, state, seg_acc, seg_end, p)
                dirty[b_id] = 1
            for i in range(NUM_BALLS):
                if next_kind[e, i] == EV_BALL_BALL:
                    o = next_other[e, i]
                    if o == a_id or (kind == EV_BALL_BALL and o == b_id):
                        dirty[i] = 1

        # Guard against events piling up without time advancing: force a microsecond of motion.
        if dt > zero:
            n_zero_time = 0
        else:
            n_zero_time += 1
            if n_zero_time > MAX_ZERO_TIME_EVENTS:
                flags = flags | ST_ZERO_TIME_CASCADE
                nudge = wp.min(Scalar(1.0e-6), t_rem)
                for i in range(NUM_BALLS):
                    s = state[e, i]
                    if _is_moving(s):
                        r1, v1, w1 = evolve(s, pos[e, i], vel[e, i], omega[e, i], nudge, p)
                        pos[e, i] = r1
                        vel[e, i] = v1
                        omega[e, i] = w1
                now = now + nudge
                t_rem = t_rem - nudge
                n_zero_time = 0
                rebuild = 1

    # Entries still marked dirty (the loop stopped right after an event) are rebuilt next launch.
    for i in range(NUM_BALLS):
        if dirty[i] == 1:
            rebuild = 1
    time[e] = now
    budget[e] = t_rem
    status[e] = flags
    cache_valid[e] = 1 - rebuild
