"""Shots with balls curving under the nap: the event loop against ODE integration with event location.

The reference integrates the equations of motion (rolling resistance plus the nap push) with SciPy
and locates every contact (balls, cushion lines, jaw arcs, pocket capture circles) as a zero of
its distance function, independently of the closed form and of the detection code.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from snooker_physics import BallParams, TableSpec, build_geometry
from snooker_physics import types as T
from snooker_physics.sim import BallSim

K_NAP = 0.3  # strong, so paths curve a lot within the short distances of a test
P = BallParams(k_nap=K_NAP)
GEO = build_geometry(TableSpec())
OFFSET = P.R * np.sqrt(1 - P.sin_theta**2)
B, C = P.mu_r * P.g, K_NAP * P.mu_r * P.g
NAP = np.array([P.nap_x, P.nap_y]) / np.hypot(P.nap_x, P.nap_y)
MOVING = (0, 2)  # rolling balls in every scenario; ball 1 rests


def place_rolling(sim, pos, vel, on_table):
    """Balls at pos; those with a velocity are rolling (no side spin)."""
    sim.reset(pos, on_table)
    sim.vel.assign(vel)
    omega = np.zeros((sim.num_envs, T.NUM_BALLS, 3))
    omega[..., 0], omega[..., 1] = -vel[..., 1] / P.R, vel[..., 0] / P.R
    sim.omega.assign(omega)
    moving = np.linalg.norm(vel, axis=-1) > 0
    sim.state.assign(np.where(moving & on_table, T.ROLLING, np.where(on_table, T.STATIONARY, T.ABSENT)).astype(np.int32))
    sim.invalidate_cache()


def reference_first_event(pos, vel, on_table, gap_at=None):
    """(type, ball a, ball b or feature, time) of the first event, from ODE integration.

    With ``gap_at = (label, t)`` also returns that event function's value at time t (the gap of
    that contact, from the dense ODE solution).
    """
    moving = [i for i in MOVING if on_table[i] and np.linalg.norm(vel[i]) > 0]

    def rhs(_t, y):
        out = np.zeros_like(y)
        for k, _i in enumerate(moving):
            v = y[4 * k + 2 : 4 * k + 4]
            out[4 * k : 4 * k + 2] = v
            out[4 * k + 2 : 4 * k + 4] = -B * v / np.linalg.norm(v) + C * NAP
        return out

    def r_of(y, i):
        return y[4 * moving.index(i) : 4 * moving.index(i) + 2] if i in moving else pos[i]

    events, labels = [], []

    def add(fn, label, terminal=False, direction=-1.0):
        fn.terminal, fn.direction = terminal, direction
        events.append(fn)
        labels.append(label)

    for k, i in enumerate(moving):
        add(lambda _t, y, k=k: np.linalg.norm(y[4 * k + 2 : 4 * k + 4]) - 1e-10, ("rest", i, -1), terminal=True)
        for q in range(len(GEO.line_p0)):
            p0, n = GEO.line_p0[q], GEO.line_n[q]
            add(lambda _t, y, i=i, p0=p0, n=n: -np.dot(n, r_of(y, i) - p0) - OFFSET, ("cushion", i, q))
        for q in range(len(GEO.arc_c)):
            add(lambda _t, y, i=i, q=q: np.linalg.norm(r_of(y, i) - GEO.arc_c[q]) - GEO.arc_r[q] - OFFSET, ("jaw", i, q))
        for q in range(len(GEO.pocket_c)):
            add(lambda _t, y, i=i, q=q: np.linalg.norm(r_of(y, i) - GEO.pocket_c[q]) - GEO.pocket_r[q], ("pocket", i, q))
        for j in range(T.NUM_BALLS):
            if on_table[j] and j != i and not (j in moving and j < i):
                add(lambda _t, y, i=i, j=j: np.linalg.norm(r_of(y, i) - r_of(y, j)) - 2 * P.R, ("ball-ball", min(i, j), max(i, j)))

    y0 = np.concatenate([np.concatenate([pos[i], vel[i]]) for i in moving])
    # Short steps: a contact that begins and ends within one step (a graze) would go unseen.
    sol = solve_ivp(
        rhs, (0.0, 60.0), y0, events=events, method="DOP853", rtol=1e-13, atol=1e-15, max_step=2e-3, dense_output=True
    )
    best = (None, None, None, np.inf)
    for label, times, states in zip(labels, sol.t_events, sol.y_events, strict=True):
        for t, y in zip(times, states, strict=True):
            kind, a, b = label
            r = r_of(y, a)
            if kind == "cushion":  # on the segment, not its extension
                p0, p1 = GEO.line_p0[b], GEO.line_p1[b]
                s = np.dot(r - p0, p1 - p0) / np.linalg.norm(p1 - p0)
                if s < 0 or s > np.linalg.norm(p1 - p0):
                    continue
            if kind == "jaw" and np.dot((r - GEO.arc_c[b]) / np.linalg.norm(r - GEO.arc_c[b]), GEO.arc_dir[b]) < GEO.arc_cos_half[b]:
                continue
            if t < best[3]:
                best = (kind, a, b, t)
            break  # later zeros of the same function cannot be first
    if gap_at is None:
        return best
    label, t = gap_at
    gap = None
    if label in labels and t <= sol.t[-1]:
        gap = events[labels.index(label)](t, sol.sol(t))
    return best, gap


def path_point(p0, v0, t):
    """Point of a curving ball's path after t (ODE), to place obstacles on it."""
    rhs = lambda _t, y: np.concatenate([y[2:], -B * y[2:] / np.linalg.norm(y[2:]) + C * NAP])  # noqa: E731
    return solve_ivp(rhs, (0.0, t), [*p0, *v0], method="DOP853", rtol=1e-12, atol=1e-14).y[:2, -1]


def random_scenarios(n, seed):
    """A curving ball 0, a ball 1 resting near its path (hits, grazes and misses), sometimes a second
    curving ball 2; slow enough that the paths bend visibly and often end near cushions or pockets."""
    rng = np.random.default_rng(seed)
    half = np.array([GEO.line_p0[:, 0].max(), GEO.line_p0[:, 1].max()]) - 2 * P.R
    # Every ball must start clear of the cushions (a ball centre comes within R cos(theta) of a nose).
    clear = np.array([TableSpec().width, TableSpec().length]) / 2 - P.R * np.sqrt(1 - P.sin_theta**2) - 1e-3
    out = []
    while len(out) < n:
        pos = np.zeros((T.NUM_BALLS, 2))
        vel = np.zeros((T.NUM_BALLS, 2))
        on = np.zeros(T.NUM_BALLS, dtype=bool)
        pos[0] = rng.uniform(-half, half)
        heading = rng.uniform(0, 2 * np.pi)
        vel[0] = rng.uniform(0.15, 1.0) * np.array([np.cos(heading), np.sin(heading)])
        t_stop = 0.8 * np.linalg.norm(vel[0]) / (B + C)
        on[[0, 1]] = True
        pos[1] = path_point(pos[0], vel[0], rng.uniform(0.2, 1.0) * t_stop)
        pos[1] += rng.uniform(-2.2, 2.2) * P.R * np.array([-vel[0][1], vel[0][0]]) / np.linalg.norm(vel[0])
        if rng.random() < 0.5:
            on[2] = True
            pos[2] = rng.uniform(-half, half)
            heading = rng.uniform(0, 2 * np.pi)
            vel[2] = rng.uniform(0.15, 1.0) * np.array([np.cos(heading), np.sin(heading)])
        d = np.linalg.norm(pos[on][:, None] - pos[on][None], axis=-1) + 9 * np.eye(on.sum())
        if d.min() < 2 * P.R + 1e-3 or np.any(np.abs(pos[on]) > np.minimum(half + P.R, clear)):
            continue
        out.append((pos, vel, on))
    return out


def check_against_reference(got, scenario):
    """Whether a simulated first event agrees with the ODE reference. Returns (reference, ok).

    Same event, and: a stop within the ODE's own resolution (it stops at 1e-10 m/s); a contact no
    later than the reference, at a time where the reference gap of that contact is between 0 and
    TOL_CONTACT. (Like every contact in the simulator, one on a curving path is declared once the
    gap is within TOL_CONTACT and closing.)
    """
    kind, a, b, t = got
    label = (kind, a, -1 if kind == "rest" else b)
    ref, gap = reference_first_event(*scenario, gap_at=(label, t))
    if (kind, a) != ref[:2] or (kind != "rest" and b != ref[2]):
        return ref, False
    if kind == "rest":
        return ref, abs(t - ref[3]) <= 2e-10 / (B - C) + 1e-10
    return ref, t <= ref[3] + 1e-10 and gap is not None and -1e-12 <= gap <= T.TOL_CONTACT + 1e-12


def first_logged_events(scenarios, device):
    n = len(scenarios)
    sim = BallSim(n, params=P, device=device)
    pos, vel, on = (np.stack(x) for x in zip(*scenarios, strict=True))
    place_rolling(sim, pos, vel, on)
    sim.max_events_per_launch = 1  # stop after the first event
    sim.advance(60.0)
    status = sim.status.numpy()
    assert not np.any(status & T.ST_REFINE_CAP)
    first = []
    for e in range(n):
        ev = sim.events(e)[0]
        kind = {"roll end": "rest"}.get(ev["type"], ev["type"])
        first.append((kind, ev["a"], ev["b"], ev["time"]))
    return first


def test_first_events_match_ode(device):
    scenarios = random_scenarios(80, seed=1)
    got = first_logged_events(scenarios, device)
    refs = [check_against_reference(g, s) for g, s in zip(got, scenarios, strict=True)]
    mismatches = [(k, got[k], r) for k, (r, ok) in enumerate(refs) if not ok]
    assert not mismatches, mismatches
    assert {"ball-ball", "cushion"} <= {r[0][0] for r in refs}  # the scenarios exercise contacts, not only stops


def test_curving_ball_into_a_pocket_and_a_jaw(device):
    """A slow ball aimed past a corner pocket curves into it; another curves into the jaw."""
    pocket = GEO.pocket_c[3]  # top right corner
    scenarios = []
    for aim_offset in (0.0, 0.06, 0.1):
        pos = np.zeros((T.NUM_BALLS, 2))
        vel = np.zeros((T.NUM_BALLS, 2))
        on = np.zeros(T.NUM_BALLS, dtype=bool)
        on[[0, 1]] = True
        pos[0] = pocket - np.array([0.6, 0.6])
        pos[1] = [-0.5, -1.0]  # out of the way
        direction = (pocket + np.array([aim_offset, -aim_offset]) - pos[0]) / np.linalg.norm(pocket - pos[0])
        vel[0] = 0.9 * direction / np.linalg.norm(direction)
        scenarios.append((pos, vel, on))
    got = first_logged_events(scenarios, device)
    for g, s in zip(got, scenarios, strict=True):
        ref, ok = check_against_reference(g, s)
        assert ok, (g, ref)


@pytest.mark.parametrize("cache_mode", [0, 1])
def test_shots_with_nap_end_in_a_valid_rest_state(device, cache_mode):
    """Full shots from the D with the nap on: same invariants as without it."""
    from test_sim import assert_valid_rest_state, kinetic_energy, random_shots

    n = 24
    sim = BallSim(n, params=P, device=device)
    sim.cache_mode = cache_mode
    sim.strike(**random_shots(n, seed=5))
    energy = [kinetic_energy(sim)]
    for _ in range(400):
        sim.advance(0.05)
        energy.append(kinetic_energy(sim))
        if np.all(sim.status.numpy() & T.ST_AT_REST):
            break
    result = sim.result()
    assert_valid_rest_state(sim, result)
    assert not np.any(result.status & T.ST_REFINE_CAP)
    assert np.all(np.diff(np.array(energy), axis=0) <= 1e-12)


def test_event_cache_and_stepping_agree_with_nap(device):
    """cache_mode 0 vs 1, and many small steps vs one rollout, with the nap on."""
    from test_sim import random_shots

    n = 24
    shots = random_shots(n, seed=6)
    out = []
    for mode, step in ((0, None), (1, None), (1, 1 / 60)):
        sim = BallSim(n, params=P, device=device)
        sim.cache_mode = mode
        sim.strike(**shots)
        if step is None:
            sim.rollout()
        else:
            for _ in range(60 * 60):
                sim.advance(step)
                if np.all(sim.status.numpy() & T.ST_AT_REST):
                    break
        out.append((sim.result(), sim.ev_count.numpy().copy(), sim.ev_type.numpy().copy()))
    ref, ref_count, ref_types = out[0]
    for got, count, types in out[1:]:
        # Splitting the work differently changes the closed form's rounding (about 1e-14 m), and
        # with the nap the slow, curving balls make many glancing contacts that amplify it: a
        # 1e-15 change of the shot speeds alone moves the results by about 4e-11 m (median, up to
        # 2e-9). So: median difference below 1e-8 m, shots with the same events within 1e-6 m.
        same = np.array([ref_count[k] == count[k] and np.array_equal(ref_types[k], types[k]) for k in range(n)])
        diff = np.abs(got.pos - ref.pos).max(axis=(1, 2))
        assert same.mean() > 0.7, same
        assert np.median(diff) < 1e-8, diff
        np.testing.assert_allclose(got.pos[same], ref.pos[same], atol=1e-6)
        np.testing.assert_array_equal(got.first_contact, ref.first_contact)


def test_nap_results_are_deterministic(device):
    from test_sim import random_shots

    shots = random_shots(16, seed=7)
    runs = []
    for _ in range(2):
        sim = BallSim(16, params=P, device=device)
        sim.strike(**shots)
        runs.append(sim.rollout())
    np.testing.assert_array_equal(runs[0].pos, runs[1].pos)
    np.testing.assert_array_equal(runs[0].time, runs[1].time)


def test_k_nap_must_stay_below_one():
    with pytest.raises(ValueError, match="k_nap"):
        BallSim(1, params=BallParams(k_nap=1.0))


def test_balls_rolling_along_a_side_cushion_past_a_middle_pocket_stay_on_the_table(device):
    """Nearly parallel to the rail (0-0.5 degrees), from beside the middle pocket onto the next
    section: the widened nap search must not drop the contact (0.7 % went through the cushion)."""
    n = 1000
    rng = np.random.default_rng(9)
    side, sign = rng.choice([-1.0, 1.0], n), rng.choice([-1.0, 1.0], n)
    offset = P.R * np.sqrt(1 - P.sin_theta**2)
    alpha = np.radians(rng.uniform(0.0, 0.5, n))
    speed = rng.uniform(0.2, 2.0, n)
    pos = np.zeros((n, T.NUM_BALLS, 2))
    pos[:, 0, 0] = side * (TableSpec().width / 2 - offset - rng.uniform(0.0, 3e-3, n))
    pos[:, 0, 1] = -sign * rng.uniform(0.15, 0.6, n)
    on = np.eye(1, T.NUM_BALLS, dtype=bool)[0]
    sim = BallSim(n, params=P, device=device)
    sim.reset(pos, on)
    v = np.zeros((n, T.NUM_BALLS, 2))
    v[:, 0] = np.stack([side * np.sin(alpha), sign * np.cos(alpha)], -1) * speed[:, None]
    w = np.zeros((n, T.NUM_BALLS, 3))
    w[:, 0, 0], w[:, 0, 1] = -v[:, 0, 1] / P.R, v[:, 0, 0] / P.R
    st = sim.state.numpy().copy()
    st[:, 0] = T.ROLLING
    sim.vel.assign(v)
    sim.omega.assign(w)
    sim.state.assign(st)
    sim.invalidate_cache()
    limit = TableSpec().width / 2 - offset + 1e-7
    for _ in range(1500):
        sim.advance(0.02)
        p = sim.pos.numpy()[:, 0]
        # beside a straight rail section, away from the pocket mouths (where a ball may drift in)
        beside_rail = (sim.state.numpy()[:, 0] < T.POCKETED) & (np.abs(p[:, 1]) > 0.2) & (np.abs(p[:, 1]) < 1.6)
        x = np.where(beside_rail, np.abs(p[:, 0]), 0.0)
        assert np.all(x <= limit), [(i, p[i].tolist()) for i in np.flatnonzero(x > limit)[:5]]
        if np.all(sim.status.numpy() & T.ST_AT_REST):
            break
