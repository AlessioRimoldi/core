"""The perception error budget of snooker_error_budget.py, redone with the ball simulator.

    pixi run python src/snookerbot/snooker_physics/tools/error_budget_sim.py
    pixi run python src/snookerbot/snooker_physics/tools/error_budget_sim.py --layouts 4 --aim-layouts 20 --draws 1   # quick check

Same questions, layouts (seed 7) and Gaussian error model as ``snooker_error_budget.py``, but every
shot is played in ``BallSim`` on the real table (jaws, capture circles, throw, nap, cushions) by a
perfect shot controller: centre-ball hit, the planned azimuth exactly, and a cue speed chosen so
that the object ball reaches the pocket at about 0.5 m/s.

A shot (object ball, pocket) is feasible if it is a clean pot: cut at most 70 deg, the cue ball
hits the object ball first, and the object ball drops in the target pocket without touching another
ball (the cue ball's fate is ignored, as in the script). The planner searches a fan of aims whose
object-ball directions span +-8 deg around the ghost-ball line, so it can compensate throw and nap.

A. PLANNING  the planner classifies feasibility on the estimated layout; compared with the truth.
             Budgets at 10/5/2% misclassified, with 95% bootstrap intervals over layouts.
B. AIMING    on truly feasible shots: the potting window of the true layout is refined by
             bisection; windows still open at the +-8 deg fan edge are searched out to +-60 deg.
             The model-aware aim is the ghost aim from the estimates plus the true window's
             throw/nap offset, so with exact positions it sits at the window centre. Linearised in
             the cue-ball, object-ball and pocket positions, its error is Gaussian, the pot rate is
             2 Phi(h / s) - 1 (h the window half-width, s the aim error's std), and each shot's
             largest sigma for a 95% pot rate follows in closed form. Pocket error is on the target
             pocket's aim point, independent of the ball errors.
"""

import argparse
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import warp as wp  # noqa: E402
from snooker_error_budget import CUT_MAX, N_OBJECT_BALLS, TABLE_L, TABLE_W, R, random_scene  # noqa: E402

from snooker_physics import BallParams, TableSpec  # noqa: E402
from snooker_physics import types as T  # noqa: E402
from snooker_physics.sim import BallSim  # noqa: E402
from snooker_physics.table import build_geometry  # noqa: E402

N_BALLS = N_OBJECT_BALLS + 1
FAN = np.radians(np.linspace(-8.0, 8.0, 48))  # object-ball direction offsets from the ghost line
_STEP = FAN[1] - FAN[0]
_PAD = int(np.ceil((np.radians(60.0) - FAN[-1]) / _STEP))
WIDE = np.concatenate([FAN[0] - _STEP * np.arange(_PAD, 0, -1), FAN, FAN[-1] + _STEP * np.arange(1, _PAD + 1)])
APPROACH_MAX = np.radians(80.0)
V_ARRIVE = 0.5  # object-ball speed at the pocket [m/s]
CUE_SPEED_MAX = 7.0  # [m/s]
MAX_TIME = 12.0  # table time per shot [s]
BOOT = 1000  # bootstrap resamples (over layouts)
Z95 = NormalDist().inv_cdf(0.975)  # a centred Gaussian aim error pots 95% when its std is h / Z95
TIERS = (50, 90, 95, 98, 99)  # % of feasible shots that must meet the aiming tolerance

r = R / 1000.0  # ball radius [m]
hw, hl = TABLE_W / 2000.0, TABLE_L / 2000.0
# Aim points and approach axes in the simulator's frame and pocket order (build_geometry): corners
# (-,-), (+,-), (-,+), (+,+), then the middle pockets at x = -, +. Aim points as in the script.
POCKETS = np.array([[-hw, -hl], [hw, -hl], [-hw, hl], [hw, hl], [-hw, 0.0], [hw, 0.0]])
AXES = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1], [-np.sqrt(2), 0], [np.sqrt(2), 0]]) / np.sqrt(2)


def to_sim(balls_mm):
    """Script frame (corner origin, x along the length, mm) -> simulator frame (centre, x across, m)."""
    return np.stack([balls_mm[:, 1] / 1000.0 - hw, balls_mm[:, 0] / 1000.0 - hl], axis=1)


def angle(v):
    return np.arctan2(v[..., 1], v[..., 0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def fan_azimuths(c, o, k, offsets=FAN):
    """Cue azimuths for cue ball c, object ball o, pocket k and object-direction offsets; NaN where unplayable."""
    theta = angle(POCKETS[k] - o) + offsets
    u = np.stack([np.cos(theta), np.sin(theta)], -1)
    ghost = o - 2 * r * u
    v = ghost - c
    cos_cut = np.sum(u * v, -1) / np.linalg.norm(v, axis=-1)
    inside = (np.abs(ghost[:, 0]) <= hw - r) & (np.abs(ghost[:, 1]) <= hl - r)
    return np.where((cos_cut > np.cos(np.radians(89.0))) & inside, angle(v), np.nan)


class Shooter:
    """Plays batches of single shots on given layouts and reports which are clean pots."""

    def __init__(self, batch, params):
        self.batch, self.p = batch, params
        self.sim = BallSim(batch, params=params, device="cuda:0")
        self.pocket_c = build_geometry(TableSpec()).pocket_c
        self.on_table = np.zeros((batch, T.NUM_BALLS), bool)
        self.on_table[:, :N_BALLS] = True
        self.parked = np.stack([10.0 + np.arange(T.NUM_BALLS), np.full(T.NUM_BALLS, 10.0)], 1)
        # Ball speed per cue speed of the strike model, to invert it.
        probe = BallSim(16, params=params, device="cuda:0")
        probe.reset(self.parked, np.eye(T.NUM_BALLS, dtype=bool)[0])
        self.cue_grid = np.linspace(0.2, 10.0, 16)
        probe.strike(speed=self.cue_grid, azimuth=0.0)
        self.ball_grid = np.linalg.norm(probe.vel.numpy()[:, 0], axis=1)
        self.shots = 0
        # Shots still moving after MAX_TIME (only pots before it count), and shots whose event loop
        # flagged trouble (zero-time cascade, a nap contact that did not converge): reported, not judged.
        self.unfinished = 0
        self.flagged = 0

    def cue_speed(self, c, o, k):
        """Cue speed for the object ball to arrive at about V_ARRIVE (ghost-line geometry)."""
        u = POCKETS[k] - o
        d_obj = np.linalg.norm(u, axis=-1)
        u = u / d_obj[..., None]
        v = o - 2 * r * u - c
        d_cue = np.linalg.norm(v, axis=-1)
        cos_cut = np.sum(u * v, -1) / d_cue
        a_r = self.p.mu_r * self.p.g
        v_obj = 7 / 5 * np.sqrt(V_ARRIVE**2 + 2 * a_r * d_obj)  # slides, then rolls at 5/7
        v_cue_impact = v_obj / (np.maximum(cos_cut, 0.05) * (1 + self.p.e_bb) / 2)
        v_ball = 7 / 5 * np.sqrt(v_cue_impact**2 + 2 * a_r * d_cue)
        return np.minimum(np.interp(v_ball, self.ball_grid, self.cue_grid), CUE_SPEED_MAX)

    def play(self, layouts, ball, pocket, azimuth, speed):
        """layouts (J, N_BALLS, 2). Returns clean (J,) and unknown (J,): potted but its pocket event not logged."""
        n = len(ball)
        clean, unknown = np.zeros(n, bool), np.zeros(n, bool)
        for s in range(0, n, self.batch):
            j = slice(s, min(s + self.batch, n))
            m = j.stop - j.start
            idx = np.arange(self.batch) % m  # pad the last batch with repeats
            pos = np.broadcast_to(self.parked, (self.batch, T.NUM_BALLS, 2)).copy()
            pos[:, :N_BALLS] = layouts[j][idx]
            self.sim.reset(pos, self.on_table)
            self.sim.strike(speed=speed[j][idx], azimuth=azimuth[j][idx])
            self.sim.rollout(max_time=MAX_TIME)
            c, u = self._judge(ball[j][idx], pocket[j][idx])
            clean[j], unknown[j] = c[:m], u[:m]
            self.shots += m
            st = self.sim.status.numpy()[:m]
            self.unfinished += int(np.sum((st & T.ST_AT_REST) == 0))
            self.flagged += int(np.sum((st & (T.ST_ZERO_TIME_CASCADE | T.ST_REFINE_CAP)) != 0))
        return clean, unknown

    def _judge(self, ball, pocket):
        s = self.sim
        e = np.arange(self.batch)
        potted = ((s.potted_mask.numpy() >> ball) & 1) == 1
        end = s.pos.numpy()[e, ball]
        in_target = np.argmin(np.linalg.norm(end[:, None] - self.pocket_c[None], axis=-1), 1) == pocket
        n_ev = np.minimum(s.ev_count.numpy(), T.MAX_LOGGED_EVENTS)
        valid = np.arange(T.MAX_LOGGED_EVENTS)[None] < n_ev[:, None]
        typ, a, b = s.ev_type.numpy(), s.ev_a.numpy(), s.ev_b.numpy()
        bi = ball[:, None]
        drop = valid & (typ == T.EV_POCKET) & (a == bi)
        logged = drop.any(1)
        k_drop = np.where(logged, np.argmax(drop, 1), T.MAX_LOGGED_EVENTS)
        kiss = valid & (typ == T.EV_BALL_BALL) & (((a == bi) & (b != 0)) | ((b == bi) & (a != 0)))
        kiss &= np.arange(T.MAX_LOGGED_EVENTS)[None] < k_drop[:, None]
        clean = (s.first_contact.numpy() == ball) & potted & in_target & logged & ~kiss.any(1)
        return clean, potted & ~logged


def perturb(layout, sigma, rng, balls=None):
    """Gaussian error on the given balls (default all), then overlaps pushed apart and balls kept inside."""
    est = layout.copy()
    idx = np.arange(len(layout)) if balls is None else np.asarray(balls)
    est[idx] += rng.normal(0.0, sigma / 1000.0, (len(idx), 2))
    fixed = False
    for _ in range(20):
        est[:, 0] = np.clip(est[:, 0], -hw + r + 1e-6, hw - r - 1e-6)
        est[:, 1] = np.clip(est[:, 1], -hl + r + 1e-6, hl - r - 1e-6)
        d = est[:, None] - est[None]
        dist = np.linalg.norm(d, axis=-1) + np.eye(len(est)) * 1.0
        i, j = np.nonzero(np.triu(dist < 2 * r + 1e-6))
        if len(i) == 0:
            break
        fixed = True
        for a, b in zip(i, j, strict=True):
            n = (est[b] - est[a]) / max(dist[a, b], 1e-12)
            push = (2 * r + 2e-6 - dist[a, b]) / 2
            est[a] -= push * n
            est[b] += push * n
    return est, fixed


def candidates(layout):
    """(ball, pocket) pairs the planner considers: cut <= 70 deg, ghost on the table, approach <= 80 deg."""
    out = []
    c = layout[0]
    for i in range(1, N_BALLS):
        o = layout[i]
        for k in range(6):
            u = POCKETS[k] - o
            u /= np.linalg.norm(u)
            if np.dot(u, AXES[k]) < np.cos(APPROACH_MAX):
                continue
            ghost = o - 2 * r * u
            v = ghost - c
            if np.dot(u, v) / np.linalg.norm(v) < np.cos(CUT_MAX):
                continue
            if abs(ghost[0]) > hw - r or abs(ghost[1]) > hl - r:
                continue
            out.append((i, k))
    return out


def fan_jobs(layouts, shooter, shots=None, offsets=FAN):
    """Every fan shot of the given (layout, ball, pocket) shots, default every candidate of every layout."""
    if shots is None:
        shots = [(li, i, k) for li, layout in enumerate(layouts) for i, k in candidates(layout)]
    lay, ball, pocket, az, speed, cand = [], [], [], [], [], []
    for li, i, k in shots:
        layout = layouts[li]
        a = fan_azimuths(layout[0], layout[i], k, offsets)
        ok = ~np.isnan(a)
        n = int(ok.sum())
        cand.append((li, i, k, np.nonzero(ok)[0]))
        lay.append(np.full(n, li))
        ball.append(np.full(n, i))
        pocket.append(np.full(n, k))
        az.append(a[ok])
        speed.append(np.full(n, shooter.cue_speed(layout[0], layout[i], k)))
    cat = [np.concatenate(x) if x else np.zeros(0) for x in (lay, ball, pocket, az, speed)]
    return cat[0].astype(int), cat[1].astype(int), cat[2].astype(int), cat[3], cat[4], cand


def classify(layouts, shooter, shots=None, offsets=FAN):
    """Feasibility (L, 12, 6) and the fan's clean-pot pattern (L, 12, 6, len(offsets)) of each layout."""
    lay, ball, pocket, az, speed, cand = fan_jobs(layouts, shooter, shots, offsets)
    clean, unknown = shooter.play(np.asarray(layouts)[lay], ball, pocket, az, speed)
    pattern = np.zeros((len(layouts), N_BALLS, 6, len(offsets)), bool)
    start = 0
    for li, i, k, fan_idx in cand:
        n = len(fan_idx)
        pattern[li, i, k, fan_idx] = clean[start : start + n]
        start += n
    return pattern.any(-1)[:, 1:], pattern[:, 1:], int(unknown.sum())


def largest_run(p):
    """First and last index of the longest run of True in a 1-D boolean array."""
    best, cur, lo = (0, -1), 0, 0
    for j, x in enumerate(p):
        if x:
            if cur == 0:
                lo = j
            cur += 1
            if cur > best[1] - best[0] + 1:
                best = (lo, j)
        else:
            cur = 0
    return best


def run_around(p, j):
    """First and last index of the run of True that contains index j."""
    lo = hi = j
    while lo > 0 and p[lo - 1]:
        lo -= 1
    while hi + 1 < len(p) and p[hi + 1]:
        hi += 1
    return lo, hi


def refine_windows(shots, runs, offsets, layouts, shooter, steps):
    """Bisect both edges of each shot's potting run (index pair into offsets). Returns object-direction
    offsets (S, 2) and open-edge flags. Unplayable aims (fan_azimuths gives NaN) count as misses."""
    S = len(shots)
    brk = np.zeros((S, 2, 2))  # [shot, edge, (pot side, miss side)]
    open_edge = np.zeros((S, 2), bool)
    for s, (lo, hi) in enumerate(runs):
        brk[s, 0] = offsets[lo], offsets[lo - 1] if lo > 0 else offsets[lo]
        brk[s, 1] = offsets[hi], offsets[hi + 1] if hi + 1 < len(offsets) else offsets[hi]
        open_edge[s] = lo == 0, hi + 1 == len(offsets)
    lay = np.array([sh[0] for sh in shots], int)
    ball = np.array([sh[1] for sh in shots], int)
    pocket = np.array([sh[2] for sh in shots], int)
    speed = np.array([shooter.cue_speed(layouts[li][0], layouts[li][i], k) for li, i, k in shots])
    for _ in range(steps):
        mid = brk.mean(-1)  # (S, 2)
        az = np.array([fan_azimuths(layouts[li][0], layouts[li][i], k, mid[s]) for s, (li, i, k) in
                       enumerate(shots)]).reshape(S, 2)
        valid = ~np.isnan(az)
        clean, _ = shooter.play(
            np.asarray(layouts)[np.repeat(lay, 2)],
            np.repeat(ball, 2),
            np.repeat(pocket, 2),
            np.where(valid, az, 0.0).ravel(),
            np.repeat(speed, 2),
        )
        clean = clean.reshape(S, 2) & valid
        brk[..., 0] = np.where(clean, mid, brk[..., 0])
        brk[..., 1] = np.where(clean, brk[..., 1], mid)
    return brk.mean(-1), open_edge


def direction_to_azimuth(layout, i, k, offsets):
    """Cue azimuths that send object ball i (ideally) along the ghost line of pocket k rotated by offsets."""
    c, o = layout[0], layout[i]
    theta = angle(POCKETS[k] - o) + np.asarray(offsets)
    u = np.stack([np.cos(theta), np.sin(theta)], -1)
    return angle(o - 2 * r * u - c)


def ghost_azimuth(c, o, p):
    u = p - o
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    return angle(o - 2 * r * u - c)


def aim_gradients(c, o, p, eps=1e-7):
    """d(ghost azimuth)/d(position) of the cue ball, object ball and pocket aim point: (S, 3, 2), rad/m."""
    g = np.zeros((len(c), 3, 2))
    for b in range(3):
        for ax in range(2):
            plus, minus = [c, o, p], [c, o, p]
            d = np.zeros(2)
            d[ax] = eps
            plus[b], minus[b] = plus[b] + d, minus[b] - d
            g[:, b, ax] = wrap(ghost_azimuth(*plus) - ghost_azimuth(*minus)) / (2 * eps)
    return g


def crossing(sigmas, rate, limit):
    """Sigma where rate first exceeds limit, linear between grid points (rate 0 at sigma 0); inf if never."""
    s, q = np.concatenate([[0.0], sigmas]), np.concatenate([[0.0], rate])
    over = np.nonzero(q > limit)[0]
    if len(over) == 0:
        return np.inf
    j = over[0]
    return float(np.interp(limit, [q[j - 1], q[j]], [s[j - 1], s[j]]))


def fmt_ci(x, lo, hi, top=np.inf, digits=3):
    """'x [lo, hi]', with values above top shown as '>top'."""
    def f(v):
        if v > top:
            return f">{top:g}"
        else:
            return f"{v:.{digits}g}"
    return f"{f(x)} [{f(lo)}, {f(hi)}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layouts", type=int, default=300, help="layouts for the planning budget")
    ap.add_argument("--aim-layouts", type=int, default=2000, help="layouts for the aiming budget")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1, 2, 3, 3.5, 5, 7.5, 10, 15, 20, 25, 30])
    ap.add_argument("--pocket-sigmas", type=float, nargs="+", default=[0, 0.5, 1, 2, 3, 5])
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--bisect", type=int, default=10)
    ap.add_argument("--k-nap", type=float, default=None, help="nap strength (default: BallParams)")
    args = ap.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    params = BallParams() if args.k_nap is None else BallParams(k_nap=args.k_nap)
    shooter = Shooter(args.batch, params)
    t0 = time.time()

    n_aim = max(args.aim_layouts, args.layouts)
    rng = np.random.default_rng(7)  # the script's seed: the same first layouts
    truth = [to_sim(random_scene(rng, N_BALLS)) for _ in range(n_aim)]
    geo = build_geometry(TableSpec())
    in_pocket = sum(
        int(np.any(np.linalg.norm(t[:, None] - geo.pocket_c[None], axis=-1) < geo.pocket_r)) for t in truth
    )
    print(f"{n_aim} layouts (the first {args.layouts} for planning), {N_OBJECT_BALLS} object balls; k_nap "
          f"{params.k_nap}; layouts with a ball in a capture circle: {in_pocket}")

    # ---- check: straight pots into every pocket ------------------------------------------------
    straight = []
    for k in range(6):
        d = -AXES[k]
        lay = np.zeros((N_BALLS, 2))
        lay[1] = POCKETS[k] + 0.4 * d
        lay[0] = lay[1] + 0.3 * d
        lay[2:, 1] = (np.arange(N_BALLS - 2) - 5) * 0.07  # the other balls in a column across the centre spot
        straight.append(lay)
    sp = np.array([shooter.cue_speed(s[0], s[1], k) for k, s in enumerate(straight)])
    az = np.array([ghost_azimuth(s[0], s[1], POCKETS[k]) for k, s in enumerate(straight)])
    ok, _ = shooter.play(np.array(straight), np.ones(6, int), np.arange(6), az, sp)
    print(f"check, straight pots (60 cm, ghost aim) per pocket: {ok.astype(int)}")

    # ---- truth ----------------------------------------------------------------------------------
    feas_true, pattern_true, unk = classify(truth, shooter)
    print(f"truth: {feas_true.mean():.1%} of ball/pocket pairs are feasible clean pots "
          f"({feas_true.sum()} shots); unlogged pots {unk}; {shooter.shots} shots, {time.time() - t0:.0f} s")

    # ---- A. planning ----------------------------------------------------------------------------
    print(f"\nA. PLANNING  (shot feasibility classification, simulated; {args.layouts} layouts x {args.draws} draws)")
    print("   sigma   planned-but-infeasible   feasible-but-missed   estimates with overlaps pushed apart")
    sig = np.array(args.sigmas)
    feas_plan = feas_true[: args.layouts]
    counts = np.zeros((len(sig), 3, args.layouts))  # (tp, fp, fn) per layout, summed over its draws
    for g, sg in enumerate(sig):
        est, fixed = [], 0
        for t in truth[: args.layouts]:
            for _ in range(args.draws):
                e, f = perturb(t, sg, rng)
                est.append(e)
                fixed += f
        feas_est, _, _ = classify(est, shooter)
        t = np.repeat(feas_plan, args.draws, axis=0)
        per_est = np.stack([(feas_est & t).sum((1, 2)), (feas_est & ~t).sum((1, 2)), (~feas_est & t).sum((1, 2))])
        counts[g] = per_est.reshape(3, args.layouts, args.draws).sum(-1)
        tp, fp, fn = counts[g].sum(-1)
        print(f"   {sg:5.2f}   {fp / max(tp + fp, 1):20.1%}   {fn / max(tp + fn, 1):19.1%}   "
              f"{fixed / len(est):10.1%}      ({shooter.shots} shots, {time.time() - t0:.0f} s)", flush=True)

    limits = (0.10, 0.05, 0.02)

    def plan_budget(cnt):  # cnt (n_sigma, 3)
        tp, fp, fn = cnt[:, 0], cnt[:, 1], cnt[:, 2]
        worst = np.maximum(fp / np.maximum(tp + fp, 1), fn / np.maximum(tp + fn, 1))
        return [crossing(sig, worst, lim) for lim in limits]

    point = plan_budget(counts.sum(-1))
    mult = rng.multinomial(args.layouts, np.full(args.layouts, 1 / args.layouts), size=BOOT)
    boot = np.array([plan_budget(counts @ m) for m in mult])
    lo, hi = np.percentile(np.minimum(boot, 1e9), [2.5, 97.5], axis=0)
    print("   admissible sigma (mm) [95% interval]:  "
          + "   ".join(f"<={lim:.0%} misclassified: {fmt_ci(point[n], lo[n], hi[n], sig[-1])}"
                       for n, lim in enumerate(limits)))

    # ---- B. aiming --------------------------------------------------------------------------------
    shots = [(li, i + 1, k) for li, i, k in zip(*np.nonzero(feas_true), strict=True)]
    S = len(shots)
    runs = [largest_run(pattern_true[li, i - 1, k]) for li, i, k in shots]
    is_open = np.array([lo == 0 or hi + 1 == len(FAN) for lo, hi in runs], bool)
    idx_c, idx_o = np.nonzero(~is_open)[0], np.nonzero(is_open)[0]
    open_shots = [shots[s] for s in idx_o]
    _, pattern_wide, _ = classify(truth, shooter, open_shots, WIDE)
    runs_wide, mismatch = [], 0
    for s, (li, i, k) in zip(idx_o, open_shots, strict=True):
        lo, hi = runs[s]
        if pattern_wide[li, i - 1, k, lo + _PAD]:
            runs_wide.append(run_around(pattern_wide[li, i - 1, k], lo + _PAD))
        else:  # the replayed fan disagrees with the first one: keep the original run
            mismatch += 1
            runs_wide.append((lo + _PAD, hi + _PAD))
    window = np.zeros((S, 2))
    still_open = np.zeros(S, bool)
    window[idx_c], _ = refine_windows([shots[s] for s in idx_c], [runs[s] for s in idx_c], FAN, truth, shooter,
                                      args.bisect)
    w, oe = refine_windows(open_shots, runs_wide, WIDE, truth, shooter, args.bisect)
    window[idx_o], still_open[idx_o] = w, oe.any(1)

    shot_layout = np.array([li for li, _, _ in shots], int)
    c = np.array([truth[li][0] for li, _, _ in shots])
    o = np.array([truth[li][i] for li, i, _ in shots])
    p = POCKETS[[k for _, _, k in shots]]
    a_true = np.array([direction_to_azimuth(truth[li], i, k, window[s]) for s, (li, i, k) in enumerate(shots)])
    a_ghost = ghost_azimuth(c, o, p)
    d_win = np.sort(wrap(a_true - a_ghost[:, None]), axis=1)  # window relative to the true ghost aim
    centre = d_win.mean(1)
    d_obj = np.linalg.norm(p - o, axis=1)
    print(f"\nB. AIMING  ({S} feasible shots from {n_aim} layouts)")
    capped = np.array([FAN[hi] - FAN[lo] for lo, hi in (runs[s] for s in idx_o)])
    full = window[idx_o, 1] - window[idx_o, 0]
    print(f"   windows open at the +-8 deg fan edge: {len(idx_o)}, searched to +-60 deg: still open "
          f"{still_open.sum()}, replay mismatches {mismatch}")
    if len(idx_o):
        print(f"   their median width (object-ball direction): {np.degrees(np.median(capped)):.1f} deg within the "
              f"fan, {np.degrees(np.median(full)):.1f} deg in full")
    ghost_pots = (d_win[:, 0] <= 0) & (d_win[:, 1] >= 0)
    print(f"   ghost-ball aim with exact positions pots {ghost_pots.mean():.1%} of feasible shots")
    corr_mm = d_obj * np.tan(window.mean(1))
    width_mm = d_obj * (window[:, 1] - window[:, 0])
    corner = np.array([k < 4 for _, _, k in shots])
    print("   throw/nap correction of the object-ball line, at the pocket: median |.| "
          f"{np.median(np.abs(corr_mm)) * 1e3:.1f} mm, p90 {np.percentile(np.abs(corr_mm), 90) * 1e3:.1f} mm")
    print("   potting window, as lateral width at the pocket (median): corner "
          f"{np.median(width_mm[corner]) * 1e3:.0f} mm, middle {np.median(width_mm[~corner]) * 1e3:.0f} mm")

    # Model-aware aim, linearised: error = g_c.e_c + g_o.e_o + g_p.e_p (rad), Gaussian.
    grad = aim_gradients(c, o, p)
    s_b = np.sqrt((grad[:, :2] ** 2).sum((1, 2)))  # aim error std per unit ball sigma [rad/m]
    s_p = np.linalg.norm(grad[:, 2], axis=1)  # per unit pocket sigma
    budget = (d_win[:, 1] - d_win[:, 0]) / 2 / Z95  # largest aim error std with a 95% pot rate [rad]

    def ball_tol(sp_mm):
        return np.sqrt(np.maximum(budget**2 - (sp_mm / 1e3 * s_p) ** 2, 0)) / s_b * 1e3

    def pocket_tol(sb_mm):
        return np.sqrt(np.maximum(budget**2 - (sb_mm / 1e3 * s_b) ** 2, 0)) / s_p * 1e3

    mult = rng.multinomial(n_aim, np.full(n_aim, 1 / n_aim), size=BOOT)
    q = [100 - t for t in TIERS]

    def tier_row(label, tol):
        pt = np.percentile(tol, q)
        bt = np.array([np.percentile(np.repeat(tol, m[shot_layout]), q) for m in mult])
        lo, hi = np.percentile(bt, [2.5, 97.5], axis=0)
        print(f"   {label:<26}" + "".join(fmt_ci(pt[n], lo[n], hi[n]).ljust(26) for n in range(len(q))), flush=True)

    print("\n   ADMISSIBLE ERROR for the model-aware aim: largest per-axis sigma (mm) that still pots >= 95%,")
    print("   met by the given share of feasible shots [95% bootstrap interval over layouts]")
    print("   " + " " * 26 + "".join(f"{t}% of shots".ljust(26) for t in TIERS))
    tier_row("balls only", ball_tol(0.0))
    tier_row("pocket only", pocket_tol(0.0))
    for sp_mm in args.pocket_sigmas:
        if sp_mm > 0:
            tier_row(f"balls, pocket at {sp_mm:g} mm", ball_tol(sp_mm))
    for sb_mm in (0.05, 0.1):
        tier_row(f"pocket, balls at {sb_mm:g} mm", pocket_tol(sb_mm))

    classes = [d_obj < 0.5, (d_obj >= 0.5) & (d_obj < 1.5), d_obj >= 1.5]
    tol_b = ball_tol(0.0)
    print("\n   pot rate, ball error only (pocket exact)")
    print("   sigma   all shots   pot<0.5m   0.5-1.5m   pot>1.5m   >=95% reliable")
    for sg in [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]:
        col = 2 * ndtr(budget * Z95 / (sg / 1e3 * s_b)) - 1
        print(f"   {sg:5.2f}   {col.mean():9.1%}   " + "   ".join(f"{col[m].mean():8.1%}" for m in classes)
              + f"   {np.mean(tol_b >= sg):10.1%}")

    # Overall pot rate: the average over the shots attempted, either every possible shot or the most forgiving
    # shot of each layout (the planner ranks shots by its own covariance).
    lays, inv_l = np.unique(shot_layout, return_inverse=True)
    n_l = np.bincount(inv_l).astype(float)
    m_l = mult[:, lays].T.astype(float)  # bootstrap multiplicities of the layouts with feasible shots (L, BOOT)

    def largest_sigma(grid, rate, target):
        """Largest sigma on the (ascending) grid whose rate is still >= target, log-interpolated."""
        bad = np.nonzero(rate < target)[0]
        if len(bad) == 0:
            return np.inf
        j = bad[0]
        if j == 0:
            return 0.0
        return float(np.exp(np.interp(target, [rate[j], rate[j - 1]], np.log([grid[j], grid[j - 1]]))))

    def overall_row(label, grid, sb_mm, sp_mm):
        std = np.sqrt((sb_mm[:, None] / 1e3 * s_b) ** 2 + (sp_mm[:, None] / 1e3 * s_p) ** 2)
        P = 2 * ndtr(budget * Z95 / np.maximum(std, 1e-300)) - 1  # (G, S)
        sum_l = np.stack([np.bincount(inv_l, weights=row, minlength=len(lays)) for row in P])  # (G, L)
        best_l = np.zeros((len(lays), len(grid)))
        np.maximum.at(best_l, inv_l, P.T)
        cells = []
        for rate_pt, rate_bt in ((sum_l.sum(1) / n_l.sum(), (sum_l @ m_l) / (n_l @ m_l)),
                                 (best_l.mean(0), (best_l.T @ m_l) / m_l.sum(0))):
            for target in (0.95, 0.98):
                pt = largest_sigma(grid, rate_pt, target)
                bt = [largest_sigma(grid, rate_bt[:, b], target) for b in range(BOOT)]
                lo, hi = np.percentile(np.minimum(bt, 1e9), [2.5, 97.5])
                cells.append(fmt_ci(pt, lo, hi, grid[-1]))
        print(f"   {label:<26}" + "".join(cell.ljust(26) for cell in cells), flush=True)

    print("\n   OVERALL POT RATE (average over the shots attempted): largest per-axis sigma (mm) [95% interval]")
    print("   " + " " * 26 + "every possible shot".ljust(52) + "most forgiving shot of each layout")
    print("   " + " " * 26 + "".join(f"{t} pot rate".ljust(26) for t in ("95%", "98%", "95%", "98%")))
    ball_grid = np.geomspace(0.001, 2.0, 400)
    for sp_mm in args.pocket_sigmas:
        label = "balls, pocket exact" if sp_mm == 0 else f"balls, pocket at {sp_mm:g} mm"
        overall_row(label, ball_grid, ball_grid, np.full(len(ball_grid), sp_mm))
    pocket_grid = np.geomspace(0.01, 50.0, 400)
    overall_row("pocket, balls exact", pocket_grid, np.zeros(len(pocket_grid)), pocket_grid)

    # ---- validation -------------------------------------------------------------------------------
    print("\nVALIDATION")
    inv = np.linalg.norm(grad.sum(1), axis=1) / s_p
    print(f"   translation invariance, max |g_c + g_o + g_p| / |g_p|: {inv.max():.1e}  (expect < 1e-4)")

    vs = np.arange(min(S, 200))
    for sg in (0.1, 0.5):
        draws = 50
        cs = c[vs, None] + sg / 1000 * rng.normal(size=(len(vs), draws, 2))
        os_ = o[vs, None] + sg / 1000 * rng.normal(size=(len(vs), draws, 2))
        a = ghost_azimuth(cs, os_, p[vs, None]).ravel()
        d = wrap(a - np.repeat(a_ghost[vs], draws))
        pred = (np.repeat(d_win[vs, 0], draws) <= d) & (d <= np.repeat(d_win[vs, 1], draws))
        lay = np.repeat([shots[s][0] for s in vs], draws)
        ball = np.repeat([shots[s][1] for s in vs], draws)
        pocket = np.repeat([shots[s][2] for s in vs], draws)
        speed = np.repeat([shooter.cue_speed(c[s], o[s], shots[s][2]) for s in vs], draws)
        sim_ok, _ = shooter.play(np.asarray(truth)[lay], ball, pocket, a, speed)
        print(f"   window prediction vs direct simulation, ghost aims at sigma {sg} mm: agree "
              f"{np.mean(pred == sim_ok):.2%} of {len(a)} shots (pot rate sim {sim_ok.mean():.1%}, "
              f"predicted {pred.mean():.1%})")

    # Linearisation: full nonlinear aims at each shot's own tolerance should pot 95% on average.
    M = 4000
    vs = rng.choice(S, min(S, 1000), replace=False)
    for label, sb, spk in (("balls only", ball_tol(0.0), np.zeros(S)), ("pocket only", np.zeros(S), pocket_tol(0.0)),
                           ("balls, pocket at 2 mm", ball_tol(2.0), np.full(S, 2.0))):
        v = vs[spk[vs] / 1e3 * s_p[vs] <= budget[vs] * (1 + 1e-9)]  # drop shots the pocket error alone fails
        e = [rng.normal(size=(len(v), M, 2)) for _ in range(3)]
        a = ghost_azimuth(c[v, None] + sb[v, None, None] / 1e3 * e[0], o[v, None] + sb[v, None, None] / 1e3 * e[1],
                          p[v, None] + spk[v, None, None] / 1e3 * e[2])
        d = wrap(a - a_ghost[v, None]) + centre[v, None]
        pot = ((d_win[v, :1] <= d) & (d <= d_win[v, 1:])).mean(1)
        print(f"   linearisation, nonlinear aims at each shot's tolerance ({label}, {len(v)} shots x {M}): mean pot "
              f"rate {pot.mean():.2%} (expect 95.0 +- 0.3%), per-shot std {pot.std():.2%} "
              f"(Monte Carlo alone {np.sqrt(0.95 * 0.05 / M):.2%})")

    # End to end: model-aware aims from noisy balls and pocket, played in the simulator.
    draws = 50
    sb = ball_tol(2.0)
    vs = np.nonzero(sb > 0)[0][:200]
    e = [rng.normal(size=(len(vs), draws, 2)) for _ in range(3)]
    a = ghost_azimuth(c[vs, None] + sb[vs, None, None] / 1e3 * e[0], o[vs, None] + sb[vs, None, None] / 1e3 * e[1],
                      p[vs, None] + 2.0 / 1e3 * e[2]) + centre[vs, None]
    lay = np.repeat([shots[s][0] for s in vs], draws)
    ball = np.repeat([shots[s][1] for s in vs], draws)
    pocket = np.repeat([shots[s][2] for s in vs], draws)
    speed = np.repeat([shooter.cue_speed(c[s], o[s], shots[s][2]) for s in vs], draws)
    sim_ok, _ = shooter.play(np.asarray(truth)[lay], ball, pocket, a.ravel(), speed)
    print(f"   end to end, model-aware aims at each shot's tolerance (balls, pocket at 2 mm), played in the simulator: "
          f"pot rate {sim_ok.mean():.2%} of {len(sim_ok)} shots (expect about 95 +- 0.5%)")

    ls = np.arange(min(S, 50))
    for sg in (0.5, 2.0):
        draws = 10
        est = []
        for s in ls:
            for _ in range(draws):
                est.append(perturb(truth[shots[s][0]], sg, rng)[0])
        sub_shots = [(n, shots[s][1], shots[s][2]) for n, s in enumerate(np.repeat(ls, draws))]
        _, pat, _ = classify(est, shooter, sub_shots, WIDE)  # the wide fan, like the true windows
        found = np.array([pat[n, i - 1, k].any() for n, i, k in sub_shots])
        idx = np.nonzero(found)[0]
        sel = [sub_shots[n] for n in idx]
        win, _ = refine_windows(sel, [largest_run(pat[n, i - 1, k]) for n, i, k in sel], WIDE, est, shooter,
                                args.bisect)
        a_search = np.array([direction_to_azimuth(est[n], i, k, win[m].mean()) for m, (n, i, k) in enumerate(sel)])
        s_of = np.repeat(ls, draws)[idx]
        e_arr = np.array(est)[idx]
        a_lin = ghost_azimuth(e_arr[:, 0], e_arr[np.arange(len(idx)), [sub_shots[n][1] for n in idx]], p[s_of])
        a_lin = a_lin + centre[s_of]
        half = (d_win[s_of, 1] - d_win[s_of, 0]) / 2
        err = np.abs(wrap(a_search - a_lin)) / half
        lay = np.array([shots[s][0] for s in s_of])
        ball = np.array([shots[s][1] for s in s_of])
        pocket = np.array([shots[s][2] for s in s_of])
        speed = np.array([shooter.cue_speed(c[s], o[s], shots[s][2]) for s in s_of])
        pot_s, _ = shooter.play(np.asarray(truth)[lay], ball, pocket, a_search, speed)
        pot_l, _ = shooter.play(np.asarray(truth)[lay], ball, pocket, a_lin, speed)
        print(f"   linearised vs searched model-aware aim at sigma {sg} mm ({len(idx)} of {len(sub_shots)} found "
              f"feasible): |difference| / window half-width median {np.median(err):.3f}, p95 "
              f"{np.percentile(err, 95):.3f}; pot rate on the true layout: searched {pot_s.mean():.1%}, "
              f"linearised {pot_l.mean():.1%}")
    print(f"\n{shooter.shots} simulated shots in {time.time() - t0:.0f} s; still moving after {MAX_TIME:.0f} s: "
          f"{shooter.unfinished}; flagged by the event loop (cascade / refine cap): {shooter.flagged}")


if __name__ == "__main__":
    main()
