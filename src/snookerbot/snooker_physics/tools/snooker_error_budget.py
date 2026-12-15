"""
Snooker perception error budget
===============================
How accurate must ball position estimates be for shot planning?

Two questions are simulated, on random table layouts:

A. PLANNING   Does the planner classify shots correctly (feasible / not)?
              A shot is feasible if the cut angle is within a limit, the
              pocket can accept the ball from that direction, and both the
              cue-ball path and the object-ball path are clear of other balls.

B. AIMING     If the aim line is computed from the *estimated* positions
              (ghost-ball method) and executed perfectly on the *true*
              layout, does the object ball still go in?

Error model: independent, zero-mean Gaussian error on every ball centre,
standard deviation SIGMA per axis (radial RMS error = SIGMA * sqrt(2)).
Pockets and cushions are assumed to be known exactly.

Physics: ideal equal-mass collision, no spin, no throw, no cushion play.
All lengths in millimetres.
"""

import numpy as np

# ----------------------------------------------------------------------------
# Geometry (full-size snooker table)
# ----------------------------------------------------------------------------
TABLE_L = 3569.0          # playing area length, cushion nose to cushion nose
TABLE_W = 1778.0          # playing area width
R = 52.5 / 2.0            # ball radius

# Pocket openings are defined by templates rather than published numbers.
# These are typical approximate values; change them to match your table.
W_CORNER = 89.0           # corner pocket opening (~3.5 in)
W_MIDDLE = 104.0          # middle pocket opening (~4.1 in)

CUT_MAX = np.radians(70)  # thinnest cut the planner will consider
N_OBJECT_BALLS = 12       # object balls on the table (mid-frame layout)

s = 1 / np.sqrt(2)
POCKET_POS = np.array([[0, 0], [TABLE_L, 0], [0, TABLE_W], [TABLE_L, TABLE_W],
                       [TABLE_L / 2, 0], [TABLE_L / 2, TABLE_W]], float)
POCKET_AXIS = np.array([[-s, -s], [s, -s], [-s, s], [s, s],
                        [0, -1], [0, 1]], float)     # points into the pocket
POCKET_W = np.array([W_CORNER] * 4 + [W_MIDDLE] * 2)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def random_scene(rng, n_balls):
    """Non-overlapping ball centres, uniformly placed. Row 0 is the cue ball."""
    pts = []
    while len(pts) < n_balls:
        p = rng.uniform([R, R], [TABLE_L - R, TABLE_W - R])
        if all(np.hypot(*(p - q)) >= 2 * R for q in pts):
            pts.append(p)
    return np.array(pts)


def point_segment_distance(P, A, B):
    """Distance from points P to segments A->B (broadcasting on leading dims)."""
    AB = B - A
    t = np.sum((P - A) * AB, -1) / np.maximum(np.sum(AB * AB, -1), 1e-12)
    t = np.clip(t, 0, 1)[..., None]
    return np.linalg.norm(P - (A + t * AB), axis=-1)


def classify_shots(balls):
    """
    Feasibility of every (object ball, pocket) shot for one layout.
    balls: (N+1, 2), row 0 = cue ball.  Returns bool array (N, 6).
    """
    c, obj = balls[0], balls[1:]
    n = len(obj)
    o = obj[:, None, :]                              # (N,1,2)
    p = POCKET_POS[None, :, :]                       # (1,6,2)

    to_pocket = p - o
    u = to_pocket / np.linalg.norm(to_pocket, axis=-1, keepdims=True)
    cos_phi = np.sum(u * POCKET_AXIS[None], -1)      # approach angle to pocket
    margin = POCKET_W[None] * cos_phi / 2 - R        # clean-entry half window

    ghost = o - 2 * R * u                            # cue-ball centre at impact
    to_ghost = ghost - c
    v = to_ghost / np.linalg.norm(to_ghost, axis=-1, keepdims=True)
    cos_cut = np.sum(u * v, -1)

    ok = (margin > 0) & (cos_cut >= np.cos(CUT_MAX))
    ok &= ((ghost[..., 0] >= R) & (ghost[..., 0] <= TABLE_L - R) &
           (ghost[..., 1] >= R) & (ghost[..., 1] <= TABLE_W - R))

    # Path clearance against every other object ball j != i
    P = obj[None, None, :, :]                        # (1,1,N,2)
    d_cue = point_segment_distance(P, c, ghost[:, :, None, :])
    d_obj = point_segment_distance(P, o[:, :, None, :], p[:, :, None, :])
    other = ~np.eye(n, dtype=bool)[:, None, :]       # (N,1,N)
    blocked = (((d_cue < 2 * R) | (d_obj < 2 * R)) & other).any(-1)
    return ok & ~blocked


def pot_outcome(c, o, p, axis, width, e_c, e_o, sigma):
    """
    Aim from noisy estimates, execute on the true layout.
    c, o, p, axis: (S,1,2)   width: (S,1)   e_c, e_o: (S,M,2) unit noise.
    Returns bool (S,M): True if the object ball is potted cleanly.
    """
    c_est, o_est = c + sigma * e_c, o + sigma * e_o
    u_est = p - o_est
    u_est /= np.linalg.norm(u_est, axis=-1, keepdims=True)
    aim = (o_est - 2 * R * u_est) - c_est
    aim /= np.linalg.norm(aim, axis=-1, keepdims=True)

    # True cue ball travels along the planned direction
    w = o - c
    t_ca = np.sum(w * aim, -1)
    perp2 = np.sum(w * w, -1) - t_ca ** 2
    hit = (perp2 < (2 * R) ** 2) & (t_ca > 0)
    t_hit = t_ca - np.sqrt(np.clip((2 * R) ** 2 - perp2, 0, None))
    contact = c + t_hit[..., None] * aim
    n = (o - contact) / (2 * R)                      # object ball direction

    to_pocket = p - o
    forward = np.sum(n * to_pocket, -1) > 0
    miss = np.abs(n[..., 0] * to_pocket[..., 1] - n[..., 1] * to_pocket[..., 0])
    margin = width * np.sum(n * axis, -1) / 2 - R
    return hit & forward & (miss <= margin)


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(7)
    n_scenes = 400
    scenes = [random_scene(rng, N_OBJECT_BALLS + 1) for _ in range(n_scenes)]
    truth = [classify_shots(b) for b in scenes]
    print(f"{n_scenes} layouts, {N_OBJECT_BALLS} object balls each, "
          f"{np.mean([t.mean() for t in truth]):.1%} of ball/pocket pairs "
          f"are feasible shots\n")

    # ---- A. Planning: feasibility classification --------------------------
    sig_plan = [0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30]
    draws = 25
    print("A. PLANNING  (shot feasibility classification)")
    print("   sigma   planned-but-infeasible   feasible-but-missed")
    plan_rows = []
    for sg in sig_plan:
        tp = fp = fn = 0
        for b, t in zip(scenes, truth, strict=False):
            for _ in range(draws):
                est = classify_shots(b + rng.normal(0, sg, b.shape))
                tp += np.sum(est & t)
                fp += np.sum(est & ~t)
                fn += np.sum(~est & t)
        fp_rate, fn_rate = fp / (tp + fp), fn / (tp + fn)
        plan_rows.append((sg, fp_rate, fn_rate))
        print(f"   {sg:5.2f}   {fp_rate:20.1%}   {fn_rate:19.1%}")

    def plan_tolerance(limit):
        sg, worst = zip(*[(r[0], max(r[1], r[2])) for r in plan_rows], strict=False)
        return float(np.interp(limit, worst, sg))

    # ---- B. Aiming: pot success when aiming from estimates ----------------
    shots = [(b[0], b[1 + i], POCKET_POS[k], POCKET_AXIS[k], POCKET_W[k])
             for b, t in zip(scenes, truth, strict=False) for i, k in zip(*np.nonzero(t), strict=False)]
    c = np.array([x[0] for x in shots])[:, None, :]
    o = np.array([x[1] for x in shots])[:, None, :]
    p = np.array([x[2] for x in shots])[:, None, :]
    ax = np.array([x[3] for x in shots])[:, None, :]
    wd = np.array([x[4] for x in shots])[:, None]
    S, M = len(shots), 800
    e_c, e_o = rng.normal(size=(S, M, 2)), rng.normal(size=(S, M, 2))
    sig_aim = np.geomspace(0.005, 40, 79)

    def pot_probability(noise_cue, noise_obj):
        """P(pot) for every shot at every sigma -> (S, G)."""
        return np.array([pot_outcome(c, o, p, ax, wd, noise_cue, noise_obj,
                                     sg).mean(1) for sg in sig_aim]).T

    def tolerance(p_pot, level=0.95):
        """Largest sigma at which each shot is still potted >= level."""
        ok = p_pot >= level
        first_fail = np.where(ok.all(1), len(sig_aim), np.argmin(ok, axis=1))
        return np.where(first_fail > 0,
                        sig_aim[np.clip(first_fail - 1, 0, None)], 0.0)

    p_ind = pot_probability(e_c, e_o)      # independent error on each ball
    p_com = pot_probability(e_o, e_o)      # same error on both (common-mode)
    tol_ind, tol_com = tolerance(p_ind), tolerance(p_com)

    d_obj = np.linalg.norm(p - o, axis=-1)[:, 0]
    classes = [d_obj < 500, (d_obj >= 500) & (d_obj < 1500), d_obj >= 1500]
    print(f"\nB. AIMING  ({S} feasible shots, aim computed from estimates, "
          "independent errors)")
    print("           ---------- pot success rate ----------   shots still")
    print("   sigma   all shots   pot<0.5m   0.5-1.5m   pot>1.5m   >=95% reliable")
    for sg in [0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10]:
        col = p_ind[:, np.argmin(np.abs(sig_aim - sg))]
        print(f"   {sg:5.2f}   {col.mean():9.1%}   " +
              "   ".join(f"{col[m].mean():8.1%}" for m in classes) +
              f"   {np.mean(tol_ind >= sg):10.1%}")

    def tiers(tol):
        return [np.percentile(tol, q) for q in (50, 10, 1)]

    # ---- Summary ----------------------------------------------------------
    print("\nADMISSIBLE ERROR (per-axis sigma of each ball centre, mm)")
    print("                                    loose    normal   conservative")
    print("   planning only                 "
          f"{plan_tolerance(0.10):8.1f} {plan_tolerance(0.05):8.1f} "
          f"{plan_tolerance(0.02):10.1f}"
          "   (<=10% / 5% / 2% of shots misclassified)")
    for label, tol in [("aiming, independent errors  ", tol_ind),
                       ("aiming, common-mode error   ", tol_com)]:
        a, b_, c_ = tiers(tol)
        print(f"   {label}  {a:8.2f} {b_:8.2f} {c_:10.2f}"
              "   (95% pot rate on 50% / 90% / 99% of shots)")


if __name__ == "__main__":
    main()
