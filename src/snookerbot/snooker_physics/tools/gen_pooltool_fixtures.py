"""Generate reference data from pooltool for the tests (test/fixtures/pooltool.npz).

Run in the separate pixi environment that has pooltool installed from GitHub::

    pixi run -e oracle python src/snookerbot/snooker_physics/tools/gen_pooltool_fixtures.py

The fixtures are tied to the pooltool commit pinned in pyproject.toml; the commit is stored in
the file. Regenerate deliberately, not on every install.

What is compared, and with which pooltool settings (see test/test_pooltool.py):
- motion:    evolve_ball_motion, with u_sp_proportionality = alpha_sp / (2.5 g)
- ball-ball: frictional-inelastic model with Alciatore friction. Exact at e = 1. For e < 1
             pooltool scales the friction impulse by e instead of (1 + e)/2, so only a
             tolerance comparison is possible.
- cushion:   mathavan_2010 ``solve`` with a fine step, contact height given explicitly
- cue:       cue_strike, which is perfectly elastic (e_tip = 1), has no end-mass in the impulse
             and treats the ball as free, so only level-cue shots are compared
- shot:      a two-ball shot without cushion contact, simulated end to end
"""

import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pooltool as pt
import pooltool.constants as const
from pooltool.physics.evolve import evolve_ball_motion
from pooltool.physics.resolve.ball_ball.frictional_inelastic import _resolve_ball_ball
from pooltool.physics.resolve.ball_cushion.mathavan_2010.model import solve as mathavan_solve
from pooltool.physics.resolve.stick_ball.instantaneous_point import cue_strike
from pooltool.physics.utils import tangent_surface_velocity

# The starting parameters of snooker_physics.params.BallParams.
R, M, G = 0.02625, 0.1406, 9.81
MU_S, MU_R, ALPHA_SP = 0.15889, 0.010348, 10.9
U_SP = ALPHA_SP * 2.0 * R / (5.0 * G)  # pooltool: spin deceleration = 5 u_sp g / (2 R)
MU_BB = (9.951e-3, 0.108, 1.088)
M_CUE = 0.340  # BallParams.m_cue is now 0.351; test_pooltool pins this value
SIN_THETA, MU_W = 0.4, 0.14
TABLE_W, TABLE_L = 1.778, 3.569

rng = np.random.default_rng(2026)
out: dict[str, np.ndarray] = {}


def rvw(r, v, w):
    return np.array([[r[0], r[1], R], [v[0], v[1], 0.0], [w[0], w[1], w[2]]], dtype=np.float64)


# ---------------------------------------------------------------- motion
n = 60
state = rng.choice([const.sliding, const.rolling, const.spinning], n)
r0 = rng.uniform(-0.5, 0.5, (n, 2))
v0 = rng.normal(0, 1.5, (n, 2))
w0 = rng.normal(0, 40.0, (n, 3))
tau = np.zeros(n)
r1, v1, w1 = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 3))
for k in range(n):
    if state[k] == const.rolling:
        w0[k, :2] = [-v0[k, 1] / R, v0[k, 0] / R]
        t_end = np.linalg.norm(v0[k]) / (MU_R * G)
    elif state[k] == const.spinning:
        v0[k] = 0.0
        w0[k, :2] = 0.0
        t_end = abs(w0[k, 2]) / ALPHA_SP
    else:
        u = v0[k] + R * np.array([-w0[k, 1], w0[k, 0]])
        t_end = 2 * np.linalg.norm(u) / (7 * MU_S * G)
    tau[k] = rng.uniform(0.05, 0.95) * t_end
    res, _ = evolve_ball_motion(int(state[k]), rvw(r0[k], v0[k], w0[k]), R, M, MU_S, U_SP, MU_R, G, float(tau[k]))
    r1[k], v1[k], w1[k] = res[0, :2], res[1, :2], res[2]
out.update(
    motion_state=state,
    motion_r0=r0,
    motion_v0=v0,
    motion_w0=w0,
    motion_tau=tau,
    motion_r1=r1,
    motion_v1=v1,
    motion_w1=w1,
)

# ---------------------------------------------------------------- ball-ball
n = 200
ang = rng.uniform(0, 2 * np.pi, n)
normal = np.stack([np.cos(ang), np.sin(ang)], 1)
vi = normal * rng.uniform(0.2, 4.0, (n, 1)) + rng.normal(0, 0.5, (n, 2))
vj = rng.normal(0, 0.3, (n, 2))
wi = rng.normal(0, 60.0, (n, 3))
wj = rng.normal(0, 20.0, (n, 3))
keep = np.sum((vi - vj) * normal, 1) > 0.05  # closing pairs only
normal, vi, vj, wi, wj = normal[keep], vi[keep], vj[keep], wi[keep], wj[keep]
n = len(vi)
out.update(bb_n=normal, bb_vi=vi, bb_wi=wi, bb_vj=vj, bb_wj=wj)
for label, e_b in (("e1", 1.0), ("e095", 0.95)):
    res = [np.zeros((n, 2)), np.zeros((n, 3)), np.zeros((n, 2)), np.zeros((n, 3))]
    for k in range(n):
        a = rvw([0.0, 0.0], vi[k], wi[k])
        b = rvw(2 * R * normal[k], vj[k], wj[k])
        n3 = np.array([normal[k, 0], normal[k, 1], 0.0])
        slip = tangent_surface_velocity(a, n3, R) - tangent_surface_velocity(b, -n3, R)
        u_b = MU_BB[0] + MU_BB[1] * np.exp(-MU_BB[2] * np.linalg.norm(slip))
        a, b = _resolve_ball_ball(a, b, R, u_b, e_b)
        res[0][k], res[1][k], res[2][k], res[3][k] = a[1, :2], a[2], b[1, :2], b[2]
    out.update({f"bb_{label}_vi": res[0], f"bb_{label}_wi": res[1], f"bb_{label}_vj": res[2], f"bb_{label}_wj": res[3]})

# ---------------------------------------------------------------- cushion (paper frame: x along, y into the cushion)
n = 150
speed = rng.uniform(0.2, 3.5, n)
angle = np.deg2rad(rng.uniform(5.0, 85.0, n))
cv = np.stack([speed * np.cos(angle) * rng.choice([-1, 1], n), speed * np.sin(angle)], 1)
cw = rng.normal(0, 0.7, (n, 3)) * speed[:, None] / R
h = R * (1.0 + SIN_THETA)
e_cushion = 0.9
cv1, cw1 = np.zeros((n, 2)), np.zeros((n, 3))
for k in range(n):
    # pooltool's step is max(scale / max_steps, delta_p); a huge max_steps makes it the fixed small
    # impulse step delta_p (its automatic step fails for slow impacts).
    vx, vy, ox, oy, oz = mathavan_solve(
        M, R, h, e_cushion, MU_S, MU_W, cv[k, 0], cv[k, 1], cw[k, 0], cw[k, 1], cw[k, 2], 10**8, 1e-6
    )
    cv1[k], cw1[k] = (vx, vy), (ox, oy, oz)
out.update(cushion_v=cv, cushion_w=cw, cushion_v1=cv1, cushion_w1=cw1, cushion_e=np.array(e_cushion))

# ---------------------------------------------------------------- cue strike (level cue)
n = 40
speed = rng.uniform(0.3, 4.0, n)
phi = rng.uniform(0, 2 * np.pi, n)
side = rng.uniform(-0.45, 0.45, n)
height = rng.uniform(-0.45, 0.45, n) * np.sqrt(np.maximum(0.0, 1 - (side / 0.45) ** 2))
sv, sw = np.zeros((n, 2)), np.zeros((n, 3))
for k in range(n):
    a, b = side[k] * R, height[k] * R
    c = np.sqrt(R * R - a * a - b * b)
    v, w = cue_strike(M, M_CUE, R, speed[k], np.rad2deg(phi[k]), 0.0, np.array([a, c, b]))
    sv[k], sw[k] = v[:2], w
out.update(cue_speed=speed, cue_azimuth=phi, cue_side=side, cue_height=height, cue_v=sv, cue_w=sw)

# ---------------------------------------------------------------- whole shots, no cushions
params = dict(
    m=M,
    R=R,
    u_s=MU_S,
    u_r=MU_R,
    u_sp_proportionality=ALPHA_SP / (2.5 * G),
    u_b=0.05,
    e_b=1.0,
    e_t=0.5,
    e_c=0.85,
    f_c=0.2,
    g=G,
)
shots = []
# Slow shots up the table, so that neither ball reaches a cushion.
for speed, cut_offset, spin in [
    (0.6, 0.010, (0.0, 0.0, 0.0)),
    (0.8, 0.025, (0.0, 0.0, 15.0)),
    (0.7, 0.030, (5.0, -8.0, -8.0)),  # swerves to the right on the way
    (0.8, 0.035, (0.0, 25.0, 0.0)),
    (0.7, 0.0, (0.0, -20.0, 0.0)),
]:
    cue_xy = np.array([-0.3, -1.2])
    target = np.array([-0.1, -0.6])
    obj_xy = target + np.array([cut_offset, 0.0])
    direction = (target - cue_xy) / np.linalg.norm(target - cue_xy)
    table = pt.Table.from_game_type(pt.GameType.SNOOKER)
    to_pt = np.array([table.w / 2, table.l / 2])
    assert abs(table.w - TABLE_W) < 1e-9 and abs(table.l - TABLE_L) < 1e-9
    balls = {
        "cue": pt.Ball.create("cue", xy=tuple(cue_xy + to_pt), **params),
        "1": pt.Ball.create("1", xy=tuple(obj_xy + to_pt), **params),
    }
    v_init = speed * direction
    # spin given in a frame aligned with the shot: (about travel axis, about the left axis, vertical)
    left = np.array([-direction[1], direction[0]])
    w_init = np.array([*(spin[0] * direction + spin[1] * left), spin[2]])
    balls["cue"].state.rvw[1, :2] = v_init
    balls["cue"].state.rvw[2] = w_init
    balls["cue"].state.s = const.sliding
    system = pt.System(cue=pt.Cue(cue_ball_id="cue"), table=table, balls=balls)
    pt.simulate(system, inplace=True)
    kinds = [str(ev.event_type) for ev in system.events]
    assert not any("cushion" in k or "pocket" in k for k in kinds), kinds
    assert sum(k == "ball_ball" for k in kinds) >= 1, (
        speed,
        cut_offset,
        spin,
        kinds,
        system.balls["cue"].state.rvw[0, :2] - to_pt,
    )
    shots.append(
        dict(
            cue_xy=cue_xy,
            obj_xy=obj_xy,
            v=v_init,
            w=w_init,
            cue_end=system.balls["cue"].state.rvw[0, :2] - to_pt,
            obj_end=system.balls["1"].state.rvw[0, :2] - to_pt,
            t_hit=[ev.time for ev in system.events if str(ev.event_type) == "ball_ball"][0],
            t_end=system.t,
        )
    )
for key in shots[0]:
    out[f"shot_{key}"] = np.array([s[key] for s in shots])

# ---------------------------------------------------------------- write
dist = importlib.metadata.distribution("pooltool-billiards")
url = json.loads(dist.read_text("direct_url.json") or "{}")
out["pooltool_version"] = np.array(dist.version)
out["pooltool_commit"] = np.array(url.get("vcs_info", {}).get("commit_id", "unknown"))
path = Path(__file__).resolve().parents[1] / "test" / "fixtures" / "pooltool.npz"
path.parent.mkdir(exist_ok=True)
np.savez_compressed(path, **out)
print(f"wrote {path} ({path.stat().st_size} bytes), pooltool {out['pooltool_version']} @ {out['pooltool_commit']}")
print("shots:", [(round(float(s["t_hit"]), 4), round(float(s["t_end"]), 3)) for s in shots])
