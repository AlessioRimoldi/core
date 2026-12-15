"""Coarse reality check against real shots logged on the old system (2019-2022).

    pixi run python src/snookerbot/snooker_physics/tools/compare_legacy_log.py [--k-nap 0.1 0.15 0.2]

The log (src/snookerbot/legacy/data/shot_log_2019.csv, from deepgreen branch ``nicolas``) holds,
per shot: cue speed, vertical tip offset, the cue ball's and the target ball's start position,
the pocket aimed at, and where the cue ball came to rest. It does NOT hold the shot direction
or what the target ball did, so this script assumes what the old code did:
- the cue was aimed at the "ghost ball" position (target ball centre minus 2R along the line
  from target to pocket), with no compensation for throw;
- only the cue ball and the target ball were on the table;
- the log's frame has its origin at a corner of the playing area, x along the length.
Those assumptions, the unknown frame calibration and the robot's execution error all add to the
differences, so the numbers say "same ballpark or not", nothing finer.

Result (2026-11-15, default parameters): INCONCLUSIVE. The simulated rest position of the cue
ball is about 1.1 m (median) from the logged one, and the old analytic model is just as far
off (1.0 m on the shots without cushion contact), while the two models differ from each other
by only 0.2 m. So the mismatch comes from the log or from the assumptions above, not from one
physics model. Known weak points of the log: the old logger stored the last cue speed and offset
it had received (3.0 m/s and 0 if none), and the "final" position is whatever the old perception
pipeline reported for the white ball 15 s after the shot.

Follow-up (2026-11-16), after reading Luzian Hug's thesis: the ghost-ball aim and the meaning of
delta z used here are what the old system did, and the log's frame is consistent (the logged
pocket is the nearest real pocket for 146 of 150 shots). Fitting speed and tip height freely
per shot reproduces 86 % of the end positions within 25 cm, but the fitted values do not
correlate with the logged ones (r = 0.11 and 0.12), and no global scale or offset helps. So the
logged speed and offset say almost nothing about the outcome: either they are not what was
executed, or an unlogged horizontal cueing error dominates (the thesis: 0.25 mm of cue hit error
deflects the cue ball by several to tens of degrees). The thesis reports 0.24 m median error for
the old model on 25 selected shots and 0.1-0.3 m scatter between identical shots.
Do not use this log to judge or tune the physics.

Nap (2026-11-17): at the prior k_nap = 0.15 the nap moves the simulated rest positions by a median
of 0.10 m (p90 0.29 m), but the error against the log stays at 1.10-1.15 m in both nap directions
(the log frame does not say which end is baulk), so the log can neither confirm nor calibrate the
nap. That needs new tracked shots (slow shots across and along the table).

For reference the old analytic model (``analytic_norail_fwd`` in deepgreen
``catkin_ws/src/ui/src/simulator.py``, which ignores cushions) is evaluated on the same shots.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snooker_physics import BallParams, TableSpec  # noqa: E402
from snooker_physics import types as T  # noqa: E402
from snooker_physics.sim import BallSim  # noqa: E402

LOG = Path(__file__).resolve().parents[2] / "legacy" / "data" / "shot_log_2019.csv"
P = BallParams()
SPEC = TableSpec()
TIP_DOME_RADIUS = 0.02588  # legacy R_CUETIP
TIP_HALF_WIDTH = 5.0e-3  # legacy R_C
HEIGHT_BIAS = 5.25e-3  # legacy: the tip axis sits this far above centre at delta z = 0


def load_log():
    rows = []
    with LOG.open() as f:
        for row in csv.reader(f):
            if len(row) == 11 and not row[0].startswith("Timestamp"):
                rows.append([float(x) for x in row[1:]])
    data = np.array(rows)

    def to_ours(xy):
        """Log frame (mm, origin at a corner, x along the length) to ours (m, origin at the centre, y along the length)."""
        return np.stack([xy[:, 1] * 1e-3 - SPEC.width / 2, xy[:, 0] * 1e-3 - SPEC.length / 2], 1)

    return {
        "cue_speed": data[:, 0],
        "cue_start": to_ours(data[:, 1:3]),
        "cue_end": to_ours(data[:, 3:5]),
        "target": to_ours(data[:, 5:7]),
        "pocket": to_ours(data[:, 7:9]),
        "delta_z": data[:, 9],
    }


def contact_height(delta_z_mm):
    """Height of the contact point above the ball centre for the old system's 'delta z' setting."""
    axis = delta_z_mm * 1e-3 + HEIGHT_BIAS
    on_dome = np.abs(axis) * TIP_DOME_RADIUS / (P.R + TIP_DOME_RADIUS) < TIP_HALF_WIDTH
    return np.where(on_dome, axis * P.R / (P.R + TIP_DOME_RADIUS), axis - np.sign(axis) * TIP_HALF_WIDTH)


def legacy_analytic_end(v0, omega0, cue, target, pocket):
    """Cue-ball rest position from the old cushion-free analytic model (one shot)."""
    g, R, mu_s, mu_r, e_bb = P.g, P.R, P.mu_s, P.mu_r, P.e_bb
    alpha = np.arctan2(*(pocket - target)[::-1])
    aim = target - 2 * R * np.array([np.cos(alpha), np.sin(alpha)])
    beta = np.arctan2(*(aim - cue)[::-1])
    d1 = np.linalg.norm(aim - cue)
    vc0 = v0 - R * omega0
    d_slide = 2 * v0 * abs(vc0) / (7 * mu_s * g) - 0.5 * mu_s * g * (2 * abs(vc0) / (7 * mu_s * g)) ** 2
    if d1 <= d_slide:
        v_before = np.sqrt(max(v0**2 - 2 * mu_s * g * d1, 0.0))
        omega_before = omega0 + np.sign(vc0) * 2.5 / R * (v0 - v_before)
    else:
        v_before = np.sqrt(max((v0 - 2 / 7 * vc0) ** 2 - 2 * mu_r * g * (d1 - d_slide), 0.0))
        omega_before = v_before / R
    normal, tangent = np.array([np.cos(alpha), np.sin(alpha)]), np.array([-np.sin(alpha), np.cos(alpha)])
    v_after = v_before * (np.sin(beta - alpha) * tangent + (1 - e_bb) / 2 * np.cos(beta - alpha) * normal)
    slip = v_after - R * omega_before * np.array([np.cos(beta), np.sin(beta)])
    v_roll = v_after - 2 / 7 * slip
    return (
        aim
        + 2 / 7 * v_after * np.linalg.norm(slip) / (mu_s * g)
        - 2 * slip * np.linalg.norm(slip) / (49 * mu_s * g)
        + v_roll * np.linalg.norm(v_roll) / (2 * mu_r * g)
    )


def summarise(label, error):
    q = np.percentile(error, [25, 50, 75, 90])
    within = [np.mean(error < d) * 100 for d in (0.1, 0.25, 0.5)]
    print(
        f"{label:<34} median {q[1]:.3f} m  quartiles {q[0]:.3f}-{q[2]:.3f}  p90 {q[3]:.3f}"
        f"   within 10/25/50 cm: {within[0]:.0f}/{within[1]:.0f}/{within[2]:.0f} %"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k-nap", type=float, nargs="+", default=[0.1, P.k_nap, 0.2], help="nap strengths to compare")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    log = load_log()
    travelled = np.linalg.norm(log["cue_end"] - log["cue_start"], axis=1)
    inside = np.all(np.abs(log["cue_start"]) < [SPEC.width / 2, SPEC.length / 2], axis=1)
    valid = (travelled > 0.05) & inside
    print(f"{len(valid)} logged shots; {valid.sum()} used (cue ball moved more than 5 cm and started on the table)")
    log = {k: v[valid] for k, v in log.items()}
    n = int(valid.sum())

    to_pocket = log["pocket"] - log["target"]
    ghost = log["target"] - 2 * P.R * to_pocket / np.linalg.norm(to_pocket, axis=1, keepdims=True)
    aim = ghost - log["cue_start"]
    azimuth = np.arctan2(aim[:, 1], aim[:, 0])
    height = contact_height(log["delta_z"]) / P.R

    pos = np.zeros((n, T.NUM_BALLS, 2))
    pos[:, T.CUE_BALL] = log["cue_start"]
    pos[:, 1] = log["target"]
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[[T.CUE_BALL, 1]] = True

    def play(params, bb_model=T.BB_CLOSED_FORM):
        sim = BallSim(n, params=params, bb_model=bb_model, device="cpu")
        sim.reset(pos, on_table)
        sim.strike(speed=log["cue_speed"], azimuth=azimuth, height=height)
        return sim, sim.rollout()

    print("\nDistance between the simulated and the logged rest position of the cue ball (no nap):")
    models = {"closed-form": T.BB_CLOSED_FORM, "cloth term": T.BB_CLOTH_TERM, "Mathavan": T.BB_MATHAVAN}
    for name, bb_model in models.items():
        sim, result = play(BallParams(k_nap=0.0), bb_model)
        error = np.linalg.norm(result.pos[:, T.CUE_BALL] - log["cue_end"], axis=1)
        summarise(f"snooker_physics, ball-ball {name}", error)
        if bb_model == T.BB_CLOSED_FORM:
            hit = result.first_contact == 1
            cushions = np.array(
                [sum(e["a"] == 0 and e["type"] in ("cushion", "jaw") for e in sim.events(k)) for k in range(n)]
            )
            potted_target = (result.potted_mask & 2) != 0
            potted_cue = (result.potted_mask & 1) != 0
            miscue = (result.status & T.ST_MISCUE) != 0
            no_cushion = (cushions == 0) & hit & ~potted_cue
            new_error = error

    v_ball = (1 + P.e_tip) * log["cue_speed"] / (1 + P.m / P.m_cue + 2.5 * height**2)
    omega = 2.5 * v_ball * height / P.R
    legacy = np.array(
        [
            legacy_analytic_end(v_ball[k], omega[k], log["cue_start"][k], log["target"][k], log["pocket"][k])
            for k in range(n)
        ]
    )
    legacy_error = np.linalg.norm(legacy - log["cue_end"], axis=1)
    summarise("old analytic model (no cushions)", legacy_error)

    print(f"\nIn the simulation: cue ball hit the target in {hit.mean() * 100:.0f} % of shots, target potted in")
    print(
        f"{potted_target.mean() * 100:.0f} %, cue ball potted in {potted_cue.mean() * 100:.0f} %, miscues {miscue.sum()};"
    )
    print(f"the cue ball touched a cushion in {np.mean(cushions > 0) * 100:.0f} % of shots.")
    print(f"\nShots where the simulated cue ball touches no cushion ({no_cushion.sum()}):")
    summarise("snooker_physics, closed-form", new_error[no_cushion])
    summarise("old analytic model", legacy_error[no_cushion])

    # The nap. The log frame's x runs along the length, but whether it starts at the baulk end or
    # the top end cannot be told from the pockets (they are symmetric), so both nap directions run.
    print("\nWith the nap (closed-form ball-ball). 'moved' = how far the nap moves the simulated rest")
    print("position compared with no nap; 'error' = distance to the logged rest position.")
    base = play(BallParams(k_nap=0.0))[1].pos[:, T.CUE_BALL]
    for k_nap in args.k_nap:
        for sign, label in ((1.0, "nap +y"), (-1.0, "nap -y")):
            _, result = play(BallParams(k_nap=k_nap, nap_y=sign))
            end = result.pos[:, T.CUE_BALL]
            moved = np.linalg.norm(end - base, axis=1)
            error = np.linalg.norm(end - log["cue_end"], axis=1)
            print(f"k_nap {k_nap:.2f} {label}: moved median {np.median(moved):.3f} m, p90 {np.percentile(moved, 90):.3f} m")
            summarise("  error, all shots", error)
            summarise("  error, no-cushion shots", error[no_cushion])


if __name__ == "__main__":
    main()
