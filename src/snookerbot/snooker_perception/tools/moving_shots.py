"""Shots for the moving-ball camera test: true ball positions at every camera frame (snooker_physics BallSim).

    pixi run python src/snookerbot/snooker_perception/tools/moving_shots.py --out DIR/shots.npz
        [--systems atlas10:200 zedx:60] [--window 1.5]
    pixi run python src/snookerbot/snooker_perception/tools/moving_shots.py --out DIR/shots.npz --extend --systems ace2:106

Each shot is a random planning layout (render_sim.random_layouts: cue ball, the six colours, six reds)
struck at one of the target speeds and spins below, at the object ball it hits first. A shot is kept if,
within the window, the cue ball hits a ball and some ball hits a cushion, and nothing is potted in the
whole shot. Speeds are cue-ball speeds just after the strike; strike() takes the cue speed, so it is
scaled from a probe strike.

For each camera system (name:fps) the frames are at mid-exposure times t0 + k / fps from 50 ms before
the strike to the end of the window, t0 a random phase. Positions come from BallSim.advance, which moves
every ball exactly (closed form) to any time. Saved per shot k, in render order (labels): layout,
strike, launch state, events, rest positions, and per system s: t, pos, vel, state.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "snooker_physics"), str(Path(__file__).parent)]

from render_sim import random_layouts  # noqa: E402

from snooker_physics import types as T  # noqa: E402
from snooker_physics.sim import EVENT_NAMES, BallSim  # noqa: E402

EVENT_CODE = {v: k for k, v in EVENT_NAMES.items()}
CONTACTS = ("ball-ball", "cushion", "jaw")

# (cue-ball speed [m/s], side, height): tip offsets as fractions of R
SHOTS = [(1.0, 0.0, 0.3), (1.0, 0.3, 0.0), (3.0, 0.0, 0.0), (3.0, 0.0, -0.3), (5.4, 0.0, 0.0), (5.4, -0.25, 0.25)]
ELEVATION = np.radians(10.0)  # the lowest cue elevation of the reach study
PRE = 0.05  # frames before the strike [s]
RED_SLOTS = list(range(1, 16))
COLOUR_SLOT = {"yellow": 16, "green": 17, "brown": 18, "blue": 19, "pink": 20, "black": 21}


def physics_index(labels) -> np.ndarray:
    """BallSim slot of each render-order ball."""
    reds = iter(RED_SLOTS)
    return np.array([0 if lab == "cue" else next(reds) if lab == "red" else COLOUR_SLOT[lab] for lab in labels])


def new_sim(xy, idx) -> BallSim:
    pos = np.zeros((T.NUM_BALLS, 2))
    on = np.zeros(T.NUM_BALLS, bool)
    pos[idx], on[idx] = xy, True
    sim = BallSim(1, device="cpu")
    sim.reset(pos, on)
    return sim


def cue_speed_for(xy, idx, ball_speed, azimuth, side, height) -> float:
    sim = new_sim(xy, idx)
    sim.strike(1.0, azimuth, ELEVATION, side, height)
    return ball_speed / np.linalg.norm(sim.vel.numpy()[0, 0])


def try_shot(xy, labels, target, spec, window):
    """Strike at target; the summary dict if the shot qualifies, else None."""
    idx = physics_index(labels)
    ball_speed, side, height = spec
    d = xy[target] - xy[0]
    azimuth = float(np.arctan2(d[1], d[0]))
    v_cue = cue_speed_for(xy, idx, ball_speed, azimuth, side, height)
    sim = new_sim(xy, idx)
    sim.strike(v_cue, azimuth, ELEVATION, side, height)
    launch = dict(vel=sim.vel.numpy()[0, 0].copy(), omega=sim.omega.numpy()[0, 0].copy())
    res = sim.rollout()
    ev = sim.events(0)
    # rollout relaunches past the event cap; what can go wrong is an incomplete event log (the truth),
    # an event-loop flag, or a shot still moving at the end
    bad = T.ST_MISCUE | T.ST_LOG_OVERFLOW | T.ST_ZERO_TIME_CASCADE | T.ST_REFINE_CAP
    if res.potted_mask[0] or res.status[0] & bad or not res.status[0] & T.ST_AT_REST:
        return None
    early = [e for e in ev if e["time"] <= window]
    if not any(e["type"] == "ball-ball" and 0 in (e["a"], e["b"]) for e in early):
        return None
    if not any(e["type"] in ("cushion", "jaw") for e in early):
        return None
    return dict(strike=np.array([v_cue, azimuth, ELEVATION, side, height]), launch_vel=launch["vel"],
                launch_omega=launch["omega"], events=ev, rest=res.pos[0][idx], rest_time=float(res.time[0]))


def sample(xy, labels, strike, times) -> dict:
    """Positions, velocities and states of the render-order balls at the given times (seconds after the strike)."""
    idx = physics_index(labels)
    sim = new_sim(xy, idx)
    pos, vel, state = np.zeros((len(times), len(idx), 2)), np.zeros((len(times), len(idx), 2)), np.zeros((len(times), len(idx)), int)
    now, struck = 0.0, False
    for i in np.argsort(times):
        t = times[i]
        if t >= 0 and not struck:
            sim.strike(*strike)
            struck = True
        if t > now:
            sim.advance(t - now)
            now = t
        pos[i], vel[i], state[i] = sim.pos.numpy()[0, idx], sim.vel.numpy()[0, idx], sim.state.numpy()[0, idx]
    return dict(pos=pos, vel=vel, state=state)


def frame_times(rng, fps: float, window: float) -> np.ndarray:
    t0 = rng.uniform(0, 1 / fps) - PRE
    return t0 + np.arange(int((window - t0) * fps) + 1) / fps


def extend(path: Path, systems, seed: int):
    """Add camera systems to an existing shots file: the same shots, new frame times; other keys unchanged."""
    out = dict(np.load(path))
    rng = np.random.default_rng([seed, len(out)])
    for k in range(int(out["n_shots"])):
        xy, labels, strike = out[f"s{k}_xy"], list(out[f"s{k}_labels"]), out[f"s{k}_strike"]
        for name, fps in systems:
            t = frame_times(rng, fps, float(out["window"]))
            for q, v in sample(xy, labels, strike, t).items():
                out[f"s{k}_{name}_{q}"] = v
            out[f"s{k}_{name}_t"], out[f"s{k}_{name}_fps"] = t, fps
    out["systems"] = np.array(list(out["systems"]) + [s for s, _ in systems if s not in out["systems"]])
    np.savez(path, **out)
    print(f"added {[s for s, _ in systems]} to {path}; systems now {list(out['systems'])}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extend", action="store_true", help="add --systems to the existing --out file (same shots)")
    p.add_argument("--systems", nargs="+", default=["atlas10:200", "zedx:60"], help="name:fps of each camera system")
    p.add_argument("--window", type=float, default=1.5, help="frames up to this time after the strike [s]")
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    layouts = random_layouts(200, seed=args.seed)
    systems = [(s.split(":")[0], float(s.split(":")[1])) for s in args.systems]
    if args.extend:
        return extend(args.out, systems, args.seed)
    out, n = {}, 0
    for spec in SHOTS:
        for tries, (xy, labels) in enumerate(layouts):  # noqa: B007 -- tries is reported after the loop
            labels = list(labels)
            shot = try_shot(xy, labels, int(rng.integers(1, len(xy))), spec, args.window)
            if shot is not None:
                break
        else:
            raise RuntimeError(f"no qualifying shot for {spec}")
        key = f"s{n}"
        out[f"{key}_xy"], out[f"{key}_labels"] = xy, np.array(labels)
        out[f"{key}_strike"], out[f"{key}_rest"], out[f"{key}_rest_time"] = shot["strike"], shot["rest"], shot["rest_time"]
        out[f"{key}_launch_vel"], out[f"{key}_launch_omega"] = shot["launch_vel"], shot["launch_omega"]
        ev = shot["events"]
        out[f"{key}_events"] = np.array([(EVENT_CODE[e["type"]], e["a"], e["b"], e["time"]) for e in ev])
        out[f"{key}_event_names"] = np.array([e["type"] for e in ev])
        for name, fps in systems:
            t = frame_times(rng, fps, args.window)
            for k, v in sample(xy, labels, shot["strike"], t).items():
                out[f"{key}_{name}_{k}"] = v
            out[f"{key}_{name}_t"], out[f"{key}_{name}_fps"] = t, fps
        early = [e for e in ev if e["time"] <= args.window and e["type"] in CONTACTS]
        print(f"shot {n}: layout {tries}, cue ball {spec[0]} m/s (cue {shot['strike'][0]:.2f} m/s), side {spec[1]}, "
              f"height {spec[2]}; {len(early)} contacts in the window, first at {early[0]['time']:.3f} s; "
              f"rest after {shot['rest_time']:.1f} s", flush=True)
        n += 1
    out["n_shots"], out["systems"], out["window"] = n, np.array([s for s, _ in systems]), args.window
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
