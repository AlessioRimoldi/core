"""Throughput of whole-shot rollouts: shots per second against the number of environments.

    pixi run python src/snookerbot/snooker_physics/tools/benchmark.py --device cuda:0
    pixi run python src/snookerbot/snooker_physics/tools/benchmark.py --device cuda:0 --stepped 0.00833
    pixi run python src/snookerbot/snooker_physics/tools/benchmark.py --device cuda:0 --k-nap 0   # without the nap

Each environment plays one random shot from the start-of-frame layout (aimed at a random ball,
so many shots run into the pack) and is rolled out until every ball is at rest.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snooker_physics import BallParams, TableSpec, standard_layout  # noqa: E402
from snooker_physics import types as T  # noqa: E402
from snooker_physics.sim import BallSim  # noqa: E402

MODELS = {"closed-form": T.BB_CLOSED_FORM, "cloth-term": T.BB_CLOTH_TERM, "mathavan": T.BB_MATHAVAN}


def random_shots(n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    layout = standard_layout(TableSpec(), BallParams().R)
    aim = layout[rng.integers(1, T.NUM_BALLS, n)] - layout[T.CUE_BALL]
    offset, direction = rng.uniform(0.0, 0.45, n), rng.uniform(0, 2 * np.pi, n)
    return {
        "speed": rng.uniform(0.5, 4.5, n),
        "azimuth": np.arctan2(aim[:, 1], aim[:, 0]) + rng.normal(0, 0.03, n),
        "side": offset * np.cos(direction),
        "height": offset * np.sin(direction),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", type=int, nargs="+", default=[64, 256, 1024, 4096, 16384])
    parser.add_argument("--bb-model", choices=MODELS, default="closed-form")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--stepped", type=float, default=0.0, metavar="DT", help="advance in steps of DT seconds instead of rollouts"
    )
    parser.add_argument("--k-nap", type=float, default=BallParams().k_nap, help="nap strength (0: no nap)")
    args = parser.parse_args()
    args.params = BallParams(k_nap=args.k_nap)
    wp.config.log_level = wp.LOG_WARNING
    if args.stepped > 0:
        stepped(args)
        return

    BallSim(4, params=args.params, device=args.device, bb_model=MODELS[args.bb_model]).rollout()  # compile
    print(f"device {args.device}, ball-ball model {args.bb_model}, k_nap {args.k_nap}")
    print(f"{'envs':>7} {'shots/s':>10} {'events/s':>12} {'events/shot':>12} {'sim s/shot':>11} {'wall s':>8}")
    for n in args.envs:
        sim = BallSim(n, params=args.params, device=args.device, bb_model=MODELS[args.bb_model])
        best = float("inf")
        for repeat in range(args.repeats):
            sim.reset()
            sim.strike(**random_shots(n, seed=repeat))
            wp.synchronize()
            start = time.perf_counter()
            result = sim.rollout()
            wp.synchronize()
            elapsed = time.perf_counter() - start
            if elapsed < best:
                best, events, sim_time = elapsed, sim.ev_count.numpy().sum(), result.time.mean()
        print(f"{n:>7} {n / best:>10.0f} {events / best:>12.0f} {events / n:>12.1f} {sim_time:>11.2f} {best:>8.3f}")


def stepped(args):
    """Cost of advancing every table by a fixed step while its shot plays out (the robot-coupled case)."""
    dt = args.stepped
    print(
        f"device {args.device}, ball-ball model {args.bb_model}, k_nap {args.k_nap}, "
        f"steps of {dt * 1e3:.2f} ms until every table is at rest"
    )
    print(f"{'envs':>7} {'mean ms':>9} {'p50 ms':>8} {'max ms':>8} {'steps':>6} {'at rest ms':>11}")
    for n in args.envs:
        sim = BallSim(n, params=args.params, device=args.device, bb_model=MODELS[args.bb_model])
        sim.advance(dt)  # compile
        sim.strike(**random_shots(n, seed=0))
        times = []
        while True:
            wp.synchronize()
            start = time.perf_counter()
            sim.advance(dt)
            wp.synchronize()
            times.append(time.perf_counter() - start)
            if np.all(sim.status.numpy() & T.ST_AT_REST):
                break
        idle = []
        for _ in range(20):
            wp.synchronize()
            start = time.perf_counter()
            sim.advance(dt)
            wp.synchronize()
            idle.append(time.perf_counter() - start)
        t = np.array(times) * 1e3
        print(
            f"{n:>7} {t.mean():>9.2f} {np.median(t):>8.2f} {t.max():>8.2f} {len(t):>6} {np.median(idle) * 1e3:>11.3f}"
        )


if __name__ == "__main__":
    main()
