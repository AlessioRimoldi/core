"""Run the cue test rig in Isaac Lab (Newton backend) with the ball simulator, check it, and time it.

    pixi run python src/snookerbot/snooker_physics/tools/run_rig_env.py --num-envs 16
    pixi run python src/snookerbot/snooker_physics/tools/run_rig_env.py --num-envs 4096 --steps 300

Every environment pushes its cue with a constant force: the cue strikes the cue ball once, the
shot is played out (fast-forward by default) and the episode ends. Checks: the ball speed the
cue-strike model predicts, the cue ball hits the red without a double hit (a double hit earns no
reward), and the ball poses in the Newton state follow the ball simulator. Reports the time per
environment step with and without the ball simulator's callbacks, and whether the CUDA-graph path
was used.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=120)
parser.add_argument("--real-time", action="store_true", help="play shots out step by step instead of fast-forward")
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--no-balls", action="store_true", help="same env without the ball simulator (for timing)")
parser.add_argument("--full-rack", action="store_true", help="all 22 balls; the shot goes into the blue, pink and pack")
parser.add_argument("--k-nap", type=float, default=None, help="nap strength in [0, 1) (default: the BallParams prior)")
args = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.app.sim_launcher import launch_simulation  # noqa: E402

from snooker_physics import types as T  # noqa: E402
from snooker_physics.isaac.rig_env import RigEnv, RigEnvCfg  # noqa: E402

cfg = RigEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.sim.device = args.device
cfg.fast_forward = not args.real_time
cfg.use_ball_physics = not args.no_balls
cfg.full_rack = args.full_rack

with launch_simulation(cfg, {"device": args.device}):
    env = RigEnv(cfg)
    if args.k_nap is not None:
        params = env.balls.params.numpy()
        params[:, T.P_K_NAP] = args.k_nap
        env.balls.set_params(params)  # validated (k_nap must stay below 1)
    env.reset()
    from isaaclab_newton.physics import NewtonManager

    n = args.num_envs
    p = env.balls.params.numpy()[0]
    action = torch.full((n, 1), 0.5, device=env.device)  # 10 N push
    finished, hits, speed_errors, pose_errors, step_times = 0, 0, [], [], []
    for step in range(args.steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        obs, reward, terminated, truncated, _ = env.step(action)
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        if args.no_balls:
            continue
        finished += int(terminated.sum())
        hits += int(reward.sum())
        # Checks, every few steps (they copy data to the host).
        if step % 5 == 0:
            vel = env.balls.vel.numpy()[:, T.CUE_BALL]
            moving = np.linalg.norm(vel, axis=1) > 0
            if args.real_time and moving.any():
                # Cue-ball speed at the strike: (1 + e) v_tip / (1 + m / m_cue) for a centre hit. While the
                # ball still slides (no event yet) its speed has dropped by mu_s g t since the strike.
                just_struck = moving & (env.balls.ev_count.numpy() == 0)
                if just_struck.any():
                    tip = np.linalg.norm(env.balls.tip_vel.numpy()[just_struck], axis=1)
                    expected = (1 + p[T.P_E_TIP]) * tip / (1 + p[T.P_M] / p[T.P_M_CUE])
                    t = env.balls.time.numpy()[just_struck]
                    at_strike = np.linalg.norm(vel[just_struck], axis=1) + p[T.P_MU_S] * p[T.P_G] * t
                    speed_errors += list(np.abs(at_strike / expected - 1))
            body_q = NewtonManager.get_state_0().body_q.numpy()
            ball_bodies = np.array(
                [i for i, name in enumerate(NewtonManager.get_model().body_label) if name.startswith("ball_")]
            ).reshape(n, T.NUM_BALLS)
            pos = env.balls.pos.numpy()
            on = env.balls.state.numpy() < T.POCKETED
            origin = env.coupling.table_origin.numpy()
            newton_xy = body_q[ball_bodies, :2] - origin[:, None, :2]
            pose_errors.append(np.abs(newton_xy - pos)[on].max())
    torch.cuda.synchronize()

    times = np.array(step_times[5:]) * 1e3
    path = "captured CUDA graph" if NewtonManager._graph is not None else "eager"
    balls = "off" if args.no_balls else ("real time" if args.real_time else "fast-forward")
    k_nap = env.balls.params.numpy()[0, T.P_K_NAP]
    print(f"envs {n}, {'full rack' if args.full_rack else 'two balls'}, ball physics {balls}, k_nap {k_nap}, physics path: {path}")
    print(f"env step: mean {times.mean():.2f} ms, p50 {np.median(times):.2f} ms, max {times.max():.2f} ms")
    if not args.no_balls:
        print(f"finished shots {finished}, of which the cue ball hit a ball: {hits}")
        print(f"ball poses in Newton vs ball simulator: max difference {max(pose_errors):.2e} m")
        if speed_errors:
            print(
                f"cue-ball speed after the strike vs closed form: max relative error {max(speed_errors):.2e} ({len(speed_errors)} strikes)"
            )
    env.close()

    # Checks (the process exits with an error if one fails).
    assert path == "captured CUDA graph" or args.device == "cpu", "the physics step did not run as a CUDA graph"
    if not args.no_balls:
        assert max(pose_errors) < 1e-6, "Newton's ball poses do not follow the ball simulator"
        if not args.real_time:
            assert finished > 0 and hits == finished, "shots did not finish, or missed the object ball"
        else:
            assert speed_errors and max(speed_errors) < 1e-9, "cue-ball speed after the strike does not match"
    print("all checks passed")
