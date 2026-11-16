# snooker_physics

Batched, event-based physics for snooker balls, written as NVIDIA Warp kernels. Newton simulates
the robot and the cue; this package simulates the balls: closed-form motion on the cloth, exact
collision times, and impulse models for ball-ball, cushion and cue-tip impacts.

The core needs only Warp and NumPy (no Isaac), runs on CPU or GPU, and uses float64 throughout.
Design, model choices and the literature behind them: `~/.claude/plans/okay-before-doing-that-graceful-anchor.md`.

## Use

```python
import numpy as np
from snooker_physics.sim import BallSim

sim = BallSim(num_envs=4096, device="cuda:0")   # start-of-frame layout in every environment
sim.strike(speed=2.0, azimuth=np.pi / 2, side=0.2, height=-0.1)   # scalars or one value per env
result = sim.rollout()                           # run every shot until all balls are at rest
result.pos, result.potted_mask, result.first_contact, sim.events(env=0)
```

Next to a robot simulation, call `sim.strike_with_cue(tip_vel, cue_axis, contact)` when the tip
reaches the cue ball (afterwards `sim.recoil` is the impulse to apply to the cue) and
`sim.advance(dt)` every step. A shot advanced in steps ends where `rollout()` ends.

Frame: origin at the centre of the playing area, x across the width, +y from the baulk cushion to
the top cushion, z up. Ball 0 is the cue ball, 1-15 the reds, 16-21 yellow, green, brown, blue,
pink, black (`snooker_physics.BALL_NAMES`).

## Coupling to Newton and Isaac Lab

`coupling.py` connects a `BallSim` to a Newton simulation. In Newton the balls are kinematic
spheres without collision, welded to the world: the MuJoCo solver turns them into mocap bodies
with no degrees of freedom, and the coupling writes their transforms into `state.body_q`, which
is what renderers and cameras read. (As free-jointed kinematic bodies they would add 132
degrees of freedom per world and slow the solver about 17 times.) The cue-tip strike is detected
by sweeping the tip against the cue ball; the reaction impulse is applied to the cue body once.

Every coupling call is kernel launches only, with no transfer to the host, so it runs inside a
captured CUDA graph. Plain Newton:

```python
state_0.clear_forces()
coupling.apply_recoil(state_0, dt)
solver.step(state_0, state_1, control, contacts, dt)
coupling.step(state_1, dt)            # strike detection, ball motion, ball poses into the state
state_0, state_1 = state_1, state_0
```

In Isaac Lab (Newton backend), `coupling.substep` runs from `NewtonManager`'s state-force
callback before every solver substep and `write_ball_poses` from its post-step callback; both are
registered at `PhysicsEvent.PHYSICS_READY`, so they are part of Isaac Lab's captured physics graph.
`isaac/rig_env.py` is a minimal `DirectRLEnv` built this way on a test rig (the cue end-effector
fixed in the world, the cue on a sliding joint: `assets/cue_rig.urdf`, derived from the legacy
`end_effector.urdf`). The rig and balls are added to every Newton world with Isaac Lab's
per-world builder hook. It exists to test and time the integration; it is not the robot.

```
pixi run python src/snookerbot/snooker_physics/tools/run_rig_env.py --num-envs 64 [--real-time] [--full-rack] [--no-balls]
pixi run python src/snookerbot/snooker_physics/tools/view_shot.py [--full-rack] [--force 0.5]   # watch a shot in the Newton GL viewer
```

**Shot outcomes.** With `sim.fast_forward[e] = 1` (default) a struck shot is rolled out to rest
within the step of the strike: `sim.shot_done`, `first_contact`, `potted_mask` and `pos` hold the
outcome at the next step, and no idle robot steps are simulated. With 0 the balls move in real
time, for when cameras must see them. `sim.reset_envs(mask)` resets environments on the device.

## What is modelled

| Effect | Model | File |
|---|---|---|
| Motion on the cloth | sliding / rolling / spinning / stationary, closed form; heading-dependent rolling friction for the nap (off by default) | `motion.py` |
| Event times | first root of a quartic by bracketing; ball-ball, cushion lines, jaw arcs, pocket capture circles | `roots.py`, `detect.py` |
| Ball-ball | `BB_CLOSED_FORM` (friction with stick cap, speed-dependent friction), `BB_CLOTH_TERM`, `BB_MATHAVAN` (Mathavan 2014, integrated) | `resolve.py` |
| Cushion | `CUSHION_MATHAVAN` (Mathavan 2010, 128 midpoint steps, speed-dependent restitution), `CUSHION_MIRROR` for debugging | `resolve.py` |
| Cue strike | one 3x3 impulse solve: speed, 3D spin, squirt, recoil, miscue | `cue_strike.py` |
| Event loop | one kernel thread per environment; whole shots and single steps share it; each ball caches its next event | `step.py` |
| Newton / Isaac Lab coupling | welded kinematic ball bodies, swept tip strike, one-step recoil, CUDA-graph safe | `coupling.py`, `isaac/` |

Not modelled: balls leaving the bed, sideways nap drift, table tilt, cushion compliance, contacts
between the robot and the balls other than the tip strike, the rules of the game.

## Parameters

`params.py` holds every physical parameter with its starting value and status. The starting
values are the legacy ones (estimated from overhead-camera footage in 2019-20) where they exist
and literature values otherwise. Still to be measured on the real table: ball mass (the legacy
0.155 kg is probably wrong), cushion nose height, cushion restitution and friction, the cue's
effective mass and end-mass, spin decay, and the whole pocket geometry in `table.py` (pooltool's
generic snooker table for now).

Pass an array of shape `(num_envs, NUM_PARAMS)` to `BallSim` to give every environment its own
parameter set (domain randomisation, or one calibration candidate per environment).

## Tests

```
pixi run pytest                               # CPU
SNOOKER_TEST_DEVICE=cuda:0 pixi run pytest    # GPU
```

They check the closed forms against ODE integration, the root solver against a 60-digit
reference, the impact models against conservation laws and Alciatore's formulas (throw, the
30-degree rule, cue speed, spin and squirt), whole-shot invariants, and agreement with
[pooltool](https://github.com/ekiefl/pooltool).

The pooltool reference data lives in `test/fixtures/pooltool.npz`. It is generated in a separate
pixi environment, so pooltool is not needed to run the tests:

```
pixi run -e oracle python src/snookerbot/snooker_physics/tools/gen_pooltool_fixtures.py
```

Agreement with pooltool (GitHub main, commit pinned in `pyproject.toml`): motion, elastic
ball-ball impacts and the level-cue strike to 1e-10; the Mathavan cushion model to 0.1 %;
two-ball shots to 0.1 mm. Known differences: pooltool scales ball-ball friction by `e` where we
use `(1 + e)/2`, and it separates colliding balls by 1 micrometre where we do not.

## Speed

Measured on an RTX 4060 laptop GPU (whose float64 rate is a small fraction of its float32 rate)
and one core of its CPU. Training will run on a GH200, which runs float64 at full rate; those
numbers are still to be measured.

**In Isaac Lab** (`tools/run_rig_env.py`, 4,096 envs, env step = 4 decimation x 2 substeps of
1/240 s, all in a captured CUDA graph):

| Scene | Ball physics off | Real-time balls | Fast-forward |
|---|---|---|---|
| Two balls | 65.2 ms | 66.4 ms | 66.7 ms |
| Full rack, shot into the pack | 64.7 ms | 69.0 ms (max 156) | 96.5 ms (max 259) |

The rig's own step dominates. Fast-forward costs a whole shot's rollout in the step of the
strike, and a launch lasts as long as its longest shot, so its worst steps are long.

**Stand-alone** (`tools/benchmark.py`, one random shot per environment, about 55 events and 7 s
of table time each):

| | GPU, 4,096 envs | GPU, 16,384 envs | one CPU core |
|---|---|---|---|
| Whole-shot rollouts, closed-form ball-ball | 3,200 shots/s | 4,600 shots/s | 8,000 shots/s |
| Stepped at 1/120 s (`--stepped`), mean per step | 5.9 ms | 10.3 ms | - |
| Stepped, all tables at rest | 0.13 ms | 0.32 ms | - |

The event cache made stepping about 6 times cheaper and CPU rollouts faster, but GPU rollouts
about 2 times slower than the earlier full-scan kernel (6,000 shots/s): each table now
recomputes a different set of balls per event, which diverges across the 32 threads of a GPU
warp. The event count per shot is also very uneven (median 26, maximum over 600), and a launch
lasts as long as its busiest table. A warp-per-table kernel (Warp tiles) would address both; it
has not been needed yet.

## Numerical notes

- After every contact the bodies separate at no less than 5 mm/s (`V_SEP_MIN`). This bounds the
  event rate when friction keeps pressing a ball against a cushion or another ball.
- A touching pair is an event only if it is closing; an exactly grazing contact is not an event.
- The Mathavan cushion integration is second order while a contact keeps sliding, first order
  when a slip stops during the impact. Worst-case error at 128 steps: 0.13 % of the speed in
  velocity and 0.46 % in surface speed (`cushion_steps` changes it).
