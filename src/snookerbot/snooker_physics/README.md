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
sim.strike(speed=2.0, azimuth=np.pi / 2, side=0.2, height=-0.1)   # cue-axis offsets / R; scalars or per env
result = sim.rollout()                           # run every shot until all balls are at rest
result.pos, result.potted_mask, result.first_contact, sim.events(env=0)
```

Next to a robot simulation, call `sim.strike_with_cue(tip_vel, cue_axis, contact)` when the tip
reaches the cue ball (afterwards `sim.recoil` is the impulse to apply to the cue) and
`sim.advance(dt)` every step. A shot advanced in steps ends where `rollout()` ends (see the
numerical notes for how closely).

`side` and `height` are offsets of the cue axis from the ball centre, as fractions of R (what the
robot commands); the tip's rounded dome touches the ball at R / (R + r_tip) of that (Alciatore TP
B-1), exactly as the Newton coupling's tip sweep does. `max_offset` caps the same cue-axis offset.

Parameters are checked when they are set (`BallSim(params=...)`, `sim.set_params(...)`): `k_nap` in
[0, 1), a nap direction when `k_nap` > 0, positive friction and spin decay, restitutions in [0, 1].

Frame: origin at the centre of the playing area, x across the width, +y from the baulk cushion to
the top cushion, z up. Ball 0 is the cue ball, 1-15 the reds, 16-21 yellow, green, brown, blue,
pink, black (`snooker_physics.BALL_NAMES`).

Perception error budget (how accurately ball positions must be known; plan in
`docs/snooker_ball_localisation_plan.md`):

```
pixi run python src/snookerbot/snooker_physics/tools/snooker_error_budget.py   # idealised table and physics, NumPy only (~2 min)
pixi run python src/snookerbot/snooker_physics/tools/error_budget_sim.py       # the same budget played in BallSim on the real table, with pocket error (~65 min on the laptop)
```

## Coupling to Newton and Isaac Lab

`coupling.py` connects a `BallSim` to a Newton simulation. In Newton the balls are kinematic
spheres without collision, welded to the world: the MuJoCo solver turns them into mocap bodies
with no degrees of freedom, and the coupling writes their transforms into `state.body_q`, which
is what renderers and cameras read. (As free-jointed kinematic bodies they would add 132
degrees of freedom per world and slow the solver about 17 times.) The cue-tip strike is detected
by sweeping the tip's rounded front (a sphere of radius `BallParams.r_tip`) against the cue ball,
so an off-centre cue touches the ball nearer its centre (Alciatore TP B-1); the reaction impulse
is applied to the cue body once.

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
pixi run python src/snookerbot/snooker_physics/tools/view_table.py [--render DIR]   # the table's USD model with the balls (RTX renderer)
```

**Shot outcomes.** With `sim.fast_forward[e] = 1` (default) a struck shot is rolled out to rest
within the step of the strike: `sim.shot_done`, `first_contact`, `potted_mask` and `pos` hold the
outcome at the next step, and no idle robot steps are simulated (unless the shot needs more than
`max_events_per_launch` events: it then finishes in real time). With 0 the balls move in real
time, for when cameras must see them. `sim.reset_envs(mask)` resets environments on the device.

The coupling arms one strike per shot: a later tip contact in the same shot (e.g. the cue's
follow-through) is applied but keeps the shot's clock, first contact and pots, and sets
`ST_DOUBLE_HIT` (a foul; the rig env gives no reward for it). `coupling.reset_tip(mask)` starts the
next attempt. Striking a potted or absent cue ball does nothing but set `ST_NO_CUE_BALL`.

## What is modelled

| Effect | Model | File |
|---|---|---|
| Motion on the cloth | sliding / rolling / spinning / stationary, closed form | `motion.py` |
| Nap | while rolling, a constant push along the nap on top of rolling resistance (the nap as a gentle slope): slow balls curve downstream and run further with the nap than against it. Exact closed form (particle on an incline with Coulomb friction, Wang 2014). `k_nap` = 0.15, a literature prior | `motion.py` |
| Event times | first root of a quartic by bracketing; ball-ball, cushion lines, jaw arcs, pocket capture circles. Curved (nap) paths: the quartic of the Taylor expansion with the contact distance widened by its error bound, refined on the exact path and polished by Newton on the exact gap | `roots.py`, `detect.py`, `step.py` |
| Ball-ball | `BB_CLOSED_FORM` (friction with stick cap, speed-dependent friction), `BB_CLOTH_TERM`, `BB_MATHAVAN` (Mathavan 2014, integrated) | `resolve.py` |
| Cushion | `CUSHION_MATHAVAN` (Mathavan 2010, 128 midpoint steps, speed-dependent restitution), `CUSHION_MIRROR` for debugging | `resolve.py` |
| Cue strike | one 3x3 impulse solve: speed, 3D spin, squirt, recoil, miscue (tip slip, offset, tip edge) | `cue_strike.py` |
| Event loop | one kernel thread per environment; whole shots and single steps share it; each ball caches its next event | `step.py` |
| Newton / Isaac Lab coupling | welded kinematic ball bodies, swept tip-dome strike (TP B-1), one-step recoil, CUDA-graph safe | `coupling.py`, `isaac/` |

Not modelled: balls leaving the bed, the nap while a ball slides, the side-spin x nap swerve,
table tilt, cushion compliance, contacts between the robot and the balls other than the tip
strike, the rules of the game, and friction from the bed during the cue strike (the bed is rigid
and frictionless while the tip is in contact, so a centre hit gets slightly faster with cue
elevation: 2.485 / 2.519 m/s at 0 / 15 degrees; check elevated shots against tracked ones, B7). (Table tilt and a side-spin x nap push have the same form as the
nap push, a constant force while rolling, so they would fit the same closed form.)

## Parameters

`params.py` holds every physical parameter with its starting value and status. The starting
values are the legacy ones (estimated from overhead-camera footage in 2019-20) where they exist
and literature values otherwise. The ball mass is the literature 0.1406 kg (the set weighs 140 g a
ball, 2026-11-23; the legacy 0.155 kg was wrong). Still to be measured on the real table: cushion nose height, cushion restitution and friction, the cue's
effective mass and end-mass, and spin decay.

The playing area in `table.py` is the official 3.569 x 1.778 m: the real table measures
3.568 x 1.786 m with a tape (2026-11-23). The jaws and pocket cut-outs are fitted to the legacy 3D
model of the real table (`legacy/table/models/snooker_table/snooker_table.dae`, local only) with
`tools/fit_table_mesh.py`, to 0.3 mm at the corner jaws and 0.5 mm at the middle jaws (`--plot`
draws both); check them against a top-down photo of a pocket. The model's own playing area is too
small (3.508 x 1.763 m, which the legacy engine also used) and its floor 33 mm too low. `POOLTOOL_SNOOKER_GENERIC` keeps pooltool's generic
table (used by the pooltool comparison).

`tools/convert_table_mesh.py` converts the same model to USD in the table frame, into
`snooker_table_description/usd/` (tracked with Git LFS); `tools/view_table.py` shows it. On the way
it fits the model to the real table: it stretches it between the pockets and the legs to the
official playing area, shortens the legs to the measured height (85.8 cm floor to cushion top), and
gives the bed a new cloth with the markings of `TableSpec`. `tools/fit_table_collision.py` fits the
collision primitives to the same fitted model.

The table's collision primitives (8 leg cylinders, a body box, 4 rail boxes, fitted around the same
model by `tools/fit_table_collision.py`) are in `snooker_table_description/config/collision.yaml`
and its URDF. `table_collision.add_table_colliders` adds them to a Newton world (`RigEnvCfg.table_colliders`).
They are in collision group -2, so they are never checked against each other. In the rig env (4,096 envs,
laptop) they slow the step from 17.7 to 58 ms with MuJoCo-Warp's contacts or Newton's pipeline alike, although
nothing collides with them and the GPU kernel time without CUDA graphs is the same with and without them
(about 56 ms): the step loses most of what graph capture gains. Cause not found yet; the rig is not
representative either (22 single-body ball articulations per world make forward kinematics about 3 ms per substep).

The nap strength `k_nap` (push = `k_nap * mu_r * g` along `nap_dir`, baulk to top) is a prior,
not a measurement. A slow plain ball rolled across the table to rest about 1.5 m away is reported
to curve 3-6 in downstream (R. Shepard, rec.sport.billiard, 1996). The model gives that drift
for `k_nap` 0.10-0.20 (drift ~ `k_nap` x distance / 2); the default is the midpoint, 0.15. The same
push makes a straight roll `1/(1 - k_nap)` longer with the nap and `1/(1 + k_nap)` shorter
against it (+18 % / -13 % at 0.15). Calibrate both effects from overhead-camera tracks of slow
shots across and along the table. `k_nap` must be below 1, or balls would never stop.

Pass an array of shape `(num_envs, NUM_PARAMS)` to `BallSim` to give every environment its own
parameter set (domain randomisation, or one calibration candidate per environment). The default
layout uses each environment's own R; the Newton coupling needs one R for all environments (its
ball spheres share a radius).

With the default tip, `mu_tip` never decides a miscue: the dome's edge (cue-axis offset 0.66 R) and
`max_offset` (0.70 R) come first, so tracked miscues cannot calibrate it.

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
ball-ball impacts and the level-cue strike to 1e-10 (spins to 1e-9); the Mathavan cushion model
to 0.1 % in velocity and 0.2 % in spin, both integrated with 4,000 steps;
two-ball shots to 0.1 mm. Known differences: pooltool scales ball-ball friction by `e` where we
use `(1 + e)/2`, and it separates colliding balls by 1 micrometre where we do not.

## Speed

Measured on 2026-11-17 in the project's Docker environment, on an RTX 4060 laptop GPU (whose
float64 rate is 1/64 of its float32 rate) and one core of its CPU. Training will run on a GH200,
which runs float64 at full rate; those numbers are still to be measured. The nap is on by
default (`k_nap` = 0.15); "no nap" is `k_nap` = 0.

**In Isaac Lab** (`tools/run_rig_env.py`, 4,096 envs, env step = 4 decimation x one 1/240 s
physics step of 2 solver substeps of 1/480 s, all in a captured CUDA graph), mean env step (max):

| Scene | Ball physics off | Real-time balls, no nap / nap | Fast-forward, no nap / nap |
|---|---|---|---|
| Two balls | 11.2 ms | - | 11.9 ms / 12.1 ms |
| Full rack, shot into the pack | 11.2 ms | 12.4 (28) / 15.2 (47) ms | 18.1 (60) / 34.0 (158) ms |

Fast-forward costs a whole shot's rollout in the step of the strike, and a launch lasts as long
as its longest shot, so its worst steps are long.

**Stand-alone** (`tools/benchmark.py`, one random shot per environment, about 55 events and 7 s
of table time each), no nap / nap:

| | GPU, 4,096 envs | GPU, 16,384 envs | one CPU core, 1,024 envs |
|---|---|---|---|
| Whole-shot rollouts, closed-form ball-ball | 15,300 / 4,000 shots/s | 21,500 / 5,600 shots/s | 8,200 / 3,000 shots/s |
| Stepped at 1/120 s (`--stepped`), mean per step | 1.4 / 5.2 ms | - | - |
| Stepped, all tables at rest | 0.08 ms | - | - |

The nap costs about 3.5x on this GPU and 2.5x on the CPU. (2026-12-15: testing a cushion segment's extent at
the located contact instead of on the widened search, which fixed balls going through cushions, costs
about 13 % of the nap rollout rate: 3,700 -> 3,200 shots/s at 4,096 envs on this machine.) The logged events per shot hardly
change; the cost is the closed-form motion of curving balls (a float64 Newton solve with exp and
log for every curving ball at every event, which this GPU runs slowly), their look-ahead
re-checks and the refinement of their contacts. Larger or smaller look-ahead budgets
(`NAP_SLACK_MAX` 1e-4 to 3e-2 m) do not help. Without the nap, the nap code paths cost about 5 %
(GPU) and 7 % (CPU).

The event count per shot is very uneven (median 26, maximum over 600), and a launch lasts as long
as its busiest table; each table also recomputes a different set of balls per event, which
diverges across the 32 threads of a GPU warp. A warp-per-table kernel (Warp tiles) would address
both; it has not been needed yet.

## Numerical notes

- After every contact the bodies separate at no less than 5 mm/s (`V_SEP_MIN`). This bounds the
  event rate when friction keeps pressing a ball against a cushion or another ball.
- A touching pair is an event only if it is closing; an exactly grazing contact is not an event.
- Nap paths. The closed form agrees with ODE integration to about 5e-13 m. A curving ball looks
  ahead only until its Taylor-expansion error bound (`b c t^3 / 6 v_min`, or `b t^2` near a stop)
  reaches 1 mm (`NAP_SLACK_MAX`), then re-checks. A candidate contact found with the widened
  distance is refined on the exact paths until the bound is below 1e-10 m (`NAP_TOL`), then
  polished by Newton on the exact gap, so contact times do not depend on where a search started
  (`test/test_nap.py` checks 80 random scenarios against ODE event location; a one-off run of
  the same check on 10,000 CPU and 2,000 GPU scenarios found no mismatch). The searches look for
  the crossing of a cushion's whole line or circle; whether the contact is on the segment or jaw
  arc itself is tested once it is located (testing it earlier dropped contacts of balls running
  along a cushion past a middle pocket). Slow curving balls make many glancing contacts, which
  amplify rounding: with the nap on, results of the same shot computed in different step sizes or
  cache modes differ by about 1e-10 to 1e-9 m (median). Rarely, with or without the nap, they
  differ by up to 1-2 mm (and CPU vs GPU likewise): a cushion impact with 128 integration steps is
  not smooth in its input in about 0.1-0.2 % of impacts (a 1e-15 change can move the rebound spin
  by up to 0.5 % of the speed), and the shots that follow amplify that. The outcomes (pots, first
  contact) did not change in the checks (2026-12-15), but finite-difference fits through cushion
  contacts should use more `cushion_steps`.
- A ball that starts inside a cushion (by any depth) and moves further in bounces at once.
- Exactly simultaneous contacts (a ball touching two others at the same instant) are resolved one
  after the other in a fixed order set by the ball indices, so such results depend on the
  numbering (a symmetric double hit sends the two balls off at 0.31 and 0.69 m/s).
- The Mathavan cushion integration is second order while a contact keeps sliding, first order
  when a slip stops during the impact. Worst-case error at 128 steps: 0.13 % of the speed in
  velocity and 0.46 % in surface speed on the test grid; 0.12 % in velocity and 0.63 % in spin x R
  over 3,000 random impacts (`cushion_steps` changes it).
