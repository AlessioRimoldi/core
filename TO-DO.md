# TO-DO

Each step: **do** → **verify**. `- [ ]` is open; `- [x] ~~done~~` is done, with the date.

**Priority:** the SnookerBot first: M0, then M2, M4, M5 and M6. M1 is the `core_rl` refactor; it can be tested on the PAROL6 (simplest) or the SnookerBot.

**Arm:** the SnookerBot keeps the **UR3 (CB3)** for now. The UR7e and the power upgrade come later (M9). The repository is modular, so the upgrade should only swap components (arm type, control box, calibration, power), not break anything.

**Notes:**
- Design notes are in `docs/`. They are not committed until reviewed.
- Private material stays in `res/` (gitignored): the grant budget, the literature and the hardware deck.

## M0 — Repository hygiene (before committing the staged work)

- [x] ~~Unstage `snooker_perception/out/` (906 renders, 333 MB) and add `out/` to `.gitignore`~~ (2026-12-14)
- [ ] Stage `.gitignore`. The `out/` and `*_cache` rules are still unstaged, and the file has no final newline.
- [ ] Put `snookerbot_description/meshes/cb3_teach_pendant.dae` (1.8 MB) in Git LFS. The pre-commit hook rejects files over 500 KB.
- [ ] Stop tracking the 13 committed `__pycache__/*.pyc` files.
- [ ] Pre-commit `check-yaml` fails on the `!degrees` tag in `assembly.yaml`. Give the hook `args: [--unsafe]` (syntax check only) or exclude that file.
- [ ] README: a Git LFS note. Run `git lfs install` before cloning, or `git lfs pull` after, otherwise the table USD files are placeholders.
- [ ] Commit the staged work in the planned groups. Commit the fixes below as follow-up commits.
- [ ] Review `docs/`, then commit it.
  - Two copied plans don't match what this file used to say about them:
    - `docs/ball_physics_event_cache_plan.md` is the speed / CUDA-graph plan, not the full physics design. That design is now in the package README and `params.py`.
    - `docs/gt_tracking_student_project.md` is the student-project posting.
- → verify: `git status` is clean apart from `docs/`, and the pre-commit hooks pass.

## M1 — `core_rl` refactor (Isaac Lab + rsl_rl)

Status (2026-12-14): in progress, left as is for now.
- Rewritten: `assets.py`, `env.py`, `robot.py`.
- `train.py` is still the Brax version and imports deleted modules.

1. [ ] **Task folder** `core_rl/tasks/joint_tracking/` (one folder per task; delete the empty `tasks/mdp/`):
   ```
   joint_tracking/
   ├── __init__.py          # gym.register("Core-JointTracking-v0", ...)
   ├── env_cfg.py           # ManagerBasedRLEnvCfg + bind_robot(robot, articulation_cfg)
   ├── agent_cfg.py         # RslRlOnPolicyRunnerCfg (task-specific PPO hyperparams)
   └── mdp/
       ├── __init__.py      # re-exports isaaclab.envs.mdp + local terms
       ├── commands.py      # JointPositionCommand: random targets within URDF limits, resampled every N s
       └── rewards.py       # joint_target_error (L2 between q and the target)
   ```
   - Reuse the stock terms in `isaaclab.envs.mdp`: `joint_pos_rel`, `joint_vel_rel`, `generated_commands`, `last_action`, `JointPositionActionCfg`, `reset_joints_by_offset`, `time_out`, `action_rate_l2`, `joint_vel_l2`.
   - `tasks/__init__.py` imports each task package so registration runs.
   - → verify: 16 headless envs reset and step random actions for 100 steps. Obs = q, dq, target and last action (24). Action dim = 6.
2. **Algorithms**: keep the registry in `algorithms/__init__.py` and fix it.
   - [x] ~~Fix the syntax error on line 37~~ (the file parses, 2026-12-14)
   - [ ] Replace the Brax types (`MakePolicyFn`, `Params`, `Metrics`) with rsl_rl/torch equivalents.
   - [ ] Reduce the abstract interface to what PPO needs: `train`, `save`, `load`, `export`.
   - [ ] Add `algorithms/ppo.py`: `@register_algorithm("ppo")`, which wraps rsl_rl `OnPolicyRunner`.
   - → verify: `get_algorithm("ppo", ...)` builds a runner on the 16-env test env, and `ruff check src/common/rl` is clean.
3. [ ] **`train.py` rewrite**: argparse + `AppLauncher` first, then imports, then `resolve_robot` → `make_env` → `get_algorithm(args.algo)` → train → save → export.
   - MLflow: log params at start and the checkpoint and ONNX at the end. Per-iteration metrics go to rsl_rl's tensorboard logger for now.
   - `env.py`: `video_interval` defaults to 0, so `step % video_interval` divides by zero when a video folder is given.
   - → verify: `pixi run python -m core_rl.train --robot parol6 --task Core-JointTracking-v0 --algo ppo --num-envs 64 --max-iterations 5 --headless` finishes and writes a checkpoint.
4. [ ] **Config**: rewrite `config/defaults.yaml` with only the global keys (num_envs, seed, iterations, MLflow, export). The algorithm hyperparams live in the task's `agent_cfg.py`. Drop the Brax keys and `test.yaml`.
   - → verify: train.py reads every key and none are left unused.
5. [ ] **ONNX export**: the PPO wrapper's `export` uses `isaaclab_rl.rsl_rl.export_policy_as_onnx` (actor plus obs normalizer). The output is joint position targets, and PD runs in the hardware interface with the same gains. Document the action scale and offset. Delete the JAX `export_onnx.py`.
   - → verify: onnxruntime output matches the torch policy on 100 random obs (max abs diff < 1e-5).
6. [ ] **Real training run**: 4096 envs, with video.
   - → verify: mean joint error < 0.05 rad at the end of the episode, and the video shows the arm reaching its targets.
7. [ ] **Cleanup of code this refactor orphaned**: `callbacks/__init__.py` (Brax `progress_fn`), `modules/`, Brax docstrings in `mlflow_logger.py`, the Redis leftovers (`defaults.yaml`, the `redis` pip dependency, `redis-tools`) and the `package.xml` description. The committed `__pycache__/` is in M0.
   - → verify: `grep -riE 'brax|mjx|jax|flax' src/` returns nothing.
   - `scene.py` (MuJoCo URDF injection) is not used by Isaac. Leave it until scenes are needed.
8. [ ] **Docs**: rewrite README.md as the knowledge base. Use the old CLAUDE.md content (architecture, Backend pattern, PAROL6 protocol, file map), updated for Isaac Lab. Add the SnookerBot packages, which the README doesn't mention yet.
   - → verify: every command in the README runs as written.

### PAROL6 test robot (2026-12-14 review, checked in the container)

- [x] ~~Switch to Source-Robotics `parol6_description` v2.15.1 (`parol6_pneumatic.urdf`, joints `base_joint` … `wrist_3_joint`)~~ (staged)
- [ ] **Before running the real arm on the new URDF:** check each joint's zero and direction against the firmware.
  - `parol6_backend.cpp` converts rad ↔ steps with only a gear ratio: no per-joint sign and no offset (lines 27, 460–477).
  - The URDF changed from PCrnjak's `PAROL6.urdf` (L1–L6) to Source-Robotics. The old file is no longer on upstream `main`, so the two could not be compared.
  - Test at low speed, one joint at a time, with the e-stop in reach. Add signs and offsets to the backend if needed.
- [ ] `spawn_parol6.py:64` sends `default_joint_pos` (rad) through `set_effort_index`, as efforts (N·m).
  - Checked in Isaac: defaults of 0.5 rad (base) and 0.8 rad (wrist 3) push those joints 0.002 and 0.035 rad off; with zero defaults they hold.
  - The script also never moves the robot to its default pose.
  - Fix: `write_joint_state_to_sim(default pos, 0)` once after reset, then `set_position_index(value=default pos)` with zero effort.
- [ ] `parol6.launch.py:69` puts only the `arm` group in `<ros2_control>`. In the MuJoCo sim the fingers have no actuator and no mimic constraint: they slide freely within their 3.5 mm range. The `sim` finger gains are never used.
  - Decide: add the `gripper` group to ros2_control (sim PD, real pneumatic I/O) or fix the fingers in the sim URDF.

## M2 — SnookerBot robot model and hardware (`src/snookerbot/`)

The SnookerBot is one robot built from three parts, chained as:
**MiR base → aluminium frame (base plate + mount box + support plate) → UR3 (CB3) → cue end effector with the LinMot slider.**
Plan and reasoning: `docs/snookerbot_m2_plan.md`.

**Hardware interface (decided):**
- **One controller manager, three hardware components.** Each part gets its own `<ros2_control>` tag in the SnookerBot xacro:
  - `mir_base`: 2 wheel joints, velocity command. `snookerbot_hardware/MirSystem` over rosbridge, `is_async="true"`.
  - `ur3`: 6 joints. `ur_robot_driver/URPositionHardwareInterface` (apt), reused as is.
  - `linmot`: prismatic `cue_joint`, position + velocity commands. `snookerbot_hardware/LinmotSystem` over LinUDP, non-blocking.
- **Mock or real per part.** Each part can be `mock` (`mock_components/GenericSystem`) or `real`, so for example the real LinMot can run with the arm and base mocked.
- **Isaac (M3).** In `isaac` mode the xacro emits a single component covering all joints, for lockstep. The joint names stay the same, so the controller config stays the same too.
- **Rate.** 125 Hz on the real robot. The CB3 sends RTDE state every 8 ms, and the UR plugin's blocking `read()` paces the loop. The LinMot generates its stroke inside the drive. The MiR is async. (The UR7e runs at 500 Hz: M9.)
  - No second controller-manager process: controllers can't claim joints across processes.

**Packages:**
- **`snookerbot_description`:**
  - xacro files: `snookerbot.urdf.xacro`, `frame.xacro` (base plate, mount box, support plate, control boxes), `base_plate.xacro`, `mount_box.xacro`, `control_box.xacro`, `inverter.xacro`, `linmot_control_box.xacro`, `ur_arm.xacro` (`ur_type` arg), `cue_end_effector.xacro`. Still to come: `snookerbot.ros2_control.xacro`.
  - config files: `assembly.yaml` (mounts and masses), `cues.yaml`, `ur3_calibration.yaml`. Still to come: `rl_config.yaml`.
  - tools: `reach_map.py`, `camera_height.py`, `render_robot.py`, mesh converters.
  - CMake runs xacro at build time to install a plain `snookerbot.urdf` for Isaac Lab and `core_rl` (not yet).
- **`snookerbot_hardware`:** the `LinmotSystem` and `MirSystem` plugins, following the `parol6_hardware_interface` structure (`hardware_interface_type`).
- **`snookerbot_launch`:** the launch file and `controllers.yaml`.

0. **Skeleton + mock bringup**
   - [x] ~~Create `snookerbot_description`~~ (2026-11-20)
   - [ ] Create `snookerbot_hardware`.
   - [ ] Create `snookerbot_launch`.
   - [x] ~~Dockerfile apt packages for the UR~~ (2026-11-20): only `ros-jazzy-ur-robot-driver` is listed, and it pulls in the others (ur_description 3.6.1, ur_robot_driver 3.10.0; both installed in the container, 2026-12-14).
   - [x] ~~Generalise `fetch_robot_descriptions.sh` to fetch several repos~~ (2026-11-20): the repo list is in `scripts/robot_descriptions.json` (read with `jq`), and checkouts go to `thirdparty/robot_descriptions/<name>`.
   - [x] ~~Top-level xacro with MiR → frame → UR3 → cue~~ (2026-11-20; cue 2026-11-30). `launch/view.launch.py` shows it in RViz.
   - [ ] The ros2_control mock blocks (`snookerbot.ros2_control.xacro`).
   - [ ] Fixes from the 2026-12-14 review:
     - [ ] `frame.xacro:41`: the LinMot control box origin is hard-coded `0 0 0`.
       - It ignores `assembly.yaml` `linmot_control_box.on_base_plate` and the plate thickness `${t}`.
       - Checked: its joint is at z = 0, while the other boxes are at z = 0.015, so the box sits 15 mm into the plate.
     - [ ] Delete `urdf/test.xacro` (a scratch file, robot `bp_test`, installed with the package).
     - [ ] `fetch_robot_descriptions.sh`: delete the old layout's root `thirdparty/robot_descriptions/COLCON_IGNORE`. The host checkout still has it, and it would hide `mir100/` from colcon.
   - → verify: `xacro … | check_urdf` passes. RViz shows the MiR, frame, UR3 and cue. In mock mode all controllers spawn and the scaled JTC moves the arm.
     - [x] ~~`xacro` + `check_urdf` with the cue, for `ur_type:=ur3` and `ur7e`, in the container~~ (2026-12-14)
     - [ ] Controllers in mock mode.
1. **MiR base**
   - [x] ~~Fetch the MiR description (pinned SHA, sparse checkout, licence checked)~~ (2026-11-20), with these differences:
     - DFKI's ROS 2 branches are an unported 2021 stub, so it comes from the ROS 2 port `relffok/mir_robot` `humble-devel` @ `adbdc00` (BSD, DFKI 2018).
     - The fetch script deletes its `find_package(gazebo_ros)` line, because Gazebo Classic is not available on Jazzy.
     - The macro is called with no prefix, and the frame is mounted on the MiR's `surface` frame (the top plate).
   - [x] ~~MiR mass~~: 66.5 kg weighed (2026-12-02; mir_description says 78.2). The difference comes off `base_link`.
   - [ ] Confirm the robot is a MiR100.
   - [ ] `MirSystem`: rosbridge websocket + JSON client (library TBD, e.g. ixwebsocket + nlohmann_json).
     - `write`: wheel velocities → twist (wheel radius and separation from the URDF) → publish `/cmd_vel`.
     - `read`: MiR's wheel joint states, or `/odom`.
   - Docking and charging stay REST missions, outside ros2_control.
   - Note: diff_drive_controller turns twist into wheel speeds and we turn them back into a twist. It's simple but redundant. *(Confirm.)*
   - → verify: against a mocked rosbridge server, a 0.2 m/s command produces the expected JSON message.
   - → verify (real): drive at low speed with the e-stop in reach, and the odom matches the movement.
2. **UR3 (CB3) on the aluminium frame**
   - **Measure (user):**
     - [x] ~~Mount box size~~ (0.50 × 0.54 × 0.4335 m, 2026-11-23)
     - [x] ~~UR base on the support plate~~ (2026-12-01)
     - [x] ~~Masses: frame 29.83 kg, support plate 4.40 kg, CB3.1 box + pendant 16.04 kg, inverter 2.58 kg, LinMot box 5.14 kg~~ (2026-12-01; `docs/snookerbot_measurements.md`)
     - [ ] Confirm or measure `base_plate.on_mir`, `mount_box.on_base_plate` and `support_plate.on_frame`. They have no "measured" note in `assembly.yaml`.
   - **Do:**
     - [x] ~~A `mount_box` link: box visual, collision and inertia. Its top face is the frame `ur_base_mount`~~ (2026-11-20). Now part of `frame.xacro`.
     - [x] ~~The `ur_robot` macro with `ur_type:=ur3` and the legacy calibration as `kinematics_params`~~ (2026-11-20): `tf_prefix="ur_"`, calibration copied to `config/ur3_calibration.yaml`.
     - [ ] The `ur_robot_driver` hardware plugin.
     - [ ] Treat the box as collision geometry: the arm must not reach into it, and Isaac needs its mass on the base.
   - **On the robot:**
     - [ ] Read the PolyScope version on the About screen.
     - [ ] Upgrade to ≥ 3.14.3 by USB if needed. The serial `2018 33 …` is a CB3 UR3 (control box CB3.1).
     - [ ] Install the External Control URCap and set the PC's IP in it.
   - → verify: a JTC goal in mock mode. Then on the real arm at reduced speed: the JTC follows a small trajectory, and the pendant's speed slider scales it.
3. **LinMot cue**
   - [x] ~~`cue_end_effector.xacro`: stator, slider, prismatic `cue_joint` and the 12 cm cue~~ (2026-11-30)
     - The legacy shapes didn't match the current hardware. The photo `res/images/cue-attachment.jpeg` shows that the cue lies in the flange plane, not along `tool0` z.
     - The LinMot is identified (`docs/linmot_info.md`), and the stator is placed in the mount from the STLs.
     - The cue is the link `cue`, with the tip at its origin. Its catalogue is `config/cues.yaml` (`docs/cue_info.md`).
     - The slider (420 mm) and the 72 V supply are confirmed.
   - [x] ~~Rounded tip~~ (2026-12-01): assumed nickel dome, `cues.yaml` `tip.shape` (nickel or dime), drawn from a mesh.
     - The ball simulator uses the dome (Alciatore TP B-1) and counts a hit with the tip's edge as a miscue (`BallParams.r_tip`, `d_tip`).
   - [ ] `on_tool0`: measure the mount's turn about the flange. The offset is estimated from the STL.
   - [ ] Confirm the stroke limits (0–0.16 m).
   - [ ] `LinmotSystem` (C1250 drive, LinUDP V2, non-blocking UDP):
     - **Activation:** enable the drive, acknowledge errors, and check the homed bit. Homing stays manual in LinMot-Talk.
       - Note: the legacy driver already homes over LinUDP when the drive reports "not homed" (control-word bit 11, `initialiseDrive`). Decide whether `LinmotSystem` does the same, with the arm parked so the slider can move freely.
     - **Commands:** a change of the position target sends one VAI Go To Pos move. The velocity command is the profile speed; the acceleration comes from config. The drive generates the trapezoid itself, so PC loop jitter never reaches the stroke. No streaming mode.
     - **State:** actual position and velocity from the status reply.
   - → verify: a unit test shows the encoded packets match the legacy driver's bytes (`legacy/linmot/C1250-Driver.py`, local only). Then test against a mock UDP drive.
   - [ ] → verify (bench): the home offset. After homing, measure how far the slider's front end sticks out of the stator. It goes into `assembly.yaml` `slider.front_at_home` (14 mm assumed).
   - [ ] → verify (bench): the tip shape (nickel assumed).
     - Hold a nickel and a dime against the tip, and keep the closer one in `cues.yaml` `tip.shape` and `BallParams.r_tip`.
     - With a nickel dome our 10 mm tip reaches its edge at 0.47 R, just before the 0.5 R miscue limit. Alciatore recommends a dime for tips under 11 mm.
   - [ ] → verify (bench): N shots at a fixed speed.
     - Measure the impact speed with a high-rate capture on the drive (the LinMot-Talk oscilloscope). The 125 Hz status replies are too coarse at 4.5 m/s.
     - Measure the cue-ball speed with the overhead camera, and report the spread.
     - Choose the standoff so the cue reaches the ball at constant speed. The acceleration distance is v²/2a, about 46 mm at 4.5 m/s and 220 m/s².
4. [ ] **Bringup**: `snookerbot_launch` with per-part `*_hardware:=mock|real`, running at 125 Hz.
   - It starts robot_state_publisher and `ros2_control_node`. When the UR is real, it also starts the UR helper nodes (dashboard client, controller stopper).
   - Controllers:
     - `joint_state_broadcaster`;
     - `scaled_joint_trajectory_controller`, `speed_scaling_state_broadcaster` and `io_and_status_controller` for the UR;
     - `diff_drive_controller` for the MiR;
     - a forward command controller for the cue (position + velocity).
   - `view.launch.py` and the bringup take a `ur_type` argument (default `ur3`), so M9 is a launch argument.
   - → verify: a mixed setup starts (real LinMot, the rest mocked), and `/joint_states` contains every joint.
5. [ ] **Sim model for `core_rl` and Isaac Lab**
   - Install the URDF generated at build time.
   - Write `rl_config.yaml` with the groups `base` (wheels), `arm` and `cue`.
   - Fix the MiR casters in the sim variant (a xacro arg), so every movable joint belongs to a group.
   - → verify: `resolve_robot("snookerbot")` validates, and Isaac Lab loads the articulation.
6. **Robot–table collisions**
   - [x] ~~`snooker_table_description`: 13 primitives in `config/collision.yaml`~~ (2026-11-22): 8 leg cylinders, body box, 4 rail boxes, fitted around the legacy 3D model by `snooker_physics/tools/fit_table_collision.py`. Every vertex is covered.
   - [x] ~~A URDF (`urdf/snooker_table.urdf.xacro`)~~ (2026-11-22)
   - [x] ~~`table_collision.add_table_colliders` for Newton worlds (`RigEnvCfg.table_colliders`, off by default)~~ (2026-11-22)
   - [ ] Detection in training: a contact sensor or penalty.
     - In the rig env the colliders slow the step from 17.7 to 58 ms (4,096 envs), but not through collision work: the GPU kernel time is unchanged, and the step loses its CUDA-graph speed-up.
     - Find out why, and measure again in the real robot env.
     - Option: a distance check of the robot's link capsules against the primitives (plus self-collision pairs) in one Warp kernel per step. It gives a distance margin, detects without a physical response, and shares its logic with the real-robot monitor.
   - [ ] On the real robot: a runtime monitor (forward kinematics against the primitives, with a margin that covers the table-pose error), plus a UR safety plane just above the bed for the TCP at the cue tip.

## M3 — ros2_control ↔ Isaac Lab (lockstep `IsaacBackend`)

1. [ ] **Transport**: ZeroMQ REQ/REP with flat float arrays (cppzmq / pyzmq). Each request carries commands, steps once and returns the state. *(Confirm the choice.)*
   - → verify: round-trip latency < 1 ms on localhost.
2. [ ] **Sim server** `core_rl/sim_server.py`: starts Isaac Lab with the same `make_articulation_cfg` and serves step requests. Cameras publish to ROS from here through rclpy.
   - Open question: can `/opt/ros/jazzy` rclpy be imported from the pixi Python 3.12? Check this first.
   - → verify: a standalone Python client steps the server and joint positions change.
3. [ ] **`common::IsaacBackend`** in `src/common/backend/`: implements `Backend` (`write` sends, `step` blocks for the reply, `read` returns the cached state). Selected with `hardware_interface_type: isaac`.
   - → verify (PAROL6): `example_trajectory.py` runs against Isaac and `/joint_states` tracks the waypoints.
   - → verify (SnookerBot): `teleop_twist_keyboard` drives the base in Isaac and the odom matches the sim pose.
   - SnookerBot: in `isaac` mode the xacro emits one `<ros2_control>` component covering all joints (base, arm, cue), so a single request steps the whole robot. The controller config stays the same as on the real robot.
4. [ ] **Policy eval loop**: run the M1 ONNX policy through ros2_control against Isaac.
   - → verify: the behaviour matches the training eval (same joint error, ±10%).

## M4 — Snooker ball physics (`src/snookerbot/snooker_physics`, Warp kernels)

Design, model choices and parameters with provenance: the package `README.md` and `params.py`. The speed plan for the event cache and CUDA graph: `docs/ball_physics_event_cache_plan.md`.

1. [x] ~~**B1 Skeleton**: package, parameters with provenance, table geometry, pytest, pooltool `oracle` pixi env~~ (2026-11-15)
2. [x] ~~**B2 Motion and detection**: closed forms match SciPy ODE integration; root solver matches a 60-digit reference~~
3. [x] ~~**B3 Event loop and resolvers**: `advance` kernel; ball-ball (3 models), Mathavan cushion, pockets~~
4. [x] ~~**B4 Cue strike and shot API**: 3x3 impulse solve, `rollout`, event log and summary~~
5. [x] ~~**B5 Batch and speed**: per-env parameters, torch views, `tools/benchmark.py`~~ (laptop)
   - → verify: `pixi run pytest` and `SNOOKER_TEST_DEVICE=cuda:0 pixi run pytest` in the container. On 2026-12-14: 118 passed + 2 skipped on the CPU, 120 passed on the GPU.
6. [x] ~~**B6 Newton / Isaac Lab coupling** on a test rig~~ (2026-11-16): `coupling.py`, `isaac/rig_env.py`, `tools/run_rig_env.py`.
   - Event cache in the kernel, no host transfers, runs inside Isaac Lab's captured CUDA graph (state-force + post-step callbacks), fast-forward or real-time shots, device-side env reset.
   - Balls are kinematic bodies welded to the world (MuJoCo mocap, no DOFs).
   - → verify: `run_rig_env.py --num-envs 64 [--real-time] [--full-rack]` prints "all checks passed".
   - [ ] On the SnookerBot: needs the sim model from M2.5 (M3 only to run it through ros2_control). See M8.
7. **B7 After real data**
   - [x] ~~Nap drift~~ (2026-11-17): while rolling, a constant push `k_nap * mu_r * g` along the nap (the nap as a gentle slope), exact closed form (Wang 2014).
     - Curved paths use a Taylor expansion with an error bound, refined on the exact path and Newton-polished.
     - Default `k_nap` = 0.15 is a literature prior (Shepard: 3–6 in drift across the table).
     - → verify: `test/test_nap.py` and the nap tests in `test_motion.py` (ODE references); `run_rig_env.py` passes with the nap on.
     - Cost on the laptop: about 3.5x per GPU rollout, 2.5x on the CPU (README, Speed).
   - [ ] Calibrate `k_nap` from overhead tracks (M5) of slow shots across the table (drift) and along it.
     - At 0.15 the model predicts +18 % distance with the nap and −13 % against it.
     - The legacy log cannot do it (`tools/compare_legacy_log.py`).
   - [ ] The side-spin × nap swerve (coaching sources: right-hand side drifts to the same side of the table up and down it) and table tilt. Both are a constant push while rolling, so they fit the same closed form.
   - [ ] Calibration tooling, foul detection, rules layer.
8. [ ] **Speed on the GH200** (one measurement covers B5, B6 and the nap cost): `tools/benchmark.py`, `run_rig_env.py`.
9. **Fixes from the 2026-12-14 review** (each reproduced in the container; scripts in the review session's scratchpad):
   - [ ] **Miscue with balls still moving leaves a stale event cache.**
     - The strike resets the shot clock before the miscue test, but only the success path sets `cache_valid = 0`.
     - Reproduced: a red rolling at 1.5 m/s goes 674 mm through the top cushion (686 mm with the nap). The cushion event fires at 1.224 s instead of 0.724 s.
     - Affects real-time mode and `BallSim.strike` while balls move.
     - Fix: move `cache_valid[e] = 0` into the shot-start block (`cue_strike.py`, after line 116).
     - Test: that scenario. Assert `cache_valid == 0` after a miscue, that the red never passes the cushion, and that the event time is right.
   - [ ] **Status flags carry into the next shot.**
     - `strike` clears only MISCUE | AT_REST (`cue_strike.py:100`).
     - Reproduced: after a 368-event break, a 20-event second shot still reports LOG_OVERFLOW.
     - Fix: clear the per-shot flags at shot start. `advance` stays as is, because flags must survive across one shot's launches.
     - Test: preset LOG_OVERFLOW | REFINE_CAP | ZERO_TIME_CASCADE, strike, roll out, assert `status == AT_REST`.
   - [ ] **Real-time strikes lag one substep in Isaac's call order.**
     - Isaac calls the callback with the state at t_{k-1}, before the solver step (`substep`). The struck ball gets a budget of dt·(1−s) where (2−s)·dt is needed.
     - Reproduced at Warp level, Isaac not launched: the ball ends 2.3 / 4.9 / 7.5 mm behind at tip speeds of 1 / 2 / 3 m/s. Fast-forward mode is unaffected.
     - Fix: an `ahead` argument to `_detect_strike` (0 from `step`, 1 from `substep`): `budget = dt*(1 + ahead - s)`, and sweep from `c - ahead*dt*vel`.
     - Test: in `test_coupling.py`, the shot clock after the strike equals t_k − t* for both call orders.
   - [ ] **Weak tests:**
     - `test_resolve.py:92` ("balls separate afterwards") still passes with the closed-form resolver replaced by a no-op. Assert `sep == max(e·v_n0, V_SEP_MIN)` to 1e-12.
     - `test_sim.py:81` energy tolerance (1e-4 J) is 57–114× what `V_SEP_MIN` adds per contact; a 10× `V_SEP_MIN` mutation passes. Use (events in the step) × m·V²/2 + 1e-12.
     - Optional: a deterministic test for a ball stopping in a moving ball's path. The random test at `test_sim.py:273` does catch that regression, but only when it leaves an overlap.
   - [ ] **README:**
     - Speed section: the solver substep is 1/480 s (1/240 s physics step × 2 substeps), not 1/240 s.
     - Align the stated tolerances with the tests (strike spin 1e-9, cushion spin 0.2 %, no-nap agreement 1e-9 m).

Open points from B1–B5:
- [x] ~~Ball mass~~ (2026-11-23): 140 g a ball, cue ball included; `params.py` uses the literature 0.1406 kg.
- [ ] Ball diameter: measured 52.24 mm; the official 52.5 mm stays until it is measured again.
- [ ] Measure on the real table: the cushion nose height.
- [ ] Measure the cue's end-mass (squirt; see `params.py`). The effective axial mass is slider + cue = 0.351 kg (`docs/cue_info.md`).
- [x] ~~Playing area~~ (2026-11-23): the official 3.569 x 1.778 m (a tape measures 3.568 x 1.786 m).
  - The 3D model's own 3.508 x 1.763 m (used by the legacy engine) was too small.
  - The USD and the collision primitives are stretched to the official size, with the legs shortened to the measured 85.8 cm floor to cushion top.
- Table geometry: `table.py` uses the legacy 3D model of the real table for the pockets, fitted with `tools/fit_table_mesh.py`.
  - The jaws are fitted to 0.3 mm at the corners and 0.5 mm at the middles. The pooltool comparison keeps `POOLTOOL_SNOOKER_GENERIC`.
  - [ ] Check on the table: a top-down photo of one corner and one middle pocket, with a ruler in the frame, to compare against the jaws.
- [ ] The Mathavan ball-ball model runs the published 1000-step scheme; a reduced-step version is untested.
- [ ] Record new shots with full trajectories (M5). The 2019–22 shot log (`legacy/data/shot_log_2019.csv`) cannot validate the physics: its logged speed and tip offset do not explain the outcomes (`tools/compare_legacy_log.py`).

## M5 — Ground-truth ball tracking (overhead cameras)

The ground truth gives ball positions and trajectories after a shot. It serves three purposes:
1. B7 parameter calibration.
2. Checking the on-board table-state pipeline (M6).
3. Measuring shot repeatability.

The student project: `docs/gt_tracking_student_project.md`. Chosen hardware and prices: `res/budget.md`; options and sizing: `res/budget_details.md`.

**Decided (2026-11-23, updated 2026-12-04):**
- **Frame:** the `snooker_physics` table frame. The origin is the centre of the playing area, x across, y from baulk to top, z up, z = 0 at the bed.
  - It is realised from the table itself, in the ground-truth images: balls frozen against all four cushions. Simulated error: 0.23 mm median, 0.30 mm at the worst point.
  - Not the charging station: a yaw error times the lever arm gives 4–22 mm.
  - Not robot-relative: that frame moves with every shot.
- **The on-board pipeline shares the frame's definition, not its realisation.** It localises the table (cushions, pockets) with its own sensors. Comparison metrics:
  - (i) balls in the table frame;
  - (ii) balls relative to the robot, through the robot pose the ground truth tracks;
  - (iii) distances between balls.
- **Sensor:** two overhead global-shutter colour cameras, not lidar.
  - Chosen (user, 2026-12-04): Basler ace 2 R a2A2448-105g5cBAS (5 MP, 106 fps, $899 each) with Edmund #89-410 3.5 mm f/2 lenses.
  - It replaced the LUCID Atlas10 (200 fps, chosen 2026-11-23), which renders showed no more accurate.
  - In the Cramér–Rao study, a 40 Hz lidar is 10–30x worse per shot.
  - At ball height, a lidar's scan plane must fit an 11.5 mm window above the rail.
- **Rig:**
  - Two of the lab's Manfrotto 161MK2B tripods on the long side the robot uses least, each with a boom of about 1.5 m to the centre line (`res/budget_details.md`, Mounting).
  - Cameras 1.75–1.90 m above the playing area (measured 2026-11-23). The table light runs across the table over the middle pockets, and an air duct limits one side.
  - Each camera covers half the table: 1.37–1.49 mm/px. The 3.5 mm lens is needed so the cameras also see the robot's top surface, 0.4–0.6 m outside the table on any side.
  - The rail tags go on the side rails only.
  - The ground truth and the robot PC share a clock, through PTP or a trigger line. Camera A triggers camera B over a cable, and the LinMot strike signal goes into camera A.
- **Repeatability is measured on the launch state, not on end positions.** The launch state is speed, direction and spin from the first 0.2–0.5 s. In simulation, 1 % speed noise plus about 1 mm of tip noise already gives 97–454 mm of end-position scatter.

1. **Hardware**
   - [ ] Settle the open checks first (`res/budget_details.md`, Check before ordering):
     - the D600 boom's reach in front of its mount, and the tripod footprint on the robot's side;
     - lens focus at 1.8 m with the Basler's IR-cut filter, the lens spacer, and the MTF at 2.74 µm pixels;
     - whether the onboard 10GbE links at 5G with 16 kB jumbo frames;
     - the Dell T2's slots for the GPU and the two camera cards, its three M.2 slots, and two 3.5" bays for 20 TB drives;
     - how far the robot's box (top 0.50 x 0.54 m, at bed level) stands from the table when shooting: at most 0.10–0.25 m, or its tags leave the view;
     - the light: the user expects the room lights to be enough; confirm no flicker at 106 fps in the first stream test.
   - [ ] Order option A, the tripod booms and the workstation in `res/budget.md` (grant).
     - The workstation records, trains and stores: a Dell Pro Max Tower T2 with an RTX PRO 6000 Blackwell 96 GB, two Basler 1-port 10GigE cards for the cameras, one 4 TB recording SSD.
     - No NAS. Each shot is processed between shots: detections, per-frame camera poses, ball crops and 1 fps full frames go to two 8 TB SSDs in the workstation.
     - Raw images are kept only for ~100 commissioning shots, on two mirrored 20 TB hard drives in the same machine. Processed shots and rosbags are backed up to ETH storage.
   - → verify:
     - Both cameras stream at 106 fps for 60 s with no dropped frames, exposure at or below 0.3 ms and timestamps on the shared clock.
     - A 31 s recording, streamed to the NVMe drive, completes with no dropped frames.
     - The two cameras' exposures line up within 10 µs.
2. [ ] **Intrinsics**: a ChArUco calibration for each camera, with the lens focus and iris locked.
   - → verify: rms reprojection error below 0.2 px on held-out board views.
3. [ ] **Table frame**
   - Freeze balls against all four cushions: at least 6 per long cushion and 4 per short one.
   - A rectangle fit gives the table frame, the playing-area size and the cushion straightness.
   - Record the rail-tag coordinates in that frame.
   - → verify:
     - The line-fit residual is below 0.5 mm per cushion.
     - The fitted size matches a tape measure within 1 mm. If it differs from 3.569 x 1.778 m, update `table.py`.
     - After the rig is moved, the tag coordinates agree within 0.3 mm.
4. [ ] **Detection**
   - Camera pose in every frame from the rail tags.
   - Colour segmentation and a sub-pixel circle fit.
   - Intersect the ray with the plane z = R, and correct the sphere eccentricity.
   - Identities from colour. Reds are associated by tracking.
   - Merge the two cameras in the overlap.
   - → verify:
     - A ball placed at 10 or more known positions is found within 1 mm.
     - Static noise is at most 0.3 mm.
     - The two cameras agree within 0.5 mm in the overlap.
5. [ ] **Trajectory fit**: fit `BallSim`, one candidate per env, to each shot's tracks: launch state and event times (`snooker_perception/launch_fit.py`). Later, the joint multi-shot fit for B7.
   - → verify:
     - On simulated tracks with the camera noise model, the fit recovers the launch state and parameters within the study's Cramér–Rao bounds.
     - On real shots, the residuals are white, with σ close to the static noise.
6. [ ] **Robot pose in the table frame**: put AprilTags (at least 100 mm) on the robot's top surface, on the table-facing side of the UR3 base, at least 0.4 m apart. The cue end effector is too small for markers.
   - → verify: on a parked robot, the pose repeats within 1 mm and 0.05°.
7. [ ] **On-board comparison tool**: compute metrics (i)–(iii), time-aligned on the shared clock.
   - → verify: fed ground-truth inputs plus known perturbations, it reports those perturbations.
8. [ ] **Repeatability protocol**: N identical commanded shots. Report the launch-state spread (speed %, direction °, spin) separately from the spread of the base pose.
   - → verify: the measurement noise on the launch state (from step 5) is below 1/3 of the measured spread.

## M6 — On-board perception (`src/snookerbot/snooker_perception`)

One colour camera on the cue does both jobs:
- **Planning:** mapping all balls. Target σ 1 mm per axis; the limit is 3.3 mm (≤ 2 % misclassified shots).
- **Aiming:** the cue ball and the target, to 0.1 mm across the shot line.

Plan and results: `docs/snooker_ball_localisation_plan.md`; targets: `docs/error-budget.md`.

1. [x] ~~**Simulation study and pipeline**~~ (2026-11-25 to 11-28)
   - Parts catalogue (`--sensor/--lens`), camera and sensor models, tags, detection (silhouette-cone fit), table-edge localisation, bundle adjustment of the arm moves.
   - Analytic Monte Carlo and Isaac Lab RTX renders (`tools/render_sim.py`, `tools/eval_sim.py`).
   - Results (rendered):
     - Aiming: 96 % within 0.14 mm (aiming station + bundle adjustment).
     - Planning: within 3.3 mm in 97 % of layouts, but only 42 % reach 1 mm.
2. [x] ~~**Camera choice**: Sony IMX540 colour (Alvium 1800 U-2460c) + Kowa LM8FC24M (8.5 mm)~~ (2026-11-27)
3. [ ] **Fixes from the 2026-12-14 review** (reproduced in the container unless noted):
   - [ ] `tools/eval_sim.py:773`: `next()` ignores the station pose, so a view where only the station solve succeeds raises `StopIteration` and stops the run. Reproduced with tags and single-view edges forced to fail.
   - [ ] `tools/eval_sim.py:771`: a unit with a single view has no station pose, so it raises `KeyError: 'edges, station'`.
     - Reproduced on 4 planning renders.
     - It also happens with `--baseline` overhead renders, which group 4 eyes as 3 + 1.
   - [ ] `localisation.py:338`: the early return gives the latest rotation with the *starting* position and leaves `refine.last_cov` unset or stale.
     - Reproduced: the rotation moved 0.010° while the position stayed at the start.
     - `localise` (line 417) then reads stale sigmas, or raises `AttributeError`.
   - [ ] `test/test_detection.py:29` only passes because the 200 angles are random. With evenly spaced angles the mean ray lies on the axis (deviation 3e-16), so the assertion fails. Rewrite or delete it.
   - [ ] `tools/eval_sim.py:1180`: `--f-number` defaults to 8 instead of the f-number saved with each render.
     - ZED X renders raise `ValueError` (the lens is fixed at f/2.2).
     - Renders made at f/2.8 are evaluated at f/8.
   - [ ] `tools/eval_sim.py:654`: the focal length 3102 px is hard-coded; use `cam.f_px`. (Read, not run.)
   - [ ] `sensor.py`: `illumination()` and `expose(falloff=)` are never called, so no evaluation includes lens fall-off. Apply it, or drop it from the README. (Read, not run.)
4. [ ] **Packaging**
   - `package.xml`: add `exec_depend` on `snooker_physics` and the Python libraries (cv2, scipy, yaml, trimesh, warp).
   - `camera.py` finds `config/` through the source tree, which only works with `--symlink-install`. Use the package share directory.
   - The table mesh `models/snooker_table/snooker_table.glb` (`table_model.py:22`) is not in the repository.
     - It comes from `docker/data/models`, generated from the gitignored legacy DAE.
     - Ship it with `snooker_table_description` (LFS), or generate it from the tracked USD.
   - Add the perception tests to `[tool.pytest.ini_options] testpaths`. Today `pixi run pytest` collects 120 tests, none from perception. Add `snooker_perception` to ruff `known-first-party`.
   - → verify: a fresh clone with a non-symlink build runs `pixi run pytest` and `eval_sim.py check`.
5. [ ] **Aiming**
   - Kalman fusion of the routes (apparent size, bundle adjustment, table pose): inflate the table-route sigmas and reject bundle-adjustment outliers.
   - Aiming detection that does not use the table pose.
   - The UR3's reach of the aiming-station viewpoints (camera height: the arm reaches 0.68 m).
6. [ ] **Planning**
   - Reject the phantom "brown" balls at the pockets.
   - More or larger rail tags, and a tag survey method, if tags are used. Tags + edges in one station solve.
7. [ ] **Hardware and bench**
   - Order the camera, lens and cable (grant, `res/budget.md` §3).
   - Camera bracket on the cue: aluminium, holding the camera-to-cue offset to about 0.1 mrad. Print a first version on the lab's H2S to check the fit.
   - → verify (bench): real balls at known positions. Compare planning and aiming errors with the rendered results.

## M7 — Onboard computer (Jetson AGX Thor)

- [ ] Order the Jetson AGX Thor developer kit (grant, `res/budget.md` §3).
- [ ] Power it on the current robot: the Thor takes at most 28 V. M9 feeds it from battery B through a Mean Well SD-350B-24.
- [ ] Run the M6 pipeline on the Thor and measure it.
  - Laptop i9, unoptimised Python, per 20 MP view: demosaic 0.43 s, balls 0.44 s posed / 1.54 s pose-free, tags 0.04 s, station pose from edges 7.5 s per 3 views, bundle adjustment ~0.3 s.
- [ ] Run `snooker_physics` in float64 on the Thor (ARM64) and measure it, for shot planning.
- [ ] Network and ROS 2: the Thor talks to the MiR, the UR controller, the LinMot drive and the camera.
- → verify: a full plan-and-aim cycle on the Thor, timed, matches the laptop results.

## M8 — SnookerBot shot task (simulation → robot)

To be designed. This connects M2.5, B6 and M1.
- [ ] An Isaac Lab env: the SnookerBot articulation (M2.5), the table colliders (M2.6) and the ball coupling (B6).
- [ ] The task: from a table state to a shot (base pose, arm pose, cue speed and tip offset). Decide between a learned policy, sampling, MPC or a mix.
- [ ] Train or tune it with `core_rl` (M1).
- [ ] Run it through ros2_control against Isaac (M3), then on the real robot with the M5 ground truth.
- → verify: the pot rate in simulation, then on the real table, against the targets in `docs/error-budget.md`.

## M9 — UR7e upgrade (future, with the power upgrade)

The UR7e reaches 90 % of shots (UR3: 52 %) and has no dead zone. Upgrading should only swap components.

- [ ] Grant approval and order: about CHF 35.8 k from a German reseller (`res/budget.md` §3). Ask UR's Swiss distributor for a quote.
- [ ] **Description:** `ur_type:=ur7e` already expands and passes `check_urdf` (2026-12-14). Make the UR3-specific parts swappable:
  - The control box: CB3.1 + pendant (16.04 kg) → the e-Series OEM DC box (4.3 kg), as a catalogue entry in `assembly.yaml`.
  - `ur_on_support_plate`, measured for the UR3 base.
  - The calibration: `ur_arm.xacro` applies `ur3_calibration.yaml` only for `ur3`. Extract the UR7e's from its controller.
  - `view.launch.py` and the bringup: a `ur_type` argument (M2.4).
  - `render_robot.py` shot pose and the `reach_map.py` `--arm` default.
- [ ] **Hardware interface:** the same `ur_robot_driver` plugin. The e-Series RTDE runs at 500 Hz, so the loop rate is set per arm (CB3: 125 Hz).
- [ ] **Power** (`docs/power_system.md`):
  - Battery A (the MiR's own pack) drives only the MiR.
  - The new battery B (24 V, 7S NMC, at least 2.1 kWh) feeds the UR7e OEM DC box, the LinMot (existing inverter + S01) and the Thor.
  - Open:
    - the MiR100 top power connector's type and current rating;
    - the e-stop must also cut the inverter feed once it runs on battery B;
    - UR may cap the arm at 500 W on 24 V.
  - Payload about 87.5 kg of 100 kg.
- [ ] Rerun `reach_map.py` and `camera_height.py` with the measured UR7e mount.
- → verify: mock bringup with `ur_type:=ur7e` and no other change. Then the real arm follows a JTC trajectory at reduced speed, and the robot runs 4 h on battery B.

## Open decisions

- ~~M5.1: which ground-truth camera option to buy.~~ Decided 2026-12-04: option A, Basler a2A2448-105g5cBAS with Edmund #89-410, on tripods (`res/budget.md`).
- M1: PAROL6 gripper: add it to ros2_control, or fix the fingers in the sim.
- M2.1: MiR wheel-level state availability over rosbridge (check against the real robot), and the twist round-trip. Confirm the model is a MiR100.
- M2.2: the remaining mount offsets (MiR → base plate → mount box → support plate) and the mount's turn on the flange (tool0 → cue). Read the UR's PolyScope version.
- M2.3: the LinMot drive's IP address (legacy code says 192.168.12.21, legacy docs say 192.168.1.21), the stroke limits, and the cue standoff. The supply (72 V) and the slider (420 mm) are confirmed (2026-11-30); the home offset is unmeasured, see `docs/linmot_info.md` §7.
- M3.1: ZMQ vs another transport.
- M3.2: rclpy inside the pixi env vs publishing images from the C++ side.
- M7: how the Thor is powered before the M9 battery upgrade.
- M8: learned policy, sampling, MPC, or a mix.
