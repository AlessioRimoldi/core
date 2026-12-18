# TO-DO

Each step: **do** → **verify**. `- [ ]` is open; `- [x] ~~done~~` is done, with the date.

**Goal:** an open-source package that retargets human motion (mocap or monocular video) to humanoids, using the constrained moving-horizon estimator (MHE) in `res/formulation.md`. Around it, a data engine runs it over thousands of internet videos, on a local GPU workstation and on ETH Euler (SLURM).

**Priority:** M0 → M1 → M2 → M3 → M4 is the paper path. M5 and M6 can start once the measurement format (M2.1) is frozen. M4.4 needs M5.3–M5.6 (the video pipeline). M8 comes after the paper.

**Notes:**

- **Location (since 2026-12-18):** the package lives in the core monorepo at `src/common/retargeting/`. Paths in this file are relative to that directory unless they say core's.
  - It keeps its own pixi workspace (`pyproject.toml`, `pixi.lock`) and its own dev container (`./docker.sh`), separate from core's Isaac Lab environment.
  - Its data, runs, private notes and fetched third-party code (`data/`, `runs/`, `res/`, `docker/data/`, `thirdparty/`) are gitignored inside the package, so it stays self-contained.
- Design notes are in `docs/`. Private material stays in `res/` (gitignored): the formulation until the paper is out, and literature notes.
- Branches go through Graphite on core's `main`, with commit messages `type(retargeting): …` (`gt create -m`); one stack per milestone, one small PR per item group.
- The package is `mhe-retarget`: import name `mhe_retarget`, CLI `mhe-retarget`.
- holosoma paths below are relative to `thirdparty/holosoma/src/holosoma_retargeting/holosoma_retargeting/`.

**Infrastructure (decided 2026-12-16):**

- **Deliverable:** a PyPI package with a CLI.
  - The core is CPU-only: the MHE retargeter, formats, metrics and viewers.
  - Commands: `retarget`, `eval`, `viz`, `render`, `reconstruct`, `data …`, `report`.
  - Extras: `[viz]`, `[track]` (MLflow) and `[data]` (catalogue, fetch, SLURM). The core never imports MLflow.
- **Dev mode:** Docker compose with three services:
  - `dev`: CUDA image, source bind-mounted;
  - `mlflow`;
  - `baseline`: the holosoma OmniRetarget container.
  - On Euler the same image runs as an Apptainer `.sif`. It is a single file, so the pixi env doesn't use up the file-count quota.
- **Environments:** pixi.
  - The core lives in `default`.
  - Each reconstruction backend gets its own `recon-<name>` env, because backends pin different torch/CUDA versions.
  - The core runs a backend as a subprocess in its env and reads its output file.
  - Backends with compiled CUDA extensions (FoundationPose, CARI4D) use their upstream Docker image instead (Apptainer on Euler), behind the same runner interface (M5.1).
- **Jobs:** `submitit` runs the same stage code in a local process pool or as a SLURM job array. Each stage declares its resources: the MHE runs on CPU nodes, reconstruction on GPU nodes.
- **No database server:**
  - **Catalogue:** Parquet tables queried with DuckDB.
    - `videos.parquet`: source, ID, URL, uploader, licence, fetch date, sha256, fps, resolution and a takedown flag. The released motions need this provenance.
    - `clips.parquet`: clip boundaries and filter scores.
  - **Outputs:** written to `runs/<stage>/<config_hash>/`, so a stage skips finished clips and resumes after a crash.
  - **Status:** read from the output files. Jobs never write to a shared table.
  - Postgres only if a live, multi-user catalogue is ever needed (e.g. a curation UI).
- **MLflow:** for experiments, not for per-clip records.
  - One run per method × config × dataset split. It logs:
    - the config;
    - aggregate metrics;
    - the per-clip metrics table (Parquet artifact);
    - renders of the best, median and worst clips;
    - plots.
  - A data-processing run lives in the catalogue and gets one summary run.
  - Workers never talk to MLflow. `report` reads the outputs and logs them, locally or after an rsync from Euler.
- **Visualization:**
  - viser for interactive viewing (holosoma's `viser_player.py`);
  - MuJoCo offscreen (EGL) mp4 renders for MLflow and batch checks.

## M0 — Repository bootstrap

- [x] ~~OmniRetarget baseline container (`docker/retargeting.Dockerfile`, `docker-compose.yml`), with the MuJoCo joint-type fix in the submodule~~ (2026-11-06)
- [x] ~~Method formulation (`res/formulation.md`)~~ (2026-12-16)
- [x] ~~Empty root commit on `main`; Graphite initialized with trunk `main`~~ (2026-12-16; not pushed)
- [x] ~~Moved from the data-engine repo into core at `src/common/retargeting/`, as a `…(retargeting): …` Graphite stack on core's `main`~~ (2026-12-18)
  - holosoma and soma-retargeter were fetched again into the package's own `thirdparty/` with their scripts. holosoma's fix now comes from the patch; the old local commit `19bd57b` is gone.
  - **(user)** The old `data-engine` checkout can be deleted once the stack is checked. The empty `AlessioRimoldi/data-engine` GitHub repo: delete it, or keep it as the future public mirror of the package (`git subtree split`).

1. [x] ~~**holosoma is not part of the repo**: it is only the comparison baseline~~ (2026-12-16)
   - The submodule is removed from the index. `scripts/fetch_holosoma.sh` clones upstream at `4ffe247` into `thirdparty/holosoma` (gitignored) and applies `patches/holosoma/0001-mujoco-joint-type-ints.patch`, the MuJoCo joint-type fix.
   - The script leaves an existing checkout alone. (Until 2026-12-18 the local checkout carried the fix as commit `19bd57b`.)
   - Checked: a fresh fetch plus the patch gives the same tree as `19bd57b`.
2. [x] ~~**`.gitignore`**: `data/`, `runs/`, `mlruns/`, `docker/data/`, `res/`, `thirdparty/`, `.pixi/` and the caches~~ (2026-12-16)
3. [x] ~~**Data**: OMOMO (InterMimic's processed version, 4421 `.pt`, 1.8 GB) moved from holosoma's `demo_data/OMOMO_new` to `data/omomo/`~~ (2026-12-16)
   - The 2 clips holosoma tracks in git were copied, not moved, so its checkout stays clean.
   - `scripts/fetch_omomo.sh` (`pixi run fetch-omomo`) downloads `OMOMO_new.zip` (929 MB) from the Drive link in holosoma's README.
     - Checked: the URL, the size and the zip layout (by range requests).
     - Not checked: the full download, because the data was already here.
   - Checked: the baseline container retargets `sub3_largebox_003` from `data/omomo/` (196 frames in 79 s), and the result equals `demo_results/g1/robot_only/omomo/sub3_largebox_003.npz`.
     - Correction (2026-12-18): that file is **not** shipped by holosoma. It is gitignored, and it was a local run from 2026-11-06 (with the fix). It is kept in the checkout as a regression reference, not an upstream result.
   - The baseline container writes files as root. M1.3 runs the containers as the host user.
   - For M2.4: holosoma ships only the `largebox` object model (`models/<object>/`), so object interaction runs only on largebox clips until the other OMOMO meshes are added.
4. **Name and licence.**
   - [x] ~~Name `mhe-retarget` (free on PyPI)~~ (2026-12-16). The repo rename is superseded by the move into core.
   - [x] ~~`LICENSE` (Apache-2.0, as holosoma) and `NOTICE` (credits holosoma)~~ (2026-12-16)
   - [ ] The copyright holder for `NOTICE` and the package metadata (see Open decisions).
5. [x] ~~**Tooling:** ruff, pre-commit, pytest~~ (2026-12-16)
   - The pre-commit hooks: whitespace, YAML/TOML, large files, ruff check and format, shellcheck. `patches/` is excluded from the whitespace hooks.
   - ruff 0.17.7 in both pixi and pre-commit. Run `pixi run pre-commit install` once per clone.
6. [ ] **(user)** Submit the retargeting stack in core (`gt submit --stack`).

- → verify: a fresh clone builds the containers, `pre-commit run --all-files` passes, and `gt log` shows the stack.

## M1 — Dev infrastructure (minimal)

Only what M2–M4 need. The data-engine parts come in M6.

1. [x] ~~**pixi workspace** in `pyproject.toml`: PEP 621 metadata, hatchling for the wheel, pixi for the env~~ (2026-12-16)
   - Env `default`: Python 3.12 and the package in editable mode with all extras (`viz`: viser; `track`: mlflow-skinny; `data`: submitit), plus pytest, ruff, pre-commit and build.
   - Resolved: numpy 2.5.5, casadi 3.8.2, Pinocchio 4.1.0 (`pin`), MuJoCo 4.1.0, mlflow-skinny 3.18.1, submitit 1.5.4.
   - The env clears `PYTHONPATH`: the host's ROS (sourced in `~/.bashrc`) otherwise loads its pytest plugins and breaks the tests.
   - Tasks: `test`, `lint`, `build-wheel`, `fetch-omomo`, `fetch-holosoma`.
   - [x] ~~→ verify: `pixi install` on the workstation~~ (2026-12-16)
   - [ ] **(user)** → verify: `pixi install --frozen` on Euler.
2. [x] ~~**Package skeleton** `src/mhe_retarget/`: `io/`, `robots/`, `mhe/`, `contacts/`, `evaluation/`, `recon/`, `data/`, `viz/`, `track/`, `cli.py`~~ (2026-12-16)
   - `evaluation/`, not `eval/`, because `eval` is a Python builtin. The CLI command is still `eval`.
   - Empty modules, and a `tyro` CLI with every command as a stub that exits with its TO-DO item.
   - Tests: `--help` lists the commands, and importing every module of the core loads no extra (mlflow, viser, submitit).
   - Checked: `pixi run mhe-retarget --help` lists the commands, and `pixi run test` passes.
3. [x] ~~**Docker** in `docker/`, with `docker.sh` (start, stop, enter, build, run, baseline)~~ (2026-12-16)
   - `dev`: Ubuntu 24.04 with the pixi env (1.7 GB image), EGL and OSMesa.
     - No CUDA base: GPU libraries come with the Python wheels, the driver from the host.
     - src, tests, scripts, data and runs are bind-mounted.
     - `.dockerignore` sends only the env files to the build.
   - `mlflow`: v3.18.1, with a SQLite backend and artifacts in `docker/data/mlflow`.
     - The UI is on port 5001, because 5000 is core's MLflow.
     - MLflow 3 rejects the `mlflow:5000` Host header unless `--allowed-hosts` lists it.
   - `baseline`: the holosoma service, moved from the root `docker-compose.yml` (profile `baseline`, viser on 8082).
   - All containers run as the host user, so the files they write belong to you.
   - Checked:
     - the MLflow UI answers on 5001;
     - in `dev`: `mhe-retarget --help` runs, `pytest` passes, MuJoCo renders a frame with EGL on the GPU, and a run logs to MLflow;
     - the baseline retargets `sub3_largebox_003` into `runs/` as the host user, with the same result as before.
   - The old image `data-engine/holosoma-retargeting:dev` (2.2 GB) is no longer used; remove it with `docker rmi` if you like.
4. **Euler.**
   - [x] ~~`scripts/build_sif.sh` builds `runs/mhe-retarget.sif` (438 MB) from the dev image~~ (2026-12-16)
     - It uses a local apptainer, or else the official `ghcr.io/apptainer/apptainer` container.
     - Checked: the build works, and the image's environment has the pixi env on `PATH`.
     - Running it was not checked locally, because unprivileged containers here have no user namespaces.
   - [x] ~~`docs/euler.md`: setup and checks~~ (2026-12-16)
   - [ ] **(user)** On Euler: run the checks in `docs/euler.md` (`mhe-retarget --help` in the `.sif` on a compute node, the GPU with `--nv`), and record the storage limits and partitions there.
5. **Executor:** `mhe_retarget/jobs.py`, `run_array(fn, items, backend=..., n_tasks=..., resources=...)` over submitit.
   - [x] ~~Local and SLURM backends~~ (2026-12-16)
     - Items are split into `n_tasks` chunks with one task per chunk, which bounds local processes and SLURM array size.
     - `Resources` is per stage: CPUs, GPUs, memory, time, partition, array parallelism.
     - `python=` starts SLURM tasks inside the `.sif` instead of the submitting Python.
   - [x] ~~Tests (chunking; 2 local tasks in 2 processes) and `scripts/smoke_jobs.py`~~ (2026-12-16). Host and dev container write identical files.
   - [ ] **(user)** → verify on Euler: `scripts/smoke_jobs.py --backend slurm`, native and with `--python "apptainer exec …"`, writes the same files as locally (`docs/euler.md`).
6. [x] ~~**CI**: lint, tests, wheel build, and a clean install of the wheel without extras that runs the CLI~~ (2026-12-16). Since the move it is core's `.github/workflows/retargeting.yml`, which runs only when the package changes.
   - Checked locally: the same steps pass. The wheel carries `LICENSE` and `NOTICE`, and installs from PyPI dependencies into a clean venv with no extra.
   - [ ] → verify: green on the first PR, once the stack is pushed.

## M2 — Formats, baseline and evaluation on OMOMO

1. [ ] **Measurement format v1** (`io/measurement.py`): one `.npz` per clip, with a `schema_version`.
   - It is the interface between reconstruction and retargeting, so freeze it before M5 and M6.
   - Contents, all in a metric, gravity-aligned, z-up world frame with the ground at z = 0:
     - **human:**
       - `body_model` (`smplh` | `smplx`; SMPL-X with expression, jaw and eyes zeroed), pose θ (T, ...), shape β, gender;
       - the 22 body joints (shared by SMPL-H and SMPL-X) as positions (T, 22, 3), with a confidence or covariance per joint (the $R_{t,i}$ of the MHE).
     - **objects:** mesh reference, poses (T, 7) and a pose confidence or covariance per frame ($R^o$);
     - **scene:** gravity direction, ground plane, optional static-scene mesh (terrain, furniture);
     - **camera:** intrinsics $K$ and per-frame extrinsics (video only);
     - **contact segments:** body, object, $t^{on}$, $t^{off}$, anchor in the object frame, covariance, source (proximity or CARI4D);
     - **provenance:** source clip, backends with their versions, config hashes and licences.
   - The body-model parameters (θ, β) never go into anything released.
   - Design: `docs/reconstruction.md` (what the video pipeline writes into it).
   - → verify: a write–read round trip in a unit test.
2. [ ] **Converters** from OMOMO `.pt`, AMASS SMPL-X and LAFAN to the measurement format.
   - LAFAN1 (77 BVH clips, Ubisoft, CC BY-NC-ND 4.0) is in `data/lafan1/`; it was moved there from holosoma's `demo_data/` on 2026-12-18. holosoma's BVH tools (`data_utils/lafan1`, the Ubisoft repo clone) stay in its checkout.
   - Reuse holosoma's loaders: `src/utils.py` (`load_intermimic_data`, `load_object_data`) and `data_utils/`.
   - Clean mocap gets a fixed small covariance.
   - → verify: the joints match holosoma's `load_motion_data` (`examples/robot_retarget.py`) on 5 OMOMO clips.
3. [ ] **Robot motion format:** holosoma-compatible `.npz` plus our own keys.
   - Holosoma keys:
     - `qpos` (T, 36): base position, base quaternion, 29 joints. It is (T, 43) when the object's free joint is appended.
     - `human_joints` and `fps`.
   - Our keys: object poses, contact segments, residuals, solver stats.
   - holosoma's `evaluation/eval_retargeting.py`, `viser_player.py` and `data_conversion/convert_data_format_mj.py` (RL training format) then work unchanged.
   - → verify: `viser_player.py` plays a file we wrote.
4. [ ] **Baseline:** OmniRetarget on all of OMOMO, robot-only and object interaction, with `examples/parallel_robot_retarget.py` in the `baseline` container.
   - Record the infeasible clips: HOI-Retarget reports OmniRetarget infeasible on 9.6 % of OMOMO clips.
   - → verify: the numbers match the OmniRetarget paper's OMOMO results within noise.
5. [ ] **Metrics** (`evaluation/`), one row per clip in a Parquet table.
   - holosoma's metrics, ported or called:
     - penetration duration and maximum depth (`evaluate_penetration`);
     - foot sliding (`detect_foot_sliding`);
     - contact preservation (`evaluate_contact_precision`).
   - New metrics:
     - contact gap (HOI-Retarget: the distance from the robot contact point to the object anchor);
     - jerk;
     - joint and velocity limit violations;
     - solve time per frame;
     - failure rate.
   - → verify: our port gives the same numbers as `eval_retargeting.py` on the baseline results.
6. [ ] **Report and renders.**
   - `mhe-retarget report` logs a run to MLflow: config, git SHA, aggregates, the per-clip table and renders.
   - `mhe-retarget render` writes an mp4: the robot, the object and the source skeleton overlaid.
   - → verify: the baseline run appears in the MLflow UI with its renders.

## M3 — MHE retargeter (`src/mhe_retarget/mhe/`)

It follows `res/formulation.md` (two layers since 2026-12-18): a human layer in SMPL, measured from video, and a robot layer, coupled by the interaction-mesh Laplacian. The G1 (29 DoF) comes first.

Order:
- A0: the single layer (items 1–7).
- A1: add the human layer (item 8).
- A2: Newton–Euler dynamics on the robot (item 9).
- Then the estimator theory (item 10).

1. [ ] **Solver check first:** Pinocchio + CasADi + IPOPT. This is HOI-Retarget's stack: exact derivatives, sparse, hard constraints.
   - Checked 2026-12-16: the PyPI `pin` wheel (Pinocchio 4.1.0) does **not** ship `pinocchio.casadi`; only conda-forge's build has it. The PyPI package therefore needs our own CasADi forward kinematics from the URDF (a tree of revolute joints).
   - Write the problem stage-wise (one stage per frame), so acados or Aligator can replace IPOPT if speed demands it.
   - → verify: CasADi FK matches MuJoCo (holosoma `models/g1/g1_29dof.xml`) to 1e-9 on 1000 random configurations.
2. [ ] **Robot spec** (`robots/g1.yaml`):
   - the URDF;
   - the keypoint map, from human joint to robot link plus an offset (start from holosoma's `joints_mapping` in `config_types/data_type.py`);
   - collision capsules (start from `models/g1/g1_29dof_spherehand.urdf`);
   - limits.
3. [ ] **Coupling (interaction mesh).**
   - Build an interaction mesh per frame by Delaunay on the measured points plus the object/scene samples, fixed during a solve. Reuse `create_interaction_mesh` and `calculate_laplacian_matrix` from holosoma `src/utils.py`.
   - The Laplacian is linear in the points, so the coupling is nonlinear only through FK.
   - Its residual is weighted by the embodiment-mismatch covariance $E_i$ (calibrated in M4.2).
   - In A0 it is also the measurement, with a robust loss $\rho$ (Huber or pseudo-Huber).
4. [ ] **Robot process model:** minimum jerk (constant acceleration with jerk noise $Q^r_t$); the base integrates on SE(3).
   - → verify: with no measurements, the smoother returns a constant-acceleration trajectory.
5. [ ] **Constraints:**
   - joint and velocity limits;
   - stance feet, with stance detected as in holosoma `extract_foot_sticking_sequence_velocity`;
   - non-penetration: capsules vs. the ground plane, and capsules vs. an object SDF grid through `casadi.interpolant`;
   - contact anchors:
     - segments come from proximity, as in holosoma `detect_demo_contact`;
     - the anchor is the segment mean in the object frame, as in HOI-Retarget.
6. [ ] **A0, full-information smoother** (H = T) first. It is the single layer: the Laplacian of the measured points with covariance $E$, i.e. the two-layer problem with $R \to 0$. It is the simplest case and the reference for the windowed solver.
   - → verify: on 20 OMOMO clips it beats the baseline on penetration and contact gap, with no infeasible clip.
7. [ ] **Windowed MHE:** window H, stride s, warm start, and an arrival cost. Use a fixed P first, then the reduced Hessian.
   - → verify: with a large H the output matches the smoother, and with P → 0 it reproduces HOI-Retarget's pinning.
8. [ ] **A1, human layer in SMPL.**
   - State: root pose and joint rotations of the SMPL body. Hands are dropped, since the G1 has no fingers. The shape β is fixed per sequence.
   - Keypoints: $z_t = J(\theta_t, \beta)$, by SMPL forward kinematics in CasADi.
   - Process: minimum jerk on the manifold ($Q^h_t$).
   - Video term: $y = J(\theta, \beta) + \nu$ with covariance $R_{t,i}$. The Huber loss moves to this term; the coupling stays quadratic.
   - Data:
     - The InterMimic OMOMO `.pt` stores 52 SMPL-H joint positions (columns 162–318, `load_intermimic_data`).
     - Check whether columns 0–162 hold the SMPL-H pose. If not, fit SMPL to the joints (β from the original OMOMO release).
   - Licence: the SMPL model files are non-commercial and can't be redistributed. Users download them, they are never shipped, and without them the package runs A0 only.
   - [ ] **(user)** The SMPL-H model files (also needed for M4.4).
   - → verify:
     - with $R \to 0$ it reproduces A0 on 20 OMOMO clips;
     - without the robot layer it is a minimum-jerk smoother of $y$;
     - our SMPL FK matches the `smplx` package.
9. [ ] **A2, Newton–Euler robot (ablation).**
   - State $(q, v)$; inputs: joint torques and contact forces at the active contacts.
   - The floating-base rows are unactuated.
   - Constraints: friction cones, torque limits, zero force off contact. Cost: effort $\|\tau\|^2_{Q_\tau^{-1}}$ instead of jerk.
   - Needs the G1 mass properties (URDF) and the contact schedule from item 5.
   - The rigid-body dynamics (RNEA) must be written in CasADi too, because the PyPI `pin` has no CasADi bindings (item 1).
   - → verify: MuJoCo inverse dynamics (`mj_inverse`) on the estimate gives the same torques and a zero residual floating-base wrench.
10. [ ] **Estimator properties (theory)**, once the process and measurement models are fixed:
    - Check that the joint human–robot system is i-IOSS (incremental input/output-to-state stable). For the linear minimum-jerk parts this reduces to detectability.
    - List the unobservable modes and how each is handled. Expected:
      - **The Laplacian's null space.** A common translation of all points doesn't change the Laplacian. So the robot's global position is observable only through fixed scene points in the mesh (ground samples, the object) or through stance and anchor constraints.
      - **Robot joints that move no mapped keypoint** (e.g. a wrist roll) are unobservable. Minimum jerk is only marginally stable (a triple integrator), so they aren't detectable either and drift across windows. Fix: a weak posture prior (like OmniRetarget's nominal-tracking term) or a mean-reverting process model.
      - **Long occlusions** ($R \to \infty$): the same drift for the hidden joints. The SMPL tree couples them to their visible parents, which helps.
      - **Bias states, if added** (open decision): scale is observable through the known object size and the ground plane, drift through the stance feet.
    - Then the robust-stability conditions of MHE (horizon length, arrival cost). References:
      - Rawlings, Mayne & Diehl, *Model Predictive Control*, ch. 4;
      - Allan & Rawlings, robust stability of full information estimation (SIAM J. Control Optim. 2021);
      - Schiller, Muntwiler, Köhler, Zeilinger & Müller, a Lyapunov function for robust stability of MHE (IEEE TAC 2023).
    - Note: no robot generated the data, so the robot's "true state" is a modelling device. The guarantee to aim for is convergence to the noise-free full-information estimate.
    - → write-up: a section "Estimator properties" in `res/formulation.md`.
11. [ ] **Tests:** FK (robot and SMPL), Laplacian, process models, and a 30-frame solve (CPU, under 1 min in CI).

- → verify: all of OMOMO for A0 and A1, with metrics and time per frame logged to MLflow next to the baseline.

## M4 — Noise-robustness benchmark

1. [ ] **Synthetic noise on OMOMO** (`evaluation/noise.py`), seeded, at levels from clean to video-like, in two classes. The split check (item 5) needs both.
   - White: jitter, occlusion dropouts ($R \to \infty$), contact flicker, object-pose jitter.
   - Smooth or biased: slow drift, depth-scale error. These look like embodiment mismatch, so they are where the split can fail.
   - After M5, fit the levels to real estimator residuals on the M4.4 dataset.
2. [ ] **Calibration of the covariances.**
   - **$E$ (embodiment mismatch)** on clean OMOMO:
     - Solve A0 with $R \to 0$. There every Laplacian residual $\hat e_{t,i} = \mathcal{L}_i(Z_t) - \mathcal{L}_i(P_t(\hat q_t))$ is mismatch, because the input has no noise.
     - $E_i$ is their covariance, per keypoint or per body part.
     - The residual depends on the $E$ used to weight the solve, so iterate (solve, re-estimate $E$) until it stops changing.
   - **$R$ (reconstruction noise)** on BEHAVE: $y - z^{GT}$ is pure reconstruction noise. Fit $R$ as a function of the estimator's confidence (done in M5.10).
     - BEHAVE's ground truth is itself fitted, so $R$ also contains its fitting error.
3. [ ] **Metrics:** error against the retarget of the clean input (joint RMSE, keypoint error, contact gap, contact timing), plus the M2.5 metrics.
   - Baselines:
     - per-frame OmniRetarget;
     - OmniRetarget on a filtered input (Savitzky–Golay or a Kalman smoother).
4. **Video dataset with ground truth: BEHAVE** (decided 2026-12-16). It is the only candidate with video, body ground truth, object meshes and per-frame object poses, behind public links.
   - EMDB, RICH and SLOPER4D have no objects. InterCap needs an account, so its sizes couldn't be checked.
   - [x] ~~`scripts/fetch_behave.sh` puts the test split in `data/behave/` (5.5 GB)~~ (2026-12-16)
     - Contents:
       - Date03: 90 sequences plus 2 empty-room recordings;
       - Kinect view 1 only, as 2048×1536 videos at 30 fps;
       - 30 fps SMPL-H and object fits (`params/<seq>/`, all 299 sequences);
       - object meshes, calibrations, frame times, the split and the error frames.
     - The ground truth is in the view-1 camera frame, so view 1 is the monocular input. It is pseudo ground truth fitted from 4 RGB-D views, not marker mocap.
     - The fit `frame_times` (e.g. `t0003.000`, in seconds) map to video frames through `times/<seq>.1.time.json` (µs per frame). Checked on `Date03_Sub03_backpack_back`: 1500 video frames (50 s), and 1335 fitted frames from 3.0 to 47.5 s.
     - Other views need a new download of the 17.7 GB archive: `VIEWS="0 1 2 3" scripts/fetch_behave.sh`.
   - Licence (MPG, non-commercial research):
     - Data derived from BEHAVE, such as retargeted motions, can't be shared without MPG's permission. It is for evaluation only and never goes into the released dataset.
     - Faces must be blurred in published images, and the paper must be cited.
   - [ ] **(user)** The SMPL-H model files (mano.is.tue.mpg.de, needs registration), to turn the fits into joints. Also needed for M3.8.
   - Running the monocular part needs M5.3–M5.6 (the video pipeline).
5. [ ] **Split check:** does the estimator separate reconstruction noise from embodiment mismatch?
   - On OMOMO with synthetic noise, the injected noise is known. Compare $\hat\nu = y - \hat z$ with it, and $\hat e$ with the mismatch from the clean-input run.
   - Do this separately for white and for smooth/biased noise.
   - If smooth noise ends up in $\hat e$, add bias states (open decision).
6. [ ] **Ablations:**
   - A0 (single layer) vs A1 (two layers, minimum jerk on both) vs A2 (two layers, Newton–Euler robot);
   - $H$, $s$, $Q^h$, $Q^r$, $R$, $E$ and ρ;
   - hard vs. soft anchors;
   - the optional temporal Laplacian (with filtered targets).

- → verify:
  - the MHE beats both baselines at every noise level, and on the M4.4 dataset;
  - A1 beats A0 on noisy input;
  - the split check passes for white noise, with the result for smooth noise reported.

## M5 — Reconstruction front end (`src/mhe_retarget/recon/`, modular)

Video → SMPL-H/X human + 4D environment → the measurement file (M2.1) → the MHE (M3). Design: `docs/reconstruction.md`.

Two pipelines, compared on BEHAVE (planned 2026-12-18):

- **S, specialised models:**
  - GVHMR (human);
  - UniDepth V2 (metric depth and intrinsics), or a camera/depth model for moving cameras;
  - a first-frame object mesh plus FoundationPose tracking;
  - our merge step.
- **C, CARI4D** (Xie et al., CVPR 2026): human and object together, at metric scale. Our merge step adds only gravity and the ground.
- **H:** CARI4D's object with GVHMR's human.

1. [ ] **Backend interface and runners** (`recon/`).
   - Slots, registered through entry points:
     - `Preprocess`;
     - `HumanReconstructor`;
     - `SceneReconstructor` (depth, intrinsics, camera motion, ground, static mesh);
     - `ObjectReconstructor` (mesh plus a 6-DoF track);
     - `ContactEstimator`;
     - `JointHOIReconstructor` (human and object together, e.g. CARI4D).
   - Two runners:
     - a pixi env (`recon-<name>`);
     - the backend's upstream Docker image (Apptainer on Euler), for backends with compiled CUDA extensions.
   - Third-party code is fetched by `scripts/fetch_<backend>.sh` at a pinned commit (like `fetch_holosoma.sh`), and weights go in `data/checkpoints/<backend>/`.
   - `mhe-retarget recon setup <backend>` checks the weights and prints the licence and the download links.
   - Outputs go to `runs/recon/<stage>/<config_hash>/<clip>/` and run through `jobs.run_array` with GPU `Resources`.
   - → verify: a dummy backend in each runner type writes its stage file, and switching backends is a config change.
2. [ ] **Preprocess** (shared by S and C):
   - decode at 30 fps;
   - single-person detection and tracking;
   - human masks;
   - human and object masks: SAM 3 with text prompts (e.g. "person", "a backpack"), tracked through the video. CARI4D recommends it and ships `prep/run_sam3_masks.py`; its checkpoint is gated on Hugging Face.
     - On BEHAVE the prompt is the category from `params/<seq>/info.json`.
     - On internet video, the object near the hands is chosen automatically (M6).
     - CARI4D needs the object mostly visible in the first frame; the M6 filters check it.
   - → verify: mask IoU against BEHAVE's masks on 5 clips (the masks are a separate 10 GB download, `masks/masks-date03.tar`).
3. [ ] **Human: GVHMR** (zju3dv/GVHMR).
   - Output: SMPL-X in the camera frame and in a gravity-aligned world frame (y-up), plus the intrinsics `K_fullimg`.
     - Expression, jaw and eyes are zeroed. The hands are zero, because GVHMR doesn't estimate them.
   - Camera rotation: SimpleVO by default, DPVO optionally, none with `--static_cam` (BEHAVE).
   - Joint confidences: from its saved ViTPose 2D keypoints (COCO-17 mapped to the 22 SMPL body joints; joints with no COCO counterpart take their neighbours' confidence). They feed $R_{t,i}$.
   - [ ] **(user)** SMPL-X and SMPL registration, the GVHMR checkpoints (Google Drive), and the GVHMR project registration. Links: `docs/reconstruction.md`, Downloads and registrations.
     - Its licence, GVHMR PRL v1.0, makes non-commercial use free, but organisations must register each project through a free form.
   - **Intrinsics ablation.** GVHMR doesn't estimate intrinsics from the image: without `--f_mm` it guesses them from the image size (`estimate_K(width, height)`). Run it with three intrinsics:
     - (a) its default guess;
     - (b) UniDepth V2's intrinsics;
     - (c) BEHAVE's calibration (`data/behave/calibs/intrinsics`).
     - Pass $K$ through `--f_mm` (converted from pixels; check GVHMR's convention) or by replacing `K_fullimg`.
   - → verify:
     - W-MPJPE, WA-MPJPE and PA-MPJPE on BEHAVE's 22 body joints (the ground truth is SMPL-H), for (a), (b) and (c);
     - how the depth-alignment scale $s$ of M5.6 changes across (a)–(c);
     - runtime and VRAM on the 8 GB laptop GPU.
4. [ ] **Scene.**
   - Metric depth and intrinsics: UniDepth V2 by default. It is what CARI4D uses, so the comparison isolates the other differences.
   - Camera motion for moving cameras: MegaSaM, π3 or VGGT-Ω, chosen after a test (open decision).
   - Ground plane: RANSAC on the background depth, constrained to the gravity from GVHMR.
   - Optional static-scene mesh: a TSDF of the background depth, for terrain and furniture (the non-penetration constraints and the mesh's scene points).
   - → verify: the ground-plane height and normal against BEHAVE's calibration.
5. [ ] **Object.**
   - The mesh from the first frame: Hunyuan3D-2, as in CARI4D's `prep/run_hy3d_recon.py`. That script uses the shape model `hunyuan3d-dit-v2-0` (fp16) and the texture model `hunyuan3d-paint-v2-0-turbo` with `hunyuan3d-delight-v2-0`; GLB → OBJ goes through Blender, or trimesh.
   - SAM 3D Objects is the alternative. CARI4D's docs accept it too, and EU, UK and Korean users need it, because Hunyuan3D-2's licence excludes those territories.
   - Its metric scale, fitted to the depth.
   - FoundationPose tracking on the predicted depth, with a check for 180° flips (CARI4D reports them under fast motion and occlusion).
   - Its per-frame score feeds $R^o$.
   - → verify: object rotation and translation error, and the mesh's Chamfer distance to BEHAVE's object template.
6. [ ] **Merge and align** into the M2.1 frame (metric, gravity-aligned, z-up, ground at z = 0).
   - Fit GVHMR's in-camera human to the depth inside the human mask: a depth offset and a global scale, as CARI4D does for NLF.
   - Take the camera-to-gravity rotation from GVHMR (its world vs. in-camera parameters).
   - Put the ground at z = 0 and the origin under the first-frame pelvis.
   - Move the object poses and the scene into the same frame, then write the measurement file.
   - → verify: reprojection overlays on 5 clips, and human/object errors against BEHAVE's ground truth in the world frame.
7. [ ] **Contacts.**
   - Segments: hand/foot–object proximity plus consistent relative velocity, with a minimum duration.
   - Anchor: the segment mean in the object frame; covariance: the anchor's spread over the segment.
   - In path C, CARI4D's hand contacts.
   - → verify: contact F1 against contacts from BEHAVE's ground-truth proximity.
8. [ ] **CARI4D backend** (NVlabs/CARI4D).
   - Their Docker image (`xiexh20/cari4d`), with an adapter into the merge step (gravity and ground only).
   - Inputs we provide:
     - the SAM 3 masks from item 2, packed into their HDF5 format;
     - the mesh from item 5;
     - 2D keypoints: GVHMR's ViTPose COCO-17 with confidences, which CARI4D accepts (J = 17). That makes Sapiens or OpenPose unnecessary. It needs Pose2Mesh's `J_regressor_coco.npy`.
   - Internals: UniDepth, NLF, Hunyuan3D-2, FoundationPose, and CoCoNet (learned, trained on BEHAVE and HODome), plus a contact-aware optimization. Output: SMPL-H, the object mesh, per-frame object poses and hand contacts.
   - Cost: about 45 min per 300 frames on an A100-80GB (its Table 5). It runs on an evaluation subset only, on Euler.
   - Licence: NVIDIA, non-commercial research only.
   - Moving cameras: not stated in the paper; check before using it on internet video.
   - → verify: its numbers on a few of its 62 BEHAVE test videos match its Table 1.
9. [ ] **Comparison on BEHAVE: S vs C vs H**, MLflow experiment `recon-behave`.
   - Metrics:
     - CARI4D's protocol (CD-h, CD-o, CD-c in cm, Acc-h, Acc-o, first-frame alignment), so the numbers compare with its paper;
     - W-MPJPE, object pose error, contact F1;
     - runtime and VRAM per clip.
   - **Downstream (the number that matters):** retarget each reconstruction with the M3 estimators (A0 and A1), and compare with retargeting BEHAVE's ground truth (robot-motion error, contact gap, penetration).
   - Fairness: BEHAVE is in-distribution for CARI4D (CoCoNet trained on it), not for GVHMR. Report this, and add an unseen HOI set (open decision).
10. [ ] **Confidence calibration:** fit the human $R_{t,i}$ (against ViTPose confidence) and the object $R^o$ (against the FoundationPose score) on BEHAVE. This is M4.2's $R$.

- → verify: video → measurement → MHE runs end to end on 5 BEHAVE clips, and switching between S and C is a config change.

## M6 — Data engine for internet videos (`src/mhe_retarget/data/`)

1. [ ] **Catalogue:** the schema (`videos.parquet`, `clips.parquet`) and DuckDB queries (`mhe-retarget data query`).
2. [ ] **Fetch** from a search query or an ID list, rate-limited, recording licence and provenance. Raw videos stay private.
3. [ ] **Split and filter:** shot detection, then filters for a single person, full body visible, camera motion, duration and resolution.
4. [ ] **Stages:** reconstruct → contacts → retarget → eval.
   - Each is idempotent on `runs/<stage>/<config_hash>/`, with outputs packed in shards.
   - Failures are logged per clip, with the traceback.
5. [ ] **Status and resume:** `mhe-retarget data status` merges the per-clip results into the catalogue.
6. [ ] **Takedown list:** a clip on it is dropped from every export.

- → verify: 100 videos end to end on the workstation. Then 1000 clips on Euler, killed halfway and resumed, with no clip done twice.

## M7 — Downstream validation

1. [ ] **Physics proxy** (cheap, on every clip): MuJoCo inverse dynamics along the reference. Measure the residual wrench on the floating base, and check the ZMP stays inside the support polygon.
2. [ ] **RL tracking in core** (decided 2026-12-18): a `core_rl/tasks/motion_tracking/` task on core's Isaac Lab 3.0 + rsl_rl stack, in its own folder with its own `mdp/`, as core's tasks are.
   - A motion loader reads our robot-motion files (M2.3) and maps joints **by name** to the articulation's `joint_names`. SONIC's converter, by contrast, hardcodes a MuJoCo → Isaac Lab index table.
   - A motion command samples reference frames; rewards track body positions, orientations and velocities, as in SONIC and BeyondMimic.
   - Train on baseline and MHE references, with the same clips and the same budget. holosoma's own whole-body tracking (IsaacSim) stays a fallback.

- → verify: tracking success rate and MPJPE, baseline vs. MHE, logged to MLflow, on the shared server (open decision).

## M8 — Release

1. [ ] **PyPI:** wheels built on a tag and published through trusted publishing, with extras `[viz]`, `[track]` and `[data]`.
2. [ ] **Images and docs:**
   - images on GHCR (dev image and the Apptainer recipe);
   - docs: install, CLI, formats, adding a backend, adding a robot;
   - `CITATION.cff`.
3. [ ] **Dataset** on the Hugging Face Hub.
   - It includes:
     - robot qpos;
     - object poses;
     - contact segments;
     - the video-ID manifest (IDs, timestamps, licences);
     - config hashes;
     - the code version.
   - No videos and no human body parameters.
4. [ ] **(user)** Check the dataset release with ETH legal / data protection first.
   - Include the licences of the reconstruction models the motions pass through: GVHMR PRL, NVIDIA non-commercial (CARI4D, FoundationPose), Hunyuan3D-2. Do they allow releasing derived motions?

- → verify: on a clean machine, `pip install mhe-retarget` works, `mhe-retarget retarget` runs on a demo clip, and a clip from the downloaded dataset plays in viser.

## Open decisions

- M0.4: the copyright holder (you, or ETH Zurich if the work is done under ETH employment).
- When the repo goes public: before or after the paper.
- ~~M4.4: the video dataset with ground truth.~~ Decided 2026-12-16: BEHAVE (test split), for evaluation only.
- ~~M3: how to represent the human state.~~ Decided 2026-12-18: SMPL (body joints, shape fixed per sequence).
- M5.4: the camera/depth model for moving cameras: MegaSaM, π3 or VGGT-Ω. Test on moving-camera clips first. EMDB has camera ground truth but needs registration and has no objects.
- M5.5: the object-mesh model. Hunyuan3D-2 is the default, as in CARI4D.
  - Its licence territory is worldwide except the EU, the UK and South Korea, so it is fine in Switzerland (read 2026-12-18).
  - The package needs SAM 3D Objects as the backend for users in those territories.
- M5.9: an unseen HOI evaluation set for a fair S-vs-C comparison. InterCap needs an account.
- M4.5: bias states for smooth video errors.
  - A per-sequence scale and a slow drift, estimated with the motion: $y_t = s\, J(\theta_t,\beta) + d_t + \nu_t$, with $d_{t+1} = d_t + \eta_t$.
  - Decide after the split check.
- M3.1: the solver at scale (IPOPT vs. acados vs. Aligator), once there are timings.
- Whether `res/formulation.md` moves to `docs/` (public).
- A live catalogue database, only if a curation UI is needed.
- **MLflow: one shared server before M7** (decided 2026-12-18: separate until then).
  - Core runs v2.16 on port 5000, while its own pixi env already has a 3.17 client. The package runs v3.18 on 5001.
  - Upgrade core's server to 3.18: back up its store, run `mlflow db upgrade`, and add `--allowed-hosts`. Then point retargeting at it, so retargeting runs and M7 tracking runs can be linked.
  - The package's own MLflow service stays behind an optional compose profile for standalone users.
- Core as a whole has no licence file; the package is Apache-2.0 on its own.
- Robots beyond the G1 (holosoma also has the H1 and T1).
