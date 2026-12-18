# Running on Euler (ETH cluster)

Status 2026-12-16: built and tested locally; **not yet run on Euler**. The steps below verify TO-DO M1.1, M1.4 and M1.5 there. Write what you find (paths, limits, partitions) into the last section.

## Two ways to run

- **Native pixi env.** The login node needs a Python with the package anyway, because it submits the jobs. By default the SLURM tasks start with that same Python. This is the simplest way.
- **Apptainer image.** The dev Docker image is converted to one `.sif` file. The tasks run inside it through `run_array(..., python="apptainer exec ... python")`.
  - This is the same environment as the dev container.
  - It is a single file instead of a pixi env's many small files.

## Setup

All paths are relative to the package directory, `src/common/retargeting/` in the core repo.

1. Locally: `./docker.sh build dev && scripts/build_sif.sh`, then copy `runs/mhe-retarget.sif` to the same `runs/` in the checkout on Euler.
2. On Euler: clone core (`git clone https://github.com/AlessioRimoldi/core.git`), `cd core/src/common/retargeting`, install pixi (`curl -fsSL https://pixi.sh/install.sh | bash`), then `pixi install --frozen`. The package's own pixi workspace doesn't need core's Isaac Lab environment.

## Checks

```bash
# M1.1: the env resolves from the lock file
pixi install --frozen && pixi run mhe-retarget --help

# M1.4: the image runs on a compute node (with a GPU: --nv, and the EGL render)
srun --pty apptainer exec --bind src:/workspace/mhe-retarget/src runs/mhe-retarget.sif mhe-retarget --help
srun --gpus=1 --pty apptainer exec --nv --bind src:/workspace/mhe-retarget/src runs/mhe-retarget.sif \
    python -c "import mujoco; m = mujoco.MjModel.from_xml_string('<mujoco/>'); print(mujoco.Renderer(m).render().shape)"

# M1.5: a 2-task array writes the same files as locally (run the local one on the workstation and copy it over)
pixi run python scripts/smoke_jobs.py --backend slurm --out runs/smoke-slurm
pixi run python scripts/smoke_jobs.py --backend slurm --out runs/smoke-sif \
    --python "apptainer exec --bind src:/workspace/mhe-retarget/src runs/mhe-retarget.sif python"
diff -r runs/smoke-local/items runs/smoke-slurm/items && diff -r runs/smoke-local/items runs/smoke-sif/items
```

## To record

- Apptainer version (`apptainer --version`, or a module to load).
- Storage per location (home, project, scratch): quota, file-count limit, purge period. This decides where pixi envs, `.sif` files, data and `runs/` live.
- GPU partitions and GPU types, and the default time limits.
