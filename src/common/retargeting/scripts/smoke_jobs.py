"""M1.5 check: the same 2-task array writes the same files locally and on SLURM (Euler).

python scripts/smoke_jobs.py --backend local --out runs/smoke-local
python scripts/smoke_jobs.py --backend slurm --out runs/smoke-slurm     # on Euler
diff -r runs/smoke-local/items runs/smoke-slurm/items                    # no output = identical

To run the SLURM tasks inside the Apptainer image, add
--python "apptainer exec --bind src:/workspace/mhe-retarget/src runs/mhe-retarget.sif python"
"""

import argparse
from functools import partial
from pathlib import Path

from mhe_retarget.jobs import Resources, run_array


def write_item(i: int, out: Path) -> str:
    path = out / "items" / f"{i:03d}.txt"
    path.write_text(f"{i} squared is {i * i}\n")
    return path.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["local", "slurm"], default="local")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partition", default=None, help="SLURM partition (default: the cluster's)")
    parser.add_argument("--python", default=None, help="SLURM: the command that starts Python in a task")
    args = parser.parse_args()

    out = args.out.resolve()
    (out / "items").mkdir(parents=True, exist_ok=True)
    resources = Resources(cpus=1, mem_gb=1, timeout_min=10, partition=args.partition)
    names = run_array(
        partial(write_item, out=out),
        list(range(10)),
        folder=out / "submitit",
        backend=args.backend,
        n_tasks=2,
        resources=resources,
        python=args.python,
    )
    print(f"{len(names)} items written by 2 {args.backend} tasks to {out / 'items'}")


if __name__ == "__main__":
    main()
