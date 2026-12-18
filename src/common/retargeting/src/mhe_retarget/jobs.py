"""Run a function over many items as an array of tasks, locally or on SLURM (submitit, the `data` extra).

The items are split into ``n_tasks`` contiguous chunks and each task runs the function over its chunk.
Locally the tasks are processes on this machine, so ``n_tasks`` bounds the parallelism; on SLURM they
are one job array, with ``Resources.max_parallel`` tasks running at once.

On SLURM the tasks start with the submitting Python by default. ``python`` replaces that command, e.g. to
run them inside the Apptainer image: ``"apptainer exec --nv --bind src:/workspace/mhe-retarget/src
mhe-retarget.sif python"``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Backend = Literal["local", "slurm", "debug"]  # debug: in this process, for stepping through with a debugger


@dataclass(frozen=True)
class Resources:
    """What one task needs. Each stage sets its own: the MHE needs CPUs, reconstruction a GPU."""

    cpus: int = 1
    gpus: int = 0
    mem_gb: float = 4.0
    timeout_min: int = 60
    partition: str | None = None  # SLURM only
    max_parallel: int = 64  # SLURM only: array tasks running at once


def chunks(items: Sequence[Any], n: int) -> list[list[Any]]:
    """Split items into at most n contiguous chunks whose sizes differ by at most one."""
    n = max(1, min(n, len(items)))
    size, extra = divmod(len(items), n)
    out, start = [], 0
    for i in range(n):
        stop = start + size + (i < extra)
        out.append(list(items[start:stop]))
        start = stop
    return out


def _run_chunk(fn: Callable[[Any], Any], chunk: list[Any]) -> list[Any]:
    return [fn(item) for item in chunk]


def run_array(
    fn: Callable[[Any], Any],
    items: Sequence[Any],
    *,
    folder: str | Path,
    backend: Backend = "local",
    n_tasks: int = 1,
    resources: Resources = Resources(),  # noqa: B008 - frozen dataclass, safe as a default
    name: str = "mhe-retarget",
    python: str | None = None,
) -> list[Any]:
    """Run ``fn(item)`` for every item and return the results in item order.

    ``fn`` must be importable (a module-level function), because the tasks unpickle it in another process.
    ``folder`` receives submitit's logs and pickles. A failed task raises when its result is collected.
    """
    import submitit

    if not items:
        return []
    executor = submitit.AutoExecutor(folder=folder, cluster=backend, slurm_python=python)
    params: dict[str, Any] = {
        "name": name,
        "timeout_min": resources.timeout_min,
        "cpus_per_task": resources.cpus,
        "mem_gb": resources.mem_gb,
        "gpus_per_node": resources.gpus,
        "slurm_array_parallelism": resources.max_parallel,
    }
    if resources.partition:
        params["slurm_partition"] = resources.partition
    executor.update_parameters(**params)
    parts = chunks(items, n_tasks)
    jobs = executor.map_array(_run_chunk, [fn] * len(parts), parts)
    return [result for job in jobs for result in job.result()]
