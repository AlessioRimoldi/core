import os
from pathlib import Path

import pytest

from mhe_retarget.jobs import chunks, run_array


def _square_and_pid(x: int) -> tuple[int, int]:
    return x * x, os.getpid()


@pytest.mark.parametrize(("n_items", "n"), [(10, 3), (3, 5), (1, 1), (7, 7)])
def test_chunks_cover_items_in_order(n_items, n):
    parts = chunks(list(range(n_items)), n)
    assert [x for part in parts for x in part] == list(range(n_items))
    assert len(parts) == min(n, n_items)
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_local_array_runs_in_separate_processes(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))  # the tasks unpickle _square_and_pid
    out = run_array(_square_and_pid, list(range(5)), folder=tmp_path, backend="local", n_tasks=2)
    assert [square for square, _ in out] == [0, 1, 4, 9, 16]
    pids = {pid for _, pid in out}
    assert len(pids) == 2
    assert os.getpid() not in pids


def test_debug_backend_runs_in_process(tmp_path):
    out = run_array(_square_and_pid, [3], folder=tmp_path, backend="debug")
    assert out == [(9, os.getpid())]
