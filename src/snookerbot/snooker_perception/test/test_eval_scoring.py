"""eval_sim's planning map is scored after the pipeline's own association: a ball found with the wrong
colour is a miss plus a wrong cluster, a detection near no ball is a phantom."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eval_sim  # noqa: E402


def test_report_map_counts_wrong_labels_and_phantoms(capsys):
    truth = (np.array([[0.0, 0.0], [0.5, 0.0]]), ["red", "blue"])
    C = np.eye(2) * 1e-8
    view = [("red", np.array([0.0002, 0.0]), C), ("pink", np.array([0.5, 0.0003]), C), ("black", np.array([1.0, 1.0]), C)]
    rows = [dict(group="L0", truth=truth, map={"tags": list(view)}) for _ in range(2)]
    eval_sim.report_map(rows, ["tags"])
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("tags"))
    found, wrong, extra = line.split()[1], int(line.split()[-2]), int(line.split()[-1])
    assert found == "1/2" and wrong == 1 and extra == 1, line
