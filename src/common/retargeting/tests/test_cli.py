import subprocess
import sys

COMMANDS = ["retarget", "eval", "viz", "render", "reconstruct", "data", "report"]


def test_help_lists_commands():
    out = subprocess.run(["mhe-retarget", "--help"], capture_output=True, text=True, check=True).stdout
    for command in COMMANDS:
        assert command in out


def test_core_does_not_import_extras():
    """The PyPI core must import without the optional extras (MLflow, viser, submitit)."""
    code = (
        "import sys, pkgutil, importlib, mhe_retarget\n"
        "for m in pkgutil.walk_packages(mhe_retarget.__path__, 'mhe_retarget.'):\n"
        "    importlib.import_module(m.name)\n"
        "print(' '.join(x for x in ('mlflow', 'viser', 'submitit') if x in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == ""
