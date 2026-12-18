"""Command-line interface: `mhe-retarget <command>`. The commands are stubs until their TO-DO item lands."""

import tyro


def _todo(item: str) -> None:
    raise SystemExit(f"not implemented yet (TO-DO {item})")


def retarget() -> None:
    """Retarget a measurement file to a robot motion with the MHE."""
    _todo("M3")


def evaluate() -> None:
    """Compute retargeting metrics, one row per clip."""
    _todo("M2.5")


def viz() -> None:
    """Play a robot motion in the interactive viewer (viser)."""
    _todo("M2.6")


def render() -> None:
    """Render a robot motion to mp4 offscreen."""
    _todo("M2.6")


def reconstruct() -> None:
    """Reconstruct human, scene and objects from a video into a measurement file."""
    _todo("M5")


def data() -> None:
    """Data engine: catalogue, fetch, filters, stages, status."""
    _todo("M6")


def report() -> None:
    """Log an experiment's outputs to MLflow."""
    _todo("M2.6")


def main() -> None:
    tyro.extras.subcommand_cli_from_dict(
        {
            "retarget": retarget,
            "eval": evaluate,
            "viz": viz,
            "render": render,
            "reconstruct": reconstruct,
            "data": data,
            "report": report,
        },
        description=__doc__,
    )


if __name__ == "__main__":
    main()
