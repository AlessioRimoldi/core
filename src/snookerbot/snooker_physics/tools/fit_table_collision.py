"""Fit collision primitives around the legacy 3D model of the table: 8 leg cylinders, a body box
and 4 rail boxes.

    pixi run python src/snookerbot/snooker_physics/tools/fit_table_collision.py

Writes snooker_table_description/config/collision.yaml, in the table frame of table.py. The model
is fitted to the real table as in tools/convert_table_mesh.py (official playing area, measured
floor), so the primitives match the USD. Each primitive encloses its part of the model, so
checks against them err on the safe side:

- legs: vertical cylinders from the floor to the underside of the body, as wide as the widest
  point of the turned leg;
- body: everything else below the bed top (frame, apron, bed, the pockets hanging below it);
- rails: everything above the bed top, from the cushion nose lines of TableSpec outwards. They
  run straight over the pocket openings, and the bed above z = 0 stays open for the balls and the cue.

The script checks that every vertex of the model lies inside a primitive, that nothing above the
bed reaches into the playing area, and prints the volume the primitives add.
"""

import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.cluster.vq import kmeans2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from convert_table_mesh import table_model  # noqa: E402

from snooker_physics.table import TableSpec  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "snooker_table_description/config/collision.yaml"
LEGS_ONLY_BELOW = -0.45  # below this height (table frame) the model has nothing but the 8 legs
MM = 1e-3


def table_frame_vertices() -> np.ndarray:
    """All vertices of the model in the table frame, fitted to the real table."""
    return np.vstack([mesh.vertices for mesh in table_model().geometry.values()])


def up(x):
    """Round a size or radius up to the next millimetre."""
    return float(np.ceil(np.asarray(x) / MM - 1e-9) * MM)


def box(name, lo, hi):
    lo = np.floor(np.asarray(lo) / MM + 1e-9) * MM
    hi = np.ceil(np.asarray(hi) / MM - 1e-9) * MM
    return {"name": name, "type": "box", "xyz": [round(float(c), 4) for c in (lo + hi) / 2],
            "size": [round(float(s), 4) for s in hi - lo]}  # fmt: skip


def inside(v, p, tol=1e-6):
    c = np.asarray(p["xyz"])
    if p["type"] == "box":
        return np.all(np.abs(v - c) <= np.asarray(p["size"]) / 2 + tol, axis=1)
    radial = np.linalg.norm(v[:, :2] - c[:2], axis=1) <= p["radius"] + tol
    return radial & (np.abs(v[:, 2] - c[2]) <= p["length"] / 2 + tol)


def volume(p):
    return np.prod(p["size"]) if p["type"] == "box" else np.pi * p["radius"] ** 2 * p["length"]


def fit(v: np.ndarray, spec: TableSpec) -> list[dict]:
    # Legs: 8 clusters of the vertices low down, then every vertex near each leg's axis.
    low = v[v[:, 2] < LEGS_ONLY_BELOW, :2]
    centres, labels = kmeans2(low, 8, seed=0, minit="++")
    centres = np.array([(low[labels == k].min(0) + low[labels == k].max(0)) / 2 for k in range(8)])
    near_leg = np.min(np.linalg.norm(v[:, None, :2] - centres[None], axis=2), axis=1) < 0.15
    body = v[~near_leg & (v[:, 2] <= 0.0)]
    body_bottom = body[:, 2].min()
    legs = []
    for k, c in enumerate(sorted(centres.tolist(), key=lambda c: (c[1], c[0]))):
        c = np.array(c)
        part = v[(np.linalg.norm(v[:, :2] - c, axis=1) < 0.15) & (v[:, 2] <= body_bottom)]
        z0 = np.floor(part[:, 2].min() / MM + 1e-9) * MM
        z1 = np.ceil(body_bottom / MM - 1e-9) * MM
        legs.append({"name": f"leg_{k + 1}", "type": "cylinder",
                     "xyz": [round(float(c[0]), 4), round(float(c[1]), 4), round(float(z0 + z1) / 2, 4)],
                     "radius": up(np.linalg.norm(part[:, :2] - c, axis=1).max()), "length": round(float(z1 - z0), 4)})  # fmt: skip
    # Body: the rest below the bed top, wherever it is (also between the legs).
    rest = v[(v[:, 2] <= 0.0) & ~np.any([inside(v, leg) for leg in legs], axis=0)]
    primitives = [box("body", rest.min(0), [*rest.max(0)[:2], 0.0])]
    # Rails: everything above the bed top, from the cushion noses out.
    top = v[v[:, 2] > 0.0]
    hw, hl = spec.width / 2, spec.length / 2
    (x0, y0, _), (x1, y1, z1) = top.min(0), top.max(0)
    primitives += [
        box("rail_left", [x0, y0, 0.0], [-hw, y1, z1]),
        box("rail_right", [hw, y0, 0.0], [x1, y1, z1]),
        box("rail_baulk", [x0, y0, 0.0], [x1, -hl, z1]),
        box("rail_top", [x0, hl, 0.0], [x1, y1, z1]),
    ]
    return primitives + legs


def main():
    v = table_frame_vertices()
    spec = TableSpec()
    primitives = fit(v, spec)

    covered = np.any([inside(v, p) for p in primitives], axis=0)
    hw, hl = spec.width / 2, spec.length / 2
    intruding = (v[:, 2] > 1e-6) & (np.abs(v[:, 0]) < hw - 1e-4) & (np.abs(v[:, 1]) < hl - 1e-4)
    for p in primitives:
        dims = f"size {p['size']}" if p["type"] == "box" else f"radius {p['radius']}, length {p['length']}"
        print(f"{p['name']:11s} {p['type']:8s} centre {p['xyz']}  {dims}")
    print(
        f"{len(v)} model vertices: {np.sum(~covered)} outside every primitive, {np.sum(intruding)} above the bed inside the playing area"
    )
    print(
        f"primitives' volume {sum(volume(p) for p in primitives):.3f} m^3 (the model is not closed, so its own volume is unknown)"
    )
    if np.any(~covered) or np.any(intruding):
        sys.exit("check FAILED")

    header = (
        "# Collision primitives of the snooker table, in the table frame of snooker_physics/table.py:\n"
        "# origin at the centre of the playing area on the bed surface, x across, y from the baulk to the\n"
        "# top cushion, z up. Generated by snooker_physics/tools/fit_table_collision.py from the legacy 3D\n"
        "# model; every primitive encloses its part of it. Box: centre xyz and full size [m]. Cylinder:\n"
        "# centre xyz, radius and length along z [m].\n"
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(header + yaml.safe_dump({"primitives": primitives}, sort_keys=False, default_flow_style=None))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
