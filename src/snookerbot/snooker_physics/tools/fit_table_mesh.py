"""Fit TableSpec's playing area and pocket jaws to the legacy 3D model of the real table.

    pixi run python src/snookerbot/snooker_physics/tools/fit_table_mesh.py [--plot out.png]

The model (legacy/table/models/snooker_table/snooker_table.dae, local only) is sliced at the
cushion nose height (7R/5 above the bed) for the cushion noses, and just below the bed top for
the cut-outs. Each jaw is fitted with table.py's own shape (rail, arc, straight facing) and each
cut-out edge with a circle. Prints the fitted values, their residuals, and the residuals of the
current TableSpec defaults against the mesh. TableSpec's playing area is the official one, larger
than the model's; its pockets are compared (and drawn) on the model's playing area.
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snooker_physics.table import TableSpec, _jaw, build_geometry  # noqa: E402

MESH = Path(__file__).resolve().parents[2] / "legacy/table/models/snooker_table/snooker_table.dae"
BED_Z = 0.85  # bed top in the model
NOSE_Z = BED_Z + 1.4 * 0.02625  # the model's cushion profile reaches its nose here
CUSHIONS, BED = "Mesh_002-mesh", "Mesh_007-mesh"  # node names in the model


def outlines(scene, node, z):
    """Polygon outlines of a mesh part cut at height z, in the table frame (x across, y along)."""
    transform, geometry = scene.graph[node]
    mesh = scene.geometry[geometry].copy()
    mesh.apply_transform(transform)
    section, _ = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1]).to_2D(to_2D=np.eye(4))
    return [np.array(p.exterior.coords)[:-1, ::-1] for p in section.polygons_full]  # the model has x along


def segment_distance(p, a, b):
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def jaw_distance(p, q, s, n, turn_deg, radius, cushion_width):
    """Distance of points p from the nose of one jaw (rail, arc, facing) as table.py builds it."""
    rail_end, (c, r, mid, cos_half), facing = _jaw(q, s, n, np.deg2rad(turn_deg), radius, cushion_width)
    v = p - c
    rr = np.linalg.norm(v, axis=1)
    d = [segment_distance(p, rail_end - 0.3 * s, rail_end), np.where(v @ mid / rr >= cos_half, np.abs(rr - r), np.inf)]
    if facing is not None:
        d.append(segment_distance(p, facing[0], facing[1]))
    return np.min(d, axis=0)


def fit_jaw(p, q0, s, n, turn0, cushion_width):
    """Fit the jaw point (along the rail), turn and radius. Returns (q, turn_deg, radius, residuals)."""

    def residuals(x):
        return jaw_distance(p, q0 + x[0] * s, s, n, x[1], x[2], cushion_width)

    x = least_squares(residuals, [0.0, turn0, 0.05], bounds=([-0.1, 20.0, 0.005], [0.1, 100.0, 0.3])).x
    return q0 + x[0] * s, x[1], x[2], residuals(x)


def fit_circle(p, guess):
    def residuals(x):
        return np.linalg.norm(p - x[:2], axis=1) - x[2]

    x = least_squares(residuals, guess).x
    return x[:2], x[2], residuals(x)


def mm(r):
    return f"rms {np.sqrt(np.mean(r**2)) * 1e3:.2f} mm, max {np.abs(r).max() * 1e3:.2f} mm, {len(r)} points"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", help="save a top view of the corner and middle pockets: mesh against TableSpec")
    args = parser.parse_args()

    scene = trimesh.load(MESH, force="scene")
    nose = np.vstack(outlines(scene, CUSHIONS, NOSE_Z))
    bed = outlines(scene, BED, BED_Z - 1e-4)[0]
    straight_x = nose[np.abs(nose[:, 1]) < 1.0, 0]
    straight_y = nose[np.abs(nose[:, 0]) < 0.5, 1]
    hw = (straight_x[straight_x > 0].min() - straight_x[straight_x < 0].max()) / 2
    hl = (straight_y[straight_y > 0].min() - straight_y[straight_y < 0].max()) / 2
    cw = np.abs(nose[:, 0]).max() - hw
    print(f"playing area {2 * hw:.4f} x {2 * hl:.4f}, cushion width {cw:.4f}")

    # The model is symmetric under x -> -x and y -> -y (checked: the four corners agree to 0.1 mm),
    # so fit the (+x, +y) corner and the +x middle pocket.
    ex, ey = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    corner = np.array([hw, hl])
    on_end = nose[
        (nose[:, 1] >= hl - 1e-6) & (nose[:, 1] < hl + cw - 1e-3) & (nose[:, 0] > hw - 0.2) & (nose[:, 0] <= hw)
    ]
    on_side = nose[
        (nose[:, 0] >= hw - 1e-6) & (nose[:, 0] < hw + cw - 1e-3) & (nose[:, 1] > hl - 0.2) & (nose[:, 1] <= hl)
    ]
    q_end, turn_end, r_end, res_end = fit_jaw(on_end, corner - 0.04 * ex, ex, ey, 45.0, cw)
    q_side, turn_side, r_side, res_side = fit_jaw(on_side, corner - 0.04 * ey, ey, ex, 45.0, cw)
    cut = bed[
        (bed[:, 0] > hw - 0.06) & (bed[:, 1] > hl - 0.06) & (bed[:, 0] < hw + cw - 1e-3) & (bed[:, 1] < hl + cw - 1e-3)
    ]
    c_corner, r_corner, res_cut = fit_circle(cut, [hw + 0.05, hl + 0.05, 0.08])
    print("corner pocket")
    print(
        f"  baulk/top-cushion jaw: setback {hw - q_end[0]:.4f}, turn {turn_end:.2f} deg, radius {r_end:.4f} ({mm(res_end)})"
    )
    print(
        f"  side-cushion jaw:      setback {hl - q_side[1]:.4f}, turn {turn_side:.2f} deg, radius {r_side:.4f} ({mm(res_side)})"
    )
    print(
        f"  cut-out circle: centre +{c_corner[0] - hw:.4f} across, +{c_corner[1] - hl:.4f} along, radius {r_corner:.4f} ({mm(res_cut)})"
    )

    on_middle = nose[(nose[:, 0] >= hw - 1e-6) & (nose[:, 0] < hw + cw - 1e-3) & (nose[:, 1] > 0) & (nose[:, 1] < 0.2)]
    q_mid, turn_mid, r_mid, res_mid = fit_jaw(on_middle, np.array([hw, 0.045]), -ey, ex, 80.0, cw)
    cut = bed[(bed[:, 0] > hw - 0.02) & (bed[:, 0] < hw + cw - 1e-3) & (np.abs(bed[:, 1]) < 0.1)]
    c_mid, r_cut_mid, res_cut_mid = fit_circle(cut, [hw + 0.05, 0.0, 0.05])
    print("middle pocket")
    print(f"  jaw: mouth {2 * q_mid[1]:.4f}, turn {turn_mid:.2f} deg, radius {r_mid:.4f} ({mm(res_mid)})")
    print(f"  cut-out circle: depth {c_mid[0] - hw:.4f}, radius {r_cut_mid:.4f} ({mm(res_cut_mid)})")

    spec = dataclasses.replace(TableSpec(), width=2 * hw, length=2 * hl)  # TableSpec's pockets on the model
    print("current TableSpec defaults against the mesh")
    for label, p, q, s, n, turn, r in [
        ("corner, baulk/top cushion", on_end, np.array([hw - spec.corner_setback_end, hl]), ex, ey, spec.corner_turn_deg, spec.corner_jaw_radius),
        ("corner, side cushion", on_side, np.array([hw, hl - spec.corner_setback_side]), ey, ex, spec.corner_turn_deg, spec.corner_jaw_radius),
        ("middle", on_middle, np.array([hw, spec.middle_mouth / 2]), -ey, ex, spec.middle_turn_deg, spec.middle_jaw_radius),
    ]:  # fmt: skip
        print(f"  {label}: {mm(jaw_distance(p, q, s, n, turn, r, spec.cushion_width))}")

    if args.plot:
        plot(args.plot, nose, bed, spec)


def plot(path, nose, bed, spec):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    geo = build_geometry(spec)
    hw, hl = spec.width / 2, spec.length / 2
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    views = [
        ((hw - 0.17, hw + 0.08), (hl - 0.17, hl + 0.08), "corner pocket"),
        ((hw - 0.12, hw + 0.13), (-0.125, 0.125), "middle pocket"),
    ]
    for ax, (xl, yl, title) in zip(axes, views, strict=True):
        ax.plot(*nose.T, ".", ms=3, color="tab:red", label="mesh: cushion nose")
        ax.plot(*np.vstack([bed, bed[:1]]).T, "-", lw=0.8, color="0.5", label="mesh: bed edge")
        for p0, p1 in zip(geo.line_p0, geo.line_p1, strict=True):
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="tab:blue", lw=1)
        for c, r, d, cos_half in zip(geo.arc_c, geo.arc_r, geo.arc_dir, geo.arc_cos_half, strict=True):
            a = np.arctan2(d[1], d[0]) + np.linspace(-1, 1, 50) * np.arccos(cos_half)
            ax.plot(c[0] + r * np.cos(a), c[1] + r * np.sin(a), color="tab:blue", lw=1)
        for c, r in zip(geo.pocket_c, geo.pocket_r, strict=True):
            ax.add_patch(plt.Circle(c, r, fill=False, ls="--", color="k", lw=0.8))
        ax.plot([], [], color="tab:blue", label="TableSpec: nose")
        ax.plot([], [], "--", color="k", label="TableSpec: capture circle")
        ax.set(xlim=xl, ylim=yl, aspect="equal", title=title, xlabel="x across [m]", ylabel="y along [m]")
        ax.grid(True, lw=0.3)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
