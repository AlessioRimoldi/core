"""Convert the legacy 3D model of the table to USD in the table frame of table.py.

    pixi run python src/snookerbot/snooker_physics/tools/convert_table_mesh.py [--force] [--as-modelled]

1. DAE -> glTF (trimesh): Isaac's asset converter reads OBJ/FBX/glTF but not COLLADA. On the way
   the model is
   - moved into the table frame: its x runs along the table with the baulk end at +x, so it is
     turned -90 deg about z (baulk to -y), and its bed top (z = 0.85) is moved to z = 0;
   - fitted to the real table (``table_model``): its playing area is 3.508 x 1.763 m, the real one
     the official 3.569 x 1.778 m (measured 3.568 x 1.786 m) and its floor 33 mm too low. The
     parts beyond a band between the pockets and the legs are moved out (up), and the parts in
     the band stretched, so the pockets, jaws and legs keep their shape;
   - given a new cloth on the bed, with the markings drawn from TableSpec. The model's own
     markings are painted in its texture at its own (short) scale.
   The wood and cushion textures are embedded as they are. --as-modelled skips the fit and the new
   cloth and writes the model as it is to usd/as_modelled/.
2. glTF -> USD (Isaac Lab MeshConverter, needs Kit): visual only (no collision, mass or rigid
   body).
3. The USD and its textures are copied to snooker_table_description/usd/ with relative texture
   paths, and checked: bounds against TableSpec, and every referenced file present.

Intermediate files stay in models/snooker_table/ (docker/data/models on the host). The fitted
GLB is also copied to snooker_table_description/meshes/ for snooker_perception. The output is
tracked with Git LFS. View it with tools/view_table.py. Its materials use the RTX renderer's MDL
shaders, which the Newton GL viewer does not show.
"""

import argparse
import copy
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snooker_physics.table import TableSpec  # noqa: E402

DAE = Path(__file__).resolve().parents[2] / "legacy/table/models/snooker_table/snooker_table.dae"
WORK = Path(__file__).resolve().parents[4] / "models/snooker_table"
TABLE_USD = Path(__file__).resolve().parents[2] / "snooker_table_description/usd/snooker_table.usd"
AS_MODELLED_USD = TABLE_USD.parent / "as_modelled/snooker_table.usd"
TABLE_GLB = TABLE_USD.parents[1] / "meshes/snooker_table.glb"  # for snooker_perception (table edges, occlusion)
BED_Z = 0.85  # bed top in the model
# DAE frame -> table frame: turn -90 deg about z, bed top to z = 0
TO_TABLE_FRAME = np.array([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, -BED_Z], [0.0, 0.0, 0.0, 1.0]])
# The model's playing area (between the cushion noses, tools/fit_table_mesh.py) and floor, in the table frame.
MODEL_WIDTH, MODEL_LENGTH, MODEL_FLOOR = 1.76285, 3.50823, -0.85
RAIL_TOP = 0.0408  # in the model; the floor is placed from the measured floor-to-rail-top height
FLOOR_TO_RAIL_TOP = 0.858  # measured with a tape, 2026-11-23
# Bands where the model is stretched: across (x) between the D and the legs, along (y) between the
# legs near the middle and the baulk line, and in z through the legs. Nothing rigid lies in them.
STRETCH_X, STRETCH_Y, STRETCH_Z = (0.2, 0.6), (0.75, 1.0), (-0.8, -0.5)
BED, CLOTH_SOURCE = "Mesh_007-mesh", (slice(None), slice(2400, 3800))  # bed part; plain cloth in its texture
CLOTH_PX = 5e-4  # new cloth texture [m per pixel]
LINE, SPOT = 0.0036, 0.011  # marking line width and spot diameter [m], as in the model's texture


def _ramp(t, band):
    return np.clip((t - band[0]) / (band[1] - band[0]), 0.0, 1.0)


def to_real_table(v: np.ndarray) -> np.ndarray:
    """Move the model's vertices (table frame) to the real table: the official playing area, and the
    measured floor. Everything beyond a stretch band moves rigidly."""
    spec = TableSpec()
    v = v.copy()
    v[:, 0] += np.sign(v[:, 0]) * (spec.width - MODEL_WIDTH) / 2 * _ramp(np.abs(v[:, 0]), STRETCH_X)
    v[:, 1] += np.sign(v[:, 1]) * (spec.length - MODEL_LENGTH) / 2 * _ramp(np.abs(v[:, 1]), STRETCH_Y)
    v[:, 2] += (RAIL_TOP - FLOOR_TO_RAIL_TOP - MODEL_FLOOR) * (1.0 - _ramp(v[:, 2], STRETCH_Z))
    return v


def cloth(material, size_x: float, size_y: float):
    """A cloth texture of size_x x size_y m centred on the table, with the markings of TableSpec.
    Image rows run along -x, columns along +y. The weave is tiled from a plain part of the model's cloth."""
    from PIL import Image, ImageDraw

    source = np.asarray(material.baseColorTexture.convert("RGB"))
    marks = source.sum(2) > source.sum(2).mean() + 60
    colour = tuple(int(c) for c in source[marks].mean(0))
    patch = source[CLOTH_SOURCE]
    patch = np.concatenate([patch, patch[::-1]], 0)
    patch = np.concatenate([patch, patch[:, ::-1]], 1)  # mirrored, so the tiles join without seams
    rows, cols = int(np.ceil(size_x / CLOTH_PX)), int(np.ceil(size_y / CLOTH_PX))
    image = np.tile(patch, (rows // patch.shape[0] + 1, cols // patch.shape[1] + 1, 1))[:rows, :cols]
    image = Image.fromarray(np.ascontiguousarray(image))

    def px(x, y):  # (column, row) of a point on the table
        return (y + size_y / 2) / CLOTH_PX, (size_x / 2 - x) / CLOTH_PX

    spec, draw = TableSpec(), ImageDraw.Draw(image)
    line = round(LINE / CLOTH_PX)
    brown = spec.spots()["brown"]
    c, r = px(*brown), spec.d_radius / CLOTH_PX
    draw.line([px(-size_x / 2, brown[1]), px(size_x / 2, brown[1])], fill=colour, width=line)
    draw.arc([c[0] - r, c[1] - r, c[0] + r, c[1] + r], 90, 270, fill=colour, width=line)  # the D, towards baulk
    for spot in spec.spots().values():
        (cx, cy), rs = px(*spot), SPOT / 2 / CLOTH_PX
        draw.ellipse([cx - rs, cy - rs, cx + rs, cy + rs], fill=colour)
    return image


def table_model(fit: bool = True):
    """The model as a trimesh Scene in the table frame, fitted to the real table unless not fit (see the module docstring)."""
    import trimesh

    source = trimesh.load(DAE, force="scene")
    scene = trimesh.Scene()
    for node in source.graph.nodes_geometry:
        transform, name = source.graph[node]
        mesh = source.geometry[name].copy()
        mesh.apply_transform(TO_TABLE_FRAME @ transform)
        if not fit:
            scene.add_geometry(mesh, geom_name=name)
            continue
        mesh.vertices = to_real_table(mesh.vertices)
        if name == BED:
            v = mesh.vertices
            size_x, size_y = 2 * np.abs(v[:, 0]).max(), 2 * np.abs(v[:, 1]).max()
            material = copy.copy(mesh.visual.material)
            material.baseColorTexture = cloth(material, size_x, size_y)
            material.name = "bed_cloth"
            uv = np.c_[(v[:, 1] + size_y / 2) / size_y, (v[:, 0] + size_x / 2) / size_x]
            mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
        scene.add_geometry(mesh, geom_name=name)
    return scene


def to_gltf(work: Path, force: bool, fit: bool) -> Path:
    glb = work / "snooker_table.glb"
    if force or not glb.exists():
        work.mkdir(parents=True, exist_ok=True)
        table_model(fit).export(glb)
    return glb


def to_usd(glb: Path, work: Path, force: bool) -> Path:
    """Needs a running Kit (see main)."""
    from isaaclab.sim.converters import MeshConverter, MeshConverterCfg

    cfg = MeshConverterCfg(
        asset_path=str(glb),
        usd_dir=str(work),
        usd_file_name="snooker_table.usd",
        collision_props=None,
        rigid_props=None,
        mass_props=None,
        make_instanceable=False,
        force_usd_conversion=force,
    )
    return Path(MeshConverter(cfg).usd_path)


def install(usd: Path, target: Path):
    """Copy the USD and its textures next to each other, with texture paths relative to the USD."""
    from pxr import Sdf, UsdUtils

    (target.parent / "textures").mkdir(parents=True, exist_ok=True)
    for old in (target.parent / "textures").glob("*"):
        old.unlink()
    layer = Sdf.Layer.FindOrOpen(str(usd)).Export(str(target)) and Sdf.Layer.FindOrOpen(str(target))

    def relocate(path):
        source = Path(path)
        if not source.is_absolute():
            return path  # e.g. the renderer's own gltf/pbr.mdl
        copy = target.parent / "textures" / source.name
        shutil.copyfile(source, copy)
        copy.chmod(0o644)
        return f"./textures/{source.name}"

    UsdUtils.ModifyAssetPaths(layer, relocate)
    layer.Save()
    target.chmod(0o644)


def check(usd: Path) -> bool:
    from pxr import Usd, UsdGeom, UsdUtils

    stage = Usd.Stage.Open(str(usd))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetDefaultPrim())
    lo, hi = np.array(box.ComputeAlignedRange().GetMin()), np.array(box.ComputeAlignedRange().GetMax())
    spec = TableSpec()
    print(f"{usd}: up {UsdGeom.GetStageUpAxis(stage)}, {UsdGeom.GetStageMetersPerUnit(stage)} m per unit")
    print(f"  bounds x [{lo[0]:+.3f}, {hi[0]:+.3f}]  y [{lo[1]:+.3f}, {hi[1]:+.3f}]  z [{lo[2]:+.3f}, {hi[2]:+.3f}]")
    # the frame is wider than the playing area both ways, the long side runs along y, and the
    # cushion tops stand 41 mm above the bed (z = 0)
    frame_ok = hi[0] > spec.width / 2 and hi[1] > spec.length / 2 and hi[1] - lo[1] > hi[0] - lo[0]
    frame_ok = frame_ok and abs(hi[2] - 0.0408) < 2e-3
    _, assets, unresolved = UsdUtils.ComputeAllDependencies(str(usd))
    unresolved = [p for p in unresolved if not p.endswith(".mdl")]  # MDL modules come with the renderer
    absolute = [a for a in assets if not Path(a).resolve().is_relative_to(usd.parent.resolve())]
    print(f"  {len(assets)} textures, unresolved {unresolved or 'none'}, outside the package {absolute or 'none'}")
    ok = frame_ok and not unresolved and not absolute
    print("  check", "passed" if ok else "FAILED")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="redo every step even if its output is up to date")
    parser.add_argument("--as-modelled", action="store_true", help="the model as it is, without the fit to the real table")
    args = parser.parse_args()
    work, target = (WORK / "as_modelled", AS_MODELLED_USD) if args.as_modelled else (WORK, TABLE_USD)
    glb = to_gltf(work, args.force, not args.as_modelled)
    if not args.as_modelled:
        TABLE_GLB.parent.mkdir(exist_ok=True)
        shutil.copyfile(glb, TABLE_GLB)
        TABLE_GLB.chmod(0o644)

    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab.sim import SimulationCfg

    # everything runs inside the Kit session: closing Kit ends the process
    with launch_simulation(SimulationCfg(), {"require_kit": True, "headless": True}):
        install(to_usd(glb, work, args.force), target)
        if not check(target):
            sys.exit(1)


if __name__ == "__main__":
    main()
