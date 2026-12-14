"""Convert UR's CB3 teach pendant STEP file into meshes/cb3_teach_pendant.dae.

Source: "Standard Teach Pendant - CB-Series - STEP file" (TP_CB3_Spare_Part_122091.STEP) from
universal-robots.com (myUR login). Use is governed by UR's Terms and Conditions for Use of
Graphical Documentation (meshes/UR_graphical_documentation_terms.txt).

The tools are not in the project env, so run this in a scratch venv:
    python3 -m venv /tmp/tpvenv
    /tmp/tpvenv/bin/pip install cascadio trimesh fast-simplification pycollada scipy
    /tmp/tpvenv/bin/python tools/convert_pendant_mesh.py TP_CB3_Spare_Part_122091.STEP meshes/cb3_teach_pendant.dae

Only the outside of the pendant is kept (no cable, no internal boards or screws), and it is
recoloured to look like the real one. Output frame, in metres: the origin is the rear end of the
hanging bar on the pendant's back (the bar that sits in the control box hooks), x points out of
the screen, y towards the e-stop side and z up.
"""
import sys
import tempfile

import cascadio
import numpy as np
import trimesh

# (STEP part, CAD colour or None for any) -> RGBA. Parts are matched by node name without the random
# suffix trimesh adds to repeated names; the two NAUO5 housings are told apart by their CAD colour.
PARTS = {
    ("NAUO5", (32, 164, 255)): (0.72, 0.84, 0.88, 1.0),  # outer shell, light blue rim
    ("NAUO5", (255, 255, 0)): (0.75, 0.76, 0.78, 1.0),   # inner housing
    ("NAUO115", None): (0.82, 0.82, 0.82, 1.0),          # front bezel (frame around the screen)
    ("NAUO136", None): (0.20, 0.20, 0.20, 1.0),          # frame around the display
    ("NAUO113", None): (0.05, 0.06, 0.08, 1.0),          # display
    ("NAUO110", None): (0.80, 0.05, 0.05, 1.0),          # e-stop head
    ("NAUO109", None): (0.95, 0.78, 0.05, 1.0),          # e-stop collar
    ("NAUO111", None): (0.50, 0.50, 0.50, 1.0),          # e-stop base
    ("NAUO112", None): (0.50, 0.50, 0.50, 1.0),
    ("NAUO107", None): (0.75, 0.75, 0.75, 1.0),          # power button
    ("NAUO108", None): (0.75, 0.75, 0.75, 1.0),
    ("NAUO77", None): (0.15, 0.15, 0.15, 1.0),           # hanging bar on the back
    ("NAUO92", None): (0.15, 0.15, 0.15, 1.0),           # cable boot (NAUO83 is a duplicate of it)
}
MAX_FACES = 4000  # per part, after decimation


def main(step_path, dae_path):
    with tempfile.TemporaryDirectory() as tmp:
        glb_path = f"{tmp}/pendant.glb"
        cascadio.step_to_glb(step_path, glb_path, tol_linear=0.5, tol_angular=0.5)
        scene = trimesh.load(glb_path)  # cascadio writes metres

    parts = []  # (key, mesh)
    for node in scene.graph.nodes_geometry:
        T, geom = scene.graph[node]
        mesh = scene.geometry[geom]
        cad_rgb = tuple(int(c) for c in np.asarray(mesh.visual.material.baseColorFactor).ravel()[:3])
        for key in ((node.split("_")[0], cad_rgb), (node.split("_")[0], None)):
            if key in PARTS:
                parts.append((key, mesh.copy().apply_transform(T)))
                break
    missing = set(PARTS) - {key for key, _ in parts}
    if missing:
        sys.exit(f"parts not found in the STEP file: {sorted(missing, key=str)}")

    # STEP frame: x along the long side, y up (cable at -y), z out of the screen.
    bar = next(mesh for key, mesh in parts if key[0] == "NAUO77").bounds
    origin = np.array([bar[:, 0].mean(), bar[:, 1].mean(), bar[0, 2]])
    to_mesh_frame = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    to_mesh_frame[:3, 3] = -to_mesh_frame[:3, :3] @ origin

    by_colour = {}
    for key, mesh in parts:
        if len(mesh.faces) > MAX_FACES:
            mesh = mesh.simplify_quadric_decimation(face_count=MAX_FACES)
        mesh.apply_transform(to_mesh_frame)
        by_colour.setdefault(PARTS[key], []).append(mesh)

    meshes = []
    for i, (rgba, group) in enumerate(by_colour.items()):
        mesh = trimesh.util.concatenate(group)
        # trimesh's COLLADA export only writes colours from PBR materials
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name=f"pendant_{i}", baseColorFactor=np.round(np.array(rgba) * 255).astype(np.uint8), roughnessFactor=0.6))
        meshes.append(mesh)
    dae = trimesh.exchange.dae.export_collada(meshes)
    # The vertices are already z-up; pycollada's default Y_UP tag would make viewers rotate the mesh.
    assert dae.count(b"<up_axis>Y_UP</up_axis>") == 1
    with open(dae_path, "wb") as f:
        f.write(dae.replace(b"<up_axis>Y_UP</up_axis>", b"<up_axis>Z_UP</up_axis>"))

    allm = trimesh.util.concatenate(meshes)
    print(f"{dae_path}: {len(allm.faces)} faces, bounds [m] {allm.bounds.round(4).tolist()}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
