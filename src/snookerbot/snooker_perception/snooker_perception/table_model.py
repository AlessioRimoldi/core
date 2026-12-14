"""The table's 3D edges, as a prior for localising the camera.

In the simulation they come from the rendered table model (snooker_table_description/meshes/snooker_table.glb,
made by snooker_physics/tools/convert_table_mesh.py; table frame, bed top z = 0). Each visible part is a
separate mesh, so the borders of these meshes are exactly the colour boundaries the camera sees:

- bed cloth (pocket openings at cloth level; its border under the cushions is mostly hidden),
- cushions (border with the rail: green cloth against wood),
- rail top (inner and outer rim),
- brass pocket plates.

Creases inside a part are left out: smooth shading hides most of them, and the rounded cushion nose
has no fixed edge (its outline moves with the view). On the real table the same edges would come
from measurements; `perturb` models their error.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

TABLE_GLB = Path(__file__).resolve().parents[2] / "snooker_table_description/meshes/snooker_table.glb"
if not TABLE_GLB.exists():  # installed without --symlink-install
    from ament_index_python.packages import get_package_share_directory

    TABLE_GLB = Path(get_package_share_directory("snooker_table_description")) / "meshes" / "snooker_table.glb"
PARTS = {"Mesh_007-mesh": "bed", "Mesh_002-mesh": "cushion", "Mesh_003-mesh_1": "rail", "Mesh_010-mesh": "plate"}
MIN_Z = -0.005  # edges lower than this are under the bed or rails and never seen from above
STEP = 0.005  # sampling along the edges [m]
CREASE_DEG = 50.0  # closed parts (bed slab, cushions, plates) show their outline as sharp creases
MIN_CHAIN = 0.15  # shortest connected edge kept [m]


@dataclass
class TableEdges:
    points: np.ndarray  # (N, 3) table frame [m]
    tangents: np.ndarray  # (N, 3) unit edge directions
    kind: np.ndarray  # (N,) index into KINDS
    component: np.ndarray  # (N,) connected border the point belongs to (for perturbation)

    def subset(self, mask: np.ndarray) -> "TableEdges":
        return TableEdges(self.points[mask], self.tangents[mask], self.kind[mask], self.component[mask])


KINDS = (*dict.fromkeys(PARTS.values()), "marking")
LINE, SPOT = 0.0036, 0.011  # marking line width and spot diameter [m], as drawn by convert_table_mesh


def marking_edges(step: float = STEP):
    """Both borders of the baulk line and of the D, and the outline of each spot, on the cloth (z = 0).

    Straight cushions and rails look the same anywhere along their length; the markings fix the
    position along the table. On a real table they are thin chalk or pencil lines and small spots,
    fainter than the model's white ones."""
    from snooker_physics.table import TableSpec

    spec = TableSpec()
    sp = spec.spots()
    by = sp["brown"][1]
    hw = spec.width / 2
    pts, tans = [], []
    for dy in (-LINE / 2, LINE / 2):  # baulk line
        x = np.arange(-hw, hw, step)
        pts.append(np.c_[x, np.full(len(x), by + dy), np.zeros(len(x))])
        tans.append(np.repeat([[1.0, 0, 0]], len(x), axis=0))
    for r in (spec.d_radius - LINE / 2, spec.d_radius + LINE / 2):  # the D, towards baulk
        a = np.linspace(np.pi, 2 * np.pi, int(np.pi * r / step))
        pts.append(np.c_[r * np.cos(a), by + r * np.sin(a), np.zeros(len(a))])
        tans.append(np.c_[-np.sin(a), np.cos(a), np.zeros(len(a))])
    for p in sp.values():
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        r = SPOT / 2
        pts.append(np.c_[p[0] + r * np.cos(a), p[1] + r * np.sin(a), np.zeros(len(a))])
        tans.append(np.c_[-np.sin(a), np.cos(a), np.zeros(len(a))])
    return np.vstack(pts), np.vstack(tans)


def _components(edges: np.ndarray, n_vertices: int) -> np.ndarray:
    """Connected-component label of each edge (union-find over its vertices)."""
    parent = np.arange(n_vertices)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(a) for a, _ in edges])


def load_edges(path: Path = TABLE_GLB, step: float = STEP, parts: dict = PARTS, markings: bool = True) -> TableEdges:
    """Border and sharp-crease edges of the visible table parts, sampled every `step` with their
    directions, plus the cloth markings unless markings is False."""
    import trimesh

    scene = trimesh.load(path)
    pts, tans, kinds, comps = [], [], [], []
    comp_offset = 0
    for name, kind in parts.items():
        g = scene.geometry[name].copy()
        g.merge_vertices(merge_tex=True, merge_norm=True)  # weld UV and normal seams: only true borders remain
        e, counts = np.unique(np.sort(g.edges, axis=1), axis=0, return_counts=True)
        sharp = np.sort(g.face_adjacency_edges[g.face_adjacency_angles > np.radians(CREASE_DEG)], axis=1)
        e = np.unique(np.vstack([e[counts == 1], sharp]), axis=0)
        v = g.vertices
        e = e[(v[e[:, 0], 2] >= MIN_Z) & (v[e[:, 1], 2] >= MIN_Z)]
        comp = _components(e, len(v))
        _, comp = np.unique(comp, return_inverse=True)
        for (a, b), cid in zip(e, comp, strict=True):
            p0, p1 = v[a], v[b]
            length = np.linalg.norm(p1 - p0)
            if length < 1e-6:
                continue
            n = max(1, int(np.ceil(length / step)))
            t = (np.arange(n) + 0.5) / n
            pts.append(p0 + t[:, None] * (p1 - p0))
            tans.append(np.repeat(((p1 - p0) / length)[None], n, axis=0))
            kinds.append(np.full(n, KINDS.index(kind)))
            comps.append(np.full(n, cid + comp_offset))
        comp_offset += int(comp.max()) + 1 if len(comp) else 0
    edges = TableEdges(np.concatenate(pts), np.concatenate(tans), np.concatenate(kinds), np.concatenate(comps))
    # small crease fragments (wood detail of the rail mesh) are not visible lines: keep edges whose
    # connected chain is at least MIN_CHAIN long
    length = np.bincount(edges.component) * step
    edges = edges.subset(length[edges.component] >= MIN_CHAIN)
    # coincident borders of neighbouring parts (cushion / rail) appear twice: keep one per 2 mm cell
    _, first = np.unique(np.round(edges.points / 0.002).astype(np.int64), axis=0, return_index=True)
    edges = edges.subset(np.sort(first))
    if markings:
        mp, mt = marking_edges(step)
        n0 = int(edges.component.max()) + 1
        edges = TableEdges(np.vstack([edges.points, mp]), np.vstack([edges.tangents, mt]),
                           np.r_[edges.kind, np.full(len(mp), KINDS.index("marking"))],
                           np.r_[edges.component, np.full(len(mp), n0)])
    return edges


def perturb(edges: TableEdges, rng: np.random.Generator, sigma_xy: float, sigma_z: float = 0.0) -> TableEdges:
    """The edges as measured on a real table: each connected border shifted as a whole by N(0, sigma)
    in x, y and z (measurement errors are smooth along an edge, not independent per point)."""
    n = int(edges.component.max()) + 1
    shift = np.c_[rng.normal(0, sigma_xy, (n, 2)), rng.normal(0, sigma_z, n)]
    return TableEdges(edges.points + shift[edges.component], edges.tangents, edges.kind, edges.component)
