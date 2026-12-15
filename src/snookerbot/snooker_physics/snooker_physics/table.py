"""Table geometry: cushion nose lines, pocket jaws, capture circles and spots.

Frame: origin at the centre of the playing area, x across the width, +y from the baulk
cushion to the top (black) cushion.

Every pocket has two jaws. A jaw is where a rail's nose line turns into the pocket: a circular
arc tangent to the rail, followed by a straight facing. The geometry here is the cushion NOSE;
the kernels keep the ball centre ``R * cos(theta)`` away from it.

The playing area is the official one, 3.569 x 1.778 m: the real table measures 3.568 x 1.786 m
with a tape (2026-11-23). The pockets are those of the real table as modelled in the legacy 3D model
(``legacy/table/models/snooker_table/snooker_table.dae``, made by a student from the real table),
fitted with ``tools/fit_table_mesh.py``. The model's own playing area is too small (3.508 x 1.763 m,
which the legacy engine also used). The markings are official (WPBSA Rulebook 2024-25, Section 1). POOLTOOL_SNOOKER_GENERIC is
pooltool's generic snooker table (the WPBSA pocket templates are unpublished).
"""

from dataclasses import dataclass

import numpy as np
import warp as wp

from . import types as T

BALL_NAMES = ["cue"] + [f"red{i}" for i in range(1, 16)] + ["yellow", "green", "brown", "blue", "pink", "black"]


@dataclass
class TableSpec:
    # [official, measured 3.568 x 1.786 m]
    length: float = 3.569  # between cushion noses along y
    width: float = 1.778  # between cushion noses along x
    # [legacy 3D model of the real table, see the module docstring; check with a pocket photo]
    # Pockets. A jaw point is where the rail and the facing would meet if the jaw were sharp; the
    # capture circle is the edge of the cut-out in the bed (the ball drops when its centre passes it).
    corner_setback_end: float = 0.0602  # corner of the playing area to the jaw point on the baulk/top cushion
    corner_setback_side: float = 0.0644  # ... to the jaw point on the side cushion
    corner_jaw_radius: float = 0.0911
    corner_turn_deg: float = 45.0  # angle the nose turns through at a corner jaw
    corner_capture_x: float = 0.0528  # capture-circle centre beyond the corner of the playing area, across
    corner_capture_y: float = 0.0469  # ... and along the table
    corner_capture_radius: float = 0.0779
    middle_mouth: float = 0.1163  # distance between the two jaw points
    middle_jaw_radius: float = 0.0546
    middle_turn_deg: float = 78.6
    middle_capture_depth: float = 0.0736  # capture-circle centre, measured outwards from the nose line
    middle_capture_radius: float = 0.0536
    cushion_width: float = 0.0654  # nose line to cushion backing; sets the length of the jaw facings
    # Markings [official]
    baulk_distance: float = 0.737  # baulk line from the face of the baulk cushion
    d_radius: float = 0.292
    black_distance: float = 0.324  # black spot from the face of the top cushion

    def spots(self) -> dict[str, np.ndarray]:
        baulk_y = -self.length / 2 + self.baulk_distance
        return {
            "brown": np.array([0.0, baulk_y]),
            "yellow": np.array([self.d_radius, baulk_y]),  # right-hand side seen from the baulk end
            "green": np.array([-self.d_radius, baulk_y]),
            "blue": np.array([0.0, 0.0]),
            "pink": np.array([0.0, self.length / 4]),
            "black": np.array([0.0, self.length / 2 - self.black_distance]),
        }


# pooltool's SNOOKER_GENERIC table: official playing area, generic pockets.
POOLTOOL_SNOOKER_GENERIC = TableSpec(
    length=3.569,
    width=1.778,
    corner_setback_end=0.08014 / np.sqrt(2.0),
    corner_setback_side=0.08014 / np.sqrt(2.0),
    corner_jaw_radius=0.0889,
    corner_turn_deg=45.0,
    corner_capture_x=0.06735 / np.sqrt(2.0),
    corner_capture_y=0.06735 / np.sqrt(2.0),
    corner_capture_radius=0.0889,
    middle_mouth=0.08457,
    middle_jaw_radius=0.0669,
    middle_turn_deg=90.0,
    middle_capture_depth=0.05159,
    middle_capture_radius=0.05319,
    cushion_width=0.04763,
)


@dataclass
class TableGeometry:
    """Cushion and pocket geometry as NumPy arrays (float64)."""

    line_p0: np.ndarray  # (NL, 2) start of each straight nose segment
    line_p1: np.ndarray  # (NL, 2) end
    line_n: np.ndarray  # (NL, 2) unit normal pointing from the table into the cushion
    arc_c: np.ndarray  # (NA, 2) jaw arc centres
    arc_r: np.ndarray  # (NA,) jaw arc radii
    arc_dir: np.ndarray  # (NA, 2) unit vector from the centre to the middle of the arc
    arc_cos_half: np.ndarray  # (NA,) cosine of half the arc's angle
    pocket_c: np.ndarray  # (6, 2) capture circle centres
    pocket_r: np.ndarray  # (6,) capture circle radii

    def to_warp(self, device=None) -> dict[str, wp.array]:
        return {
            "line_p0": wp.array(self.line_p0, dtype=T.vec2, device=device),
            "line_p1": wp.array(self.line_p1, dtype=T.vec2, device=device),
            "line_n": wp.array(self.line_n, dtype=T.vec2, device=device),
            "arc_c": wp.array(self.arc_c, dtype=T.vec2, device=device),
            "arc_r": wp.array(self.arc_r, dtype=T.Scalar, device=device),
            "arc_dir": wp.array(self.arc_dir, dtype=T.vec2, device=device),
            "arc_cos_half": wp.array(self.arc_cos_half, dtype=T.Scalar, device=device),
            "pocket_c": wp.array(self.pocket_c, dtype=T.vec2, device=device),
            "pocket_r": wp.array(self.pocket_r, dtype=T.Scalar, device=device),
        }


def _jaw(q, s, n, turn, radius, cushion_width):
    """Geometry of one jaw.

    q: the corner point the rail and the facing would meet at if the jaw were sharp.
    s: unit vector along the rail, pointing towards the pocket.
    n: the rail's unit normal (into the cushion).
    Returns the rail's end point, the arc (centre, radius, mid direction, cos of half angle) and the
    facing (start, end, normal). The facing is None when the arc already reaches the backing.
    """
    tangent_len = radius * np.tan(turn / 2)
    facing_dir = np.cos(turn) * s + np.sin(turn) * n
    facing_n = np.cos(turn) * n - np.sin(turn) * s
    rail_end = q - tangent_len * s
    centre = rail_end + radius * n
    mid = -(n + facing_n)
    mid /= np.linalg.norm(mid)
    facing_len = cushion_width / np.sin(turn)
    facing = None
    if facing_len > tangent_len:
        facing = (q + tangent_len * facing_dir, q + facing_len * facing_dir, facing_n)
    return rail_end, (centre, radius, mid, np.cos(turn / 2)), facing


def build_geometry(spec: TableSpec | None = None) -> TableGeometry:
    spec = spec or TableSpec()
    hw, hl = spec.width / 2, spec.length / 2
    qe, qs = spec.corner_setback_end, spec.corner_setback_side
    hm = spec.middle_mouth / 2
    corner = (np.deg2rad(spec.corner_turn_deg), spec.corner_jaw_radius)
    middle = (np.deg2rad(spec.middle_turn_deg), spec.middle_jaw_radius)
    ex, ey = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    # Each rail: (jaw point a, direction to its pocket, jaw type), (same for b), normal.
    rails = []
    for sy in (-1.0, 1.0):  # baulk and top cushions
        rails.append(
            ((np.array([-(hw - qe), sy * hl]), -ex, corner), (np.array([hw - qe, sy * hl]), ex, corner), sy * ey)
        )
    for sx in (-1.0, 1.0):  # side cushions, each split by a middle pocket
        x = sx * hw
        rails.append(((np.array([x, -(hl - qs)]), -ey, corner), (np.array([x, -hm]), ey, middle), sx * ex))
        rails.append(((np.array([x, hm]), -ey, middle), (np.array([x, hl - qs]), ey, corner), sx * ex))

    lines, arcs = [], []
    for jaw_a, jaw_b, n in rails:
        ends = []
        for q, s, (turn, radius) in (jaw_a, jaw_b):
            rail_end, arc, facing = _jaw(q, s, n, turn, radius, spec.cushion_width)
            ends.append(rail_end)
            arcs.append(arc)
            if facing is not None:
                lines.append(facing)
        lines.append((ends[0], ends[1], n))

    pocket_c, pocket_r = [], []
    for sy in (-1.0, 1.0):
        for sx in (-1.0, 1.0):
            pocket_c.append(np.array([sx * (hw + spec.corner_capture_x), sy * (hl + spec.corner_capture_y)]))
            pocket_r.append(spec.corner_capture_radius)
    for sx in (-1.0, 1.0):
        pocket_c.append(np.array([sx * (hw + spec.middle_capture_depth), 0.0]))
        pocket_r.append(spec.middle_capture_radius)

    return TableGeometry(
        line_p0=np.array([ln[0] for ln in lines]),
        line_p1=np.array([ln[1] for ln in lines]),
        line_n=np.array([ln[2] for ln in lines]),
        arc_c=np.array([a[0] for a in arcs]),
        arc_r=np.array([a[1] for a in arcs]),
        arc_dir=np.array([a[2] for a in arcs]),
        arc_cos_half=np.array([a[3] for a in arcs]),
        pocket_c=np.array(pocket_c),
        pocket_r=np.array(pocket_r),
    )


def standard_layout(spec: TableSpec | None = None, R: float = 0.02625, gap: float = 1.0e-4) -> np.ndarray:
    """Ball positions (22, 2) at the start of a frame, ordered as BALL_NAMES.

    ``gap`` is the clearance between neighbouring reds, and between the apex red and the pink.
    The cue ball is placed inside the D.
    """
    spec = spec or TableSpec()
    spots = spec.spots()
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[T.CUE_BALL] = spots["brown"] + np.array([0.1, -0.1])
    d = 2 * R + gap
    apex = spots["pink"] + np.array([0.0, d])
    i = 1
    for row in range(5):
        for j in range(row + 1):
            pos[i] = apex + np.array([(j - row / 2) * d, row * d * np.sqrt(3.0) / 2])
            i += 1
    for k, name in enumerate(["yellow", "green", "brown", "blue", "pink", "black"]):
        pos[16 + k] = spots[name]
    return pos
