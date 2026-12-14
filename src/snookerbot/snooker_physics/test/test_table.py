import numpy as np
import pytest

from snooker_physics import POOLTOOL_SNOOKER_GENERIC, BallParams, TableSpec, build_geometry, standard_layout
from snooker_physics import types as T


def test_parameter_array_has_every_column_once():
    arr = BallParams().to_array(3)
    assert arr.shape == (3, T.NUM_PARAMS)
    assert arr[0, T.P_R] == 0.02625
    assert arr[2, BallParams.column("mu_s")] == 0.15889
    columns = sorted(BallParams.column(name) for name in BallParams.__dataclass_fields__)
    assert columns == list(range(T.NUM_PARAMS))


def test_geometry_counts_and_symmetry():
    geo = build_geometry()
    # 6 rails + 8 corner facings + 4 middle facings
    assert geo.line_p0.shape == (18, 2)
    # pooltool's middle-pocket arcs reach the cushion backing, so they have no facing
    assert build_geometry(POOLTOOL_SNOOKER_GENERIC).line_p0.shape == (14, 2)
    assert geo.arc_c.shape == (12, 2)
    assert geo.pocket_c.shape == (6, 2)
    np.testing.assert_allclose(np.linalg.norm(geo.line_n, axis=1), 1.0)
    np.testing.assert_allclose(np.linalg.norm(geo.arc_dir, axis=1), 1.0)
    # the table is symmetric under x -> -x and y -> -y
    for arr in (geo.pocket_c, geo.arc_c):
        pts = {tuple(np.round(p, 9)) for p in arr}
        assert {(-x, y) for x, y in pts} == pts
        assert {(x, -y) for x, y in pts} == pts


def rot(v, a):
    """Rotate the 2D vector v by angle a."""
    return np.array([np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1]])


@pytest.mark.parametrize("spec", [TableSpec(), POOLTOOL_SNOOKER_GENERIC], ids=["real", "pooltool"])
def test_jaws_join_rails_and_facings_smoothly(spec):
    geo = build_geometry(spec)
    for c, r, d, cos_half in zip(geo.arc_c, geo.arc_r, geo.arc_dir, geo.arc_cos_half, strict=True):
        half = np.arccos(cos_half)
        ends = [c + r * rot(d, half), c + r * rot(d, -half)]
        # each end of the arc touches the end of a straight segment
        segment_ends = np.vstack([geo.line_p0, geo.line_p1])
        touching = [np.min(np.linalg.norm(segment_ends - e, axis=1)) for e in ends]
        has_facing = not (spec is POOLTOOL_SNOOKER_GENERIC and np.isclose(r, spec.middle_jaw_radius))
        assert min(touching) < 1e-12  # the rail end
        if has_facing:
            assert max(touching) < 1e-12  # the facing start


def test_pockets_are_open_and_capture_behind_the_mouth():
    """The jaws leave a gap wider than a ball, and a ball touching the rails is never captured."""
    spec, R = TableSpec(), 0.02625
    geo = build_geometry(spec)
    hw, hl = spec.width / 2 - R, spec.length / 2 - R  # ball centres touching the rails lie on this rectangle
    t = np.linspace(-1.0, 1.0, 2001)
    edge = np.vstack([np.c_[t * hw, np.full_like(t, hl)], np.c_[t * hw, np.full_like(t, -hl)],
                      np.c_[np.full_like(t, hw), t * hl], np.c_[np.full_like(t, -hw), t * hl]])  # fmt: skip
    for c, r in zip(geo.pocket_c, geo.pocket_r, strict=True):
        assert np.linalg.norm(edge - c, axis=1).min() > r
    # narrowest gap between the two jaw arcs of a pocket, at the nose
    arcs = list(zip(geo.arc_c, geo.arc_r, strict=True))
    for i, (ci, ri) in enumerate(arcs):
        j = min((k for k in range(len(arcs)) if k != i), key=lambda k: np.linalg.norm(arcs[k][0] - ci))
        cj, rj = arcs[j]
        assert np.linalg.norm(ci - cj) - ri - rj > 2 * R


def test_rails_lie_on_the_playing_area_boundary():
    spec = TableSpec()
    geo = build_geometry(spec)
    rails = [i for i in range(len(geo.line_p0)) if abs(abs(geo.line_n[i]).max() - 1.0) < 1e-12]
    assert len(rails) == 6
    for i in rails:
        for p in (geo.line_p0[i], geo.line_p1[i]):
            d = p @ geo.line_n[i]
            assert np.isclose(d, spec.width / 2) or np.isclose(d, spec.length / 2)


def test_standard_layout_has_no_overlaps_and_is_on_the_table():
    spec = TableSpec()
    R = 0.02625
    pos = standard_layout(spec, R)
    assert pos.shape == (T.NUM_BALLS, 2)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(T.NUM_BALLS)
    assert d.min() > 2 * R
    assert np.all(np.abs(pos[:, 0]) < spec.width / 2 - R)
    assert np.all(np.abs(pos[:, 1]) < spec.length / 2 - R)
    # cue ball inside the D
    brown = spec.spots()["brown"]
    assert np.linalg.norm(pos[T.CUE_BALL] - brown) < spec.d_radius and pos[T.CUE_BALL, 1] < brown[1]


def test_table_colliders_match_the_playing_area():
    """The collision primitives leave the bed open above z = 0, and the rails start at the cushion noses."""
    from snooker_physics.table_collision import load_table_collision

    spec = TableSpec()
    hw, hl = spec.width / 2, spec.length / 2
    primitives = load_table_collision()
    assert len(primitives) == 13
    for p in primitives:
        c = np.array(p["xyz"])
        if p["type"] == "cylinder":
            assert c[2] + p["length"] / 2 <= 0.0  # the legs stay below the bed
            continue
        lo, hi = c - np.array(p["size"]) / 2, c + np.array(p["size"]) / 2
        if hi[2] > 1e-9:  # above the bed: must not reach into the playing area
            assert lo[2] >= -1e-9
            assert lo[0] >= hw - 1e-3 or hi[0] <= -hw + 1e-3 or lo[1] >= hl - 1e-3 or hi[1] <= -hl + 1e-3, p["name"]
    rails = {p["name"]: p for p in primitives if p["name"].startswith("rail_")}
    inner = {
        "rail_left": rails["rail_left"]["xyz"][0] + rails["rail_left"]["size"][0] / 2,
        "rail_right": rails["rail_right"]["xyz"][0] - rails["rail_right"]["size"][0] / 2,
        "rail_baulk": rails["rail_baulk"]["xyz"][1] + rails["rail_baulk"]["size"][1] / 2,
        "rail_top": rails["rail_top"]["xyz"][1] - rails["rail_top"]["size"][1] / 2,
    }
    np.testing.assert_allclose(list(inner.values()), [-hw, hw, -hl, hl], atol=1e-3)
