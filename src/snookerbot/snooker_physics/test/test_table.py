import numpy as np

from snooker_physics import BallParams, TableSpec, build_geometry, standard_layout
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
    # 6 rails + 8 corner facings (the middle-pocket arcs reach the backing, so they have no facing)
    assert geo.line_p0.shape == (14, 2)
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


def test_jaws_join_rails_and_facings_smoothly():
    spec = TableSpec()
    geo = build_geometry(spec)
    for c, r, d, cos_half in zip(geo.arc_c, geo.arc_r, geo.arc_dir, geo.arc_cos_half, strict=True):
        half = np.arccos(cos_half)
        ends = [c + r * rot(d, half), c + r * rot(d, -half)]
        # each end of the arc touches the end of a straight segment
        segment_ends = np.vstack([geo.line_p0, geo.line_p1])
        touching = [np.min(np.linalg.norm(segment_ends - e, axis=1)) for e in ends]
        is_middle = np.isclose(r, spec.middle_jaw_radius)
        assert min(touching) < 1e-12  # the rail end
        if not is_middle:
            assert max(touching) < 1e-12  # the facing start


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
