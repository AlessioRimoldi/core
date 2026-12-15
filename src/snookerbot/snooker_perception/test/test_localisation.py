import cv2
import numpy as np

from snooker_perception.camera import CameraModel
from snooker_perception.geometry import look_at
from snooker_perception.localisation import localise
from snooker_perception.table_model import TableEdges


def rectangle(hw, hl, z, step=0.005):
    """Boundary points and tangents of a rectangle |x| <= hw, |y| <= hl at height z."""
    corners = np.array([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl], [-hw, -hl]])
    pts, tans = [], []
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        n = int(np.linalg.norm(b - a) / step)
        t = (np.arange(n) + 0.5) / n
        pts.append(np.c_[a + t[:, None] * (b - a), np.full(n, z)])
        tans.append(np.repeat([[*(b - a) / np.linalg.norm(b - a), 0.0]], n, axis=0))
    return np.vstack(pts), np.vstack(tans)


def draw(cam, Rwc, c, polygons, ss=4):
    """Supersampled image of filled table-frame polygons [(points (N, 3), value)], drawn in order."""
    big = np.full((cam.height * ss, cam.width * ss), 0.6, np.float32)
    for pts, value in polygons:
        Xc = (pts - c) @ Rwc.T
        uv = (cam.project_camera(Xc) + 0.5) * ss - 0.5
        cv2.fillPoly(big, [np.round(uv * 16).astype(np.int32)], value, lineType=cv2.LINE_AA, shift=4)
    return big.reshape(cam.height, ss, cam.width, ss).mean((1, 3))


def test_edges_recover_the_pose_of_a_synthetic_table():
    cam = CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 8.0)
    Rwc, c = look_at([0.95, -0.3, 0.5], [-0.2, 0.4, 0.0])
    rail, rail_t = rectangle(1.03, 1.92, 0.04, 0.002)
    cushion, cushion_t = rectangle(0.95, 1.85, 0.04, 0.002)
    bed, bed_t = rectangle(0.889, 1.7845, 0.0, 0.002)
    img = draw(cam, Rwc, c, [(rail, 0.15), (cushion, 0.5), (bed, 0.3)])
    edges = TableEdges(np.vstack([rail, cushion, bed]), np.vstack([rail_t, cushion_t, bed_t]),
                       np.zeros(len(rail) + len(cushion) + len(bed), int), np.zeros(len(rail) + len(cushion) + len(bed), int))
    # start 2 cm and 1 deg (heading) off, as from the robot's odometry
    yaw = np.radians(1.0)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    res = localise(cam, img, edges, None, Rwc @ Rz.T, c + [0.02, -0.015, 0.0], span_xy=0.06, span_yaw_deg=2.0)
    dR = np.degrees(np.linalg.norm(cv2.Rodrigues(res.Rwc @ Rwc.T)[0]))
    assert res.ok, res
    # floor set by the drawing, not the solver (2026-11-27: 0.010 deg / 1.1 mm at 4x supersampling,
    # 0.009 deg / 0.87 mm at 8x; more iterations change nothing)
    assert dR < 0.02 and np.linalg.norm(res.c - c) < 0.002, (dR, np.linalg.norm(res.c - c))


def test_refine_returns_a_consistent_pose_when_a_window_finds_no_edges(monkeypatch):
    """A window that finds too few edges ends refine with the pose reached so far, marked as failed.

    It used to return the latest rotation with the starting position, and no sigmas.
    """
    import snooker_perception.localisation as loc

    cam = CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 8.0)
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-0.5, 0.5, (300, 2)), rng.uniform(1.5, 2.5, 300)]
    T = np.c_[rng.normal(size=(300, 2)), np.zeros(300)]
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    offsets = 0.5 + 0.05 * rng.standard_normal(300)

    def edges_only_in_wide_windows(grey, uv, nrm, window, *args, **kwargs):
        return offsets[: len(uv)], np.full(len(uv), window >= 12)

    monkeypatch.setattr(loc, "search_edges", edges_only_in_wide_windows)
    grey = np.zeros((10, 10))
    R12, c12, n12, _ = loc.refine(cam, grey, X, T, np.eye(3), np.zeros(3), [12], iters=2)
    R, c, n_in, rms = loc.refine(cam, grey, X, T, np.eye(3), np.zeros(3), [12, 8], iters=2)
    assert n12 > 0 and n_in == 0 and np.isnan(rms)
    assert loc.refine.last_cov == (np.inf, np.inf)
    assert np.degrees(np.arccos(min(1.0, (np.trace(R) - 1) / 2))) > 1e-3  # the pose did move
    np.testing.assert_allclose(R, R12, atol=1e-12)
    np.testing.assert_allclose(c, c12, atol=1e-12)


def test_rotation_sigma_is_a_true_angle_at_any_heading():
    """refine's rotation sigma must be the angle the camera can turn, not the Rodrigues vector's
    spread (1.25-1.53x larger for table views, which turn the camera by ~175 degrees)."""
    from snooker_perception.localisation import _pose_sigmas

    rng = np.random.default_rng(0)
    Rwc, c = look_at([np.sin(np.radians(8)), np.cos(np.radians(8)), 0.2], [0.0, 0.0, 0.2 - np.tan(np.radians(10))])
    rvec = cv2.Rodrigues(Rwc)[0]
    tvec = -Rwc @ np.asarray(c, float)[:, None]
    M = rng.normal(size=(6, 6))
    A = M @ M.T * 1e8 + np.eye(6) * 1e6  # a normal matrix with correlated, uneven sigmas
    _, s_rot = _pose_sigmas(A, rvec, tvec, 1.0)
    cov = np.linalg.inv(A)
    turns = []
    for d in rng.multivariate_normal(np.zeros(6), cov, 20000):
        rel = Rwc.T @ cv2.Rodrigues(rvec + d[:3, None])[0]  # small turns: the skew part is the rotation vector
        turns.append(0.5 * np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]))
    sampled = np.degrees(np.sqrt(np.linalg.eigvalsh(np.cov(np.array(turns).T)).max()))
    assert abs(s_rot / sampled - 1) < 0.05, (s_rot, sampled)


def test_localise_without_edges_or_tags_is_not_ok():
    cam = CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 8.0)
    Rwc, c = look_at([0.0, -1.8, 0.5], [0.0, -0.3, 0.0])
    result = localise(cam, np.zeros((cam.height, cam.width), np.float32), None, None, Rwc, c)
    assert not result.ok
