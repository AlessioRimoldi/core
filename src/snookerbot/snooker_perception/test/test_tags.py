import numpy as np

from snooker_perception.camera import CameraModel
from snooker_perception.geometry import look_at, tag_corners
from snooker_perception.tags import detect, marker_image, solve_pose


def test_pose_from_exact_tag_corners_with_distortion():
    cam = CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 8.0)
    model = tag_corners()
    Rwc, c = look_at([0.95, 0.3, 0.5], [0.0, -0.4, 0.0])
    uv, depth = cam.project(model.reshape(-1, 3), Rwc, c)
    uv = uv.reshape(-1, 4, 2)
    seen = (depth.reshape(-1, 4) > 0).all(1) & ((uv >= 0) & (uv < [cam.width, cam.height])).all((1, 2))
    det = {i: uv[i] for i in np.flatnonzero(seen)}
    assert len(det) >= 3
    Re, ce, ids, rms = solve_pose(det, model, cam)
    assert rms < 1e-6 and np.abs(Re - Rwc).max() < 1e-8 and np.abs(ce - c).max() < 1e-8


def test_detected_corners_use_the_pixel_centre_convention():
    """Black square spanning pixels [m, m + n) has its corners at m - 0.5 and m + n - 0.5."""
    cell = 12
    img = marker_image(5, cell_px=cell)
    canvas = np.full((400, 400), 255, np.uint8)
    canvas[100 : 100 + img.shape[0], 140 : 140 + img.shape[1]] = img
    det = detect(canvas)
    assert list(det) == [5]
    m0 = np.array([140 + cell, 100 + cell]) - 0.5
    n = 8 * cell
    expected = m0 + np.array([[0, 0], [n, 0], [n, n], [0, n]])
    assert np.abs(det[5] - expected).max() < 0.3
