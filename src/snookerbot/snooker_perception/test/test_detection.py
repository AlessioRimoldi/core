import cv2
import numpy as np
import pytest

from snooker_perception.camera import CameraModel
from snooker_perception.detection import fit_centre, fit_cone, silhouette, sphere_box
from snooker_perception.sensor import expose
from snooker_perception.synthetic import sphere_image

R = 0.02625


def tangent_rays(C, n, rng):
    """Unit rays tangent to a sphere of radius R at camera-frame centre C."""
    a = C / np.linalg.norm(C)
    alpha = np.arcsin(R / np.linalg.norm(C))
    e1 = np.cross(a, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    t = rng.uniform(0, 2 * np.pi, n)
    return np.cos(alpha) * a + np.sin(alpha) * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2), a, alpha


def test_cone_fit_recovers_the_sphere_centre_direction():
    rng = np.random.default_rng(0)
    C = np.array([0.4, -0.2, 1.3])
    d, a, alpha = tangent_rays(C, 200, rng)
    ax, al, res = fit_cone(d, d.mean(0), alpha * 1.1, 3000.0)
    assert np.linalg.norm(ax - a) < 1e-12 and al == pytest.approx(alpha, abs=1e-12)


def test_image_ellipse_centre_is_not_the_projected_ball_centre():
    """Why the cone fit is needed: off axis, perspective moves the outline's centre outwards.

    The ball centre projects onto the cone axis, not onto the centre of the ellipse in the image.
    """
    cam = CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 8.0)
    for C, lo, hi in (([0.0, 0.0, 1.3], 0.0, 1e-3), ([0.4, -0.2, 1.3], 0.2, 1.0)):
        C = np.array(C)
        a = C / np.linalg.norm(C)
        (cx, cy), _, _ = cv2.fitEllipse(silhouette(cam, a, np.arcsin(R / np.linalg.norm(C))).astype(np.float32))
        shift = np.array([cx, cy]) - cam.project_camera(a[None])[0]
        assert lo <= np.linalg.norm(shift) <= hi
        if lo > 0:  # outwards, along the ball's direction in the image
            assert shift @ C[:2] / (np.linalg.norm(shift) * np.linalg.norm(C[:2])) > 0.99


@pytest.mark.parametrize(("sensor", "bands"), [
    ("imx540_mono", [("g", 1)]),
    ("imx540_colour", [("r", 1), ("g", -1)]),  # red ball on green cloth: brighter in red, darker in green
])
@pytest.mark.parametrize("partial", [False, True])
def test_centre_from_an_analytic_image_is_unbiased(sensor, bands, partial):
    """Area-integrated silhouette, lens distortion, diffraction at f/8, colour filter, ADC; no noise:
    the method's own bias stays within 0.02 px, a fifth of the 0.1 px aiming budget. Measured
    2026-11-27: <= 0.007 px except a colour-sensor ball in the image corner with the lower arc
    dropped, 0.0105 px (blur on a curved edge shifts it inwards; on a partial arc that does not cancel)."""
    cam = CameraModel.from_catalogue(sensor, "kowa_lm8fc24m", 8.0)
    errs = []
    for C in ([0.0, 0.0, 0.8], [0.45, -0.25, 0.9], [-0.7, 0.4, 1.4]):  # centre, mid-field, near the corner
        C = np.array(C)
        uv = cam.project_camera(C[None])[0]
        r = cam.f_px * R / np.linalg.norm(C)
        x0, y0, w, h = sphere_box(cam, C, R, 0.6 * r)  # beyond the fit's search window
        tile = sphere_image(cam, C[None], R, [0.9, 0.15, 0.1], [0.05, 0.35, 0.1], (x0, y0, w, h), ss=6)
        full = np.zeros((cam.height, cam.width, 3))
        full[y0 : y0 + h, x0 : x0 + w] = tile
        raw = expose(cam, full, 5000.0, None)
        down = np.array([0.0, 1.0]) if partial else None
        fit = fit_centre(raw, cam, uv + [1.5, -1.0], r * 1.05, bands, down)
        errs.append(np.linalg.norm(fit.uv - uv))
    assert max(errs) < 0.02, errs


def test_mono_sensor_counts_each_edge_point_once():
    """A mono sensor's three "bands" are one plane: asking for all three must not triple the points
    (the angular sigma downstream scales with 1 / sqrt(points))."""
    cam = CameraModel.from_catalogue("imx540_mono", "kowa_lm8fc24m", 8.0)
    C = np.array([0.45, -0.25, 0.9])
    uv = cam.project_camera(C[None])[0]
    r = cam.f_px * R / np.linalg.norm(C)
    x0, y0, w, h = sphere_box(cam, C, R, 0.6 * r)
    tile = sphere_image(cam, C[None], R, [0.9, 0.15, 0.1], [0.05, 0.35, 0.1], (x0, y0, w, h), ss=6)
    full = np.zeros((cam.height, cam.width, 3))
    full[y0 : y0 + h, x0 : x0 + w] = tile
    raw = expose(cam, full, 5000.0, None)
    one = fit_centre(raw, cam, uv + [1.5, -1.0], r * 1.05, [("g", 1)])
    three = fit_centre(raw, cam, uv + [1.5, -1.0], r * 1.05, [("r", 1), ("g", 1), ("b", 1)])
    assert one.n_points == three.n_points
