import numpy as np
import pytest

from snooker_perception.camera import CameraModel, fit_distortion, load_parts


@pytest.fixture
def cam():
    return CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 8.0)


def test_default_camera_matches_the_datasheets(cam):
    assert cam.f_px == pytest.approx(8.5 / 2.74e-3)
    assert (cam.width, cam.height) == (5144, 3868)  # 14.1 x 10.6 mm, even for the Bayer period
    h, v = cam.fov_deg
    assert h == pytest.approx(79.2, abs=0.3) and v == pytest.approx(63.8, abs=0.3)  # Kowa: 79.2 x 63.8 deg
    assert all(o % 2 == 0 for o in cam.origin)


def test_distortion_fit_follows_the_curve(cam):
    c = np.array(cam.lens.distortion)
    r = np.tan(np.radians(c[:, 0]))
    k = fit_distortion(c)
    assert np.abs((k[0] * r**2 + k[1] * r**4 + k[2] * r**6) * 100 - c[:, 1]).max() < 0.1  # graph read to ~0.05 %


def test_project_and_undistort_round_trip(cam):
    rng = np.random.default_rng(0)
    uv = rng.uniform([0, 0], [cam.width - 1, cam.height - 1], (200, 2))
    xy = cam.undistort(uv)
    assert np.abs(cam.project_camera(np.c_[xy, np.ones(len(xy))]) - uv).max() < 1e-8


def test_swapping_parts_changes_only_what_each_part_owns(cam):
    lens12 = CameraModel.from_catalogue("imx540_colour", "kowa_lm12fc24m", 8.0)
    assert lens12.f_px == pytest.approx(12.0 / 2.74e-3)
    assert not np.allclose(lens12.dist, cam.dist)
    assert (lens12.width, lens12.height) == (cam.width, cam.height)
    mono = CameraModel.from_catalogue("imx540_mono", "kowa_lm8fc24m", 8.0)
    assert mono.sensor.mono and np.allclose(mono.K, cam.K) and np.allclose(mono.dist, cam.dist)


def test_unknown_part_and_bad_aperture_are_rejected():
    with pytest.raises(KeyError):
        load_parts("imx540_colour", "no_such_lens")
    with pytest.raises(ValueError):
        CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 1.4)


def test_depth_of_field_grows_when_stopping_down():
    near8 = CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 8.0)
    near11 = CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 11.0)
    assert near11.depth_of_field_m(near11.hyperfocal_m)[0] < near8.depth_of_field_m(near8.hyperfocal_m)[0]


def test_triangulation_recovers_a_point():
    from snooker_perception.geometry import triangulate

    rng = np.random.default_rng(1)
    X = np.array([0.1, -0.2, 1.5])
    origins = rng.normal(0, 0.15, (6, 3))
    assert np.abs(triangulate(origins, X - origins) - X).max() < 1e-12
