import numpy as np
import pytest

from snooker_perception.camera import CameraModel
from snooker_perception.sensor import demosaic, electrons_per_unit, expose, planes, to_electrons


@pytest.fixture(params=["imx540_colour", "imx540_mono"])
def cam(request):
    return CameraModel.from_catalogue(request.param, "kowa_lm8fc24m", 8.0)


def test_photon_transfer(cam):
    """Mean = signal, variance = signal + read noise^2 (in electrons), per band site."""
    hdr = np.full((200, 200, 3), [1.0, 2.0, 0.5])
    mean_e = electrons_per_unit(cam, hdr) * 2000.0
    raw = np.stack([expose(cam, hdr, 2000.0, np.random.default_rng(i)) for i in range(20)])
    e = to_electrons(cam, raw)
    step = cam.sensor.full_well_e / (2**cam.sensor.adc_bits - 1)
    for img, _ in planes(cam, np.arange(e[0].size).reshape(e[0].shape), "g"):
        rows, cols = np.unravel_index(img.ravel(), e[0].shape)
        m = mean_e[rows, cols]
        x = e[:, rows, cols]
        assert x.mean() == pytest.approx(m.mean(), rel=0.01)
        assert x.var(0, ddof=1).mean() == pytest.approx(m.mean() + cam.sensor.read_noise_e**2 + step**2 / 12, rel=0.03)


def test_bayer_sites_see_their_band_only():
    cam = CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 8.0)
    e = electrons_per_unit(cam, np.tile([1.0, 0.0, 0.0], (4, 4, 1)))  # red light
    assert e[0, 0] == pytest.approx(cam.sensor.qe["r"]) and e[0, 1] == 0 and e[1, 0] == 0 and e[1, 1] == 0


@pytest.mark.parametrize("light", [0, 1, 2])
def test_demosaic_keeps_the_colour(light):
    cam = CameraModel.from_catalogue("imx540_colour", "kowa_lm8fc24m", 8.0)
    hdr = np.zeros((32, 32, 3))
    hdr[..., light] = 1.0
    rgb = demosaic(cam, expose(cam, hdr, 5000.0, None))
    assert np.argmax(rgb[16, 16]) == light


def test_saturation_clips_at_full_well(cam):
    raw = expose(cam, np.full((4, 4, 3), 1.0), 1e6, None)
    assert raw.max() == 2**cam.sensor.adc_bits - 1
