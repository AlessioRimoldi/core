"""From a linear render to the raw image a sensor would deliver, and back to colour.

The render's three channels are treated as radiance in three bands (no spectra). A colour pixel
collects its own band (QE of that channel); a mono pixel collects all three (sum of band QEs).

Exposure is a scale from render units to photons. `auto_exposure` gives unlimited light (the frame
fills the well); `exposure_for` gives a real exposure time under a real light level, set by one number
S: green electrons per pixel per ms on the cloth for the reference camera (REF_*, the GT rig's
Atlas10 at f/2.8). Other cameras collect more or less by pixel area / N^2 and their QE. The camera's
analog gain (CameraModel.gain, `pick_gain`) then sets how many electrons fill the ADC.
"""

import cv2
import numpy as np

from .camera import CameraModel

# (row, column) of each colour within the 2 x 2 Bayer period
_SITES = {
    "RGGB": {"r": [(0, 0)], "g": [(0, 1), (1, 0)], "b": [(1, 1)]},
    "BGGR": {"b": [(0, 0)], "g": [(0, 1), (1, 0)], "r": [(1, 1)]},
    "GRBG": {"g": [(0, 0), (1, 1)], "r": [(0, 1)], "b": [(1, 0)]},
    "GBRG": {"g": [(0, 0), (1, 1)], "b": [(0, 1)], "r": [(1, 0)]},
}
# OpenCV names a Bayer pattern by the 2 x 2 block starting at the second row and column, so an RGGB
# sensor (red at the top-left pixel) is OpenCV's "BG"
_CV_BAYER = {"RGGB": cv2.COLOR_BayerBG2RGB_EA, "BGGR": cv2.COLOR_BayerRG2RGB_EA,
             "GRBG": cv2.COLOR_BayerGB2RGB_EA, "GBRG": cv2.COLOR_BayerGR2RGB_EA}
BANDS = ("r", "g", "b")


def electrons_per_unit(cam: CameraModel, hdr: np.ndarray) -> np.ndarray:
    """Mean electrons per pixel for a render with exposure 1 (before scaling and noise), (H, W)."""
    q = cam.sensor.qe
    if cam.sensor.mono:
        return sum(q[b] * hdr[..., i] for i, b in enumerate(BANDS))
    e = np.zeros(hdr.shape[:2])
    for i, b in enumerate(BANDS):
        for r0, c0 in _SITES[cam.sensor.colour_filter][b]:
            e[r0::2, c0::2] = q[b] * hdr[r0::2, c0::2, i]
    return e


def illumination(cam: CameraModel, shape: tuple[int, int], x0: int = 0, y0: int = 0) -> np.ndarray:
    """Lens fall-off over an image (or tile at x0, y0) of the given shape."""
    v, u = np.mgrid[y0 : y0 + shape[0], x0 : x0 + shape[1]]
    return cam.relative_illumination(np.c_[u.ravel(), v.ravel()]).reshape(shape)


def auto_exposure(cam: CameraModel, hdr: np.ndarray, fill: float = 0.8, percentile: float = 99.9) -> float:
    """Exposure that puts the given percentile of the pixel signal at fill x full well."""
    return fill * cam.sensor.full_well_e / np.percentile(electrons_per_unit(cam, hdr), percentile)


REF_PIXEL_UM, REF_QE_G, REF_F_NUMBER = 2.74, 0.53, 2.8  # the camera S is quoted for: IMX537 at f/2.8


def exposure_for(cam: CameraModel, cloth_g: float, light: float, t_ms: float) -> float:
    """Exposure scale for t_ms under light S (green electrons per pixel per ms on the cloth for the
    reference camera); cloth_g is the render's green value on the cloth (same scene for every camera)."""
    area = (cam.sensor.pixel_um / REF_PIXEL_UM) ** 2
    return light * t_ms / (REF_QE_G * cloth_g) * area * (REF_F_NUMBER / cam.f_number) ** 2


def pick_gain(cam: CameraModel, hdr: np.ndarray, exposure: float, fill: float = 0.8, percentile: float = 99.9) -> float:
    """Analog gain that puts the given percentile of the mean signal at fill x the ADC's full scale,
    between 1 and the sensor's maximum."""
    e = np.percentile(electrons_per_unit(cam, hdr), percentile) * exposure
    return float(np.clip(fill * cam.sensor.full_well_e / max(e, 1e-12), 1.0, 10 ** (cam.sensor.max_gain_db / 20)))


def blur(cam: CameraModel, hdr: np.ndarray) -> np.ndarray:
    """Diffraction blur per band at the camera's f-number (renders are perfect pinholes)."""
    out = np.empty(hdr.shape, np.float32)
    for i, b in enumerate(BANDS):
        out[..., i] = cv2.GaussianBlur(hdr[..., i].astype(np.float32), (0, 0), cam.psf_sigma_px(b),
                                       borderType=cv2.BORDER_REPLICATE)
    return out


def expose(cam: CameraModel, hdr: np.ndarray, exposure: float, rng: np.random.Generator | None,
           falloff: np.ndarray | None = None, optics: bool = True) -> np.ndarray:
    """Raw digital numbers (uint16, H x W): lens blur, fall-off, shot noise, read noise, saturation, ADC.

    rng None gives the noise-free mean signal (still quantised by the ADC). optics False skips the blur.
    The analog gain cam.gain scales electrons before the ADC (read noise stays in electrons).
    """
    e = electrons_per_unit(cam, blur(cam, hdr) if optics else hdr) * exposure
    if falloff is not None:
        e = e * falloff
    if rng is not None:
        e = rng.poisson(np.clip(e, 0, None)).astype(float) + rng.normal(0, cam.sensor.read_noise_e, e.shape)
    full, top = cam.sensor.full_well_e, 2**cam.sensor.adc_bits - 1
    dn = np.round(np.clip(np.clip(e, 0, full) * (cam.gain * top / full), 0, top))
    return dn.astype(np.uint16)


def to_electrons(cam: CameraModel, raw: np.ndarray) -> np.ndarray:
    return raw.astype(float) * (cam.sensor.full_well_e / (2**cam.sensor.adc_bits - 1) / cam.gain)


def planes(cam: CameraModel, raw: np.ndarray, band: str) -> list[tuple[np.ndarray, tuple[int, int]]]:
    """The raw samples of one band as half-resolution images, each with its (row, column) offset.

    Plane pixel (i, j) sits at full-resolution pixel (2 i + row, 2 j + column). Mono gives the whole
    image with offset (0, 0) and period 1 (see `period`).
    """
    if cam.sensor.mono:
        return [(raw, (0, 0))]
    return [(raw[r0::2, c0::2], (r0, c0)) for r0, c0 in _SITES[cam.sensor.colour_filter][band]]


def period(cam: CameraModel) -> int:
    return 1 if cam.sensor.mono else 2


def demosaic(cam: CameraModel, raw: np.ndarray) -> np.ndarray:
    """Colour image (H, W, 3) float in electrons per band; mono gives three equal channels."""
    if cam.sensor.mono:
        return np.repeat(to_electrons(cam, raw)[..., None], 3, axis=2)
    rgb = cv2.cvtColor(raw, _CV_BAYER[cam.sensor.colour_filter])
    q = np.array([cam.sensor.qe[b] for b in BANDS])
    return to_electrons(cam, rgb) / q * q.mean()  # white-balance by QE


def grey(cam: CameraModel, raw: np.ndarray) -> np.ndarray:
    """Linear grey image (electrons, float32) for sub-pixel tag work."""
    return demosaic(cam, raw).mean(axis=2).astype(np.float32)


def grey8(cam: CameraModel, raw: np.ndarray, g: np.ndarray | None = None) -> np.ndarray:
    """8-bit grey image for the tag detector: square-root tone curve, nothing clipped.

    Clipping the brightest pixels (the tags' white margins are among them) flattens the top of the
    blurred tag edges and pulled detected corners 2-4 px inwards in the rendered check."""
    g = grey(cam, raw) if g is None else g
    return (255.0 * np.sqrt(np.clip(g, 0, None) / max(float(g.max()), 1e-9))).astype(np.uint8)
