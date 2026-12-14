"""A camera is a sensor plus a lens, each an entry of the parts catalogue (config/cameras.yaml).

Conventions (OpenCV): camera frame x right, y down, z forward; pixel (0, 0) is the centre of the
top-left pixel. The image is the part of the sensor the lens covers (max_format_mm), centred and
aligned to the colour-filter period so the crop keeps the Bayer phase.

Lens distortion follows the OpenCV radial model, fitted to the lens's F-tan(theta) distortion curve:
with r = tan(theta) the undistorted normalised radius, r_d = r (1 + k1 r^2 + k2 r^4 + k3 r^6).
"""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

CATALOGUE = Path(__file__).resolve().parents[1] / "config" / "cameras.yaml"
if not CATALOGUE.exists():  # installed without --symlink-install: config/ is in the share directory
    from ament_index_python.packages import get_package_share_directory

    CATALOGUE = Path(get_package_share_directory("snooker_perception")) / "config" / "cameras.yaml"
COC_PX = 2.0  # circle of confusion for depth of field [px]
WAVELENGTH_UM = {"r": 0.61, "g": 0.535, "b": 0.465}  # band centres for diffraction


@dataclass(frozen=True)
class SensorSpec:
    name: str
    resolution: tuple[int, int]  # width, height [px]
    pixel_um: float
    colour_filter: str  # Bayer phase such as "RGGB", or "mono"
    qe: dict  # quantum efficiency per band: r, g, b
    full_well_e: float
    read_noise_e: float
    adc_bits: int
    fps: float
    max_gain_db: float = 0.0  # analog gain available above unity

    @property
    def mono(self) -> bool:
        return self.colour_filter == "mono"


@dataclass(frozen=True)
class LensSpec:
    name: str
    focal_length_mm: float
    f_number_range: tuple[float, float]
    max_format_mm: tuple[float, float]  # width, height covered without dark corners
    distortion: tuple  # ((field angle [deg], F-tan(theta) distortion [%]), ...)
    relative_illumination: tuple | None  # ((image height [mm], fraction), ...) at full aperture
    min_object_distance_m: float
    weight_g: float


def load_parts(sensor: str, lens: str, path: Path = CATALOGUE) -> tuple[SensorSpec, LensSpec]:
    cat = yaml.safe_load(Path(path).read_text())
    for kind, name in (("sensors", sensor), ("lenses", lens)):
        if name not in cat[kind]:
            raise KeyError(f"no {kind[:-1]} '{name}' in {path}; known: {', '.join(cat[kind])}")
    s, ln = cat["sensors"][sensor], cat["lenses"][lens]
    sens = SensorSpec(
        sensor, tuple(s["resolution"]), s["pixel_um"], s["colour_filter"], dict(s["qe"]),
        s["full_well_e"], s["read_noise_e"], s["adc_bits"], s["fps"], s.get("max_gain_db", 0.0),
    )
    ri = ln.get("relative_illumination")
    lens_spec = LensSpec(
        lens, ln["focal_length_mm"], tuple(ln["f_number_range"]), tuple(ln["max_format_mm"]),
        tuple(map(tuple, ln["distortion"])), tuple(map(tuple, ri)) if ri else None,
        ln["min_object_distance_m"], ln["weight_g"],
    )
    return sens, lens_spec


def fit_distortion(curve) -> np.ndarray:
    """k1, k2, k3 of the OpenCV radial model from an F-tan(theta) distortion curve."""
    c = np.asarray(curve, float)
    r = np.tan(np.radians(c[:, 0]))
    A = np.stack([r**2, r**4, r**6], 1)
    return np.linalg.lstsq(A, c[:, 1] / 100, rcond=None)[0]


@dataclass
class CameraModel:
    sensor: SensorSpec
    lens: LensSpec
    f_number: float
    gain: float = 1.0  # analog gain: the ADC's full scale is full_well / gain electrons (sensor.expose)
    width: int = field(init=False)
    height: int = field(init=False)
    origin: tuple[int, int] = field(init=False)  # crop origin on the sensor [px]
    f_px: float = field(init=False)
    K: np.ndarray = field(init=False)
    dist: np.ndarray = field(init=False)  # OpenCV (k1, k2, p1, p2, k3)

    @classmethod
    def from_catalogue(cls, sensor: str, lens: str, f_number: float, path: Path = CATALOGUE) -> "CameraModel":
        return cls(*load_parts(sensor, lens, path), f_number)

    def __post_init__(self):
        lo, hi = self.lens.f_number_range
        if not lo <= self.f_number <= hi:
            raise ValueError(f"f/{self.f_number} outside {self.lens.name}'s range f/{lo}-{hi}")
        pitch = self.sensor.pixel_um * 1e-3
        period = 2  # also for mono, so colour and mono versions of a sensor share the pixel grid (and renders)
        size = []
        for n, fmt in zip(self.sensor.resolution, self.lens.max_format_mm, strict=True):
            size.append(min(n, int(fmt / pitch) // period * period))
        self.width, self.height = size
        self.origin = tuple((n - s) // 2 // period * period for n, s in zip(self.sensor.resolution, size, strict=True))
        self.f_px = self.lens.focal_length_mm / pitch
        self.K = np.array([[self.f_px, 0, (self.width - 1) / 2], [0, self.f_px, (self.height - 1) / 2], [0, 0, 1.0]])
        k1, k2, k3 = fit_distortion(self.lens.distortion)
        self.dist = np.array([k1, k2, 0.0, 0.0, k3])

    # --- derived optics -------------------------------------------------------------------------
    @property
    def pitch_mm(self) -> float:
        return self.sensor.pixel_um * 1e-3

    @property
    def fov_deg(self) -> tuple[float, float]:
        """Horizontal and vertical field of view of the pinhole model."""
        return tuple(2 * np.degrees(np.arctan(n / 2 / self.f_px)) for n in (self.width, self.height))

    @property
    def hyperfocal_m(self) -> float:
        f = self.lens.focal_length_mm
        return (f * f / (self.f_number * COC_PX * self.pitch_mm) + f) * 1e-3

    def depth_of_field_m(self, focus_m: float) -> tuple[float, float]:
        h, f = self.hyperfocal_m, self.lens.focal_length_mm * 1e-3
        near = focus_m * (h - f) / (h + focus_m - 2 * f)
        far = focus_m * (h - f) / (h - focus_m) if focus_m < h else np.inf
        return near, far

    def psf_sigma_px(self, band: str) -> float:
        """Gaussian approximation of the diffraction blur (Airy core, sigma = 0.42 lambda N) [px].

        Lens aberrations would add to it; the catalogue has no MTF data, so they are left out."""
        return 0.42 * WAVELENGTH_UM[band] * self.f_number / self.sensor.pixel_um

    def relative_illumination(self, uv: np.ndarray) -> np.ndarray:
        """Lens fall-off at pixels uv (full aperture curve; 1 if the lens has none)."""
        if self.lens.relative_illumination is None:
            return np.ones(len(uv))
        c = np.asarray(self.lens.relative_illumination)
        h = np.hypot(*(uv - self.K[:2, 2]).T) * self.pitch_mm
        return np.interp(h, c[:, 0], c[:, 1])

    # --- projection -----------------------------------------------------------------------------
    def distort_normalised(self, xy: np.ndarray) -> np.ndarray:
        k1, k2, _, _, k3 = self.dist
        r2 = (xy**2).sum(-1, keepdims=True)
        return xy * (1 + r2 * (k1 + r2 * (k2 + r2 * k3)))

    def project_camera(self, Xc: np.ndarray, distort: bool = True) -> np.ndarray:
        """Pixels of camera-frame points (N, 3)."""
        xy = Xc[:, :2] / Xc[:, 2:]
        if distort:
            xy = self.distort_normalised(xy)
        return xy * self.f_px + self.K[:2, 2]

    def project(self, X: np.ndarray, Rwc: np.ndarray, c: np.ndarray, distort: bool = True):
        """Pixels and depths of world points X (N, 3) for a camera with world-to-camera rotation Rwc at c."""
        Xc = (np.asarray(X, float) - c) @ Rwc.T
        return self.project_camera(Xc, distort), Xc[:, 2]

    def undistort(self, uv: np.ndarray) -> np.ndarray:
        """Normalised undistorted coordinates (N, 2) of distorted pixels uv (N, 2)."""
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)
        out = cv2.undistortPointsIter(np.asarray(uv, np.float64).reshape(-1, 1, 2), self.K, self.dist, None, None, crit)
        return out.reshape(-1, 2)

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Unit viewing rays in the camera frame (N, 3) through distorted pixels uv."""
        xy = self.undistort(uv)
        d = np.c_[xy, np.ones(len(xy))]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def tile(self, x0: int, y0: int, w: int, h: int) -> dict:
        """Intrinsics of the sub-image [x0, x0 + w) x [y0, y0 + h) at full pixel pitch."""
        return dict(fx=self.f_px, fy=self.f_px, cx=self.K[0, 2] - x0, cy=self.K[1, 2] - y0, width=w, height=h)

    def summary(self) -> str:
        h, v = self.fov_deg
        near, _ = self.depth_of_field_m(self.hyperfocal_m)
        return (
            f"{self.sensor.name} + {self.lens.name} at f/{self.f_number:g}: {self.width} x {self.height} px, "
            f"f = {self.f_px:.0f} px, FOV {h:.1f} x {v:.1f} deg, sharp from {near:.2f} m (focus at hyperfocal "
            f"{self.hyperfocal_m:.2f} m), k1..k3 = {self.dist[0]:.4f}, {self.dist[1]:.4f}, {self.dist[4]:.4f}"
        )
