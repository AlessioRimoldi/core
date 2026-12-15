"""Find the balls in an image, label them by colour, and measure each centre to sub-pixel precision.

1. Detection (`find_balls`): on a demosaiced, downscaled image, pixels whose chroma differs from the
   cloth's (or that are much brighter) inside the projected table; components split at distance-
   transform maxima; kept if ball-sized for their distance; labelled by nearest palette colour.
2. Centre (`fit_centre`): edge points on the raw samples of the band with the most ball/cloth contrast
   for that colour (no demosaicing), found as gradient peaks along radial profiles; the lower arc
   (shadow, contact) is dropped. The silhouette of a sphere is a circular cone from the camera
   centre, so the fit is that cone: unit axis a (the direction of the sphere centre, which is the
   cone correction) and half-angle alpha, from the undistorted edge rays. Range = R / sin(alpha).
3. Position (`ball_position`): the axis ray meets the plane z = R.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from .camera import CameraModel
from .geometry import ray_plane
from .sensor import BANDS, demosaic, period, planes

BALL_NAMES = ("cue", "red", "yellow", "green", "brown", "blue", "pink", "black")
DOWN = 4  # detection works on the image downscaled by this factor
EPS_E = 20.0  # electrons added before taking logs of colour ratios
LOWER_ARC_DEG = 75.0  # edge points within this angle of the image direction to the contact point are dropped


def features(rgb: np.ndarray) -> np.ndarray:
    """(..., 3): log(R/G), log(B/G), log(mean): chroma that ignores shading, plus brightness."""
    r, g, b = (rgb[..., i] + EPS_E for i in range(3))
    return np.stack([np.log(r / g), np.log(b / g), np.log((r + g + b) / 3)], -1)


@dataclass
class Palette:
    """Colour model learned from one image with known balls, as on the real table with balls on spots."""

    cloth: np.ndarray  # mean feature of the cloth
    cloth_spread: np.ndarray  # robust std of the cloth features
    colours: dict = field(default_factory=dict)  # label -> mean feature of the ball body
    # label -> [(band, polarity)]: bands with enough ball/cloth contrast at the edge; polarity +1 if the
    # ball edge is brighter than the cloth in that band
    bands: dict = field(default_factory=dict)

    def classify(self, f: np.ndarray) -> tuple[str, float]:
        w = np.array([1.0, 1.0, 0.5])  # brightness varies with shading: weigh it less
        d = {k: float(np.linalg.norm((f - v) * w)) for k, v in self.colours.items()}
        k = min(d, key=d.get)
        return k, d[k]


def clip_to_view(cam: CameraModel, poly: np.ndarray, slack: float = 1.15) -> np.ndarray:
    """Clip a camera-frame polygon (N, 3) to the view frustum widened by slack (Sutherland-Hodgman),
    so that only points where the lens model is valid get projected."""
    tx, ty = slack * cam.width / 2 / cam.f_px, slack * cam.height / 2 / cam.f_px
    for n in ([0, 0, 1.0, -0.05], [-1, 0, tx, 0], [1, 0, tx, 0], [0, -1, ty, 0], [0, 1, ty, 0]):  # n . (x, 1) >= 0
        n = np.asarray(n)
        if len(poly) == 0:
            break
        out = []
        for p, q in zip(poly, np.roll(poly, -1, axis=0), strict=True):
            dp, dq = n[:3] @ p + n[3], n[:3] @ q + n[3]
            if dp >= 0:
                out.append(p)
            if (dp >= 0) != (dq >= 0):
                out.append(p + dp / (dp - dq) * (q - p))
        poly = np.array(out)
    return poly


def table_mask(cam: CameraModel, Rwc, c, spec, shape, scale: float = 1.0, z_levels=(0.0, 0.0525)) -> np.ndarray:
    """Pixels inside the projected playing area (cushion-nose rectangle at the given heights)."""
    hw, hl = spec.width / 2, spec.length / 2
    t = np.linspace(0, 1, 60, endpoint=False)[:, None]
    corners = np.array([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl], [-hw, -hl]])
    ring = np.concatenate([a + t * (b - a) for a, b in zip(corners[:-1], corners[1:], strict=True)])
    mask = np.zeros(shape, np.uint8)
    for z in z_levels:
        Xc = clip_to_view(cam, (np.c_[ring, np.full(len(ring), z)] - c) @ Rwc.T)
        if len(Xc) < 3:
            continue
        uv = cam.project_camera(Xc) * scale
        cv2.fillPoly(mask, [np.round(uv).astype(np.int32)], 1)
    return mask.astype(bool)


@dataclass
class Candidate:
    uv: np.ndarray  # approximate centre [full-resolution px]
    radius: float  # expected radius [px]
    label: str
    distance: float  # palette distance of the label


def expected_radius(cam: CameraModel, Rwc, c, uv: np.ndarray, R: float) -> np.ndarray:
    """Expected image radius [px] of a ball whose centre is seen at pixels uv."""
    d = cam.rays(uv) @ Rwc
    p = ray_plane(c, d, R)
    D = np.linalg.norm(np.c_[p, np.full(len(p), R)] - c, axis=1)
    return cam.f_px * np.tan(np.arcsin(np.clip(R / D, 0, 1)))


def find_balls(rgb: np.ndarray, cam: CameraModel, Rwc, c, palette: Palette, spec, R: float,
               chroma_sigma: float = 6.0, bright_factor: float = 2.5, down: int = DOWN) -> list[Candidate]:
    """Rwc None: without a table pose (aiming in the cue frame): no table outline, and a ball's size
    comes from its own image blob, which must then be round. down: the downscale the search works at
    (balls should stay ~4 px or more in radius there)."""
    small = cv2.resize(rgb.astype(np.float32), None, fx=1 / down, fy=1 / down, interpolation=cv2.INTER_AREA)
    f = features(small)
    posed = Rwc is not None
    inside = table_mask(cam, Rwc, c, spec, small.shape[:2], 1 / down) if posed else np.ones(small.shape[:2], bool)
    dc = np.linalg.norm((f[..., :2] - palette.cloth[:2]) / palette.cloth_spread[:2], axis=-1)
    fg = ((dc > chroma_sigma) | (f[..., 2] - palette.cloth[2] > np.log(bright_factor))) & inside
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(fg, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if posed:
            r_exp = expected_radius(cam, Rwc, c, cent[i][None] * down, R)[0] / down
            if area < 0.25 * np.pi * r_exp**2:
                continue
        comp = (lab[y : y + h, x : x + w] == i).astype(np.uint8)
        dt = cv2.distanceTransform(np.pad(comp, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if posed:
            peaks = (dt >= 0.5 * r_exp) & (dt == cv2.dilate(dt, np.ones((3, 3), np.uint8)))
        else:  # no expected size: every distance-transform peak of 3+ px is a ball of that inscribed radius
            peaks = (dt >= 3) & (dt == cv2.dilate(dt, np.ones((3, 3), np.uint8)))
        pts = np.argwhere(peaks)[np.argsort(-dt[peaks])]
        kept = []
        for p in pts:  # non-maximum suppression at about one ball radius
            rad = 1.2 * r_exp if posed else 1.0 * max(dt[tuple(p)], 3)
            if all(np.hypot(*(p - q)) > max(rad, 1.0 * dt[tuple(q)] if not posed else rad) for q in kept):
                kept.append(p)
        for py, px in kept:
            uv = np.array([x + px + 0.5, y + py + 0.5]) * down - 0.5
            r = expected_radius(cam, Rwc, c, uv[None], R)[0] if posed else float(dt[py, px]) * down
            yy, xx = np.mgrid[-int(r) : int(r) + 1, -int(r) : int(r) + 1]
            disk = (xx**2 + yy**2) <= (0.6 * r) ** 2
            us, vs = np.clip(np.round(uv[0] + xx[disk]).astype(int), 0, rgb.shape[1] - 1), np.clip(
                np.round(uv[1] + yy[disk]).astype(int), 0, rgb.shape[0] - 1)
            body = rgb[vs, us]
            bright = body.sum(1)
            body = body[bright <= np.percentile(bright, 90)]  # drop the specular highlight
            label, dist = palette.classify(features(body.mean(0)))
            out.append(Candidate(uv, r, label, dist))
    return out


@dataclass
class Fit:
    axis: np.ndarray  # unit direction of the sphere centre, camera frame
    alpha: float  # half-angle of the silhouette cone [rad]
    uv: np.ndarray  # pixel of the sphere centre (distorted)
    n_points: int
    rms_px: float  # RMS edge residual [px]

    def range(self, R: float) -> float:
        return R / np.sin(self.alpha)


def basis(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to the unit vector a and to each other."""
    e1 = np.cross(a, [0, 0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def silhouette(cam: CameraModel, a: np.ndarray, alpha: float, n: int = 720) -> np.ndarray:
    """(n, 2) pixels of the silhouette of the cone (a, alpha): an ellipse-like curve that, off axis
    (perspective, distortion), is up to ~2x longer than f tan(alpha)."""
    e1, e2 = basis(a)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return cam.project_camera(np.cos(alpha) * a + np.sin(alpha) * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2))


def sphere_box(cam: CameraModel, C: np.ndarray, R: float, margin: float) -> tuple[int, int, int, int]:
    """(x0, y0, w, h), even-aligned, around the silhouette of the camera-frame sphere C plus margin px."""
    d = np.linalg.norm(C)
    s = silhouette(cam, C / d, np.arcsin(R / d))
    lo = (np.floor(s.min(0) - margin).astype(int) // 2) * 2
    hi = np.ceil(s.max(0) + margin).astype(int)
    return int(lo[0]), int(lo[1]), int(hi[0] - lo[0]) // 2 * 2 + 2, int(hi[1] - lo[1]) // 2 * 2 + 2


def silhouette_radius(cam: CameraModel, a: np.ndarray, alpha: float, uv: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Distance from uv to the projected silhouette of the cone (a, alpha) along image directions th."""
    d = silhouette(cam, a, alpha) - uv
    phi, rho = np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])
    o = np.argsort(phi)
    return np.interp(np.mod(th + np.pi, 2 * np.pi) - np.pi, phi[o], rho[o], period=2 * np.pi)


SIGMA_PX = 1.0  # profile smoothing in plane pixels (x2 in full-resolution px on a Bayer plane)


def min_window(cam: CameraModel) -> float:
    """Half-width of the edge search [px] that keeps the smoothing kernel off the profile ends."""
    return 4 * SIGMA_PX * period(cam) + 2


def edge_points(raw, cam: CameraModel, uv0, rho: np.ndarray, th: np.ndarray, band: str, window: float,
                step: float = 0.25, min_rel: float = 0.3) -> np.ndarray:
    """Sub-pixel edge points (N, 2) [full-resolution px] on the raw samples of one band, searched along
    image directions th within +-window px of the expected edge distances rho.

    Each profile sets its own polarity from its inner and outer quarters, because what lies behind a
    ball varies (bed cloth, cushion, rail, wall). Of the gradient peaks of that polarity that reach
    min_rel of the median peak, the one nearest the expected edge counts (cushion and rail lines
    further away are ignored); profiles without one are dropped (occlusion, shadow)."""
    p = period(cam)
    n_ang = len(th)
    s = rho[:, None] + np.arange(-window, window, step)
    m = s.shape[1]
    pts = []
    for img, (r0, c0) in planes(cam, raw, band):
        u = uv0[0] + np.cos(th)[:, None] * s
        v = uv0[1] + np.sin(th)[:, None] * s
        x = ((u - c0) / p).astype(np.float32)
        y = ((v - r0) / p).astype(np.float32)
        prof = cv2.remap(img.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        pol = np.sign(prof[:, : m // 4].mean(1) - prof[:, -(m // 4) :].mean(1))
        g = -pol[:, None] * gaussian_filter1d(prof, SIGMA_PX * p / step, axis=1, order=1)  # fall from inside to outside
        is_max = np.zeros_like(g, bool)
        is_max[:, 1:-1] = (g[:, 1:-1] >= g[:, :-2]) & (g[:, 1:-1] > g[:, 2:]) & (g[:, 1:-1] > 0)
        top = g.max(1)
        if not (top > 0).any():
            continue
        is_max &= g >= min_rel * np.median(top[top > 0])
        centre = np.abs(np.arange(m) - m / 2)
        k = np.argmin(np.where(is_max, centre, np.inf), axis=1)
        ok = is_max[np.arange(n_ang), k] & (pol != 0)
        i = np.arange(n_ang)[ok]
        k = k[ok]
        a, b, c = g[i, k - 1], g[i, k], g[i, k + 1]
        den = a - 2 * b + c
        off = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / den, 0.0)
        r = s[i, k] + np.clip(off, -1, 1) * step
        pts.append(np.c_[uv0[0] + np.cos(th[i]) * r, uv0[1] + np.sin(th[i]) * r])
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def fit_cone(rays: np.ndarray, a0: np.ndarray, alpha0: float, f_px: float) -> tuple[np.ndarray, float, np.ndarray]:
    """Circular cone through unit rays (N, 3): axis, half-angle, residuals [px]. Robust, then trimmed."""
    a0 = a0 / np.linalg.norm(a0)
    e1, e2 = basis(a0)

    def axis(x):
        a = a0 + x[0] * e1 + x[1] * e2
        return a / np.linalg.norm(a)

    def res(x, d):
        return (np.arccos(np.clip(d @ axis(x), -1, 1)) - x[2]) * f_px

    sol = least_squares(res, [0.0, 0.0, alpha0], args=(rays,), loss="soft_l1", f_scale=0.5, x_scale=[1e-3, 1e-3, 1e-3])
    r = sol.fun
    keep = np.abs(r - np.median(r)) < max(3 * 1.4826 * np.median(np.abs(r - np.median(r))), 0.05)
    sol = least_squares(res, sol.x, args=(rays[keep],), x_scale=[1e-3, 1e-3, 1e-3], xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return axis(sol.x), float(sol.x[2]), sol.fun


def fit_centre(raw, cam: CameraModel, uv0, r_px, bands, down_dir=None, iters: int = 2) -> Fit | None:
    """Sphere-centre direction from the silhouette, re-sampling the edges around each new estimate.

    bands: [(band, polarity)] (the polarity is now set per profile, see edge_points); edge points of
    all bands enter one fit. On a Bayer sensor the bands sit at different offsets in the 2 x 2
    period, so their sampling errors partly cancel."""
    uv = np.asarray(uv0, float)
    if cam.sensor.mono:
        bands = bands[:1]  # every band is the same plane: more would count each edge point again
    a, alpha = cam.rays(uv[None])[0], np.arctan(float(r_px) / cam.f_px)
    window = max(0.4 * float(r_px), min_window(cam))  # first pass: the detection's centre and size are rough
    for _ in range(iters):
        n_ang = int(np.clip(2 * np.pi * r_px / 1.5, 48, 720))
        th = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
        rho = silhouette_radius(cam, a, alpha, uv, th)
        pts = np.concatenate([edge_points(raw, cam, uv, rho, th, b, window) for b, _ in bands])
        if down_dir is not None and len(pts):
            d = (pts - uv) / np.linalg.norm(pts - uv, axis=1, keepdims=True)
            pts = pts[d @ down_dir < np.cos(np.radians(LOWER_ARC_DEG))]
        if len(pts) < 12:
            return None
        a, alpha, res = fit_cone(cam.rays(pts), a, alpha, cam.f_px)
        uv = cam.project_camera(a[None])[0]
        window = max(min_window(cam), 0.1 * float(r_px))  # later passes start from the fitted silhouette
    return Fit(a, alpha, uv, len(res), float(np.sqrt(np.mean(res**2))))


def ball_position(fit: Fit, Rwc, c, R: float) -> np.ndarray:
    """xy where the sphere-centre ray meets the plane z = R."""
    return ray_plane(c, (fit.axis @ Rwc)[None], R)[0]


def down_direction(cam: CameraModel, Rwc, c, xy, R: float, uv) -> np.ndarray:
    """Unit image direction from a ball's centre pixel to its contact point on the cloth."""
    q = cam.project(np.array([[*xy, 0.0]]), Rwc, c)[0][0]
    d = q - uv
    return d / (np.linalg.norm(d) + 1e-12)


def calibrate_palette(raw, cam: CameraModel, Rwc, c, balls_xy, labels, spec, R: float,
                      min_snr_ratio: float = 0.5) -> Palette:
    """Palette from an image whose ball positions and labels are known. A band is used for a colour's
    edges if its contrast is at least min_snr_ratio of the best band's."""
    rgb = demosaic(cam, raw)
    uv, _ = cam.project(np.c_[balls_xy, np.full(len(balls_xy), R)], Rwc, c)
    r = expected_radius(cam, Rwc, c, uv, R)
    H, W = rgb.shape[:2]
    vv, uu = np.mgrid[0:H:DOWN, 0:W:DOWN]
    inside = table_mask(cam, Rwc, c, spec, (H, W))[::DOWN, ::DOWN]
    near = np.zeros_like(inside)
    for (u0, v0), rr in zip(uv, r, strict=True):
        near |= np.hypot(uu - u0, vv - v0) < 2.5 * rr
    cf = features(rgb[::DOWN, ::DOWN][inside & ~near])
    med = np.median(cf, 0)
    pal = Palette(med, 1.4826 * np.median(np.abs(cf - med), 0) + 1e-3)
    acc: dict = {}
    centres = (np.c_[balls_xy, np.full(len(balls_xy), R)] - c) @ np.asarray(Rwc).T  # camera frame
    for (u0, v0), rr, lab, X in zip(uv, r, labels, centres, strict=True):
        # rings relative to the ball's own (off axis: elliptical) silhouette, not a circle
        a, alpha = X / np.linalg.norm(X), np.arcsin(min(R / np.linalg.norm(X), 1.0))
        reach = 1.5 * rr / max(a[2], 0.3) ** 2
        y, x = np.mgrid[int(v0 - reach) : int(v0 + reach) + 1, int(u0 - reach) : int(u0 + reach) + 1]
        ok = (x >= 0) & (y >= 0) & (x < W) & (y < H)
        x, y = x[ok], y[ok]
        rho = silhouette_radius(cam, a, alpha, np.array([u0, v0]), np.arctan2(y - v0, x - u0))
        d = np.hypot(x - u0, y - v0) / rho
        px = rgb[y, x]
        body = px[d < 0.6]
        body = body[body.sum(1) <= np.percentile(body.sum(1), 90)]
        acc.setdefault(lab, []).append((features(body.mean(0)), px[(d > 0.75) & (d < 0.92)].mean(0),
                                        px[(d > 1.1) & (d < 1.3)].mean(0)))
    for lab, rows in acc.items():
        pal.colours[lab] = np.mean([r_[0] for r_ in rows], 0)
        limb, cloth = np.mean([r_[1] for r_ in rows], 0), np.mean([r_[2] for r_ in rows], 0)
        # shot-noise contrast per band; green has twice the samples of red and blue on a Bayer sensor
        n = np.array([1.0, 1.0, 1.0]) if cam.sensor.mono else np.array([1.0, 2.0, 1.0])
        snr = np.abs(limb - cloth) / np.sqrt(limb + cloth + 1) * np.sqrt(n)
        use = [k for k in range(3) if snr[k] >= min_snr_ratio * snr.max()]
        if cam.sensor.mono:
            use = use[:1]  # the three "bands" of a mono sensor are one and the same
        pal.bands[lab] = [(BANDS[k], int(np.sign(limb[k] - cloth[k]) or 1)) for k in use]
    return pal


@dataclass
class Measurement:
    label: str
    xy: np.ndarray  # position in the table frame [m]
    fit: Fit
    range_plane: float  # camera-to-centre distance from the ray-plane intersection [m]
    range_size: float  # the same from the apparent size [m]


def measure(raw, cam: CameraModel, Rwc, c, palette: Palette, spec, R: float, size_tol: float = 0.06,
            downscale: int = DOWN) -> list[Measurement]:
    """The whole per-image pipeline: detect, label, fit, intersect, size check. With Rwc None (aiming
    in the cue frame) there is no table pose: no outline, no intersection, no size check (xy None).

    A candidate is dropped when its range from the apparent size and from the ray-plane intersection
    differ by more than size_tol (relative): pocket openings, cushion features and wrong fits are not
    balls of radius R on the cloth. Size ranges read ~0.5-1 % long in the renders, plane ranges a few
    % off at grazing views with a 0.1 deg pose error."""
    out = []
    for cand in find_balls(demosaic(cam, raw), cam, Rwc, c, palette, spec, R, down=downscale):
        if cand.label not in palette.bands:
            continue
        if Rwc is None:  # cue frame, no table pose: the camera has no roll, so the contact point is below
            fit = fit_centre(raw, cam, cand.uv, cand.radius, palette.bands[cand.label], np.array([0.0, 1.0]))
            if fit is not None:
                out.append(Measurement(cand.label, None, fit, np.nan, fit.range(R)))
            continue
        xy0 = ray_plane(c, (cam.rays(cand.uv[None]) @ Rwc), R)[0]
        down = down_direction(cam, Rwc, c, xy0, R, cand.uv)
        fit = fit_centre(raw, cam, cand.uv, cand.radius, palette.bands[cand.label], down)
        if fit is None:
            continue
        xy = ball_position(fit, Rwc, c, R)
        m = Measurement(cand.label, xy, fit, float(np.linalg.norm([*xy, R] - c)), fit.range(R))
        if abs(m.range_size - m.range_plane) <= size_tol * m.range_plane:
            out.append(m)
    return out
