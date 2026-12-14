"""AprilTag 36h11 detection and camera pose from the surveyed tags (OpenCV aruco)."""

import cv2
import numpy as np

from .camera import CameraModel

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
CELLS = 8  # 36h11: 6 x 6 data cells plus a one-cell black border


def marker_image(tag_id: int, cell_px: int = 32, margin_cells: int = 1) -> np.ndarray:
    """Printable tag image: the black square (CELLS cells) inside a white margin."""
    img = cv2.aruco.generateImageMarker(DICTIONARY, tag_id, CELLS * cell_px, borderBits=1)
    m = margin_cells * cell_px
    return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


def detector(refine: str = "subpix") -> cv2.aruco.ArucoDetector:
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = {"none": cv2.aruco.CORNER_REFINE_NONE, "subpix": cv2.aruco.CORNER_REFINE_SUBPIX,
                                "apriltag": cv2.aruco.CORNER_REFINE_APRILTAG}[refine]
    p.cornerRefinementWinSize = 4
    p.cornerRefinementMaxIterations = 100
    p.cornerRefinementMinAccuracy = 0.001
    # default 0.03 of the largest image side: 154 px of perimeter on a 5144 px image, which drops the
    # slanted rail tags of the planning views
    p.minMarkerPerimeterRate = 0.008
    return cv2.aruco.ArucoDetector(DICTIONARY, p)


def detect(grey: np.ndarray, det: cv2.aruco.ArucoDetector | None = None) -> dict[int, np.ndarray]:
    """{tag id: (4, 2) corner pixels}, corners in the marker's top-left, top-right, bottom-right,
    bottom-left order; pixel (0, 0) is the centre of the top-left pixel."""
    corners, ids, _ = (det or detector()).detectMarkers(grey)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.ravel(), corners, strict=True)}


def refine_corners(grey: np.ndarray, quad: np.ndarray, step: float = 0.1, sigma: float = 0.8) -> np.ndarray | None:
    """Corners as intersections of straight lines fitted to the four outer edges of the black square.

    grey: linear image (float32); quad: (4, 2) detected corners. Each edge is sampled along its
    normal between 15 % and 85 % of its length (away from the rounded corners); the black-to-white
    step is the gradient peak within under one marker cell, so the inner pattern edges are not
    picked up. Returns None for markers too small to refine."""
    centre = quad.mean(0)
    lines = []
    for k in range(4):
        a, b = quad[k], quad[(k + 1) % 4]
        length = np.linalg.norm(b - a)
        if length < 12:
            return None
        t = (b - a) / length
        n = np.array([t[1], -t[0]])
        if n @ (a - centre) < 0:
            n = -n  # outward
        across = abs(n @ (quad[(k + 2) % 4] - a))  # marker extent along the normal
        half = float(np.clip(0.8 * across / (CELLS + 2), 1.0, 5.0))
        off = np.arange(-half, half, step)
        s = np.linspace(0.15, 0.85, max(8, int(0.7 * length / 2)))
        base = a + s[:, None] * (b - a)
        P = base[:, None, :] + off[None, :, None] * n
        prof = cv2.remap(grey, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        from scipy.ndimage import gaussian_filter1d

        g = gaussian_filter1d(prof, sigma / step, axis=1, order=1)  # black inside -> white outside: rising
        i = np.argmax(g, axis=1)
        ok = (i > 0) & (i < len(off) - 1) & (g[np.arange(len(s)), i] > 0)
        j = np.arange(len(s))[ok]
        i = i[ok]
        if len(j) < 4:
            return None
        g0, g1, g2 = g[j, i - 1], g[j, i], g[j, i + 1]
        den = g0 - 2 * g1 + g2
        o = np.where(np.abs(den) > 1e-12, 0.5 * (g0 - g2) / den, 0.0)
        pts = base[j] + (off[i] + np.clip(o, -1, 1) * step)[:, None] * n
        for _ in range(2):  # line fit, then drop outliers and refit
            c = pts.mean(0)
            d = np.linalg.svd(pts - c)[2][0]
            r = (pts - c) @ np.array([d[1], -d[0]])
            keep = np.abs(r) <= max(3 * 1.4826 * np.median(np.abs(r)), 0.05)
            if keep.sum() < 4:
                break
            pts = pts[keep]
        lines.append((pts.mean(0), np.linalg.svd(pts - pts.mean(0))[2][0]))
    out = []
    for k in range(4):  # corner k joins edge k-1 (into it) and edge k (out of it)
        (c1, d1), (c2, d2) = lines[k - 1], lines[k]
        A = np.c_[d1, -d2]
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        out.append(c1 + np.linalg.solve(A, c2 - c1)[0] * d1)
    return np.array(out)


def detect_refined(grey: np.ndarray, grey_8bit: np.ndarray, det: cv2.aruco.ArucoDetector | None = None) -> dict:
    """Detect on the 8-bit image, then refine every corner on the linear image (unrefinable tags dropped)."""
    out = {}
    for i, q in detect(grey_8bit, det).items():
        r = refine_corners(grey, q)
        if r is not None and np.abs(r - q).max() < 6:
            out[i] = r
    return out


def solve_pose(detections: dict[int, np.ndarray], model: np.ndarray, cam: CameraModel, guess=None, K=None, dist=None):
    """Camera pose from detected tags and their surveyed corners model (T, 4, 3), indexed by tag id.

    Returns (Rwc, c, ids used, RMS reprojection error [px]) or None with fewer than 3 tags.
    guess: optional (Rwc, c) seed (odometry). K, dist default to the camera model's.
    """
    ids = sorted(i for i in detections if i < len(model))
    if len(ids) < 3:
        return None
    obj = model[ids].reshape(-1, 3)
    img = np.stack([detections[i] for i in ids]).reshape(-1, 2)
    K = cam.K if K is None else K
    dist = cam.dist if dist is None else dist
    if guess is None:
        _, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    else:
        rv, tv = cv2.Rodrigues(guess[0])[0], (-guess[0] @ guess[1]).reshape(3, 1)
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist, rv, tv, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-12))
    Rwc = cv2.Rodrigues(rv)[0]
    proj = cv2.projectPoints(obj, rv, tv, K, dist)[0].reshape(-1, 2)
    return Rwc, -Rwc.T @ tv.ravel(), ids, float(np.sqrt(np.mean(np.sum((proj - img) ** 2, 1))))
