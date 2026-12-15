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
