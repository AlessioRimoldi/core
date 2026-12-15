"""How precisely one cue-mounted camera can map the balls for planning (analytic: no images).

    pixi run python src/snookerbot/snooker_perception/tools/planning_camera_sim.py [--trials 200]
        [--sensor imx540_colour] [--lens kowa_lm8fc24m] [--f-number 8]

The camera is a sensor + lens from config/cameras.yaml. It is the only camera and sits on the cue, so
the planning views are only as high as the arm can lift it. Each view:
  1. camera pose by PnP from AprilTags on the rail tops (no stereo; odometry only seeds the solver);
  2. each ball-centre pixel (cone correction assumed exact) -> viewing ray -> intersection with z = R;
  3. all views fused per ball by covariance-weighted least squares.
Error sources, drawn anew in every trial: tag-corner pixel noise, tag survey error (in-plane and
height), a plane-height error shared by all balls, a per-ball height error (cloth, ball size),
intrinsics error (focal length, principal point), ball-centre pixel noise. Pixels are undistorted
(distortion assumed calibrated). Not modelled: occlusion by other balls, residual lens distortion,
missed detections, motion blur.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "snooker_physics")]

from snooker_perception.camera import CameraModel  # noqa: E402
from snooker_perception.geometry import backproject, fuse, tag_corners, view_covariance, views  # noqa: E402
from snooker_physics.table import TableSpec  # noqa: E402

R = 0.02625  # ball radius [m]
MIN_TAG_PX = 24  # shortest projected tag side that is still detected (36h11 tag: 10 cells)
MIN_ELEV, MAX_DIST = np.radians(8), 3.5  # ball views shallower or further than this are dropped
MARGIN = 10  # px


def project(Rwc, c, K, X):
    Xc = (X - c) @ Rwc.T
    return Xc[:, :2] / Xc[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2], Xc[:, 2]


def trial(rng, cam, vlist, corners, balls_xy, a, per_view=None):
    K, (nx, ny) = cam.K, (cam.width, cam.height)

    def inside(uv):
        return (uv[..., 0] > MARGIN) & (uv[..., 0] < nx - MARGIN) & (uv[..., 1] > MARGIN) & (uv[..., 1] < ny - MARGIN)

    T = len(corners)
    e = np.concatenate([rng.normal(0, a.survey, (T, 1, 2)), rng.normal(0, a.survey, (T, 1, 1))], -1)
    believed = corners + e  # the surveyed tag model the solver uses
    Ke = K.copy()
    Ke[[0, 1], [0, 1]] += rng.normal(0, a.df)
    Ke[:2, 2] += rng.normal(0, a.dpp, 2)
    zb = R + rng.normal(0, a.plane) + rng.normal(0, a.ball_z, len(balls_xy))
    balls = np.c_[balls_xy, zb]
    info, vec = np.zeros((len(balls), 2, 2)), np.zeros((len(balls), 2))
    w_px = np.hypot(a.ball_px, 0.3)  # weights only: pixel noise plus a pose allowance
    for Rwc, c in vlist:
        uv, depth = project(Rwc, c, K, corners.reshape(-1, 3))
        uv, depth = uv.reshape(T, 4, 2), depth.reshape(T, 4)
        side = np.linalg.norm(uv - np.roll(uv, 1, axis=1), axis=2).min(1)
        ok = (depth > 0).all(1) & inside(uv).all(1) & (side >= MIN_TAG_PX)
        if ok.sum() < 3:
            continue
        img = uv[ok] + rng.normal(0, a.corner, uv[ok].shape)
        r0, t0 = cv2.Rodrigues(Rwc)[0], (-Rwc @ c).reshape(3, 1)
        _, rv, tv = cv2.solvePnP(believed[ok].reshape(-1, 3), img.reshape(-1, 2), Ke, None, r0.copy(), t0.copy(), True)
        Re = cv2.Rodrigues(rv)[0]
        ce = -Re.T @ tv.ravel()
        ub, db = project(Rwc, c, K, balls)
        horiz = np.linalg.norm(balls_xy - c[:2], axis=1)
        vis = (db > 0) & inside(ub) & (np.hypot(horiz, c[2] - zb) <= MAX_DIST) & (np.arctan2(c[2] - zb, horiz) >= MIN_ELEV)
        if not vis.any():
            continue
        p, J, g = backproject(Re, ce, Ke, ub[vis] + rng.normal(0, a.ball_px, (vis.sum(), 2)), R)
        Ci = np.linalg.inv(view_covariance(J, g, w_px, max(a.ball_z, 1e-4)))
        info[vis] += Ci
        vec[vis] += (Ci @ p[:, :, None])[:, :, 0]
        if per_view is not None:  # error across / along the viewing direction, by distance
            u = (balls_xy[vis] - c[:2]) / horiz[vis, None]
            err = p - balls_xy[vis]
            per_view.append(np.c_[horiz[vis], np.abs(err[:, 0] * u[:, 1] - err[:, 1] * u[:, 0]), np.abs((err * u).sum(1))])
    est, _ = fuse(info, vec)
    return est - balls_xy


def ball_grid(spec: TableSpec) -> np.ndarray:
    gx, gy = np.meshgrid(np.linspace(-spec.width / 2 + R, spec.width / 2 - R, 8),
                         np.linspace(-spec.length / 2 + R, spec.length / 2 - R, 15))
    return np.c_[gx.ravel(), gy.ravel()]


def run(name, cam, a, trials, rng):
    vlist, n_st = views(a.h, a.n)
    corners = tag_corners()
    balls_xy = ball_grid(TableSpec())
    pv = []
    errs = np.stack([trial(rng, cam, vlist, corners, balls_xy, a, pv if i < 20 else None) for i in range(trials)])
    sig = np.sqrt(np.nanmean(errs**2, axis=0)) * 1e3  # per ball, per axis [mm]
    worst = np.nanmax(sig, axis=1)
    unseen = np.isnan(errs).any(axis=(0, 2)).sum()
    pv = np.concatenate(pv)
    bands = []
    for lo, hi in [(0.2, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.5)]:
        m = (pv[:, 0] >= lo) & (pv[:, 0] < hi)
        bands.append(f"{np.sqrt(np.mean(pv[m, 1] ** 2)) * 1e3:.2f}/{np.sqrt(np.mean(pv[m, 2] ** 2)) * 1e3:.2f}" if m.any() else "-")
    print(
        f"{name:42s} {n_st:3d} {len(vlist):4d}  {np.nanmedian(worst):5.2f} {np.nanpercentile(worst, 90):5.2f} {np.nanmax(worst):5.2f}"
        f"  {np.mean(worst <= 1.0) * 100:4.0f}%  {unseen:3d}   " + "  ".join(f"{b:>11s}" for b in bands)
    )  # the "<= 1 mm" share is of grid positions whose RMS error per axis is <= 1 mm, not of single balls


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--sensor", default="imx540_colour")
    p.add_argument("--lens", default="kowa_lm8fc24m")
    p.add_argument("--f-number", type=float, default=8.0)
    args = p.parse_args()
    cam = CameraModel.from_catalogue(args.sensor, args.lens, args.f_number)
    rng = np.random.default_rng(args.seed)
    base = dict(h=0.5, n=5, survey=0.2e-3, plane=0.2e-3, ball_z=0.2e-3, corner=0.2, ball_px=0.2, df=2.0, dpp=1.0)
    zero = dict(base, survey=0, plane=0, ball_z=0, corner=0, ball_px=0, df=0, dpp=0)
    scen = [
        ("check: no noise", zero),
        ("h 0.50 m, 8 stations", dict(base, n=3)),
        ("h 0.50 m, 12 stations (base)", base),
        ("h 0.40 m, 12 stations", dict(base, h=0.4)),
        ("h 0.30 m, 12 stations", dict(base, h=0.3)),
        ("h 0.85 m (UR7e), 8 stations", dict(base, h=0.85, n=3)),
        ("h 0.85 m (UR7e), 12 stations", dict(base, h=0.85)),
        ("base, tag survey 0.5 mm", dict(base, survey=0.5e-3)),
        ("base, tag corners 0.3 px (colour sensor)", dict(base, corner=0.3)),
        ("base, tag corners 0.5 px", dict(base, corner=0.5)),
        ("base, ball centre 0.5 px", dict(base, ball_px=0.5)),
        ("base, plane and ball height 0.5 mm", dict(base, plane=0.5e-3, ball_z=0.5e-3)),
        ("base, intrinsics f 10 px, centre 5 px", dict(base, df=10.0, dpp=5.0)),
    ]
    print(cam.summary())
    print(f"{trials_line(args.trials)}")
    print(f"{'scenario':42s} {'st':>3s} {'view':>4s}  {'med':>5s} {'p90':>5s} {'max':>5s}  {'<=1mm':>5s} {'unseen':>6s}  single view across/along [mm] at 0.2-1 / 1-1.5 / 1.5-2 / 2-3.5 m")
    for name, a in scen:
        run(name, cam, argparse.Namespace(**a), args.trials, rng)


def trials_line(trials: int) -> str:
    return f"{trials} trials; 120 ball positions; sigma = per-axis RMS error per ball [mm], worst axis"


if __name__ == "__main__":
    main()
