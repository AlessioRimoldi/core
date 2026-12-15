"""Evaluate rendered scenes (tools/render_sim.py) with the sensor model and the pipeline (no Kit).

    pixi run python src/snookerbot/snooker_perception/tools/eval_sim.py check --renders DIR

check: fits every self-lit sphere of DIR/check.npz (noise-free, with the lens blur, colour filter and
ADC of the sensor it was rendered for) and compares the centre with the camera model's projection of
the true centre, for each supersampling factor, with and without lens distortion. The same spheres
drawn analytically (snooker_perception.synthetic) give the method's own error for reference.
Gate: centre offset < 0.02 px with the chosen supersampling.
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "snooker_physics")]

from snooker_perception.camera import CameraModel  # noqa: E402
from snooker_perception.detection import fit_centre, sphere_box  # noqa: E402
from snooker_perception.sensor import auto_exposure, expose, illumination  # noqa: E402
from snooker_perception.synthetic import sphere_image  # noqa: E402

WHITE = [("r", 1), ("g", 1), ("b", 1)]
R = 0.02625


def compose(cam: CameraModel, tiles, imgs, tile: int, background=None) -> np.ndarray:
    """Full image (H, W, 3) from full-resolution tiles placed at (x0, y0); background elsewhere."""
    full = np.zeros((cam.height, cam.width, 3), np.float32) if background is None else background.copy()
    for (x0, y0), img in zip(tiles, imgs, strict=True):
        w, h = min(tile, cam.width - x0), min(tile, cam.height - y0)
        full[y0 : y0 + h, x0 : x0 + w] = img[:h, :w]
    return full


def without_distortion(cam: CameraModel) -> CameraModel:
    c = copy.copy(cam)
    c.dist = np.zeros(5)
    return c


def fit_spheres(cam: CameraModel, hdr: np.ndarray, Xc: np.ndarray, R: float):
    """Centre offset (N, 2) and radius error (N,) [px] of each sphere, noise-free."""
    raw = expose(cam, hdr, 0.6 * cam.sensor.full_well_e / max(cam.sensor.qe.values()), None)
    uv = cam.project_camera(Xc)
    out, dr = [], []
    for C, u in zip(Xc, uv, strict=True):
        alpha = np.arcsin(R / np.linalg.norm(C))
        fit = fit_centre(raw, cam, u + [1.5, -1.0], cam.f_px * np.tan(alpha) * 1.05, WHITE)
        out.append(fit.uv - u if fit else [np.nan, np.nan])
        dr.append(cam.f_px * (fit.alpha - alpha) if fit else np.nan)
    return np.array(out), np.array(dr)


def run_check(d):
    cam = CameraModel.from_catalogue(str(d["sensor"]), str(d["lens"]), float(d["f_number"]))
    Xc, R, tile, tiles = d["Xc"], float(d["R"]), int(d["tile"]), d["tiles"]
    print(cam.summary())
    print(f"{len(Xc)} spheres, depth {Xc[:, 2].min():.1f}-{Xc[:, 2].max():.1f} m, radius "
          f"{cam.f_px * R / Xc[:, 2].max():.0f}-{cam.f_px * R / Xc[:, 2].min():.0f} px; offsets in px")
    print(f"{'image':34s} {'mean du':>8s} {'mean dv':>8s} {'max |d|':>8s} {'mean dr':>8s}")
    for dist in (1, 0):
        model = cam if dist else without_distortion(cam)
        for ss in d["ss"]:
            key = f"ss{ss}_d{dist}"
            e, dr = fit_spheres(model, compose(model, tiles, d[key], tile), Xc, R)
            name = f"RTX, ss {ss}, distortion {'on' if dist else 'off'}"
            print(f"{name:34s} {e[:, 0].mean():8.3f} {e[:, 1].mean():8.3f} {np.abs(e).max():8.3f} {dr.mean():8.3f}")
        ref = np.zeros((model.height, model.width, 3), np.float32)
        for C in Xc:
            x0, y0, w, h = sphere_box(model, C, R, 4)
            x0, y0 = max(x0, 0), max(y0, 0)
            w, h = min(w, model.width - x0), min(h, model.height - y0)
            ref[y0 : y0 + h, x0 : x0 + w] = np.maximum(ref[y0 : y0 + h, x0 : x0 + w],
                                                     sphere_image(model, C[None], R, [1, 1, 1], [0, 0, 0], (x0, y0, w, h), 6))
        e, dr = fit_spheres(model, ref, Xc, R)
        name = f"analytic, distortion {'on' if dist else 'off'}"
        print(f"{name:34s} {e[:, 0].mean():8.3f} {e[:, 1].mean():8.3f} {np.abs(e).max():8.3f} {dr.mean():8.3f}")


def load_view(path: Path, cam: CameraModel | None = None):
    """A saved view (a dict of its arrays). With ``cam``, checks the view was rendered with that camera's
    geometry (its saved K and distortion; the lens name for renders older than 2026-12-15)."""
    d = dict(np.load(path))
    if cam is not None:
        if "K" in d:
            if not (np.allclose(d["K"], cam.K, rtol=0, atol=1e-6) and np.allclose(d["dist"], cam.dist, rtol=0, atol=1e-12)):
                raise ValueError(f"{path.name} was rendered with another camera (f = {d['K'][0, 0]:.1f} px, "
                                 f"evaluating with {cam.K[0, 0]:.1f} px): evaluate it in a run of its own")
        elif "lens" in d and str(d["lens"]) != cam.lens.name:
            raise ValueError(f"{path.name} was rendered with lens {d['lens']}, evaluating with {cam.lens.name}")
    return d


def exposed(cam: CameraModel, img: np.ndarray, exposure: float | None, rng) -> np.ndarray:
    """Raw image of a render with the lens fall-off over this image or crop (a crop camera carries its own
    principal point). exposure None: auto-exposure, which sees the darkened image.

    The catalogue's fall-off curves are at full aperture; at the f-numbers used here a lens vignettes
    less, so this is a pessimistic bound."""
    falloff = illumination(cam, img.shape[:2])
    if exposure is None:
        exposure = auto_exposure(cam, img * falloff[..., None])
    return expose(cam, img, exposure, rng, falloff=falloff)


def rendered_camera(args, cal) -> CameraModel:
    """The camera the views were rendered with; --sensor and --f-number replace the render's own."""
    f_number = args.f_number if args.f_number is not None else float(cal["f_number"])
    return CameraModel.from_catalogue(args.sensor or str(cal["sensor"]), str(cal["lens"]), f_number)


def compose_view(cam: CameraModel, d) -> np.ndarray:
    """Full-resolution HDR: the 4x downscaled frame repeated, with the full-resolution crops pasted in."""
    full = np.repeat(np.repeat(d["low"].astype(np.float32), 4, 0), 4, 1)[: cam.height, : cam.width].copy()
    for i, (x, y, w, h) in enumerate(d["roi_box"]):
        full[y : y + h, x : x + w] = d[f"roi_{i}"].astype(np.float32)
    return full


def defocus(cam: CameraModel, hdr: np.ndarray, d, focus_m: float) -> np.ndarray:
    """Blur each ball's crop by its thin-lens defocus (uniform disc ~ Gaussian sigma = diameter / 4)."""
    import cv2

    f = cam.lens.focal_length_mm
    Xc = (np.c_[d["balls_xy"], np.full(len(d["balls_xy"]), R)] - d["c"]) @ d["Rwc"].T
    dist = np.linalg.norm(Xc, axis=1) * 1e3
    out = hdr.copy()
    order = np.argsort(-dist)  # far first, near ones paint over
    for i in order:
        coc_mm = f * f / (cam.f_number * (focus_m * 1e3 - f)) * abs(dist[i] - focus_m * 1e3) / dist[i]
        sigma = coc_mm / cam.pitch_mm / 4
        if sigma < 0.2 or Xc[i, 2] <= 0.05:
            continue
        x, y, w, h = sphere_box(cam, Xc[i], R, 0.8 * cam.f_px * R / np.linalg.norm(Xc[i]) + 8)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, cam.width), min(y + h, cam.height)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = cv2.GaussianBlur(hdr[y0:y1, x0:x1], (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    return out


def perturb_pose(rng, Rwc, c, rot_deg: float, trans_m: float):
    from scipy.spatial.transform import Rotation

    dR = Rotation.from_rotvec(np.radians(rng.normal(0, rot_deg, 3))).as_matrix()
    return dR @ Rwc, c + rng.normal(0, trans_m, 3)


def match(meas, uv_true, r_true):
    """Per true ball, the measurement whose fitted centre pixel is within half a radius of the true
    centre's projection, or None. Matching in the image does not depend on the assumed camera pose."""
    out = [None] * len(uv_true)
    for m in meas:
        dist = np.linalg.norm(uv_true - m.fit.uv, axis=1)
        k = int(np.argmin(dist))
        if dist[k] < 0.5 * r_true[k] and out[k] is None:
            out[k] = m
    return out


def run_aiming(args):
    from snooker_perception.detection import calibrate_palette, measure
    from snooker_physics.table import TableSpec

    spec = TableSpec()
    files = sorted(args.renders.glob("aim_*.npz"))
    cal = load_view(args.renders / "calib.npz")
    cam = rendered_camera(args, cal)
    focus = args.focus or cam.hyperfocal_m
    print(cam.summary())
    print(f"focus {focus:.2f} m: sharp {cam.depth_of_field_m(focus)[0]:.2f}-{min(cam.depth_of_field_m(focus)[1], 99):.2f} m; "
          f"{len(files)} views x {args.draws} noise draws")
    rng = np.random.default_rng(args.seed)
    hdr = compose_view(cam, cal)
    raw = exposed(cam, hdr, None, rng)
    pal = calibrate_palette(raw, cam, cal["Rwc"], cal["c"], cal["balls_xy"], list(cal["labels"]), spec, R)
    print("edge bands per colour:", {k: "".join(f"{b}{'+' if s > 0 else '-'}" for b, s in v) for k, v in pal.bands.items()})
    rows = []  # one per (view, draw, pose mode, object ball)
    det = dict(total=0, found=0, wrong_label=0, extra=0)
    for f in files:
        d = load_view(f)
        img = defocus(cam, compose_view(cam, d), d, focus)
        xy_true, labels = d["balls_xy"], list(d["labels"])
        n = np.array([-d["shot"][1], d["shot"][0]])  # across the shot line
        uv_true = cam.project((np.c_[xy_true, np.full(len(xy_true), R)]), d["Rwc"], d["c"])[0]
        dist = np.linalg.norm(np.c_[xy_true, np.full(len(xy_true), R)] - d["c"], axis=1)
        for _ in range(args.draws):
            raw = exposed(cam, img, None, rng)
            for mode in ("true", "perturbed"):
                Rwc, c = (d["Rwc"], d["c"]) if mode == "true" else perturb_pose(rng, d["Rwc"], d["c"], 0.1, 0.002)
                meas = measure(raw, cam, Rwc, c, pal, spec, R)
                m = match(meas, uv_true, cam.f_px * R / dist)
                if mode == "true":
                    det["total"] += len(labels)
                    det["found"] += sum(x is not None for x in m)
                    det["wrong_label"] += sum(x is not None and x.label != lab for x, lab in zip(m, labels, strict=True))
                    det["extra"] += len(meas) - sum(x is not None for x in m)
                if m[0] is None:
                    continue
                e_cue = m[0].xy - xy_true[0]

                def in_cam(xy, Rw, cc):  # camera-frame x (horizontal, across the cue axis)
                    return (Rw @ (np.array([*xy, R]) - cc))[0]

                for k in range(1, len(labels)):
                    if m[k] is None:
                        continue
                    e_obj = m[k].xy - xy_true[k]
                    rel_cam = (in_cam(m[k].xy, Rwc, c) - in_cam(m[0].xy, Rwc, c)) - (
                        in_cam(xy_true[k], d["Rwc"], d["c"]) - in_cam(xy_true[0], d["Rwc"], d["c"]))
                    a_true = d["Rwc"] @ (np.array([*xy_true[k], R]) - d["c"])
                    a_true /= np.linalg.norm(a_true)
                    ang = np.cross(a_true, m[k].fit.axis)  # small-angle error vector, camera frame
                    rows.append(dict(view=f.stem, mode=mode, colour=labels[k], d_c=float(d["d_c"]), elev=float(d["elev"]),
                                     ang_x=float(ang[1]), dD_size=float(m[k].range_size - dist[k]),
                                     L=float(np.linalg.norm(xy_true[k] - xy_true[0])), dist=float(dist[k]),
                                     rel=float((e_obj - e_cue) @ n) * 1e3, rel_cam=float(rel_cam) * 1e3,
                                     obj=float(e_obj @ n) * 1e3, cue=float(e_cue @ n) * 1e3,
                                     px_obj=float(np.linalg.norm(m[k].fit.uv - uv_true[k])),
                                     px_cue=float(np.linalg.norm(m[0].fit.uv - uv_true[0]))))
        print(f"{f.stem}: {sum(x is not None for x in m)}/{len(labels)} found", flush=True)
    report_aiming(rows, det, cam.f_px)
    if args.save:
        np.save(args.save, rows, allow_pickle=True)


def report_aiming(rows, det, f_px: float):
    import collections

    print(f"\ndetection (true pose): {det['found']}/{det['total']} balls found, {det['wrong_label']} wrong labels, "
          f"{det['extra']} extra detections")

    def table(key, title, fmt=str):
        groups = collections.defaultdict(list)
        for r in rows:
            groups[(r["mode"], fmt(r[key]))].append(r)
        print(f"\n{title}: object relative to cue ball across the cue axis [mm]: median |e|, 90th percentile, max;"
              " table frame and camera (cue) frame; object centre error [px] median / 90th percentile")
        print(f"{'':12s} {'pose':10s} {'n':>4s} {'table frame':>22s} {'cue frame':>22s} {'px obj':>12s}")
        for (mode, k), g in sorted(groups.items(), key=lambda t: (t[0][0] != "true", t[0][1])):
            a = {q: np.abs([r[q] for r in g]) for q in ("rel", "rel_cam", "px_obj")}
            cells = " ".join(f"{np.median(a[q]):6.3f} {np.percentile(a[q], 90):6.3f} {a[q].max():7.2f}" for q in ("rel", "rel_cam"))
            print(f"{k:12s} {mode:10s} {len(g):4d} {cells}  {np.median(a['px_obj']):5.3f} {np.percentile(a['px_obj'], 90):5.3f}")

    table("colour", "by object colour")
    table("L", "by cue-to-object distance", lambda x: f"{0.5 * np.floor(x / 0.5):.1f}-{0.5 * np.floor(x / 0.5) + 0.5:.1f} m")
    table("d_c", "by camera-to-cue-ball distance", lambda x: f"{x:.2f} m")
    table("elev", "by cue elevation", lambda x: f"{x:.0f} deg")
    report_aimed([r for r in rows if r["mode"] == "true"], f_px)
    for mode in ("true", "perturbed"):
        a = np.abs([r["rel_cam"] for r in rows if r["mode"] == mode])
        print(f"\nall, {mode} pose, cue frame: {len(a)} object balls; |e| <= 0.1 mm: {np.mean(a <= 0.1) * 100:.0f} %, "
              f"<= 0.14 mm (0.1 mm per ball, combined): {np.mean(a <= 0.1414) * 100:.0f} %, median {np.median(a):.3f} mm, "
              f"90th percentile {np.percentile(a, 90):.3f} mm")


def perturbed_camera(cam: CameraModel, rng, df: float, dpp: float) -> CameraModel:
    """The camera as calibrated: focal length and principal point off by N(0, df) and N(0, dpp) px."""
    c = copy.copy(cam)
    c.K = cam.K.copy()
    c.K[[0, 1], [0, 1]] += rng.normal(0, df)
    c.K[:2, 2] += rng.normal(0, dpp, 2)
    c.f_px = float(c.K[0, 0])
    return c


def cloth_green(cam: CameraModel, d, img: np.ndarray, n: int = 400) -> float:
    """Median green render value on the cloth in a view: random points on the playing area, clear of the
    balls by 3 radii and of the cushions by 5 cm, projected into the image."""
    from snooker_physics.table import TableSpec

    spec, rng = TableSpec(), np.random.default_rng(0)
    xy = np.c_[rng.uniform(-1, 1, 4 * n) * (spec.width / 2 - 0.05), rng.uniform(-1, 1, 4 * n) * (spec.length / 2 - 0.05)]
    xy = xy[(np.linalg.norm(xy[:, None] - d["balls_xy"][None], axis=-1) > 3 * R).all(1)]
    uv, depth = cam.project(np.c_[xy, np.zeros(len(xy))], d["Rwc"], d["c"])
    ok = (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < cam.width - 1) & (uv[:, 1] < cam.height - 1)
    u, v = np.round(uv[ok]).astype(int).T
    return float(np.median(img[v[:n], u[:n], 1]))


def fixed_exposure(cam: CameraModel, cal, hdr: np.ndarray, light: float, t_ms: float) -> float:
    """Exposure scale for t_ms under light S, with the camera's gain set once from the calibration view
    (sets cam.gain). Prints the cloth signal and the gain."""
    from snooker_perception.sensor import exposure_for, pick_gain

    cg = cloth_green(cam, cal, hdr)
    exposure = exposure_for(cam, cg, light, t_ms)
    cam.gain = pick_gain(cam, hdr, exposure)
    print(f"light S = {light:g} e-/ms, exposure {t_ms:g} ms: cloth {light * t_ms:.1f} green e- per pixel for the "
          f"reference camera, {cam.sensor.qe['g'] * cg * exposure:.1f} for this one; gain {20 * np.log10(cam.gain):.1f} dB "
          f"({cam.sensor.full_well_e / cam.gain / (2 ** cam.sensor.adc_bits - 1):.2f} e-/DN)")
    return exposure


def fuse_measurements(items, tol: float = 0.03):
    """Associate per-view estimates across views by label and distance to the running fused estimate,
    and fuse each group by covariance weighting. items: (label, xy, cov). Returns [(label, xy, n views)]."""
    from snooker_perception.geometry import fuse

    groups = []  # [label, info, vec]
    for lab, xy, C in items:
        Ci = np.linalg.inv(C)
        best = None
        for g in groups:
            if g[0] != lab:
                continue
            est = np.linalg.solve(g[1], g[2])
            if np.linalg.norm(est - xy) < tol and (best is None or np.linalg.norm(est - xy) < best[0]):
                best = (np.linalg.norm(est - xy), g)
        if best is None:
            groups.append([lab, Ci.copy(), Ci @ xy, 1])
        else:
            best[1][1] += Ci
            best[1][2] += Ci @ xy
            best[1][3] += 1
    if not groups:
        return []
    est, _ = fuse(np.array([g[1] for g in groups]), np.array([g[2] for g in groups]))
    return [(g[0], e, g[3]) for g, e in zip(groups, est, strict=True)]


def run_planning(args):
    from snooker_perception.detection import calibrate_palette, measure
    from snooker_perception.geometry import backproject, view_covariance
    from snooker_perception.sensor import grey, grey8
    from snooker_perception.tags import detect_refined, detector, solve_pose
    from snooker_physics.table import TableSpec

    spec = TableSpec()
    cal = load_view(args.renders / "calib.npz")
    cam = rendered_camera(args, cal)
    print(cam.summary())
    if args.true_pose:
        print("true camera poses and exact intrinsics (detection only)")
    else:
        print(f"errors drawn per layout: tag survey {args.survey * 1e3:.2f} mm, focal length {args.df} px, "
              f"principal point {args.dpp} px")
    rng = np.random.default_rng(args.seed)
    hdr = compose_view(cam, cal)
    fixed = fixed_exposure(cam, cal, hdr, args.light, args.exposure_ms) if args.light else None
    pal = calibrate_palette(exposed(cam, hdr, fixed, rng), cam, cal["Rwc"], cal["c"],
                            cal["balls_xy"], list(cal["labels"]), spec, R)
    det = detector("none")  # corners are refined on edge lines (tags.refine_corners)
    counts: dict = {}
    for f in args.renders.glob("plan_l*_v*.npz"):
        k = int(f.stem.split("_")[1][1:])
        counts[k] = counts.get(k, 0) + 1
    layouts = sorted(k for k, n in counts.items() if n == max(counts.values()))  # complete layouts only
    corner_err, centre_err, ball_err, summary = [], {}, [], dict(missed=0, wrong=0, extra=0, balls=0, views=0, posed=0)
    for k in layouts:
        files = sorted(args.renders.glob(f"plan_l{k}_v*.npz"))
        if args.views is not None:
            files = [f for f in files if int(f.stem.split("_v")[1]) in args.views]
        d0 = load_view(files[0], cam)
        model_true = d0.get("tag_corners", np.zeros((0, 4, 3)))  # renders made with --no-tags have none
        T = len(model_true)
        e = np.concatenate([rng.normal(0, args.survey, (T, 1, 2)), rng.normal(0, args.survey, (T, 1, 1))], -1)
        believed = model_true + e
        cam_e = cam if args.true_pose else perturbed_camera(cam, rng, args.df, args.dpp)
        items = []
        for f in files:
            d = load_view(f, cam)
            img = compose_view(cam, d)
            raw = exposed(cam, img, fixed, rng)
            g = grey(cam, raw)
            tags = detect_refined(g, grey8(cam, raw, g), det) if T else {}
            summary["views"] += 1
            summary.setdefault("tags_per_view", []).append(len(tags))
            for i, cs in tags.items():  # corner error against the exact projection
                if i < T:
                    corner_err.append(cs - cam.project(model_true[i], d["Rwc"], d["c"])[0])
            pose = (d["Rwc"], d["c"]) if args.true_pose else solve_pose(tags, believed, cam_e)
            if pose is None:
                continue
            summary["posed"] += 1
            Rwc, c = pose[0], pose[1]
            uv_true, depth = cam.project(np.c_[d["balls_xy"], np.full(len(d["balls_xy"]), R)], d["Rwc"], d["c"])
            for m in measure(raw, cam_e, Rwc, c, pal, spec, R, args.size_tol, downscale=args.down):
                gi = int(np.argmin(np.linalg.norm(uv_true - m.fit.uv, axis=1)))
                if np.linalg.norm(uv_true[gi] - m.fit.uv) < 0.5 * cam.f_px * R / max(depth[gi], 1e-3):
                    centre_err.setdefault(str(d["labels"][gi]), []).append(np.linalg.norm(uv_true[gi] - m.fit.uv))
                uv_ideal = cam_e.K[:2, :2] @ (m.fit.axis[:2] / m.fit.axis[2]) + cam_e.K[:2, 2]
                _, J, g = backproject(Rwc, c, cam_e.K, uv_ideal[None], R)
                items.append((m.label, m.xy, view_covariance(J, g, np.hypot(0.2, 0.3), 2e-4)[0]))
        fused = fuse_measurements(items)
        truth = list(zip(d0["labels"], d0["balls_xy"], strict=True))
        used = set()
        for lab, xy in truth:
            summary["balls"] += 1
            cands = [(np.linalg.norm(f_[1] - xy), j) for j, f_ in enumerate(fused) if f_[0] == lab and j not in used]
            cands = [t for t in cands if t[0] < 0.03]
            if not cands:
                summary["missed"] += 1
                summary.setdefault("missed_by", {}).setdefault(str(lab), 0)
                summary["missed_by"][str(lab)] += 1
                continue
            _, j = min(cands)
            used.add(j)
            ball_err.append((k, lab, *(fused[j][1] - xy), fused[j][2]))
        for j, f_ in enumerate(fused):
            if j in used:
                continue
            near = min(np.linalg.norm(f_[1] - xy) for _, xy in truth)
            key = "wrong" if near < 0.03 else "extra"
            summary[key] += 1
            if f_[2] >= 2:
                summary[key + "_multi"] = summary.get(key + "_multi", 0) + 1
                print(f"  layout {k}: {key} cluster '{f_[0]}' from {f_[2]} views at {np.round(f_[1], 3)}, "
                      f"nearest ball {near * 1e3:.0f} mm away")
        worst = [max(abs(b[2]), abs(b[3])) * 1e3 for b in ball_err if b[0] == k] or [np.nan]
        print(f"layout {k}: {len(worst)}/{len(truth)} balls, worst-axis error median {np.median(worst):.2f} mm, "
              f"max {max(worst):.2f} mm", flush=True)
    ce = np.concatenate(corner_err).reshape(-1, 2) if corner_err else np.zeros((0, 2))
    worst = np.array([max(abs(b[2]), abs(b[3])) for b in ball_err]) * 1e3
    if not len(worst) or not len(ce):
        print(f"\nno ball placed (views posed from tags: {summary['posed']}/{summary['views']}); balls: {summary['balls']}")
        return
    tpv = np.array(summary.get("tags_per_view", [0]))
    print(f"\nviews posed from tags: {summary['posed']}/{summary['views']} (tags per view: median {np.median(tpv):.0f}, "
          f"min {tpv.min()}, max {tpv.max()}); tag corners: RMS per axis {np.sqrt(np.mean(ce**2, 0)).round(3)} px, "
          f"median |error| {np.median(np.abs(ce)):.3f} px, 95th percentile {np.percentile(np.abs(ce), 95):.3f} px over {len(ce)} corners")
    print("ball centre error [px] RMS by colour:", {k: round(float(np.sqrt(np.mean(np.square(v)))), 3) for k, v in sorted(centre_err.items())})
    print(f"balls: {summary['balls']}, missed {summary['missed']} {summary.get('missed_by', {})}, wrong-label clusters {summary['wrong']} "
          f"({summary.get('wrong_multi', 0)} seen in 2+ views), extra clusters {summary['extra']} "
          f"({summary.get('extra_multi', 0)} seen in 2+ views)")
    n_all = summary["balls"]  # shares over all balls: a missed ball counts as outside every bound
    print(f"fused worst-axis error [mm] of the {len(worst)} found balls: median {np.median(worst):.2f}, 90th percentile "
          f"{np.percentile(worst, 90):.2f}, max {worst.max():.2f}; of all {n_all} balls within 0.5 mm: "
          f"{np.sum(worst <= 0.5) / n_all * 100:.0f} %, within 1 mm: {np.sum(worst <= 1) / n_all * 100:.0f} %, "
          f"within 3.3 mm: {np.sum(worst <= 3.3) / n_all * 100:.0f} %")
    by_lab = {}
    for b in ball_err:
        by_lab.setdefault(b[1], []).append(max(abs(b[2]), abs(b[3])) * 1e3)
    print("by colour, worst-axis error RMS [mm]:", {k: round(float(np.sqrt(np.mean(np.square(v)))), 2) for k, v in sorted(by_lab.items())})


def crop_camera(cam: CameraModel, x0: int, y0: int) -> CameraModel:
    """The camera for a sub-image starting at (x0, y0) (even: same Bayer phase): only the principal point
    moves. width and height stay the full image's, because detection.clip_to_view builds the view frustum
    from them around the optical axis; everything else takes its size from the array."""
    c = copy.copy(cam)
    c.K = cam.K.copy()
    c.K[0, 2] -= x0
    c.K[1, 2] -= y0
    return c


def motion_blur(img: np.ndarray, d_px) -> np.ndarray:
    """img averaged over a straight move of d_px (dx, dy) pixels centred on its position (box blur)."""
    import cv2

    n = int(np.ceil(np.hypot(*d_px) / 0.25)) + 1
    if n <= 2:
        return img
    acc = np.zeros_like(img)
    for s in np.linspace(-0.5, 0.5, n):
        M = np.float32([[1, 0, s * d_px[0]], [0, 1, s * d_px[1]]])
        acc += cv2.warpAffine(img, M, img.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return acc / n


SPEED_BINS = [(0.0, 0.05), (0.05, 1.0), (1.0, 2.5), (2.5, 4.0), (4.0, 5.6)]  # [m/s]; the first is at rest


def run_moving(args):
    """Moving balls (render_sim.py moving): per tile, the background plus the ball's own contribution
    blurred over the exposure, exposed under --light / --exposure-ms, measured; per frame the synchronised
    views fused; per shot the launch state fitted (snooker_perception.launch_fit) and the rest positions
    it predicts compared with the truth."""
    sys.path.insert(0, str(Path(__file__).parent))
    from moving_shots import CONTACTS, EVENT_CODE, physics_index

    from snooker_perception.detection import calibrate_palette, measure
    from snooker_perception.geometry import backproject, view_covariance
    from snooker_perception.launch_fit import NAMES, Observation, fit_shot, rest_positions
    from snooker_perception.sensor import auto_exposure
    from snooker_physics.table import TableSpec

    spec = TableSpec()
    sh = dict(np.load(args.shots))
    cal = load_view(args.renders / "calib.npz")
    cam = rendered_camera(args, cal)
    print(cam.summary())
    rng = np.random.default_rng(args.seed)
    hdr = compose_view(cam, cal)
    if args.blur_ref:
        return blur_check(args, cam, hdr)
    expo = (fixed_exposure(cam, cal, hdr, args.light, args.exposure_ms) if args.light
            else auto_exposure(cam, hdr * illumination(cam, hdr.shape[:2])[..., None]))
    pal = calibrate_palette(exposed(cam, hdr, expo, rng), cam, cal["Rwc"], cal["c"], cal["balls_xy"], list(cal["labels"]), spec, R)
    t_exp = args.exposure_ms * 1e-3
    contact_codes = {EVENT_CODE[n] for n in CONTACTS}
    rows, fits = [], []
    shots = args.shot_ids if args.shot_ids is not None else range(int(sh["n_shots"]))
    for k in shots:
        xy, labels, strike = sh[f"s{k}_xy"], list(sh[f"s{k}_labels"]), sh[f"s{k}_strike"]
        idx = physics_index(labels)
        t, pos, vel = (sh[f"s{k}_{args.system}_{q}"] for q in ("t", "pos", "vel"))
        ev = sh[f"s{k}_events"]
        items: dict = {}  # (frame, ball) -> [(view, xy, cov)]
        seen: dict = {}  # (frame, ball) -> views in which the ball was rendered
        for f_mov in sorted(args.renders.glob(f"mov_s{k}_v*.npz")):
            j = int(f_mov.stem.split("_v")[1])
            if args.views is not None and j not in args.views:
                continue
            mv = np.load(f_mov)
            if "pos" in mv:  # the truth these frames were rendered from
                if str(mv["system"]) != args.system:
                    raise ValueError(f"{f_mov.name} was rendered with --system {mv['system']}, not {args.system}")
                t, pos, vel = mv["t"], mv["pos"], mv["vel"]
            bg = compose_view(cam, load_view(args.renders / f"bg_s{k}_v{j}.npz", cam))
            Rwc, c, T_ = mv["Rwc"], mv["c"], int(mv["roi_tile"])
            for tile, (x0, y0), f, b in zip(mv["tiles"], mv["origins"], mv["frame"], mv["ball"], strict=True):
                seen.setdefault((f, b), []).append(j)
                cc = crop_camera(cam, int(x0), int(y0))
                region = bg[y0 : y0 + T_, x0 : x0 + T_]
                P = np.array([[*(pos[f, b] - vel[f, b] * t_exp / 2), R], [*(pos[f, b] + vel[f, b] * t_exp / 2), R]])
                uv2 = cc.project(P, Rwc, c)[0]
                img = region + motion_blur(tile.astype(np.float32) - region, uv2[1] - uv2[0])
                raw = exposed(cc, img, expo, rng)
                uv_t, depth = cc.project(np.array([[*pos[f, b], R]]), Rwc, c)
                r_t = cam.f_px * R / depth[0]
                best = None
                for m in measure(raw, cc, Rwc, c, pal, spec, R, args.size_tol, downscale=args.down):
                    dd = np.linalg.norm(m.fit.uv - uv_t[0])
                    if m.label == labels[b] and dd < 0.5 * r_t and (best is None or dd < best[0]):
                        best = (dd, m)
                if best is None:
                    continue
                m = best[1]
                uv_i = cc.K[:2, :2] @ (m.fit.axis[:2] / m.fit.axis[2]) + cc.K[:2, 2]
                _, J, g = backproject(Rwc, c, cc.K, uv_i[None], R)
                items.setdefault((f, b), []).append((j, m.xy, view_covariance(J, g, np.hypot(0.2, 0.3), 2e-4)[0]))
        obs_t, obs_b, obs_xy, obs_cov = [], [], [], []
        for (f, b), views in sorted(seen.items()):
            slot = idx[b]
            # a contact of this ball within the exposure (cushion and jaw events hold a cushion index in e[2])
            straddle = any(int(e[0]) in contact_codes and abs(e[3] - t[f]) < t_exp / 2 + 1e-4
                           and (slot == int(e[1]) or (int(e[0]) == EVENT_CODE["ball-ball"] and slot == int(e[2])))
                           for e in ev)
            its = items.get((f, b), [])
            row = dict(shot=k, frame=f, t=t[f], ball=b, label=labels[b], speed=np.linalg.norm(vel[f, b]),
                       vel=vel[f, b], straddle=straddle, n_views=len(views), n_found=len(its))
            if its:
                info = sum(np.linalg.inv(C) for _, _, C in its)
                cov = np.linalg.inv(info)
                est = cov @ sum(np.linalg.inv(C) @ x for _, x, C in its)
                row.update(err=est - pos[f, b], view_err=[x - pos[f, b] for _, x, _ in its])
                if not straddle:
                    obs_t.append(t[f])
                    obs_b.append(slot)
                    obs_xy.append(est)
                    obs_cov.append(cov)
            rows.append(row)
        pos0, on = np.zeros((22, 2)), np.zeros(22, bool)
        pos0[idx], on[idx] = xy, True
        truth = np.array([0.0, strike[0], strike[1], strike[3], strike[4]])
        prng = np.random.default_rng(1000 + k)
        th0 = truth + prng.uniform(-1, 1, 5) * [0.005, 0.05 * strike[0], np.radians(1.0), 0.1, 0.1]
        if len(obs_t) >= 10:
            fit = fit_shot(pos0, on, strike[2], Observation(np.array(obs_t), np.array(obs_b), np.array(obs_xy),
                                                             np.array(obs_cov)), th0)
            rest = rest_positions(pos0, on, strike[2], fit.theta)[idx]
            rest_err = np.linalg.norm(rest - sh[f"s{k}_rest"], axis=1)
            fits.append(dict(shot=k, err=fit.theta - truth, sigma=np.sqrt(np.diag(fit.cov)), chi2=fit.chi2_dof,
                             n_obs=fit.n_obs, speed=strike[0], rest_err=rest_err))
            e = fit.theta - truth
            print(f"shot {k} ({np.linalg.norm(sh[f's{k}_launch_vel']):.1f} m/s): {fit.n_obs} fused positions, chi2/dof "
                  f"{fit.chi2_dof:.2f}; t0 {e[0] * 1e3:+.3f} ms, cue speed {e[1] / strike[0] * 100:+.3f} %, azimuth "
                  f"{np.degrees(e[2]) * 60:+.2f} arcmin, side {e[3]:+.4f} R, height {e[4]:+.4f} R; rest positions off "
                  f"median {np.median(rest_err) * 1e3:.1f} mm, max {rest_err.max() * 1e3:.1f} mm", flush=True)
        else:
            print(f"shot {k}: only {len(obs_t)} fused positions, no fit", flush=True)
    report_moving(rows, fits, args, NAMES)
    if args.save:
        np.save(args.save, np.array([rows, fits], dtype=object), allow_pickle=True)


def report_moving(rows, fits, args, names):
    print(f"\n{args.system}, {args.exposure_ms:g} ms, light {args.light}: per-frame fused error of moving balls "
          f"(frames straddling a contact excluded)")
    print(f"{'speed [m/s]':>12} {'frames':>7} {'found':>6} {'along med/p90 [mm]':>19} {'across med/p90':>15} "
          f"{'<=0.5 mm':>9} {'<=1 mm':>7} {'<=3.3 mm':>9}")
    for lo, hi in SPEED_BINS:
        sel = [r for r in rows if lo <= r["speed"] < hi and not r["straddle"]]
        if not sel:
            continue
        found = [r for r in sel if "err" in r]
        al, ac, worst = [], [], []
        for r in found:
            e = r["err"] * 1e3
            u = r["vel"] / np.linalg.norm(r["vel"]) if r["speed"] > 0.05 else np.array([1.0, 0.0])
            al.append(abs(e @ u)), ac.append(abs(e[0] * u[1] - e[1] * u[0])), worst.append(np.hypot(*e))
        q = lambda v, p: np.percentile(v, p) if v else np.nan  # noqa: E731
        w = np.array(worst)
        print(f"{lo:5.2f}-{hi:<5.2f} {len(sel):7d} {len(found) / len(sel) * 100:5.0f}% {q(al, 50):9.2f} /{q(al, 90):6.2f} "
              f"{q(ac, 50):7.2f} /{q(ac, 90):5.2f} {np.mean(w <= 0.5) * 100:8.0f}% {np.mean(w <= 1) * 100:6.0f}% "
              f"{np.mean(w <= 3.3) * 100:8.0f}%")
    by_col = {}
    for r in rows:
        by_col.setdefault(r["label"], []).append(r["n_found"] > 0)
    print("found by colour (all frames):", {k: f"{np.mean(v) * 100:.0f}%" for k, v in sorted(by_col.items())})
    pv = [np.hypot(*e) * 1e3 for r in rows if "err" in r and not r["straddle"] for e in r["view_err"]]
    fu = [np.hypot(*r["err"]) * 1e3 for r in rows if "err" in r and not r["straddle"]]
    if pv:
        print(f"per view: median {np.median(pv):.2f} mm over {len(pv)}; fused: median {np.median(fu):.2f} mm over {len(fu)}")
    if fits:
        E = np.array([f["err"] for f in fits])
        sp = np.array([f["speed"] for f in fits])
        rest = np.concatenate([f["rest_err"] for f in fits]) * 1e3
        print(f"launch fit over {len(fits)} shots, RMS error: t0 {np.sqrt(np.mean(E[:, 0] ** 2)) * 1e3:.3f} ms, cue speed "
              f"{np.sqrt(np.mean((E[:, 1] / sp) ** 2)) * 100:.3f} %, azimuth {np.degrees(np.sqrt(np.mean(E[:, 2] ** 2))) * 60:.2f} "
              f"arcmin, side {np.sqrt(np.mean(E[:, 3] ** 2)):.4f} R, height {np.sqrt(np.mean(E[:, 4] ** 2)):.4f} R; "
              f"predicted rest positions: median {np.median(rest):.1f} mm, 90th percentile {np.percentile(rest, 90):.1f} mm")
    print("timestamp error adds v x dt along the track: 1 ms at 5 m/s is 5 mm")


def blur_check(args, cam: CameraModel, hdr_cal):
    """K = 1 render plus motion_blur against the K-subframe reference (render_sim --subframes) at the
    reference's exposure: fitted centre difference on noise-free images."""
    from snooker_perception.detection import calibrate_palette
    from snooker_perception.sensor import auto_exposure
    from snooker_physics.table import TableSpec

    spec = TableSpec()
    cal = load_view(args.renders / "calib.npz")
    expo = auto_exposure(cam, hdr_cal)
    pal = calibrate_palette(expose(cam, hdr_cal, expo, None), cam, cal["Rwc"], cal["c"], cal["balls_xy"], list(cal["labels"]), spec, R)
    diffs = []
    for f_ref in sorted(args.blur_ref.glob("mov_s*_v*.npz")):
        ref, one = np.load(f_ref), np.load(args.renders / f_ref.name)
        t_exp = float(ref["exposure_ms"]) * 1e-3
        bg = compose_view(cam, load_view(args.renders / f_ref.name.replace("mov_", "bg_")))
        T_ = int(ref["roi_tile"])
        key = {(int(f), int(b)): i for i, (f, b) in enumerate(zip(one["frame"], one["ball"], strict=True))}
        speed = np.linalg.norm(ref["vel"][ref["frame"], ref["ball"]], axis=1)
        for i in np.argsort(-speed)[: args.blur_frames]:
            f, b = int(ref["frame"][i]), int(ref["ball"][i])
            if (f, b) not in key:
                continue
            x0, y0 = ref["origins"][i]
            one_i = key[(f, b)]
            if tuple(one["origins"][one_i]) != (x0, y0):
                continue
            cc = crop_camera(cam, int(x0), int(y0))
            region = bg[y0 : y0 + T_, x0 : x0 + T_]
            p, v = ref["pos"][f, b], ref["vel"][f, b]
            uv2 = cc.project(np.array([[*(p - v * t_exp / 2), R], [*(p + v * t_exp / 2), R]]), ref["Rwc"], ref["c"])[0]
            a = region + motion_blur(one["tiles"][one_i].astype(np.float32) - region, uv2[1] - uv2[0])
            uv0 = cc.project(np.array([[*p, R]]), ref["Rwc"], ref["c"])[0][0]
            r0 = cam.f_px * R / np.linalg.norm(np.array([*p, R]) - ref["c"])
            lab = str(np.load(args.shots)[f"s{f_ref.stem.split('_')[1][1:]}_labels"][b])
            fits = [fit_centre(expose(cc, im, expo, None), cc, uv0, r0, pal.bands[lab]) for im in (a, ref["tiles"][i].astype(np.float32))]
            if all(x is not None for x in fits):
                diffs.append((np.linalg.norm(v), np.linalg.norm(uv2[1] - uv2[0]), fits[0].uv - fits[1].uv))
    for sp, blur_px, d in diffs:
        print(f"ball at {sp:.2f} m/s, blur {blur_px:.1f} px: K=1 + eval blur minus K-subframe render: {np.round(d, 3)} px")
    print(f"max |difference| {max(np.hypot(*d) for *_, d in diffs):.3f} px over {len(diffs)} tiles")


def report_aimed(rows, f_px: float, seed: int = 0):
    """The aimed cue: once the cue points at the ghost ball, the object ball sits within y = 2R sin(cut)
    of the cue axis, and its error across the axis is D * (angular error) + (y / D) * (range error).
    The range comes from the apparent size; its bias is calibrated per colour as linear in distance,
    leaving out each layout repeat in turn (calibrated on the others). y is uniform in [-2R, 2R]."""
    rng = np.random.default_rng(seed)
    print("\naimed cue (object ball within 2R of the cue axis), range from apparent size:")
    print(f"{'colour':8s} {'n':>4s} {'angle err [px]':>16s} {'range bias [%]':>15s} {'range after cal [%]':>20s} "
          f"{'|e| [mm] median p90':>21s} {'<=0.1':>6s} {'<=0.14':>7s}")
    all_raw, all_cal = [], []
    for col in sorted({r["colour"] for r in rows}):
        g = [r for r in rows if r["colour"] == col]
        D = np.array([r["dist"] for r in g])
        ang = np.array([r["ang_x"] for r in g])
        rel = np.array([r["dD_size"] for r in g]) / D
        rep = np.array([int(r["view"].rsplit("_r", 1)[1]) for r in g])
        cal = np.empty_like(rel)
        for k in np.unique(rep):
            fit_on = rep != k if (rep != k).any() else np.ones_like(rep, bool)
            A = np.c_[np.ones(fit_on.sum()), D[fit_on]]
            coef = np.linalg.lstsq(A, rel[fit_on], rcond=None)[0]
            cal[rep == k] = rel[rep == k] - np.c_[np.ones((rep == k).sum()), D[rep == k]] @ coef
        y = rng.uniform(-2 * R, 2 * R, len(g))
        e_raw = np.abs(D * ang + y * rel) * 1e3
        e_cal = np.abs(D * ang + y * cal) * 1e3
        all_raw += list(e_raw)
        all_cal += list(e_cal)
        print(f"{col:8s} {len(g):4d} {np.median(np.abs(ang)) * f_px:7.3f} {np.percentile(np.abs(ang), 90) * f_px:7.3f}"
              f" {rel.mean() * 100:+14.2f} {np.median(np.abs(cal)) * 100:9.2f} {np.percentile(np.abs(cal), 90) * 100:9.2f}"
              f" {np.median(e_cal):10.3f} {np.percentile(e_cal, 90):9.3f} {np.mean(e_cal <= 0.1) * 100:5.0f}% {np.mean(e_cal <= 0.1414) * 100:6.0f}%")
    for name, e in (("uncalibrated", np.array(all_raw)), ("calibrated", np.array(all_cal))):
        print(f"all, {name:12s}: median {np.median(e):.3f} mm, 90th percentile {np.percentile(e, 90):.3f} mm, "
              f"<= 0.1 mm {np.mean(e <= 0.1) * 100:.0f} %, <= 0.14 mm {np.mean(e <= 0.1414) * 100:.0f} %")


START_LEVELS = {  # robot's own pose guess: position sigma per axis [m], heading [deg], tilt [deg]
    "A": (0.03, 1.0, 0.3),  # MiR100 spec +-50 mm
    "B": (0.06, 2.0, 0.5),  # user: ~6 cm; MiR250 lists +-4 deg heading
}


def start_pose(rng, Rwc, c, level: str):
    """The true pose disturbed like the robot's guess: camera moved in x, y (and 5 mm in height) and
    turned about the world axes through its centre."""
    from scipy.spatial.transform import Rotation

    s_xy, s_yaw, s_tilt = START_LEVELS[level]
    dR = Rotation.from_euler("zxy", [rng.normal(0, s_yaw), rng.normal(0, s_tilt), rng.normal(0, s_tilt)], degrees=True)
    return (dR.as_matrix() @ Rwc.T).T, c + np.r_[rng.normal(0, s_xy, 2), rng.normal(0, 0.005)]


def pose_error(Rwc_e, c_e, Rwc, c):
    import cv2

    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Rwc_e @ Rwc.T)[0]))), float(np.linalg.norm(c_e - c) * 1e3)


def run_localisation(args):
    """Tags only vs table edges vs both, from the robot's start-pose guess; then ball errors with each pose."""
    from snooker_perception.detection import ball_position, calibrate_palette, measure
    from snooker_perception.geometry import backproject, view_covariance
    from snooker_perception.localisation import Occluder, localise
    from snooker_perception.sensor import grey, grey8
    from snooker_perception.table_model import load_edges, perturb
    from snooker_perception.tags import detect_refined, detector, solve_pose
    from snooker_physics.table import TableSpec

    spec = TableSpec()
    cal = load_view(args.renders / "calib.npz")
    cam = rendered_camera(args, cal)
    rng = np.random.default_rng(args.seed)
    hdr = compose_view(cam, cal)
    pal = calibrate_palette(exposed(cam, hdr, None, rng), cam, cal["Rwc"], cal["c"],
                            cal["balls_xy"], list(cal["labels"]), spec, R)
    edges_true = load_edges()
    occ = Occluder()
    det = detector("none")
    import zlib

    from snooker_perception.localisation import localise_station, view_pose

    files = sorted(f for f in args.renders.glob("*.npz") if f.stem != "calib")
    units: dict = {}  # planning: the 3 views of a station (base still, arm turns the camera); aiming: one view
    for f in files:
        if f.stem.startswith("plan_") and "_v" in f.stem:
            layout, v = f.stem.rsplit("_v", 1)
            units.setdefault((layout, int(v) // 3), []).append(f)
        else:
            units.setdefault((f.stem, 0), []).append(f)
    units = list(units.values())[: args.limit] if args.limit else list(units.values())
    station = any(len(u) > 1 for u in units)
    methods = ("tags", "edges", "tags+edges") + (("edges, station",) if station else ())
    print(cam.summary())
    if units and load_view(units[0][0]).get("edges_full_res", True) is not True:  # (not saved before 2026-12-15)
        print("note: these views keep no full-resolution cells along the table edges (render_sim --edges): the "
              "edges are fitted on the 4x upsampled frame")
    print(f"{sum(map(len, units))} views in {len(units)} units; start level {args.level} {START_LEVELS[args.level]}; "
          f"model error {args.model_sigma * 1e3:.1f} mm; tag survey {args.survey * 1e3:.1f} mm")
    span_xy, span_yaw = 3 * START_LEVELS[args.level][0], 3 * START_LEVELS[args.level][1]
    rows = []
    for unit in units:
        ds = [load_view(f, cam) for f in unit]
        group = unit[0].stem.rsplit("_v", 1)[0] if "_v" in unit[0].stem else unit[0].stem
        # the camera as calibrated (one calibration per station); images are rendered with the true one
        cam_e = cam if args.true_pose else perturbed_camera(cam, rng, args.df, args.dpp)
        mrng = np.random.default_rng(zlib.crc32(f"{group}/{args.seed}".encode()))  # same model error per layout
        model = perturb(edges_true, mrng, args.model_sigma, args.model_sigma) if args.model_sigma else edges_true
        tag_corners = ds[0].get("tag_corners", np.zeros((0, 4, 3)))  # renders made with --no-tags have none
        T = len(tag_corners)
        believed = tag_corners + np.concatenate([mrng.normal(0, args.survey, (T, 1, 2)),
                                                 mrng.normal(0, args.survey, (T, 1, 1))], -1)
        rels = [(d["Rwc"] @ ds[0]["Rwc"].T, ds[0]["Rwc"] @ (d["c"] - ds[0]["c"])) for d in ds]  # known arm moves
        if args.arm_deg or args.arm_mm:  # the arm's moves as the robot knows them: small errors per move
            from scipy.spatial.transform import Rotation

            rels = [rels[0]] + [(Rotation.from_rotvec(np.radians(rng.normal(0, args.arm_deg, 3))).as_matrix() @ Q,
                                 dv + rng.normal(0, args.arm_mm * 1e-3, 3)) for Q, dv in rels[1:]]
        S0 = start_pose(rng, ds[0]["Rwc"], ds[0]["c"], args.level)  # one robot-base error for the station
        imgs = []
        for d in ds:
            img = compose_view(cam, d)
            raw = exposed(cam, img, None, rng)
            g = grey(cam, raw)
            imgs.append((raw, g, detect_refined(g, grey8(cam, raw, g), det)))
        st = None
        if len(ds) > 1:
            res, vposes = localise_station(cam_e, [g for _, g, _ in imgs], model, occ, rels, *S0, span_xy, span_yaw, rng=rng)
            st = (res.ok, vposes)
            e_st = pose_error(res.Rwc, res.c, ds[0]["Rwc"], ds[0]["c"])
            print(f"  station {group} {unit[0].stem[-3:]}: error {e_st[0]:.3f} deg {e_st[1]:.1f} mm; "
                  + ", ".join(f"{k} {v:.3g}" for k, v in res.info.items()), flush=True)
        for j, (f, d) in enumerate(zip(unit, ds, strict=True)):
            raw, g, tags = imgs[j]
            R0, c0 = view_pose(*S0, rels[j])
            poses = {}
            if st is not None:
                poses["edges, station"] = (*st[1][j], st[0])
            tp = solve_pose(tags, believed, cam_e) if T else None
            poses["tags"] = (tp[0], tp[1], True) if tp is not None else (R0, c0, False)
            r = localise(cam_e, g, model, occ, R0, c0, span_xy, span_yaw, rng=rng)
            poses["edges"] = (r.Rwc, r.c, r.ok)
            ids = [i for i in tags if i < T]
            tag_obs = (believed[ids].reshape(-1, 3), np.stack([tags[i] for i in ids]).reshape(-1, 2)) if ids else None
            if tp is not None:  # tags give a good start: no coarse search needed
                r2 = localise(cam_e, g, model, occ, tp[0], tp[1], tags=tag_obs, coarse=False, rng=rng)
            else:
                r2 = localise(cam_e, g, model, occ, R0, c0, span_xy, span_yaw, tags=tag_obs, rng=rng)
            poses["tags+edges"] = (r2.Rwc, r2.c, r2.ok)
            have = [m for m in methods if m in poses]  # a single-view unit has no station pose
            row = dict(view=f.stem, group=group, n_tags=len(ids), start=pose_error(R0, c0, d["Rwc"], d["c"]))
            for m in have:
                row[m] = (*pose_error(poses[m][0], poses[m][1], d["Rwc"], d["c"]), poses[m][2])
            if "offset" not in d:
                # planning map: each method finds the balls with its own pose and keeps every detection;
                # report_map associates them across views as the robot would (no truth involved)
                row["map"] = {}
                for m in have:
                    Rm, cm_, okm = poses[m]
                    found = []
                    if okm:
                        for mm in measure(raw, cam_e, Rm, cm_, pal, spec, R):
                            uv_i = cam_e.K[:2, :2] @ (mm.fit.axis[:2] / mm.fit.axis[2]) + cam_e.K[:2, 2]
                            _, J, gg = backproject(Rm, cm_, cam_e.K, uv_i[None], R)
                            found.append((mm.label, ball_position(mm.fit, Rm, cm_, R),
                                          view_covariance(J, gg, np.hypot(0.2, 0.3), 2e-4)[0]))
                    row["map"][m] = found
            # aimed views: fit once with the best pose available; the target is found by matching to the
            # truth (which ball is the target), then placed with each method's pose
            Rb, cb = next((poses[m][:2] for m in ("tags+edges", "edges", "tags", "edges, station")
                           if m in poses and poses[m][2]), (R0, c0))
            meas = measure(raw, cam_e, Rb, cb, pal, spec, R) if "offset" in d else []
            uv_true, depth = cam.project(np.c_[d["balls_xy"], np.full(len(d["balls_xy"]), R)], d["Rwc"], d["c"])
            balls = []
            for mm in meas:
                k = int(np.argmin(np.linalg.norm(uv_true - mm.fit.uv, axis=1)))
                if np.linalg.norm(uv_true[k] - mm.fit.uv) > 0.5 * cam.f_px * R / max(depth[k], 1e-3):
                    continue
                dist_k = float(np.linalg.norm(d["Rwc"] @ (np.array([*d["balls_xy"][k], R]) - d["c"])))
                entry = dict(k=k, label=mm.label, axis=mm.fit.axis, range_size=mm.range_size, dist=dist_k)
                for m in have:
                    Rm, cm_, okm = poses[m]
                    xy = ball_position(mm.fit, Rm, cm_, R)
                    uv_i = cam_e.K[:2, :2] @ (mm.fit.axis[:2] / mm.fit.axis[2]) + cam_e.K[:2, 2]
                    _, J, gg = backproject(Rm, cm_, cam_e.K, uv_i[None], R)
                    entry[m] = (xy, view_covariance(J, gg, np.hypot(0.2, 0.3), 2e-4)[0], okm)
                balls.append(entry)
            row["balls"] = balls
            row["truth"] = (d["balls_xy"], list(d["labels"]))
            row["pose_true"] = (d["Rwc"], d["c"])
            row["poses"] = {m: poses[m] for m in have}
            for key in ("shot", "offset", "d_c", "elev", "target"):
                if key in d:
                    row[key] = d[key]
            rows.append(row)
            print(f"{f.stem}: tags {len(ids)}; " + "; ".join(
                f"{m} {'ok' if row[m][2] else 'FAIL'} {row[m][0]:.3f} deg {row[m][1]:.1f} mm" for m in have), flush=True)
    report_localisation(rows, methods)
    if args.save:
        np.save(args.save, np.array(rows, dtype=object), allow_pickle=True)


def report_localisation(rows, methods):
    print(f"\npose error by method ({len(rows)} views); failures = no tags / not converged")
    print(f"{'method':11s} {'ok':>8s} {'rot median':>11s} {'p90':>7s} {'pos median':>11s} {'p90':>7s}  (ok views; deg, mm)")
    for m in methods:
        rs = [r for r in rows if m in r]
        ok = np.array([r[m][2] for r in rs], bool)
        rot = np.array([r[m][0] for r in rs])[ok]
        pos = np.array([r[m][1] for r in rs])[ok]
        if ok.any():
            print(f"{m:11s} {ok.sum():3d}/{len(ok):<4d} {np.median(rot):11.3f} {np.percentile(rot, 90):7.3f} "
                  f"{np.median(pos):11.1f} {np.percentile(pos, 90):7.1f}")
        else:
            print(f"{m:11s} {0:3d}/{len(ok):<4d}")
    if "offset" in rows[0]:
        report_aimed_ranges(rows, methods)
    else:
        report_map(rows, methods)


def report_map(rows, methods):
    """Planning: for each method, the detections of a layout's views (each found with that method's own
    pose) are associated across views by label and distance (fuse_measurements), as the robot would do,
    and only then scored against the truth. A ball counts as found if a cluster of its colour lies within
    30 mm; missed balls count as failures in every share; clusters near no ball of their colour are
    counted as wrong (another ball's colour within 30 mm) or extra (a phantom)."""
    from collections import defaultdict

    print("\nplanning map: fused per-axis error of each ball [mm]; shares over ALL balls (missed = failed)")
    print(f"{'method':15s} {'found':>9s} {'median':>7s} {'p90':>6s} {'max':>6s} {'<=1 mm':>7s} {'<=3.3 mm':>9s} "
          f"{'wrong':>6s} {'extra':>6s}")
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    for m in methods:
        worst, wrong, extra = [], 0, 0
        for g in groups.values():
            xy_true, labels = g[0]["truth"]
            fused = fuse_measurements([item for r in g for item in r.get("map", {}).get(m, [])])
            used = set()
            for lab, xy in zip(labels, xy_true, strict=True):
                cands = [(np.linalg.norm(f_[1] - xy), j) for j, f_ in enumerate(fused)
                         if f_[0] == lab and j not in used and np.linalg.norm(f_[1] - xy) < 0.03]
                if not cands:
                    worst.append(np.inf)
                    continue
                _, j = min(cands)
                used.add(j)
                worst.append(np.abs(fused[j][1] - xy).max() * 1e3)
            for j, f_ in enumerate(fused):
                if j not in used:
                    near = min(np.linalg.norm(f_[1] - xy) for xy in xy_true)
                    wrong, extra = (wrong + 1, extra) if near < 0.03 else (wrong, extra + 1)
        w = np.array(worst)
        f = w[np.isfinite(w)]
        if not len(f):
            print(f"{m:15s} {0:4d}/{len(w):<4d}")
            continue
        print(f"{m:15s} {len(f):4d}/{len(w):<4d} {np.median(f):7.2f} {np.percentile(f, 90):6.2f} {f.max():6.2f} "
              f"{np.mean(w <= 1) * 100:6.0f}% {np.mean(w <= 3.3) * 100:8.0f}% {wrong:6d} {extra:6d}")


def report_aimed_ranges(rows, methods):
    """Aimed cue: the target ball's error across the cue axis in the camera (cue) frame, with its range
    from apparent size (bias calibrated per colour on the other repeats), from the plane z = R with
    each pose, and from a plane fitted to the balls' own centres."""
    import collections

    for r in rows:  # true camera-to-centre distance (not the depth along the optical axis)
        Rt, ct = r["pose_true"]
        for b in r["balls"]:
            b["dist"] = float(np.linalg.norm(Rt @ (np.array([*r["truth"][0][b["k"]], R]) - ct)))
    # size-range bias per colour, linear in distance, from all balls of all views except the same repeat
    sizes = collections.defaultdict(list)
    for r in rows:
        rep = r["view"].rsplit("_r", 1)[1]
        for b in r["balls"]:
            sizes[b["label"]].append((rep, b["dist"], b["range_size"] / b["dist"] - 1))

    def calibrated(label, rep, D, rng_size):
        rows_ = [(dd, e) for rp, dd, e in sizes[label] if rp != rep] or [(dd, e) for _, dd, e in sizes[label]]
        A = np.array([[1, dd] for dd, _ in rows_])
        coef = np.linalg.lstsq(A, np.array([e for _, e in rows_]), rcond=None)[0]
        return rng_size / (1 + coef[0] + coef[1] * D)

    out = collections.defaultdict(list)
    for r in rows:
        Rt, ct = r["pose_true"]
        xy_true, labels = r["truth"]
        rep = r["view"].rsplit("_r", 1)[1]
        k_t = int(r["target"])
        by_k = {b["k"]: b for b in r["balls"]}
        if 0 not in by_k or k_t not in by_k:
            out["missed"].append(1)
            continue
        cue, tgt = by_k[0], by_k[k_t]

        def lateral_true(k):  # called only within this iteration, so Rt, xy_true and ct are current
            return (Rt @ (np.array([*xy_true[k], R]) - ct))[0]  # noqa: B023

        truth = lateral_true(k_t) - lateral_true(0)
        cue_x = (cue["axis"] * calibrated("cue", rep, cue["dist"], cue["range_size"]))[0]
        D_size = calibrated(tgt["label"], rep, tgt["dist"], tgt["range_size"])
        out["size"].append((tgt["axis"] * D_size)[0] - cue_x - truth)
        for m in methods:  # plane z = R with this pose: the target's centre where its ray meets the plane
            Rm, cm_, ok = r["poses"].get(m, (None, None, False))
            if not ok:
                continue
            Xw = np.array([*tgt[m][0], R])
            out[f"plane, {m} pose"].append((Rm @ (Xw - cm_))[0] - cue_x - truth)
        pts = np.array([b["axis"] * calibrated(b["label"], rep, b["dist"], b["range_size"]) for b in r["balls"]])
        if len(pts) >= 4:  # plane through the balls' own centres (they all lie at z = R)
            cen = pts.mean(0)
            nrm = np.linalg.svd(pts - cen)[2][2]
            D_plane = (nrm @ cen) / (nrm @ tgt["axis"])
            out["plane through the balls"].append((tgt["axis"] * D_plane)[0] - cue_x - truth)
    n_views = len(rows)  # shares over every view: a missed target or a failed pose counts as outside the bounds
    print(f"\naimed cue: target ball across the cue axis [mm] (missed views: {len(out.pop('missed', []))}; "
          f"shares over all {n_views} views)")
    print(f"{'range from':32s} {'n':>9s} {'median |e|':>11s} {'p90':>7s} {'<=0.1 mm':>9s} {'<=0.14 mm':>10s}")
    for k, v in out.items():
        a = np.abs(v) * 1e3
        print(f"{k:32s} {len(a):4d}/{n_views:<4d} {np.median(a):11.3f} {np.percentile(a, 90):7.3f} "
              f"{np.sum(a <= 0.1) / n_views * 100:8.0f}% {np.sum(a <= 0.1414) / n_views * 100:9.0f}%")


ARM_LEVELS = [(0.0, 0.0), (0.01, 0.1), (0.03, 0.3), (0.1, 1.0)]  # error of each arm move: [deg], [mm]


def run_aim_station(args):
    """Aiming station: the aiming view plus 5 arm-moved views (base still, no tags). The target's offset
    from the cue axis (aiming camera x, relative to the cue ball), each route with its sigma:
    - apparent size (aiming view only, bias calibrated per colour on the other repeats);
    - triangulation with the arm's moves (3 or 6 views);
    - bundle adjustment: the moves estimated from the balls, the arm's moves as a prior (directions;
      + sizes; + "balls on one plane");
    - table route: plane z = R with the station's pose from the table edges.
    Pass 1 reads the images (fits, station poses); pass 2 runs the rest for each arm-error level and
    draw (--draws: a new image noise draw of every view and new arm errors). The bundle adjustment's
    prior is the arm accuracy it assumes (--prior-deg/--prior-mm), not the simulated error level."""
    import zlib
    from collections import defaultdict

    from scipy.spatial.transform import Rotation

    from snooker_perception.detection import calibrate_palette, measure
    from snooker_perception.localisation import Occluder, localise_station
    from snooker_perception.sensor import grey
    from snooker_perception.table_model import load_edges, perturb
    from snooker_physics.table import TableSpec

    spec = TableSpec()
    cal = load_view(args.renders / "calib.npz")
    cam = rendered_camera(args, cal)
    focus = args.focus or cam.hyperfocal_m
    rng = np.random.default_rng(args.seed)
    hdr = compose_view(cam, cal)
    pal = calibrate_palette(exposed(cam, hdr, None, rng), cam, cal["Rwc"], cal["c"],
                            cal["balls_xy"], list(cal["labels"]), spec, R)
    edges_true, occ = load_edges(), Occluder()
    units = defaultdict(list)
    for f in sorted(args.renders.glob("aimst_*_v*.npz")):
        units[f.stem.rsplit("_v", 1)[0]].append(f)
    names = sorted(units)[: args.limit] if args.limit else sorted(units)
    print(cam.summary())
    print(f"{len(names)} stations x {len(units[names[0]])} views, {args.draws} noise and arm-error draws; focus {focus:.2f} m; "
          f"start level {args.level}; model error {args.model_sigma * 1e3:.1f} mm; arm levels {ARM_LEVELS}")
    span_xy, span_yaw = 3 * START_LEVELS[args.level][0], 3 * START_LEVELS[args.level][1]
    stations, sizes = [], []
    levels = list(dict.fromkeys(ARM_LEVELS + [tuple(lv) for lv in args.station_arm]))
    for name in names:  # pass 1: images, a new noise draw of every view per draw
        files = sorted(units[name], key=lambda f: int(f.stem.rsplit("_v", 1)[1]))
        ds = [load_view(f, cam) for f in files]
        rels_true = [(d["Rwc"] @ ds[0]["Rwc"].T, ds[0]["Rwc"] @ (d["c"] - ds[0]["c"])) for d in ds]
        xy_true, labels = ds[0]["balls_xy"], list(ds[0]["labels"])
        X0 = (np.c_[xy_true, np.full(len(xy_true), R)] - ds[0]["c"]) @ ds[0]["Rwc"].T  # truth, aiming frame
        uv0 = cam.project_camera(X0)
        imgs = [defocus(cam, compose_view(cam, d), d, focus) for d in ds]  # deterministic: once per view
        rep = name.rsplit("_r", 1)[1]
        k_t = int(ds[0]["target"])
        st = dict(name=name, rep=rep, label=labels[k_t], truth=float(X0[k_t, 0] - X0[0, 0]), D=float(np.linalg.norm(X0[k_t])),
                  draws=[])
        mrng = np.random.default_rng(zlib.crc32(f"{name}/{args.seed}".encode()))
        model = perturb(edges_true, mrng, args.model_sigma, args.model_sigma) if args.model_sigma else edges_true
        S0 = start_pose(rng, ds[0]["Rwc"], ds[0]["c"], args.level)
        for dr in range(args.draws):
            greys, meas = [], []
            for img in imgs:
                raw = exposed(cam, img, None, rng)
                greys.append(grey(cam, raw))
                meas.append(measure(raw, cam, None, None, pal, spec, R))
            balls = []  # the balls fitted in the aiming view, matched to the truth for scoring only
            for m in meas[0]:
                k = int(np.argmin(np.linalg.norm(uv0 - m.fit.uv, axis=1)))
                if np.linalg.norm(uv0[k] - m.fit.uv) < 0.5 * cam.f_px * R / X0[k, 2] and all(b[1] != k for b in balls):
                    balls.append((m, k))
                    sizes.append((m.label, rep, float(np.linalg.norm(X0[k])), m.range_size / np.linalg.norm(X0[k]) - 1))
            i_cue = next((i for i, (_, k) in enumerate(balls) if k == 0), None)
            i_tgt = next((i for i, (_, k) in enumerate(balls) if k == k_t), None)
            if i_cue is None or i_tgt is None:
                st["draws"].append(dict(missed=True))
                continue
            arm = {lv: [rels_true[0]] + [(Rotation.from_rotvec(np.radians(rng.normal(0, lv[0], 3))).as_matrix() @ Q,
                                          dv + rng.normal(0, lv[1] * 1e-3, 3)) for Q, dv in rels_true[1:]] for lv in levels}
            table = {}
            if dr == 0:  # the table route (first draw only: it is slow)
                for lv in args.station_arm:
                    r_st, _ = localise_station(cam, greys, model, occ, arm[tuple(lv)], *S0, span_xy, span_yaw, rng=rng)
                    table[tuple(lv)] = table_route(cam, r_st, balls[i_cue][0], balls[i_tgt][0])
            st["draws"].append(dict(missed=False, balls=balls, meas=meas, i_cue=i_cue, i_tgt=i_tgt, arm=arm, table=table))
        stations.append(st)
        print(f"{name}: target {labels[k_t]} at {st['D']:.2f} m; cue and target found in "
              f"{sum(not d['missed'] for d in st['draws'])}/{args.draws} draws", flush=True)
    cases = [aim_station_estimates(st, sizes, cam, (args.prior_deg, args.prior_mm)) for st in stations]
    report_aim_station(cases, len(stations) * args.draws)
    if args.save:
        np.save(args.save, np.array(cases, dtype=object), allow_pickle=True)


def table_route(cam, r_st, cue, tgt):
    """Target offset (and sigma) from the plane z = R with the station's pose; None if not localised.
    The sigma propagates the station's (optimistic) pose sigmas numerically."""
    from snooker_perception.geometry import ray_plane

    if not r_st.ok:
        return None

    def offset(Rwc, c):
        Xc = [Rwc @ (np.array([*ray_plane(c, (m.fit.axis @ Rwc)[None], R)[0], R]) - c) for m in (cue, tgt)]
        return Xc[1][0] - Xc[0][0]

    import cv2

    v0 = offset(r_st.Rwc, r_st.c)
    s_r, s_p = np.radians(r_st.info.get("sigma_rot_deg", 0.0)), r_st.info.get("sigma_pos_mm", 0.0) * 1e-3
    var = 0.0
    for ax in np.eye(3):
        var += ((offset(r_st.Rwc @ cv2.Rodrigues((ax * 1e-6).reshape(3, 1))[0].T, r_st.c) - v0) / 1e-6 * s_r) ** 2
        var += ((offset(r_st.Rwc, r_st.c + ax * 1e-6) - v0) / 1e-6 * s_p) ** 2
    return v0, float(np.sqrt(var))


def aim_station_estimates(st, sizes, cam, prior):
    """All routes for one station, per arm level and draw: {(level, draw): {route: (offset, sigma)}}.
    prior: (deg, mm), the arm accuracy the bundle adjustment assumes. Missed draws have no entry."""

    def calibrated(label, D0):  # size range with the colour's bias (linear in distance) from the other repeats
        rows = [(D, e) for lab, rp, D, e in sizes if lab == label and rp != st["rep"]] or \
               [(D, e) for lab, _, D, e in sizes if lab == label]
        coef = np.linalg.lstsq(np.array([[1, D] for D, _ in rows]), np.array([e for _, e in rows]), rcond=None)[0]
        return D0 / (1 + coef[0] + coef[1] * D0)

    out = dict(name=st["name"], truth=st["truth"], D=st["D"], label=st["label"], est={}, arm={})
    s_rot, s_t = np.radians(max(prior[0], 1e-4)), max(prior[1], 1e-3) * 1e-3
    for dr, drw in enumerate(st["draws"]):
        if drw["missed"]:
            continue
        out["est"].update(_draw_estimates(drw, dr, calibrated, cam, s_rot, s_t, out))
    return out


def _draw_estimates(drw, dr, calibrated, cam, s_rot, s_t, out):
    """The routes of one noise draw, for every arm level of that draw."""
    from snooker_perception import bundle
    from snooker_perception.geometry import triangulate

    balls, meas, ic, it = drw["balls"], drw["meas"], drw["i_cue"], drw["i_tgt"]
    res_est = {}
    # apparent size, aiming view only
    Xs = [m.fit.axis * calibrated(m.label, m.range_size) for m, _ in balls]
    sig = [np.hypot(0.003 * np.linalg.norm(x) * abs(m.fit.axis[0]), np.linalg.norm(x) * 0.05 / cam.f_px)
           for x, (m, _) in zip(Xs, balls, strict=True)]
    size_est = (Xs[it][0] - Xs[ic][0], float(np.hypot(sig[it], sig[ic])))
    for lv, rels in drw["arm"].items():
        if lv not in ARM_LEVELS:
            continue
        key = (lv, dr)
        out["arm"][key] = rels
        est = {"size": size_est}
        # observations: every aiming-view ball, found in the other views near where the arm says
        obs = []
        for b, (m0, _) in enumerate(balls):
            Xg = Xs[b]
            for j, (Q, dv) in enumerate(rels):
                if j == 0:
                    m = m0
                else:
                    p = cam.project_camera((Q @ (Xg - dv))[None])[0]
                    r_px = cam.f_px * R / np.linalg.norm(Xg - dv)
                    near = [mm for mm in meas[j] if mm.label == m0.label and np.linalg.norm(mm.fit.uv - p) < max(30, 0.6 * r_px)]
                    if not near:
                        continue
                    m = min(near, key=lambda mm: np.linalg.norm(mm.fit.uv - p))
                s_ang = max(m.fit.rms_px / np.sqrt(max(m.fit.n_points, 2) / 2), 0.03) / cam.f_px
                obs.append(bundle.Observation(b, j, m.fit.axis, s_ang, calibrated(m.label, m.range_size)))
        for nv, tag in ((3, "tri3"), (len(rels), "tri6")):  # triangulation with the arm's moves
            pts = []
            for b in (ic, it):
                o = [x for x in obs if x.ball == b and x.view < nv]
                pts.append(triangulate(np.array([rels[x.view][1] for x in o]), np.array([rels[x.view][0].T @ x.axis for x in o]))
                           if len(o) >= 2 else None)
            if pts[0] is not None and pts[1] is not None:
                est[tag] = (pts[1][0] - pts[0][0], np.nan)
        for tag, kw in (("BA, directions", dict(size_sigma_rel=None)), ("BA, + size", {}),
                        ("BA, + size + plane", dict(plane_sigma=2e-4))):
            res = bundle.adjust(obs, rels, len(balls), s_rot, s_t, **kw)
            est[tag] = res.offset(it, ic)
            if tag == "BA, + size":
                out.setdefault("moves", {})[key] = res.rels
        if lv in drw["table"] and drw["table"][lv] is not None:
            est["table route"] = drw["table"][lv]
        res_est[key] = est
    return res_est


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval of a share k / n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def report_aim_station(cases, attempts):
    """attempts: stations x draws. Shares are over every attempt: a missed draw (cue or target not
    found) or a route that gave no estimate counts as outside every bound."""
    import cv2

    found = sum(1 for c in cases for (lv, _) in c["est"] if lv == ARM_LEVELS[0])
    print(f"\naiming station: cue and target found in {found}/{attempts} station draws")
    print(f"{'arm error':>15s} {'route':22s} {'n':>9s} {'median':>7s} {'p90':>6s} {'<=0.1':>6s} {'<=0.14':>7s} "
          f"{'95 % interval':>14s} {'|z| med':>8s} {'|z|<=2':>7s}   (error of the target across the cue axis [mm]; "
          f"z = error / sigma; shares over all {attempts} attempts)")
    routes = ("size", "tri3", "tri6", "BA, directions", "BA, + size", "BA, + size + plane", "table route")
    for lv in ARM_LEVELS:
        for rt in routes:
            e, z = [], []
            for c in cases:
                for (lv_, _), est in c["est"].items():
                    if lv_ == lv and rt in est:
                        v, s = est[rt]
                        e.append((v - c["truth"]) * 1e3)
                        if np.isfinite(s) and s > 0:
                            z.append((v - c["truth"]) / s)
            if not e or (rt == "size" and lv != ARM_LEVELS[0]):
                continue
            a = np.abs(e)
            n_att = attempts if rt != "table route" else len(cases)  # the table route runs on the first draw only
            k14 = int(np.sum(a <= 0.1414))
            lo, hi = _wilson(k14, n_att)
            zs = (f"{np.median(np.abs(z)):8.2f} {np.mean(np.abs(z) <= 2) * 100:6.0f}%" if z else f"{'-':>8s} {'-':>7s}")
            print(f"{('-' if rt == 'size' else f'{lv[0]} deg {lv[1]} mm'):>15s} {rt:22s} {len(a):4d}/{n_att:<4d} "
                  f"{np.median(a):7.3f} {np.percentile(a, 90):6.3f} {np.sum(a <= 0.1) / n_att * 100:5.0f}% "
                  f"{k14 / n_att * 100:6.0f}% {lo * 100:6.0f}-{hi * 100:3.0f} % {zs}")
    print("\nmove errors after the bundle adjustment (with size) vs the arm's, per extra view: rotation [deg] median, translation [mm] median")
    for lv in ARM_LEVELS[1:]:
        er_arm, er_ba, et_arm, et_ba = [], [], [], []
        for c in cases:
            for (lv_, dr), rels in c.get("moves", {}).items():
                if lv_ != lv:
                    continue
                true = c["arm"][(ARM_LEVELS[0], dr)]
                arm = c["arm"][(lv, dr)]
                for j in range(1, len(rels)):
                    er_arm.append(np.degrees(np.linalg.norm(cv2.Rodrigues(arm[j][0] @ true[j][0].T)[0])))
                    er_ba.append(np.degrees(np.linalg.norm(cv2.Rodrigues(rels[j][0] @ true[j][0].T)[0])))
                    et_arm.append(np.linalg.norm(arm[j][1] - true[j][1]) * 1e3)
                    et_ba.append(np.linalg.norm(rels[j][1] - true[j][1]) * 1e3)
        if er_ba:
            print(f"  arm {lv}: rotation {np.median(er_arm):.4f} -> {np.median(er_ba):.4f} deg; "
                  f"translation {np.median(et_arm):.3f} -> {np.median(et_ba):.3f} mm")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "aiming", "planning", "localisation", "aim_station", "moving"])
    p.add_argument("--shots", type=Path, default=None, help="moving: shots from tools/moving_shots.py")
    p.add_argument("--system", default="atlas10", help="moving: the camera system's frames in the shots file")
    p.add_argument("--shot-ids", type=int, nargs="+", default=None, help="moving: these shots only")
    p.add_argument("--blur-ref", type=Path, default=None,
                   help="moving: renders with --subframes K to check the eval-side motion blur against")
    p.add_argument("--blur-frames", type=int, default=5, help="moving: fastest tiles per view in the blur check")
    p.add_argument("--station-arm", type=lambda s: [tuple(map(float, x.split(","))) for x in s.split(";")],
                   default=None, help="aim_station: arm levels 'deg,mm;deg,mm' that also run the station pose "
                                      "(default 0,0;0.03,0.3)")
    p.add_argument("--prior-deg", type=float, default=None,
                   help="aim_station: arm accuracy the bundle adjustment assumes, rotation per move [deg] (default 0.03)")
    p.add_argument("--prior-mm", type=float, default=None,
                   help="aim_station: arm accuracy the bundle adjustment assumes, translation per move [mm] (default 0.3)")
    p.add_argument("--level", choices=list(START_LEVELS), default="B", help="localisation: start-pose error level")
    p.add_argument("--model-sigma", type=float, default=0.0, help="localisation: table-model error per border [m]")
    p.add_argument("--limit", type=int, default=0, help="localisation: first N stations / views only")
    p.add_argument("--arm-deg", type=float, default=None, help="localisation: error of each arm move between views [deg]")
    p.add_argument("--arm-mm", type=float, default=None, help="localisation: error of each arm move between views [mm]")
    p.add_argument("--survey", type=float, default=0.2e-3, help="planning: tag survey error per axis [m]")
    p.add_argument("--df", type=float, default=None, help="planning, localisation: focal-length calibration error [px] (2)")
    p.add_argument("--dpp", type=float, default=None,
                   help="planning, localisation: principal-point calibration error [px] (1)")
    p.add_argument("--true-pose", action="store_true",
                   help="planning: true camera poses and exact intrinsics (the detection-only error); "
                        "localisation: exact intrinsics")
    p.add_argument("--views", type=int, nargs="+", default=None,
                   help="planning: use only these view indices of each layout (e.g. the left eyes of a stereo rig: 0 2)")
    p.add_argument("--light", type=float, default=None,
                   help="planning: light S, green e- per pixel per ms on the cloth for an IMX537 at f/2.8; with "
                        "--exposure-ms gives a fixed exposure and gain instead of auto-exposure per frame")
    p.add_argument("--exposure-ms", type=float, default=None, help="planning: exposure time with --light [ms] (0.3)")
    p.add_argument("--size-tol", type=float, default=None,
                   help="planning: size check, apparent-size vs plane range (0.06 for ~19 px radius; the ZED X's ~9.5 px "
                        "balls read 6-12 %% long, so 0.15)")
    p.add_argument("--down", type=int, default=None,
                   help="planning: downscale of the ball search (4 for ~38 px balls; 2 for the ZED X's ~19 px)")
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--sensor", default=None, help="sensor for the noise and colour filter (default: as rendered)")
    p.add_argument("--f-number", type=float, default=None, help="default: as rendered")
    p.add_argument("--focus", type=float, default=None, help="focus distance [m] (default: hyperfocal)")
    p.add_argument("--draws", type=int, default=None,
                   help="aiming: noise draws per view; aim_station: noise and arm-error draws per station (3)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", type=Path, default=None, help="save the per-ball rows (.npy)")
    args = p.parse_args()
    # options that only some modes read: an error elsewhere (they would be silently ignored), else the default
    used_by = {"draws": ("aiming", "aim_station"), "focus": ("aiming", "aim_station"),
               "size_tol": ("planning", "moving"), "down": ("planning", "moving"), "light": ("planning", "moving"),
               "exposure_ms": ("planning", "moving"), "views": ("planning", "moving"),
               "df": ("planning", "localisation"), "dpp": ("planning", "localisation"),
               "true_pose": ("planning", "localisation"), "arm_deg": ("localisation",), "arm_mm": ("localisation",),
               "station_arm": ("aim_station",), "prior_deg": ("aim_station",), "prior_mm": ("aim_station",)}
    defaults = {"draws": 3, "size_tol": 0.06, "down": 4, "exposure_ms": 0.3, "df": 2.0, "dpp": 1.0, "arm_deg": 0.0,
                "arm_mm": 0.0, "station_arm": [(0.0, 0.0), (0.03, 0.3)], "prior_deg": 0.03, "prior_mm": 0.3}
    for opt, modes in used_by.items():
        if getattr(args, opt) not in (None, False) and args.mode not in modes:
            p.error(f"--{opt.replace('_', '-')} has no effect in mode {args.mode} (used by {', '.join(modes)})")
        if getattr(args, opt) is None and opt in defaults:
            setattr(args, opt, defaults[opt])
    if args.mode == "check":
        run_check(np.load(args.renders / "check.npz"))
    elif args.mode == "aiming":
        run_aiming(args)
    elif args.mode == "planning":
        run_planning(args)
    elif args.mode == "localisation":
        run_localisation(args)
    elif args.mode == "aim_station":
        run_aim_station(args)
    elif args.mode == "moving":
        run_moving(args)


if __name__ == "__main__":
    main()
