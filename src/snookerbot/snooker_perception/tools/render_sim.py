"""Render scenes for the onboard-camera simulation with Isaac Lab RTX (needs Kit; run in the container).

    pixi run python src/snookerbot/snooker_perception/tools/render_sim.py check --out DIR
        [--sensor imx540_colour] [--lens kowa_lm8fc24m] [--f-number 8] [--ss 1 2 4] [--tile 256]

Rendering model: the camera is a pinhole with the lens's OpenCV distortion and the sensor's pixel grid
(snooker_perception.camera.CameraModel). RTX renders fixed-size tiles at ss x ss supersampling (anti-
aliasing, DLSS and denoiser off); averaging each ss x ss block integrates the full-resolution pixel
over its area. A tile is an off-centre crop: its principal point is set on the camera prim's
OpenCV-intrinsics attributes before each render. Lens blur, fall-off, colour filter and noise are
added later by tools/eval_sim.py (snooker_perception.sensor); renders are linear HDR.

check: self-lit spheres (radius 26.25 mm) in an unlit black scene, at known camera-frame positions
from the image centre to the corners and 0.5-2 m away. Their images are uniform discs, so the
fitted centres must match the camera model's projection; any offset is the renderer's (pixel
convention, off-centre intrinsics, tessellation, pixel integration). Writes DIR/check.npz.

overhead: the ground-truth rig instead of the onboard camera (--sensor imx537_colour --lens edmund_89410):
two cameras looking straight down from --height (default 1.80 m) over the centre of each half of the
table, the planning layouts, rail tags. The files have the planning names (calib, plan_l*_v*), so
`eval_sim.py planning` evaluates them. --baseline makes each camera a stereo pair (ZED X: --sensor
ar0234_colour --lens zedx_2p2 --f-number 2.2 --baseline 0.12).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "snooker_physics")]

from snooker_perception.camera import CameraModel  # noqa: E402
from snooker_perception.detection import sphere_box  # noqa: E402
from snooker_perception.geometry import look_at  # noqa: E402

R = 0.02625
PREFIX = "omni:lensdistortion:opencvPinhole"
# check spheres in the camera frame: (x/z, y/z) as fractions of the half field, and depth [m]
CHECK_SPHERES = [(0.0, 0.0, 0.8), (0.3, -0.2, 0.6), (-0.45, 0.35, 1.0), (0.6, 0.5, 1.3), (-0.75, -0.6, 1.6),
                 (0.8, -0.7, 2.0), (-0.2, 0.75, 0.7), (0.85, 0.1, 1.1), (-0.85, -0.15, 0.5)]


def uv_sphere(R: float, n_lon: int = 720, n_lat: int = 360):
    """Points, normals, face vertex counts and indices of a UV sphere.

    RTX tessellates UsdGeom.Sphere coarsely: the check measured radii 0.9-2 % short and centres off by
    up to 0.7 px. 720 x 360 segments bound the outline error at R (1 - cos(pi / 720)) ~ 1e-5 R."""
    lat = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    ring = np.stack([np.sin(lat)[:, None] * np.cos(lon), np.sin(lat)[:, None] * np.sin(lon),
                     np.cos(lat)[:, None] * np.ones_like(lon)], -1).reshape(-1, 3)
    n = np.vstack([[0, 0, 1.0], ring, [0, 0, -1.0]])
    top, bottom = 0, len(n) - 1
    idx = lambda i, j: 1 + i * n_lon + (j % n_lon)  # noqa: E731
    counts, faces = [], []
    for j in range(n_lon):  # counter-clockwise seen from outside (USD right-handed front faces)
        counts.append(3)
        faces += [top, idx(0, j), idx(0, j + 1)]
        counts.append(3)
        faces += [bottom, idx(n_lat - 2, j + 1), idx(n_lat - 2, j)]
    for i in range(n_lat - 2):
        for j in range(n_lon):
            counts.append(4)
            faces += [idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]
    return n * R, n, counts, faces


_SPHERE_CACHE: dict = {}


def spawn_ball(path: str, centre, R: float, material_cfg):
    """A finely tessellated mesh sphere at centre with a visual material."""
    import isaaclab.sim as sim_utils
    import omni.usd
    from pxr import Gf, UsdGeom, Vt

    if R not in _SPHERE_CACHE:
        p, nrm, counts, faces = uv_sphere(R)
        _SPHERE_CACHE[R] = (Vt.Vec3fArray.FromNumpy(p.astype(np.float32)), Vt.Vec3fArray.FromNumpy(nrm.astype(np.float32)),
                            Vt.IntArray(counts), Vt.IntArray(faces))
    pts, nrm, counts, faces = _SPHERE_CACHE[R]
    stage = omni.usd.get_context().get_stage()
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateNormalsAttr(nrm)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr([Gf.Vec3f(-R, -R, -R), Gf.Vec3f(R, R, R)])
    UsdGeom.XformCommonAPI(mesh).SetTranslate(Gf.Vec3d(*map(float, centre)))
    material_cfg.func(path + "_material", material_cfg)
    sim_utils.bind_visual_material(path, path + "_material")


def tile_camera(cam: CameraModel, tile: int, ss: int, prim: str, distortion: bool = True):
    """An Isaac Lab camera that renders one tile (tile x tile full-resolution px) at ss x ss supersampling."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg

    k1, k2, _, _, k3 = cam.dist
    n = tile * ss
    dist = sim_utils.OpenCvPinholeDistortionCfg(
        fx=cam.f_px * ss, fy=cam.f_px * ss, cx=n / 2 - 0.5, cy=n / 2 - 0.5, image_size=(n, n),
        k1=float(k1), k2=float(k2), k3=float(k3), apply_lens_distortion=distortion,
    )
    spawn = sim_utils.PinholeCameraCfg(clipping_range=(0.02, 50.0), distortion=dist)
    settings = IsaacRtxRendererGlobalSettingsCfg(antialiasing_mode="Off", enable_dl_denoiser=False)
    cfg = CameraCfg(prim_path=prim, width=n, height=n, data_types=["rgb_hdr"], spawn=spawn,
                    update_latest_camera_pose=True, renderer_cfg=IsaacRtxRendererCfg(global_settings=settings))
    return Camera(cfg)


def set_pose(camera, Rwc: np.ndarray, c: np.ndarray):
    import torch
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(Rwc.T).as_quat()  # camera-to-world, (x, y, z, w), ROS = OpenCV axes
    dev = camera.device
    camera.set_world_poses(torch.tensor([c], dtype=torch.float32, device=dev),
                           torch.tensor([q], dtype=torch.float32, device=dev), convention="ros")


def render_tiles(sim, camera, cam: CameraModel, tiles, ss: int, tile: int, steps: int) -> list[np.ndarray]:
    """Area-integrated linear HDR of each full-resolution tile (x0, y0): list of (tile, tile, 3) float32."""
    import omni.usd

    prim = omni.usd.get_context().get_stage().GetPrimAtPath(camera.cfg.prim_path)
    out = []
    for x0, y0 in tiles:
        # pixel u of the full image is sub-pixel block u - x0 of the tile; sub-pixel j of a block sits at
        # u + (j + 0.5) / ss - 0.5 (OpenCV: pixel centres at integers). RTX puts pixel centres at
        # index + 0.5 (measured with the check: -0.5 / ss px otherwise), so its principal point is
        # ss (cx - x0 + 0.5)
        prim.GetAttribute(f"{PREFIX}:cx").Set(float(ss * (cam.K[0, 2] - x0 + 0.5)))
        prim.GetAttribute(f"{PREFIX}:cy").Set(float(ss * (cam.K[1, 2] - y0 + 0.5)))
        for _ in range(steps):
            sim.step()
        camera.update(sim.get_physics_dt())
        img = camera.data.output["rgb_hdr"][0, ..., :3].cpu().numpy().astype(np.float32)
        if not np.isfinite(img).all():
            raise RuntimeError(f"tile ({x0}, {y0}) is not finite")
        out.append(img.reshape(tile, ss, tile, ss, 3).mean(axis=(1, 3)))
    if max(o.max() for o in out) <= 0:  # RTX returns black images without an error when out of memory
        raise RuntimeError(f"every tile of {camera.cfg.prim_path} rendered black (out of GPU memory?)")
    return out


def check_scene(cam: CameraModel):
    """Camera pose and world sphere centres for the check."""
    Rwc, c = look_at([0.0, 0.0, 1.0], [0.0, 1.0, 1.0])
    hx, hy = cam.width / 2 / cam.f_px, cam.height / 2 / cam.f_px
    Xc = np.array([[fx * hx * z, fy * hy * z, z] for fx, fy, z in CHECK_SPHERES])
    return Rwc, c, Xc, Xc @ Rwc + c


def tiles_covering(cam: CameraModel, boxes, tile: int):
    """Grid tiles (x0, y0) of size tile that cover every box (x0, y0, w, h)."""
    out = set()
    for bx, by, bw, bh in boxes:
        for x0 in range(max(bx, 0) // tile * tile, min(bx + bw, cam.width), tile):
            for y0 in range(max(by, 0) // tile * tile, min(by + bh, cam.height), tile):
                out.add((x0, y0))
    return sorted(out)


def sphere_tiles(cam: CameraModel, Xc: np.ndarray, R: float, tile: int):
    """Tiles covering each sphere's silhouette plus the edge search window and smoothing (0.6 r)."""
    return tiles_covering(cam, [sphere_box(cam, C, R, 0.6 * cam.f_px * R / np.linalg.norm(C)) for C in Xc], tile)


TABLE_USD = ROOT.parent / "snooker_table_description/usd/snooker_table.usd"
# linear diffuse colours as in snooker_physics/tools/view_table.py (not measured)
COLOURS = {"cue": (0.95, 0.95, 0.9), "red": (0.75, 0.05, 0.05), "yellow": (0.95, 0.85, 0.1),
           "green": (0.05, 0.5, 0.15), "brown": (0.45, 0.25, 0.1), "blue": (0.1, 0.2, 0.8),
           "pink": (0.95, 0.5, 0.6), "black": (0.03, 0.03, 0.03)}
BALL_ROUGHNESS = 0.1  # phenolic resin, glossy (assumed)
ROI_MARGIN = 0.8  # full-resolution crops keep the silhouette plus this many radii (search window, shadow)


def build_room():
    """Table, lights: a tube light 1.90 m above the bed across the table over the middle pockets (as
    measured for the GT rig), lights at both ends of the room, a weak dome."""
    import isaaclab.sim as sim_utils

    table = sim_utils.UsdFileCfg(usd_path=str(TABLE_USD))
    table.func("/World/Table", table)
    tube = sim_utils.CylinderLightCfg(intensity=30000.0, length=1.8, radius=0.04)
    tube.func("/World/Lights/Table", tube, translation=(0.0, 0.0, 1.90))
    for i, y in enumerate((-3.0, 3.0)):
        end = sim_utils.SphereLightCfg(intensity=20000.0, radius=0.15)
        end.func(f"/World/Lights/End{i}", end, translation=(0.0, y, 2.4))
    dome = sim_utils.DomeLightCfg(intensity=60.0)
    dome.func("/World/Lights/Dome", dome)


def place_balls(xy: np.ndarray, labels: list[str]):
    """Replace the balls on the table."""
    import isaaclab.sim as sim_utils
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath("/World/Balls"):
        stage.RemovePrim("/World/Balls")
    for i, (p, lab) in enumerate(zip(xy, labels, strict=True)):
        mat = sim_utils.PreviewSurfaceCfg(diffuse_color=COLOURS[lab], roughness=BALL_ROUGHNESS)
        spawn_ball(f"/World/Balls/B{i}", (p[0], p[1], R), R, mat)


def move_balls(xy: np.ndarray, visible: np.ndarray):
    """Move the balls placed by place_balls (same order) to xy and show or hide them, without
    re-creating meshes or materials."""
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    for i, (p, vis) in enumerate(zip(xy, visible, strict=True)):
        prim = stage.GetPrimAtPath(f"/World/Balls/B{i}")
        UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(float(p[0]), float(p[1]), R))
        img = UsdGeom.Imageable(prim)
        img.MakeVisible() if vis else img.MakeInvisible()


def place_tags(out_dir: Path):
    """AprilTags (geometry.tag_corners, ids in that order) as textured squares on the rail tops: the
    black square plus a one-cell white margin; textures written to out_dir/tags."""
    import cv2
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    from snooker_perception.geometry import TAG_SIZE, tag_corners
    from snooker_perception.tags import CELLS, marker_image

    stage = omni.usd.get_context().get_stage()
    tdir = out_dir / "tags"
    tdir.mkdir(parents=True, exist_ok=True)
    half = TAG_SIZE / 2 + TAG_SIZE / CELLS
    for i, cs in enumerate(tag_corners()):
        png = tdir / f"tag{i}.png"
        cv2.imwrite(str(png), marker_image(i, cell_px=64))
        cx, cy, z = cs.mean(0)
        path = f"/World/Tags/T{i}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(cx + dx, cy + dy, z) for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half))])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])  # counter-clockwise from above
        mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray([(0, 0), (1, 0), (1, 1), (0, 1)]))  # image top towards +y, right towards +x
        mat = UsdShade.Material.Define(stage, path + "/Mat")
        pbr = UsdShade.Shader.Define(stage, path + "/Mat/PBR")
        pbr.CreateIdAttr("UsdPreviewSurface")
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
        reader = UsdShade.Shader.Define(stage, path + "/Mat/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(stage, path + "/Mat/tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(png.resolve()))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def render_view(sim, camera, cam: CameraModel, Rwc, c, ss: int, tile: int, steps: int) -> np.ndarray:
    """Full-resolution, area-integrated linear HDR image (H, W, 3) of one view."""
    set_pose(camera, Rwc, c)
    tiles = [(x0, y0) for y0 in range(0, cam.height, tile) for x0 in range(0, cam.width, tile)]
    imgs = render_tiles(sim, camera, cam, tiles, ss, tile, steps)
    full = np.zeros((cam.height, cam.width, 3), np.float32)
    for (x0, y0), img in zip(tiles, imgs, strict=True):
        w, h = min(tile, cam.width - x0), min(tile, cam.height - y0)
        full[y0 : y0 + h, x0 : x0 + w] = img[:h, :w]
    return full


CELL, EDGE_BAND = 64, 32  # full-resolution cells kept along the table edges [px]


def save_view(path: Path, cam: CameraModel, hdr: np.ndarray, Rwc, c, balls_xy, labels, extra=None, tags=None,
              edges=None):
    """A view as a 4x downscaled full frame (detection) plus full-resolution crops around the balls,
    the tags (corners (T, 4, 3)) and the table edges (points (N, 3)), if given."""
    Xc = (np.c_[balls_xy, np.full(len(balls_xy), R)] - c) @ Rwc.T
    raw_boxes = []
    for C in Xc:
        if C[2] <= 0.05:
            continue
        r = cam.f_px * R / np.linalg.norm(C)
        uv = cam.project_camera(C[None])[0]
        if ((uv < -2 * r) | (uv > [cam.width + 2 * r, cam.height + 2 * r])).any():
            continue  # out of view (near the camera such a box would cover the whole image)
        raw_boxes.append(sphere_box(cam, C, R, ROI_MARGIN * r + 8))
    if tags is not None:
        for cs in tags:
            Tc = (cs - c) @ Rwc.T
            if (Tc[:, 2] <= 0.05).any():
                continue
            uv = cam.project_camera(Tc)
            if ((uv < -50) | (uv > [cam.width + 50, cam.height + 50])).any():
                continue
            lo, hi = np.floor(uv.min(0) - 16).astype(int), np.ceil(uv.max(0) + 16).astype(int)
            raw_boxes.append((lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]))
    if edges is not None:  # 64 px cells along the projected table edges (+-EDGE_BAND px), full resolution
        uv, depth = cam.project(edges, Rwc, c)
        uv = uv[(depth > 0.05) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] < cam.height)]
        cells = set()
        for du in (-EDGE_BAND, 0, EDGE_BAND):
            for dv in (-EDGE_BAND, 0, EDGE_BAND):
                q = np.floor((uv + [du, dv]) / CELL).astype(int)
                cells.update(map(tuple, q))
        raw_boxes += [(cx * CELL, cy * CELL, CELL, CELL) for cx, cy in cells]
    boxes = []
    for x0, y0, w, h in raw_boxes:
        x1, y1 = min(x0 + w, cam.width), min(y0 + h, cam.height)
        x0, y0 = max(x0, 0), max(y0, 0)
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1 - x0, y1 - y0))
    H, W = cam.height, cam.width
    low = hdr.reshape(H // 4, 4, W // 4, 4, 3).mean(axis=(1, 3))
    rois = {f"roi_{i}": hdr[y : y + h, x : x + w].astype(np.float16) for i, (x, y, w, h) in enumerate(boxes)}
    np.savez(path, low=low.astype(np.float16), roi_box=np.array(boxes, int).reshape(-1, 4), Rwc=Rwc, c=c,
             balls_xy=balls_xy, labels=np.array(labels), sensor=cam.sensor.name, lens=cam.lens.name,
             f_number=cam.f_number, K=cam.K, dist=cam.dist, edges_full_res=edges is not None, R=R, **rois,
             **(extra or {}))


def aiming_scenes(rng, n_rep: int, cam: CameraModel):
    """Camera on the cue axis behind the cue ball; one object ball of each colour (and a second red)
    spread ahead, in view (of ``cam``, the camera rendered with) and not overlapping in the image."""
    from snooker_physics.table import TableSpec

    spec = TableSpec()
    hw, hl = spec.width / 2, spec.length / 2
    scenes = []
    colours = ["red", "yellow", "green", "brown", "blue", "pink", "black", "red"]

    def image_disc(Rwc, c, p):
        C = (np.array([*p, R]) - c) @ Rwc.T
        return cam.project_camera(C[None])[0], cam.f_px * R / np.linalg.norm(C)

    for d_c in (0.35, 0.5, 0.75):
        for elev in (10, 20, 30):
            for rep in range(n_rep):
                psi = np.radians(90 + rng.uniform(-20, 20))
                u = np.array([np.cos(psi), np.sin(psi)])
                cue = np.array([rng.uniform(-0.45, 0.45), rng.uniform(-1.25, -0.8)])
                e = np.radians(elev)
                Rwc, c = look_at(np.array([*cue, R]) - d_c * np.array([np.cos(e) * u[0], np.cos(e) * u[1], -np.sin(e)]),
                                 [*cue, R])
                xy, discs, labels = [cue], [image_disc(Rwc, c, cue)], ["cue"]
                for lab in colours:  # greedy: each colour tries random places until it fits
                    for _ in range(400):
                        L, phi = rng.uniform(0.3, 2.5), np.radians(rng.uniform(-35, 35))
                        p = cue + L * np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]]) @ u
                        if abs(p[0]) > hw - R or abs(p[1]) > hl - R:
                            continue
                        if min(np.linalg.norm(p - q) for q in xy) < 2.5 * R:
                            continue
                        uv, r = image_disc(Rwc, c, p)
                        if ((uv - 1.5 * r < 0) | (uv + 1.5 * r > [cam.width, cam.height])).any():
                            continue
                        if all(np.linalg.norm(uv - q) > 1.15 * (r + s) + 6 for q, s in discs):
                            xy.append(p)
                            discs.append((uv, r))
                            labels.append(lab)
                            break
                scenes.append(dict(name=f"aim_d{int(d_c * 100)}_e{elev}_r{rep}", Rwc=Rwc, c=c, xy=np.array(xy),
                                   labels=labels, shot=u, d_c=d_c, elev=elev))
    return scenes


def random_layouts(n_layouts: int, seed: int = 7):
    """Random layouts (snooker_error_budget.random_scene, seed 7 as in the error budget; layouts with a
    ball over a pocket opening are skipped): list of (xy (N, 2) in the table frame [m], labels)."""
    sys.path.insert(0, str(ROOT.parent / "snooker_physics" / "tools"))
    from snooker_error_budget import N_OBJECT_BALLS, TABLE_L, TABLE_W, random_scene

    pockets = np.array([[sx * 0.9418, sy * 1.8314] for sx in (-1, 1) for sy in (-1, 1)] + [[-0.9626, 0], [0.9626, 0]])
    labels = ["cue", "yellow", "green", "brown", "blue", "pink", "black"] + ["red"] * (N_OBJECT_BALLS - 6)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_layouts:
        mm = random_scene(rng, N_OBJECT_BALLS + 1)
        xy = np.stack([mm[:, 1] / 1000 - TABLE_W / 2000, mm[:, 0] / 1000 - TABLE_L / 2000], axis=1)  # to_sim()
        if (np.linalg.norm(xy[:, None] - pockets[None], axis=-1) < 0.09).any():
            continue
        out.append((xy, labels))
    return out


def planning_scenes(n_layouts: int, h: float, n_side: int, seed: int = 7):
    """Random layouts (random_layouts), each seen from every planning view."""
    from snooker_perception.geometry import views

    vlist, _ = views(h, n_side)
    scenes = []
    for k, (xy, labels) in enumerate(random_layouts(n_layouts, seed)):
        for j, (Rwc, c) in enumerate(vlist):
            scenes.append(dict(name=f"plan_l{k}_v{j:02d}", Rwc=Rwc, c=c, xy=xy, labels=labels, layout=k, view=j))
    return scenes


GT_Y = 0.89  # ground-truth cameras above the centre of each half of the table, y = -GT_Y and +GT_Y [m]


def overhead_pose(y: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """A camera at (0, y, h) looking straight down, image x along +x (across the table), image y along -y.
    (look_at is undefined for a vertical view.)"""
    return np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]), np.array([0.0, y, h])


def overhead_eyes(h: float, baseline: float = 0.0):
    """Poses of the rig's cameras: one per rig position (baulk half, top half), or with a stereo baseline
    two eyes per position at x = -b/2 (left in the image) and +b/2: views rig 0 left, right, rig 1 left, right."""
    out = []
    for y in (-GT_Y, GT_Y):
        Rwc, c = overhead_pose(y, h)
        out += [(Rwc, c + [dx, 0.0, 0.0]) for dx in ((-baseline / 2, baseline / 2) if baseline else (0.0,))]
    return out


def overhead_scenes(n_layouts: int, h: float, seed: int = 7, baseline: float = 0.0):
    """The ground-truth rig: every random layout seen by every overhead camera (overhead_eyes)."""
    scenes = []
    for k, (xy, labels) in enumerate(random_layouts(n_layouts, seed)):
        for j, (Rwc, c) in enumerate(overhead_eyes(h, baseline)):
            scenes.append(dict(name=f"plan_l{k}_v{j:02d}", Rwc=Rwc, c=c, xy=xy, labels=labels, layout=k, view=j))
    return scenes


def aimed_scenes(rng, n_rep: int, cam: CameraModel):
    """The cue pointed at the ghost ball: the camera on the cue axis behind the cue ball, one target ball
    at 0.3-2.5 m whose centre is within y in [-2R, 2R] of the cue axis (2R sin(cut)), the other colours
    elsewhere. The target is kept clear of the cue ball in the image."""
    from snooker_physics.table import TableSpec

    spec = TableSpec()
    hw, hl = spec.width / 2, spec.length / 2
    colours = ["red", "yellow", "green", "brown", "blue", "pink", "black"]

    def image_disc(Rwc, c, p):
        C = (np.array([*p, R]) - c) @ Rwc.T
        return cam.project_camera(C[None])[0], cam.f_px * R / np.linalg.norm(C)

    def fits(p, xy, discs, Rwc, c):
        if abs(p[0]) > hw - R or abs(p[1]) > hl - R or min(np.linalg.norm(p - q) for q in xy) < 2.5 * R:
            return None
        uv, r = image_disc(Rwc, c, p)
        if ((uv - 1.5 * r < 0) | (uv + 1.5 * r > [cam.width, cam.height])).any():
            return None
        if not all(np.linalg.norm(uv - q) > 1.15 * (r + s) + 6 for q, s in discs):
            return None
        return uv, r

    scenes = []
    for d_c in (0.35, 0.5, 0.75):
        for elev in (10, 20, 30):
            for rep in range(n_rep):
                target = colours[(rep + int(d_c * 100) + elev) % len(colours)]
                for _ in range(1000):
                    psi = np.radians(90 + rng.uniform(-20, 20))
                    u = np.array([np.cos(psi), np.sin(psi)])
                    n = np.array([-u[1], u[0]])
                    cue = np.array([rng.uniform(-0.45, 0.45), rng.uniform(-1.25, -0.8)])
                    e = np.radians(elev)
                    Rwc, c = look_at(np.array([*cue, R]) - d_c * np.array([np.cos(e) * u[0], np.cos(e) * u[1], -np.sin(e)]),
                                     [*cue, R])
                    L, y = rng.uniform(0.3, 2.5), rng.uniform(-2 * R, 2 * R)
                    p = cue + L * u + y * n
                    disc = fits(p, [cue], [image_disc(Rwc, c, cue)], Rwc, c)
                    if disc is not None:
                        break
                else:
                    raise RuntimeError("no aimed layout found")
                xy, discs, labels = [cue, p], [image_disc(Rwc, c, cue), disc], ["cue", target]
                for lab in [col for col in colours if col != target] + ["red"]:
                    for _ in range(400):
                        q = cue + rng.uniform(0.3, 2.5) * (np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ u
                                                           if (a := np.radians(rng.choice([-1, 1]) * rng.uniform(8, 35))) else u)
                        dq = fits(q, xy, discs, Rwc, c)
                        if dq is not None:
                            xy.append(q)
                            discs.append(dq)
                            labels.append(lab)
                            break
                scenes.append(dict(name=f"aimed_d{int(d_c * 100)}_e{elev}_r{rep}", Rwc=Rwc, c=c, xy=np.array(xy),
                                   labels=labels, shot=u, d_c=d_c, elev=elev, offset=y, target=1))
    return scenes


AIM_STATION_OFFSETS = [  # extra viewpoints of an aiming station, in the aiming camera's frame (x right, y down) [m]
    (0.0, 0.0, 0.0), (0.15, 0.0, 0.0), (-0.15, 0.0, 0.0), (0.0, -0.15, 0.0), (0.1, -0.1, 0.0), (-0.1, -0.1, 0.0)]


def aim_station_scenes(rng, n_rep: int, cam: CameraModel):
    """Aimed layouts (aimed_scenes) seen from an aiming station: view 0 is the aiming pose on the cue axis;
    the arm moves the camera to the other offsets (base still) and looks between the cue ball and the
    target. Arm reach is not checked."""
    out = []
    for s in aimed_scenes(rng, n_rep, cam):
        Rwc0, c0 = s["Rwc"], s["c"]
        cue, tgt = s["xy"][0], s["xy"][int(s["target"])]
        mid = np.array([*(0.5 * (cue + tgt)), R])
        for j, off in enumerate(AIM_STATION_OFFSETS):
            if j == 0:
                Rwc, c = Rwc0, c0
            else:
                c = c0 + Rwc0.T @ np.array(off)
                c[2] = max(c[2], R + 0.03)
                Rwc, c = look_at(c, mid)
            out.append(dict(s, name=f"aimst_{s['name'][6:]}_v{j}", Rwc=Rwc, c=c))
    return out


def calibration_scene(pose=None):
    """One ball of each colour in a row across the table, seen from behind the baulk cushion (or from pose)."""
    xy = np.c_[np.linspace(-0.7, 0.7, len(COLOURS)), np.full(len(COLOURS), -0.3)]
    Rwc, c = pose or look_at([0.0, -1.84, 0.5], [0.0, -0.3, 0.0])
    return dict(name="calib", Rwc=Rwc, c=c, xy=xy, labels=list(COLOURS))


def run_scenes(sim, args, cam: CameraModel, scenes, tags: bool = False):
    from snooker_perception.geometry import tag_corners
    from snooker_perception.table_model import load_edges

    edge_points = load_edges().points if args.edges else None

    camera = tile_camera(cam, args.tile, 4, "/World/Cam")
    build_room()
    args.out.mkdir(parents=True, exist_ok=True)
    if tags:
        place_tags(args.out)
    sim.reset()
    for _ in range(30):  # let textures load
        sim.step()
    placed = None
    for i, s in enumerate(scenes):
        if (args.out / f"{s['name']}.npz").exists() and not args.overwrite:
            continue
        t0 = time.time()
        if placed is None or placed.shape != s["xy"].shape or not np.allclose(placed, s["xy"]):
            place_balls(s["xy"], s["labels"])
            placed = s["xy"]
        hdr = render_view(sim, camera, cam, s["Rwc"], s["c"], 4, args.tile, args.steps)
        extra = {k: v for k, v in s.items() if k not in ("name", "Rwc", "c", "xy", "labels")}
        if tags:
            extra["tag_corners"] = tag_corners()
        save_view(args.out / f"{s['name']}.npz", cam, hdr, s["Rwc"], s["c"], s["xy"], s["labels"], extra,
                  tag_corners() if tags else None, edge_points)
        if i == 0 or args.preview:
            from PIL import Image

            img = hdr[::4, ::4] / np.percentile(hdr, 99.5)
            Image.fromarray((np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(args.out / f"{s['name']}.png")
        print(f"{s['name']}: {time.time() - t0:.0f} s ({i + 1}/{len(scenes)})", flush=True)


def run_check(sim, args, cam: CameraModel):
    import isaaclab.sim as sim_utils

    Rwc, c, Xc, Xw = check_scene(cam)
    glow = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), emissive_color=(1.0, 1.0, 1.0))
    for i, p in enumerate(Xw):
        if args.implicit:
            sphere = sim_utils.SphereCfg(radius=R, visual_material=glow)
            sphere.func(f"/World/Check/S{i}", sphere, translation=tuple(map(float, p)))
        else:
            spawn_ball(f"/World/Check/S{i}", p, R, glow)
    tiles = sphere_tiles(cam, Xc, R, args.tile)
    cams = {(ss, d): tile_camera(cam, args.tile, ss, f"/World/Cam_ss{ss}_d{int(d)}", d)
            for d in (True, False) for ss in args.ss}  # sensors must exist before reset
    sim.reset()
    results = {}
    for (ss, d), camera in cams.items():
        set_pose(camera, Rwc, c)
        t0 = time.time()
        imgs = render_tiles(sim, camera, cam, tiles, ss, args.tile, args.steps)
        dt = (time.time() - t0) / len(tiles)
        results[f"ss{ss}_d{int(d)}"] = np.stack(imgs)
        print(f"ss {ss}, distortion {d}: {len(tiles)} tiles of {args.tile} px ({args.tile * ss} px rendered), "
              f"{dt:.2f} s per tile with all {len(cams)} cameras rendering")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "check.npz", tiles=np.array(tiles), Rwc=Rwc, c=c, Xc=Xc, R=R, tile=args.tile,
             ss=np.array(args.ss), sensor=cam.sensor.name, lens=cam.lens.name, f_number=cam.f_number, **results)
    print(f"saved {args.out / 'check.npz'}")


def load_shots(path: Path) -> dict:
    return dict(np.load(path))


def centred_tile(cam: CameraModel, uv, tile: int) -> tuple[int, int]:
    """Origin of a tile x tile window centred on pixel uv, kept inside the image (even, for the Bayer phase)."""
    x0 = int(np.clip(round(uv[0] - tile / 2), 0, cam.width - tile)) // 2 * 2
    y0 = int(np.clip(round(uv[1] - tile / 2), 0, cam.height - tile)) // 2 * 2
    return x0, y0


def run_moving(sim, args, cam: CameraModel):
    """Moving balls (tools/moving_shots.py) seen by the rig (overhead_eyes). Per (shot, view): the view
    without the balls that move (bg_s{k}_v{j}.npz, as save_view) and, per frame, one tile centred on each
    moving ball in view, rendered with the balls at their mid-exposure positions (mov_s{k}_v{j}.npz).
    --subframes K > 1 instead averages K renders spread over --exposure-ms along each ball's velocity (the
    blur check). --ghost-check renders one tile after a 50 mm jump and twice at rest (renderer history)."""
    from snooker_perception.geometry import tag_corners

    sh = load_shots(args.shots)
    h = args.height or 1.80
    eyes = overhead_eyes(h, args.baseline)
    camera = tile_camera(cam, args.tile, 4, "/World/Cam")
    roi_cam = tile_camera(cam, args.roi_tile, 4, "/World/RoiCam")  # sensors must exist before reset
    build_room()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.no_tags:
        place_tags(args.out)
    sim.reset()
    for _ in range(30):
        sim.step()
    if not (args.out / "calib.npz").exists():
        s = calibration_scene(overhead_pose(-GT_Y, h))
        place_balls(s["xy"], s["labels"])
        hdr = render_view(sim, camera, cam, s["Rwc"], s["c"], 4, args.tile, args.steps)
        save_view(args.out / "calib.npz", cam, hdr, s["Rwc"], s["c"], s["xy"], s["labels"])
    shots = args.shot_ids if args.shot_ids is not None else range(int(sh["n_shots"]))
    for k in shots:
        xy, labels = sh[f"s{k}_xy"], list(sh[f"s{k}_labels"])
        t, pos, vel = (sh[f"s{k}_{args.system}_{q}"] for q in ("t", "pos", "vel"))
        keep = t <= args.max_time
        t, pos, vel = t[keep], pos[keep], vel[keep]
        moving = np.flatnonzero(np.ptp(pos, axis=0).max(-1) > 1e-6)
        place_balls(xy, labels)
        for j, (Rwc, c) in enumerate(eyes):
            out = args.out / f"mov_s{k}_v{j}.npz"
            if out.exists() and not args.overwrite and not args.ghost_check:
                continue
            t0 = time.time()
            vis = np.ones(len(xy), bool)
            vis[moving] = False
            move_balls(xy, vis)
            static = np.flatnonzero(vis)
            hdr = render_view(sim, camera, cam, Rwc, c, 4, args.tile, args.steps)
            save_view(args.out / f"bg_s{k}_v{j}.npz", cam, hdr, Rwc, c, xy[static], [labels[i] for i in static],
                      dict(tag_corners=tag_corners()), tag_corners())
            set_pose(roi_cam, Rwc, c)
            tiles, origins, frames, balls = [], [], [], []
            sub = (np.arange(args.subframes) + 0.5) / args.subframes - 0.5  # fractions of the exposure
            for f in range(len(t)):
                for b in moving:
                    C = (np.array([*pos[f, b], R]) - c) @ Rwc.T
                    uv = cam.project_camera(C[None])[0]
                    r = cam.f_px * R / np.linalg.norm(C)
                    if ((uv < -r) | (uv > [cam.width + r, cam.height + r])).any():
                        continue
                    x0, y0 = centred_tile(cam, uv, args.roi_tile)
                    acc = 0
                    for dt in sub * args.exposure_ms * 1e-3:
                        move_balls(pos[f] + vel[f] * dt, np.ones(len(xy), bool))
                        acc = acc + render_tiles(sim, roi_cam, cam, [(x0, y0)], 4, args.roi_tile, args.steps)[0]
                    tiles.append((acc / len(sub)).astype(np.float16))
                    origins.append((x0, y0))
                    frames.append(f)
                    balls.append(b)
            if args.ghost_check and tiles:
                f, b = frames[len(frames) // 2], balls[len(frames) // 2]
                x0, y0 = origins[len(frames) // 2]
                jump = pos[f].copy()
                jump[b] += 0.05 * vel[f, b] / max(np.linalg.norm(vel[f, b]), 1e-9)
                move_balls(jump, np.ones(len(xy), bool))
                render_tiles(sim, roi_cam, cam, [(x0, y0)], 4, args.roi_tile, args.steps)
                move_balls(pos[f], np.ones(len(xy), bool))
                after_jump = render_tiles(sim, roi_cam, cam, [(x0, y0)], 4, args.roi_tile, args.steps)[0]
                rest = [render_tiles(sim, roi_cam, cam, [(x0, y0)], 4, args.roi_tile, args.steps)[0] for _ in range(2)]
                np.savez(args.out / f"ghost_s{k}_v{j}.npz", after_jump=after_jump, rest_a=rest[0], rest_b=rest[1],
                         origin=(x0, y0), frame=f, ball=b)
                scale = float(rest[0].max())
                print(f"ghost check s{k} v{j}: max |jump - rest| {np.abs(after_jump - rest[0]).max() / scale:.2e}, "
                      f"max |rest - rest| {np.abs(rest[1] - rest[0]).max() / scale:.2e} (relative to the tile maximum)")
                return
            np.savez(out, tiles=np.array(tiles, np.float16).reshape(-1, args.roi_tile, args.roi_tile, 3),
                     origins=np.array(origins, int).reshape(-1, 2), frame=np.array(frames, int), ball=np.array(balls, int),
                     t=t, pos=pos, vel=vel, Rwc=Rwc, c=c, system=args.system, subframes=args.subframes,
                     exposure_ms=args.exposure_ms if args.subframes > 1 else 0.0, roi_tile=args.roi_tile)
            n = len(tiles)
            print(f"s{k} v{j}: {len(t)} frames, {n} tiles, {time.time() - t0:.0f} s "
                  f"({(time.time() - t0) / max(n, 1):.2f} s per tile incl. background)", flush=True)


def run_video(sim, args):
    """One shot (tools/moving_shots.py) played to rest by BallSim and rendered by RTX from a 3/4 view,
    full frames with anti-aliasing and denoiser, encoded to --video."""
    import imageio
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg
    from moving_shots import sample

    sh = load_shots(args.shots)
    k = args.shot_ids[0] if args.shot_ids else 0
    xy, labels, strike = sh[f"s{k}_xy"], list(sh[f"s{k}_labels"]), sh[f"s{k}_strike"]
    w, hgt = args.video_size
    spawn = sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.05, 50.0))
    camera = Camera(CameraCfg(prim_path="/World/VideoCam", width=w, height=hgt, data_types=["rgb"], spawn=spawn,
                              update_latest_camera_pose=True))
    build_room()
    sim.reset()
    for _ in range(30):
        sim.step()
    place_balls(xy, labels)
    Rwc, c = look_at(args.video_eye, args.video_target)
    set_pose(camera, Rwc, c)
    rest = float(sh[f"s{k}_rest_time"]) if f"s{k}_rest_time" in sh else 10.0
    times = np.arange(-0.3, min(rest + 0.5, args.max_time), 1 / args.video_fps)
    traj = sample(xy, labels, strike, times)
    args.video.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.video, fps=args.video_fps, quality=8, macro_block_size=8)
    t0 = time.time()
    for f in range(len(times)):
        move_balls(traj["pos"][f], traj["state"][f] < 4)  # hide POCKETED / ABSENT
        for _ in range(args.steps):
            sim.step()
        camera.update(sim.get_physics_dt())
        writer.append_data(camera.data.output["rgb"][0, ..., :3].cpu().numpy())
        if f % 60 == 0:
            print(f"frame {f}/{len(times)}, {time.time() - t0:.0f} s", flush=True)
    writer.close()
    print(f"saved {args.video}: shot {k}, {len(times)} frames at {args.video_fps} fps")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "aiming", "aimed", "aim_station", "planning", "overhead", "moving", "video"])
    p.add_argument("--shots", type=Path, default=None, help="moving, video: shots from tools/moving_shots.py")
    p.add_argument("--system", default="atlas10", help="moving: the camera system's frames in the shots file")
    p.add_argument("--shot-ids", type=int, nargs="+", default=None, help="moving, video: these shots only")
    p.add_argument("--max-time", type=float, default=1e9, help="moving: frames up to this time after the strike [s]")
    p.add_argument("--roi-tile", type=int, default=128, help="moving: tile centred on each moving ball [px]")
    p.add_argument("--subframes", type=int, default=1, help="moving: renders averaged over --exposure-ms (blur check)")
    p.add_argument("--exposure-ms", type=float, default=0.3, help="moving: exposure for --subframes > 1 [ms]")
    p.add_argument("--ghost-check", action="store_true", help="moving: test the renderer for history after a jump")
    p.add_argument("--video", type=Path, default=None, help="video: output .mp4")
    p.add_argument("--video-fps", type=float, default=60.0)
    p.add_argument("--video-size", type=int, nargs=2, default=[1280, 720])
    p.add_argument("--video-eye", type=float, nargs=3, default=[-1.7, -2.9, 1.7], help="video: camera position [m]")
    p.add_argument("--video-target", type=float, nargs=3, default=[0.0, 0.1, 0.0], help="video: point looked at [m]")
    p.add_argument("--no-tags", action="store_true", help="leave the AprilTags off the rails")
    p.add_argument("--edges", action="store_true", help="also keep full-resolution cells along the table edges")
    p.add_argument("--layouts", type=int, default=5, help="planning, overhead: number of random layouts")
    p.add_argument("--height", type=float, default=None,
                   help="planning, overhead: camera height above the cloth [m] (default 0.5, overhead 1.80)")
    p.add_argument("--stations", type=int, default=5, help="planning: stations per long side")
    p.add_argument("--baseline", type=float, default=0.0,
                   help="overhead: stereo baseline [m]; each rig camera becomes two eyes (ZED X: 0.12)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sensor", default="imx540_colour")
    p.add_argument("--lens", default="kowa_lm8fc24m")
    p.add_argument("--f-number", type=float, default=8.0)
    p.add_argument("--ss", type=int, nargs="+", default=[1, 2, 4], help="supersampling factors to compare")
    p.add_argument("--tile", type=int, default=256, help="tile size in full-resolution px")
    p.add_argument("--steps", type=int, default=4, help="renderer steps per tile")
    p.add_argument("--implicit", action="store_true", help="check: use UsdGeom.Sphere instead of the mesh balls")
    p.add_argument("--reps", type=int, default=3, help="aiming: layouts per (cue distance, elevation)")
    p.add_argument("--limit", type=int, default=0, help="render only the first N scenes (0: all)")
    p.add_argument("--seed", type=int, default=None,
                   help="scene seed (default: 3 for aiming, aimed and aim_station; 7, the error budget's, for the "
                        "planning and overhead layouts)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--preview", action="store_true", help="save a PNG of every view")
    args = p.parse_args()
    cam = CameraModel.from_catalogue(args.sensor, args.lens, args.f_number)

    def seed(default: int) -> int:
        return default if args.seed is None else args.seed
    print(cam.summary())

    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab.sim import SimulationCfg

    sim_cfg = SimulationCfg(dt=0.01)
    with launch_simulation(sim_cfg, {"require_kit": True, "headless": True, "enable_cameras": True}):
        import isaaclab.sim as sim_utils

        sim = sim_utils.SimulationContext(sim_cfg)
        if args.mode == "check":
            run_check(sim, args, cam)
        elif args.mode == "aiming":
            scenes = [calibration_scene(), *aiming_scenes(np.random.default_rng(seed(3)), args.reps, cam)]
            run_scenes(sim, args, cam, scenes[: args.limit] if args.limit else scenes)
        elif args.mode == "aim_station":
            scenes = [calibration_scene(), *aim_station_scenes(np.random.default_rng(seed(3)), args.reps, cam)]
            run_scenes(sim, args, cam, scenes[: args.limit] if args.limit else scenes, tags=not args.no_tags)
        elif args.mode == "aimed":
            scenes = [calibration_scene(), *aimed_scenes(np.random.default_rng(seed(3)), args.reps, cam)]
            run_scenes(sim, args, cam, scenes[: args.limit] if args.limit else scenes, tags=not args.no_tags)
        elif args.mode == "planning":
            scenes = [calibration_scene(), *planning_scenes(args.layouts, args.height or 0.5, args.stations, seed(7))]
            run_scenes(sim, args, cam, scenes[: args.limit] if args.limit else scenes, tags=not args.no_tags)
        elif args.mode == "overhead":
            h = args.height or 1.80
            scenes = [calibration_scene(overhead_pose(-GT_Y, h)), *overhead_scenes(args.layouts, h, seed(7), args.baseline)]
            run_scenes(sim, args, cam, scenes[: args.limit] if args.limit else scenes, tags=not args.no_tags)
        elif args.mode == "moving":
            run_moving(sim, args, cam)
        elif args.mode == "video":
            run_video(sim, args)


if __name__ == "__main__":
    main()
