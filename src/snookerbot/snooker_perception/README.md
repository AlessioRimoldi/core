# snooker_perception

The onboard camera pipeline for SnookerBot and its simulation: one colour camera on the cue maps the
balls for planning (AprilTag registration, colour detection, sub-pixel centres, fusion) and measures
the object ball against the cue axis for aiming. Design and error budget:
`docs/snooker_ball_localisation_plan.md`; hardware and prices: `res/budget.md`.

## Layout

| Path | Contents |
|---|---|
| `config/cameras.yaml` | parts catalogue: sensors and lenses with datasheet values and sources (data only) |
| `snooker_perception/camera.py` | `CameraModel(sensor, lens, f_number)`: crop, K, distortion fitted to the lens curve, FOV, depth of field, diffraction blur, projection |
| `snooker_perception/sensor.py` | linear render to raw image: lens blur, fall-off, colour filter, shot and read noise, ADC; demosaic; grey images for tags |
| `snooker_perception/geometry.py` | table frame, rail tag layout, planning views, ray-plane intersection, covariance fusion |
| `snooker_perception/tags.py` | AprilTag 36h11 detection, edge-line corner refinement, pose |
| `snooker_perception/detection.py` | colour detection and labels, edge points on raw colour planes, silhouette-cone fit (includes the cone correction), ball position |
| `snooker_perception/table_model.py` | the table's 3D edges as a localisation prior: borders and creases of the rendered table mesh, cloth markings; `perturb` for survey error |
| `snooker_perception/localisation.py` | camera pose from the table edges (coarse search, robust edge alignment, visibility by warp ray casting), single view or a whole station (3 views, known arm moves), optionally with tag corners |
| `snooker_perception/bundle.py` | bundle adjustment of an aiming station: the camera's moves between views from the balls (arm moves as prior, ball sizes for scale), with covariance |
| `snooker_perception/synthetic.py` | analytic, area-integrated sphere images for tests and reference |
| `tools/planning_camera_sim.py` | analytic Monte Carlo of the planning map (no images) |
| `tools/render_sim.py` | Isaac Lab RTX renders (Kit): `check`, `aiming`, `planning` |
| `tools/eval_sim.py` | sensor model + pipeline on the renders, against the known positions (no Kit) |

## Commands (in the container)

```
docker exec env bash -lc 'cd /ros2_ws/core && pixi run pytest src/snookerbot/snooker_perception/test'
docker exec env bash -lc 'cd /ros2_ws/core && pixi run python src/snookerbot/snooker_perception/tools/planning_camera_sim.py'
docker exec env bash -lc 'cd /ros2_ws/core && pixi run python src/snookerbot/snooker_perception/tools/render_sim.py check --out src/snookerbot/snooker_perception/out/check'
docker exec env bash -lc 'cd /ros2_ws/core && pixi run python src/snookerbot/snooker_perception/tools/eval_sim.py check --renders src/snookerbot/snooker_perception/out/check'
```

then `render_sim.py aiming|aimed|planning --tile 512 --out DIR` (`--edges` keeps full-resolution cells along the table
edges) and `eval_sim.py aiming|planning|localisation|aim_station --renders DIR` (`localisation`: `--level A|B` start error,
`--model-sigma` table-model error [m], `--arm-deg`/`--arm-mm` arm error between a station's views).
The raw images include the lens fall-off (the catalogue's full-aperture curve, a pessimistic bound). Results change a lot
with `--seed` (planning, with the fall-off: 88–97 % of balls within 3.3 mm on the same renders), so compare means over
several seeds.

How the numbers are scored (since 2026-12-15): the planning map associates each method's detections across a layout's
views by colour and distance, as the robot would (`fuse_measurements`), before comparing with the truth, and counts
missed balls, wrongly labelled and phantom clusters; `localisation` estimates with a calibrated camera (`--df`, `--dpp`,
as `planning`) and finds the balls with each method's own pose; `aim_station` draws new image noise for every draw and
gives the bundle adjustment a fixed assumed arm accuracy (`--prior-deg`, `--prior-mm`). Every share is over all balls,
views or station draws, with failures counted, and the aiming share comes with a 95 % interval. Options a mode does not
read are rejected. Numbers from before 2026-12-15 were scored against the truth directly (best cases).

`render_sim.py overhead --sensor imx537_colour --lens edmund_89410 --f-number 2.8 --layouts 10` renders the ground-truth
rig instead (two cameras straight down, 1.80 m above the cloth); its files have the planning names, so
`eval_sim.py planning --renders DIR` evaluates them (`--true-pose`: true camera poses, the detection-only error).

- `render_sim.py` takes `--sensor`, `--lens` and `--f-number`; `eval_sim.py` reads them from the renders (its
  `--sensor` and `--f-number` override them; a different sensor on the same pixel grid, colour vs mono, needs no
  re-render; a different lens does, and `eval_sim.py` refuses views whose saved K differs from its camera).
- `render_sim.py` writes to `out/` (gitignored). Files the container writes are root-owned.
- Rendering: 512 px tiles at 4 x 4 supersampling, about 16-30 s per 20 MP view on an RTX 4060 laptop
  (8 GB; 1024 px tiles run out of memory). A view is stored as a 4x downscaled frame plus
  full-resolution crops around the balls and tags.

## Rendering conventions found with the check

- RTX puts pixel centres at index + 0.5; the tile principal point is set as ss (cx - x0 + 0.5).
- RTX tessellates `UsdGeom.Sphere` coarsely (radii 1-2 % short, centres off by up to 0.7 px), so balls
  are 720 x 360 UV-sphere meshes (`render_sim.uv_sphere`).
- With anti-aliasing and denoiser off and 4 x 4 supersampling, self-lit spheres fit within 0.010 px of
  the camera model, with lens distortion and off-centre tiles (analytic floor 0.005 px).
- OpenCV names Bayer patterns from the second row and column: an RGGB sensor is `COLOR_BayerBG2RGB`.
- Do not clip the image given to the tag detector: clipped white margins pulled corners 2-4 px inwards.

## Results

See `docs/snooker_ball_localisation_plan.md`, "Simulation with rendered images".
