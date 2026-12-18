# Video reconstruction pipeline (TO-DO M5)

Status 2026-12-18: **plan**. Nothing here is implemented yet; it follows the M2 → M3 order. Claims about third-party models come from their papers, READMEs and licences, read on 2026-12-18; anything those sources don't state is marked as such.

## Data flow

```
video ─► preprocess ─► human (GVHMR) ────────┐
         (frames,      scene (depth, camera,  ├─► merge/align ─► contacts ─► measurement.npz ─► MHE (M3)
          masks)        ground, static mesh)  │   (metric, gravity,
                       object (mesh + track) ─┘    z-up world)
         └────────► CARI4D (human + object) ─┘   (alternative path, same merge)
```

The pipelines compared on BEHAVE (M5.9):

| Pipeline | Human | Scene | Object | Refinement |
|---|---|---|---|---|
| **S** (specialised) | GVHMR | UniDepth V2 (+ camera model if the camera moves) | first-frame mesh + FoundationPose | none; the MHE does the joint human–object consistency |
| **C** (CARI4D) | CARI4D (NLF + SMPL-H) | CARI4D (UniDepth) | CARI4D (Hunyuan3D-2 + FoundationPose) | CARI4D's learned CoCoNet + contact optimization |
| **H** (hybrid) | GVHMR | as S | CARI4D | none |

S and C share several components (UniDepth, FoundationPose, possibly Hunyuan3D-2). So the comparison is mainly about two things:

- GVHMR vs. NLF for the human;
- CARI4D's learned refinement vs. our MHE.

## Stage files

Every stage writes to `runs/recon/<stage>/<config_hash>/<clip>/` (idempotent, run through `jobs.run_array`). Planned keys:

| Stage | File | Keys |
|---|---|---|
| preprocess | `preprocess.npz` | `fps`, `n_frames`, `size`, `bbox` (T,4), `mask_human` and `mask_object` (RLE per frame), `object_prompt` |
| human / gvhmr | `human.npz` | `body_model`=`smplx`, `gender`, `betas`; in-camera and world `global_orient`, `transl`; `body_pose` (T,63); `K`; `joints_c` (T,22,3); `kp2d` (T,17,3: ViTPose, with confidence); `joint_conf` (T,22) |
| scene / unidepth | `scene.npz` (+ `scene.ply`) | `K`; `T_wc` (T,4,4; identity for a static camera); ground plane `(n, d)` in the camera frame; optional static-scene mesh. Dense depth only in debug mode. |
| object / mesh+foundationpose | `object.npz` (+ `object.obj`, metric) | `T_co` (T,4,4); `score` (T,) |
| hoi / cari4d | `hoi.npz` | SMPL-H parameters, object mesh, object poses, hand contacts (T,2) |
| merge | `measurement.npz` | the M2.1 format |

## Frames and conventions

- **Our world:** metric, z-up, ground at z = 0, origin under the first-frame pelvis. This is the M2.1 frame and the robot's frame.
- **GVHMR's world:** gravity-aligned and y-up. This is inferred from its demo code (it uses `verts[..., 1]` as the height), not documented. Convert with a +90° rotation about x: $R_x(90°)\,(0,1,0)^\top = (0,0,1)^\top$.
- **Body models:**
  - SMPL-H (OMOMO, BEHAVE, CARI4D) and SMPL-X (GVHMR) share the first 22 body joints, which are what the measurement stores.
  - SMPL-X expression, jaw and eyes are set to zero. Hand poses are zero, because neither GVHMR nor CARI4D estimates fingers.
- **Object poses:** $T^w_{o,t} = T_{wc,t}\, T^c_{o,t}$.

## Merge and align (M5.6)

1. **Gravity.** GVHMR gives the root orientation in both frames, $R^w_t$ (world) and $R^c_t$ (camera). The camera-to-gravity rotation is therefore $R_{wc,t} = R^w_t (R^c_t)^\top$.
   - For a static camera, average it over $t$ (a robust mean on SO(3)).
   - For a moving camera, compose it with the camera model's rotation.
2. **Scale and depth.** Align the in-camera human with the metric depth inside the human mask.
   - ICP between the visible SMPL surface and the back-projected depth pixels, solving for one global scale $s$ and a smooth per-frame offset $\delta_t$ along the optical axis. CARI4D does this for NLF on UniDepth.
   - Which side carries the scale (the human to the depth, or the depth to the human, whose size is fixed by β) is tested in M5.9.
3. **Ground.** RANSAC a plane on the background depth, with its normal constrained to gravity. Shift so that it lies at z = 0.
   - Check against the stance feet: the lowest foot joints during stance should sit at z ≈ 0.
4. **Origin.** Translate x and y so the first-frame pelvis is at the origin; keep the camera's yaw.
5. Move the object poses and the static mesh into this frame, then write `measurement.npz`.

Contacts (M5.7) are computed after the merge, in the world frame:
- Hand/foot–object segments: proximity below a threshold, a consistent relative velocity, and a minimum duration.
- The anchor is the mean contact point in the object frame; its covariance is the spread over the segment.

## Backends

| Slot | Default | Alternatives | Runner | Licence | Compute |
|---|---|---|---|---|---|
| human and object masks | SAM 3 (text prompts, video tracking; as CARI4D's `prep/run_sam3_masks.py`) | SAM 2 (point/box prompts) | pixi | SAM licence (gated on Hugging Face, manual approval) | 24 GB with CARI4D's 300-frame chunks |
| human | GVHMR | WHAM, PromptHMR, NLF | pixi (DPVO, optional, is a CUDA build) | GVHMR PRL v1.0: non-commercial use free; organisations must register each project (free form) | not stated; measure on the 8 GB GPU |
| depth + intrinsics | UniDepth V2 | MoGe-2 | pixi | not checked | GPU |
| camera motion | none (static camera) | MegaSaM, π3, VGGT-Ω | pixi | not checked | GPU |
| object mesh | Hunyuan3D-2: shape `hunyuan3d-dit-v2-0` (fp16), texture `hunyuan3d-paint-v2-0-turbo` + `hunyuan3d-delight-v2-0` | SAM 3D Objects (required for EU, UK and Korean users), TRELLIS | pixi (+ Blender, or trimesh, for GLB → OBJ) | Tencent Hunyuan 3D 2.0 community licence: worldwide except the EU, the UK and South Korea | large GPU |
| object track | FoundationPose | — | container (NVlabs image) | NVIDIA, non-commercial: check the exact terms | GPU |
| human + object | CARI4D | — | container (`xiexh20/cari4d`; Apptainer on Euler) | NVIDIA, non-commercial research only | about 45 min per 300 frames on an A100-80GB (its Table 5) |

Later candidates for joint human–scene reconstruction (human, scene and camera together): Human3R (feed-forward, built on CUT3R), JOSH (optimization) and WildHSR. These are not planned yet.

**Choosing the moving-camera model.** Reported results disagree on which is best:
- VGGT-Ω reports that the optimization-based MegaSaM is still ahead of feed-forward models (π3, VGGT) on camera pose at strict thresholds, but about 50× slower.
- π3 improves on VGGT.
- These methods are weak on metric scale. ViPE adds a metric-depth module for this.

So this is decided by a test (open decision M5.4). BEHAVE's camera is static, so it can't settle the question.

## CARI4D, as read on 2026-12-18

- **Inputs:**
  - an RGB video;
  - human and object masks (the paper uses f-BRS; its custom-video docs use SAM 3, packed into HDF5);
  - 2D body keypoints (COCO-17 or OpenPose-25 with confidence; we feed GVHMR's ViTPose COCO-17, which needs Pose2Mesh's `J_regressor_coco.npy`);
  - human masks.
  - The object must be mostly visible in the first frame.
- **Internals:**
  - UniDepth (metric depth and intrinsics);
  - NLF (human), fitted to SMPL-H;
  - Hunyuan3D-2 (mesh from the first frame), with a metric scale found through UniDepth and FoundationPose;
  - FoundationPose with its own hypothesis selection;
  - CoCoNet, a learned render-and-compare refinement trained on BEHAVE and HODome;
  - a contact-aware optimization.
- **Output:** SMPL-H, the object mesh, per-frame 6-DoF object poses, and hand contacts, at metric scale.
- **Not stated:** whether the camera may move, whether camera poses are output, and the coordinate frame.
- **Evaluation:**
  - BEHAVE (62 selected test videos, in-distribution) and InterCap (22 videos, unseen).
  - Chamfer distances CD-h, CD-o, CD-c (cm) and acceleration errors, after aligning only the first frame.
  - BEHAVE, Table 1: CD-h 7.74, CD-o 12.05, CD-c 9.23.
- **Limitations stated:**
  - no finger articulation;
  - 180° flips of FoundationPose under fast motion or occlusion;
  - it depends on its initialisation.

## Evaluation protocol (M5.9)

- **Data:** the BEHAVE test split (Date03), camera view 1, ground truth in that camera's frame.
  - For comparison with the CARI4D paper, use its 62 selected videos where possible.
  - CARI4D's cost means it runs on an agreed subset (e.g. 300-frame windows).
- **Metrics:**
  - human: W-MPJPE and WA-MPJPE on the 22 body joints, using GVHMR's protocol;
  - object: rotation and translation error, and the mesh's Chamfer distance to the template;
  - CARI4D's CD-h, CD-o, CD-c, Acc-h and Acc-o, with first-frame alignment;
  - contact F1 against contacts from the ground-truth proximity;
  - runtime and VRAM per clip.
- **Downstream (decisive):**
  - Retarget every reconstruction with the M3 estimators (A0 and A1).
  - Compare with the retarget of BEHAVE's ground truth: robot-motion error, contact gap, penetration, foot sliding.
- **Fairness:** BEHAVE is in-distribution for CARI4D, not for GVHMR. An unseen HOI set (InterCap needs an account) is open decision M5.9.
- **Logging:** the MLflow experiment `recon-behave`, with one run per pipeline and config.

## Downloads and registrations

Body models go in `data/body_models/{smpl,smplh,smplx}/`, everything else in `data/checkpoints/<backend>/`. Both are gitignored and never shipped. Links were checked on 2026-12-18.

Each file is downloaded once. The backend wrappers link these paths into the layout each upstream expects (GVHMR's `inputs/checkpoints/`, CARI4D's `data/smpl/` and `weights/`):

```
data/
├── body_models/
│   ├── smpl/    SMPL_{NEUTRAL,MALE,FEMALE}.pkl
│   ├── smplh/   SMPLH_{male,female}.pkl, kid_template.npy   (AGORA's smpl_kid_template.npy, renamed as CARI4D expects)
│   └── smplx/   SMPLX_{NEUTRAL,MALE,FEMALE}.npz
└── checkpoints/
    ├── gvhmr/          the Drive folder as is: gvhmr/gvhmr_siga24_release.ckpt, hmr2/epoch=10-step=25000.ckpt,
    │                   vitpose/vitpose-h-multi-coco.pth, yolo/yolov8x.pt, dpvo/dpvo.pth
    ├── cari4d/         step031397.pth, nlf_l_multi_0.3.2.torchscript
    ├── foundationpose/ the Drive folder as is (shared by CARI4D and pipeline S)
    ├── unidepth/       Hugging Face cache (HF_HOME points here)
    ├── hunyuan3d-2/    tencent/Hunyuan3D-2/{hunyuan3d-dit-v2-0, hunyuan3d-paint-v2-0-turbo, hunyuan3d-delight-v2-0}
    └── sam3/
```

**Need a personal account (licence accepted on the site):**

| What | Where | Used by |
|---|---|---|
| SMPL-X (`SMPLX_{NEUTRAL,MALE,FEMALE}.npz`) | https://smpl-x.is.tue.mpg.de/ | GVHMR, the human layer |
| SMPL (`SMPL_{GENDER}.pkl`) | https://smpl.is.tue.mpg.de/ | GVHMR (rendering, evaluation) |
| SMPL-H (`SMPLH_{male,female}.pkl`, "Extended SMPL+H model") | https://mano.is.tue.mpg.de/download.php | OMOMO, BEHAVE ground truth, CARI4D, the human layer |
| AGORA kid template (`smpl_kid_template.npy`) | https://agora.is.tue.mpg.de/download.php | CARI4D's `data/smpl` |
| GVHMR project registration (organisations; free) | https://docs.google.com/forms/d/e/1FAIpQLSff5QjjANlJ2hnXYqBSAzKWxEM58gIxPLh17-t3j3-MqO1a5w/viewform | GVHMR PRL v1.0 |

**No account needed:**

| What | Where | Notes |
|---|---|---|
| GVHMR code | https://github.com/zju3dv/GVHMR | |
| GVHMR checkpoints (gvhmr, hmr2, vitpose, yolo, dpvo) | https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD | Downloading means accepting each model's licence. YOLOv8 is Ultralytics (AGPL-3.0). |
| CARI4D code | https://github.com/NVlabs/CARI4D | Docker: `docker pull xiexh20/cari4d` |
| CARI4D CoCoNet checkpoint | https://huggingface.co/nvidia/CARI4D/blob/main/step031397.pth | goes in `experiments/cari4d-release/` |
| NLF weights (CARI4D) | https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.torchscript | MIT |
| FoundationPose weights (CARI4D and pipeline S) | https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i | code: https://github.com/NVlabs/FoundationPose |
| VolumetricSMPL (CARI4D, patched for SMPL-H) | https://github.com/markomih/VolumetricSMPL | |
| CARI4D's BEHAVE evaluation files | https://huggingface.co/nvidia/CARI4D/blob/main/behave-test-gt.zip, `behave-recon-meshes.zip`, `behave-test-openpose.zip` (same repo) | packed test ground truth, its object meshes, OpenPose; useful for matching its 62-video protocol |
| UniDepth V2 | https://github.com/lpiccinelli-eth/UniDepth | weights: https://huggingface.co/lpiccinelli/unidepth-v2-vitl14 |
| Hunyuan3D-2 | https://github.com/Tencent-Hunyuan/Hunyuan3D-2 | weights: https://huggingface.co/tencent/Hunyuan3D-2. Only the files CARI4D uses (about 16 GB), in `data/checkpoints/hunyuan3d-2/tencent/Hunyuan3D-2/`; set `HY3DGEN_MODELS=data/checkpoints/hunyuan3d-2` so the loader finds them instead of downloading the full repo. |
| Pose2Mesh COCO joint regressor (CARI4D with COCO-17 keypoints) | https://github.com/hongsukchoi/Pose2Mesh_RELEASE/blob/master/data/COCO/J_regressor_coco.npy | |

**Needs access approval:** SAM 3, at https://huggingface.co/facebook/sam3 (gated, manual approval). After approval, `hf auth login`, and the checkpoint downloads on first use. SAM 2 (https://github.com/facebookresearch/sam2, Apache-2.0, ungated) is only a fallback.

## Sources

- GVHMR: [README](https://raw.githubusercontent.com/zju3dv/GVHMR/HEAD/README.md), [LICENSE](https://raw.githubusercontent.com/zju3dv/GVHMR/HEAD/LICENSE), [paper](https://arxiv.org/abs/2409.06662)
- CARI4D: [paper](https://arxiv.org/html/2512.11988), [code](https://github.com/NVlabs/CARI4D), [project page](https://nvlabs.github.io/CARI4D/)
- Camera/depth: [VGGT-Ω](https://arxiv.org/abs/2605.15195), [π3](https://arxiv.org/abs/2507.13347), [ViPE](https://arxiv.org/abs/2508.10934)
- Joint human–scene: [Human3R](https://arxiv.org/abs/2510.06219), [WildHSR](https://arxiv.org/abs/2609.29106)
