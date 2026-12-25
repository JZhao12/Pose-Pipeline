<div align="center">

<h1>Pose-Pipeline</h1>

<p><b>Zero-Shot Model-Based &amp; Model-Free 6-DoF Object Pose Estimation, 3D Reconstruction, and Real-Time Tracking from RGB-D Video</b></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.8.0%20%2B%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.8.0 CUDA 12.8">
  <img src="https://img.shields.io/badge/YCB--V%20Zero--GT-99.12%25%20ADD--S%400.1d-10B981" alt="YCB-V 99.12%">
  <img src="https://img.shields.io/badge/Code%20License-MIT-10B981" alt="MIT License">
  <img src="https://img.shields.io/badge/FoundationPose-Non--Commercial-F59E0B" alt="FoundationPose Non-Commercial License">
</p>

<p><b>Author:</b> <a href="https://scholar.google.com/citations?user=b6qSMLwAAAAJ&hl=en">Jianyu Zhao</a></p>

<p>
  <b>Docs:</b>
  English README (this page) &bull;
  <a href="docs/GUIDE_ZH.md"><b>详尽中文技术文档与调试手册 (GUIDE_ZH.md)</b></a> &bull;
  <a href="docs/PROJECT_MEMORY.md"><b>Engineering Memory &amp; Invariants (PROJECT_MEMORY.md)</b></a>
</p>

<p>
  <a href="#algorithms--architecture">Algorithms</a> &bull;
  <a href="#benchmarks--visualisation-results">Benchmarks</a> &bull;
  <a href="#operating-modes--quick-start">Modes &amp; Usage</a> &bull;
  <a href="#installation--model-weights">Installation</a> &bull;
  <a href="#debugging-tuning--environment-variables">Debugging</a> &bull;
  <a href="#tests">Tests</a> &bull;
  <a href="#current-known-issues--limitations">Known Issues</a>
</p>

</div>

---

**Pose-Pipeline** is a zero-shot, end-to-end 6-DoF rigid object pose estimation, on-the-fly 3D object reconstruction, and real-time tracking system for RGB-D video and live Intel RealSense streams—requiring **no object-specific training**.

It supports two unified paradigms across both **offline batch/BOP pipelines** and an **interactive PySide6 online real-time desktop GUI** with **ZeroMQ robot streaming**:
- **Model-Based Mode (`--mode model-based`)**: Given metric CAD meshes (`.obj`/`.ply`), performs zero-shot CNOSv2 localization (SAM 2.1 + DINOv3 + GPU `nvdiffrast` 162-view templates), 6-DoF registration, and single-/multi-object tracking through heavy occlusion, reflective IR depth dropouts, and out-of-view re-entry.
- **Model-Free Mode (`--mode model-free`)**: Given **no prior CAD model**, segments any unseen object interactively via SAM 2.1 prompts (`bbox` / foreground-background `points` / `mask`), captures multi-view (or single-view) RGB-D onboarding frames with live 360° coverage HUD and embedded 3D preview, reconstructs a metric textured 3D mesh (`sam3d_hybrid` 2.0 / `sam3d` / `2dgs` / `tsdf_nvdiffrast` / `bundlesdf`), optionally saves it into `assets/objects/` (or one-click **`Save & Add Multi`**), and immediately tracks its 6-DoF pose in real time.

> Verified on Linux (Ubuntu), Python 3.10.22, PyTorch 2.8.0 + CUDA 12.8, GCC 12.4, NVIDIA RTX 3090 (`sm_86`, 24 GB) and RTX 5070 (`sm_120`), with live Intel RealSense D435 hardware. Isolated optional `sam3d` worker runs in Python 3.11.

---

## Algorithms & Architecture

<p align="center">
  <img src="docs/images/pipeline_overview.png" alt="Pose-Pipeline Method Overview" width="100%">
</p>

### Full Algorithm Inventory

| Subsystem | Module(s) | Algorithms & Key Techniques |
|---|---|---|
| **Zero-Shot 2D Detection (Model-Based)** | `cnosv2/src/model/sam2.py`, `dinov3.py`, `src/online/cnos_service.py`, `src/redetector.py` | **CNOSv2** upgraded to **SAM 2.1** (`large` / `base_plus` / `small`) + **DINOv3 ViT-L/16** (`x_norm_clstoken` + Top-K patch reranking, `weight=0.35`, Top-3 template aggregation). Accelerations: static `image_encoder` `torch.compile`, bit-identical early-IoU `MaskDecoder` pruning before `output_upscaling`, depth-valid & active-object exclude prompt pruning, GPU `nvdiffrast` batched **162-view (level-1)** template rendering with fingerprinted disk cache (`cache/templates/`). |
| **Interactive Prompt Segmentation (Model-Free)** | `src/model_free/segmentor.py` | **SAM 2.1 `SAM2ImagePredictor`** supporting 2D bounding box (`bbox`), foreground/background point clicks (`points`), and external binary masks, sharing the global SAM 2.1 backbone with `CNOSService` via `src/vram_manager.py`. |
| **2D Video Object Tracking (VOT)** | `src/VOT.py`, `Cutie/` | **Cutie** (`cutie-base-mega`, AMP + `torch.compile`, `max_internal_size=480`, `cutie_seg_threshold=0.10`), isolated single-object reset (`reinitialize_object` / `reinitialize_objects`) preserving sibling tracks, and **3D→2D anti-bleed mask correction feedback** (`ObjectTrack.build_3d_corrected_mask`) that subtracts foreground occluders and re-anchors drifted 2D masks from confident 3D poses. |
| **6-DoF Pose Registration & Refinement** | `FoundationPose/estimater.py`, `predict_pose_refine.py`, `predict_score.py`, `src/multi_tracker.py` | **FoundationPose** (`PoseRefinePredictor` + `ScorePredictor`) with **Coarse-to-Fine registration** (`252` icosphere hypotheses → `4` coarse iters → Top-`48` fine iters), automatic raster LOD decimation (`>30k → 20k` faces), **`B=1..16` CUDA Graphs** (shared graph memory pool across Refiner & Scorer), **cross-object batched `predict_multi`**, and **GPU in-place `0.05 ms` occlusion-aware depth masking** (`_compute_occluder_mask_roi` + `occ_roi` in `predict_multi`). |
| **6-DoF Filtering & Symmetry** | `src/utils/kalman_filter_6d.py`, `src/utils/pose_utils.py` | **12-D Left-Perturbation `SO(3)` Error-State Kalman Filter** `[t, log(R), v_t, w]` with real wall-clock `dt_s` (clamped `[1/120, 0.25] s`), velocity decay (`vel_alpha_t=0.85`, `vel_alpha_rot=0.0`), Joseph-form covariance update with Cholesky jitter fallback, and **anisotropic continuous-symmetry subspace projection** (`continuous_axes`) suppressing spin-axis jitter without lagging orthogonal tilts. |
| **Gating, Recovery & Anti-Flip Guards** | `src/multi_tracker.py`, `src/config.py` | **Hysteresis 2D-3D Consistency Gating** (half-res GPU `nvdiffrast` silhouette IoU / coverage / rendered depth error + 3D physical depth support anchoring), **3-Tier Progressive Recovery** (Tier-1 13-hypothesis local recovery `~15–30 ms` → Tier-2 global `reregister()` → Tier-3 lazy `CnosReDetector`), **Pseudo-Symmetric 180° Appearance Early-Check (`<4 ms`) + Flip Watchdog + Near-In-Place Flip Guard** (within `max(0.10, 0.85*d)`), and **Reflective-Surface IR Depth-Dropout Guard** (prevents background-leakage teleports when `>85%` of eroded mask depth is zero). |
| **Model-Free Onboarding Pose Estimation** | `src/model_free/pose_estimator.py` | Multi-view object-centric relative camera pose estimation with `auto` selection across **VGGT**, **LoFTR (`kornia`) + Colored/Point-to-Plane ICP (`loftr_icp`)**, and **SIFT + ICP (`icp_sift`)**, refined by **360° Open3D PoseGraph** global loop closure with adaptive Tikhonov damping and degenerate-edge fallback. |
| **Model-Free 3D Reconstruction & Texture Baking** | `src/model_free/reconstructor.py`, `sam3d_reconstructor.py`, `hybrid_reconstructor.py`, `gs_reconstructor.py`, `tsdf_reconstructor.py`, `texture_baker.py` | 6 selectable methods: **`auto`** (multi-view: `sam3d_hybrid → 2dgs → tsdf_nvdiffrast`; single-view: `sam3d`), **`sam3d_hybrid`** (SAM 3D Objects isolated daemon prior + multi-view metric Umeyama/ICP alignment + view-span-gated differentiable GPU geometry refinement with `0.5 mm` depth commit guard + multi-view UV texture baking), **`sam3d`** (single-view generative 3D prior + depth metric scale + pre-decimation + interior-shell removal), **`2dgs`** (`gsplat==1.5.3` 2D Gaussian Splatting + depth/normal regularization + TSDF mesh extraction), **`tsdf_nvdiffrast`** (adaptive-voxel RGB-D TSDF fusion + differentiable `nvdiffrast` texture optimization), **`bundlesdf`** (legacy Neural Object Modeling fallback). UV parameterization via `xatlas` + GPU `nvdiffrast` visibility-weighted blending. |
| **Online Engine, GUI & Robot Streaming** | `src/online/backend.py`, `gui.py`, `preview3d.py`, `camera.py`, `pose_publisher.py`, `src/vram_manager.py` | **3-thread decoupled runtime** (Capture Thread with single-slot latest frame + Single GPU/EGL Worker Thread + Drop-Oldest Async Visualization Thread `_vis_thread`), global singleton model pool, VRAM offload/restore orchestration (`vram_manager.py`), RealSense D435 disparity-domain spatial filtering & precomputed undistortion maps (`INTER_LINEAR` RGB / `INTER_NEAREST` depth), embedded interactive 3D preview (`preview3d.py`) + 360° coverage HUD, and **ZeroMQ PUB 6-DoF streaming** with optional **Hand-Eye Calibration (`T_base_cam`)**. |

---

## Benchmarks & Visualisation Results

### Animated Sequence Previews (Intel RealSense D435)

Two hand-held sequences recorded with an Intel RealSense D435 at `640×480` (`teabox_D435`: **455 frames**; `medbox_D435`: **404 frames**), demonstrating continuous 6-DoF tracking under full 3D rotation and hand occlusion:

<table align="center">
  <tr>
    <td align="center"><b>Tea Box (D435 &bull; 455 frames)</b></td>
    <td align="center"><b>Medicine Box (D435 &bull; 404 frames)</b></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/teabox_D435.gif" width="400" alt="Tea box 6-DoF pose tracking animation"></td>
    <td align="center"><img src="docs/images/medbox_D435.gif" width="400" alt="Medicine box 6-DoF pose tracking animation"></td>
  </tr>
</table>

### 1. YCB-Video Full 12-Scene Benchmark (Zero-GT CNOS)

Evaluated on all **12 full video sequences** from [`ycbv_test_all.zip`](https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_test_all.zip) (`datasets/ycbv/test_all/`, `000048`–`000059`, **20,738 frames**, **98,567 object-frames**) using the strictly zero-GT CNOS pipeline (`python src/eval_bop_all.py --dataset_root datasets/ycbv --split test_all --mask_source cnos --est_refine_iter 5 --track_refine_iter 2 --kf_scale 0.05 --seed 0`):

| Milestone | Valid Rate | `ADD-S@0.1d` | Rot Err (Mean / Med) | `ADD-S` (Mean / Med) | Trans Err (Mean / Med) | Key Upgrades |
|---|---:|---:|---:|---:|---:|---|
| Baseline | 99.57% | 95.84% | 7.34° / 2.68° | 9.57 / 3.19 mm | 9.88 / 2.53 mm | Initial zero-GT pipeline |
| Phase 1 | 99.82% | 96.53% | 8.17° / — | 5.65 / — mm | 3.27 / — mm | Hysteresis gating + 3-tier recovery |
| Phase 2 | 99.79% | 99.12% (`0.99119`) | 3.92° / 2.77° | 3.83 / 3.16 mm | 3.27 / 2.53 mm | Pseudo-sym Flip Watchdog + `predict_multi` |
| **Phase 3 (Current)** | **99.79%** | **99.12% (`0.99121`)** | **3.63° / 2.71°** | **3.80 / 3.16 mm** | **3.26 / 2.54 mm** | First-frame 180° check, ScoreNet `N>256` fix, IR depth-dropout guard, GPU occlusion masking, 3D→2D Cutie feedback |

<details>
<summary><b>Phase 3 per-scene breakdown (000048–000059, 20,738 frames)</b></summary>

| Scene | Frames | Objects | Valid Rate | Trans Err (mm, Mean / Med) | Rot Err (deg, Mean / Med) | ADD-S (mm, Mean / Med) | `ADD-S@0.1d` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `000048` | 2,243 | 5 | 100.00% | 4.91 / 3.96 | 4.99 / 4.72 | 4.42 / 3.65 | 99.04% |
| `000049` | 2,401 | 4 | 100.00% | 3.88 / 2.66 | 2.73 / 2.50 | 4.29 / 3.06 | 97.17% |
| `000050` | 1,916 | 5 | 98.58% | 3.18 / 2.60 | 3.29 / 2.42 | 4.06 / 3.39 | 98.08% |
| `000051` | 2,008 | 5 | 100.00% | 3.10 / 2.63 | 2.59 / 2.25 | 3.59 / 3.50 | 100.00% |
| `000052` | 899 | 3 | 100.00% | 1.72 / 1.71 | 3.03 / 2.78 | 3.12 / 2.95 | 100.00% |
| `000053` | 836 | 3 | 100.00% | 3.00 / 2.05 | 3.44 / 3.07 | 3.25 / 3.26 | 100.00% |
| `000054` | 1,928 | 5 | 100.00% | 3.36 / 2.30 | 2.73 / 2.49 | 3.29 / 3.18 | 100.00% |
| `000055` | 1,829 | 6 | 99.98% | 3.41 / 2.91 | 4.29 / 3.30 | 4.29 / 3.59 | 99.98% |
| `000056` | 1,225 | 4 | 100.00% | 2.56 / 2.56 | 2.97 / 2.35 | 3.53 / 3.10 | 100.00% |
| `000057` | 1,871 | 5 | 100.00% | 3.69 / 3.42 | 2.52 / 2.38 | 3.21 / 3.27 | 100.00% |
| `000058` | 1,719 | 4 | 100.00% | 1.66 / 1.50 | 2.02 / 1.96 | 2.39 / 2.31 | 99.99% |
| `000059` | 1,863 | 6 | 99.41% | 2.37 / 2.16 | 6.86 / 3.02 | 4.45 / 2.85 | 97.33% |

</details>

### 2. Model-Free 3D Reconstruction Benchmark (`sam3d_hybrid` 2.0)

Evaluated via `src/eval_model_free_recon.py` on NVIDIA RTX 3090:

| Benchmark Suite | Metric | Phase 2 | Phase 3 (`sam3d_hybrid` 2.0) | Improvement |
|---|---|---:|---:|---|
| RealSense 360° (3 sequences mean) | Total Recon Runtime | 201.0 s | **62.7 s** | **3.21× faster** (`ball_D435`: `473.7 s → 82.6 s`, **5.73×**) |
| RealSense 360° (3 sequences mean) | Extent Err / Track Mask IoU | 8.4% / 0.819 | **5.7% / 0.829** | `-2.7%` scale err, `+0.010` IoU, `100%` valid |
| RealSense `medbox_D435` | Chamfer Distance (CD-L1) | 2.20 mm | **2.04 mm** | `-0.16 mm` |
| YCB-V 3 objects (`obj_2/4/14`) | Downstream Tracking `Acc@0.1d` | 0.550 | **0.653** | **`+10.3%`** (`obj_000014`: `0.650 → 0.960`, `obj_000004` CD-L1: `2.73 → 2.42 mm`) |
| `hand_cream` proxy | RGB L1 / Depth L1 / ADD(-S) / CNOS | 0.099 / 2.33 mm / 24.32 mm / 0.722 | **0.075 / 2.27 mm / 23.43 mm / 0.737** | All 4 metrics improved |

### 3. Runtime Throughput & ZeroMQ Latency (RTX 3090, Online Mode `deterministic=False`)

| Workload | Latency / Throughput | Notes |
|---|---|---|
| **CNOSv2 162-view Template Prep** | **0.97–1.83 s** (vs `31.54 s` CPU `pyrender`) | GPU `nvdiffrast` batched renderer (**17–32× faster**, mean DINOv3 cos sim `0.9780`) |
| **CNOSv2 Warm Segmentation** | **363.1 ms** (depth) / **225.5 ms** (excl 50% + depth) | Static `sam2.image_encoder` compile + early-IoU decoder pruning (**3.2× faster** vs ~730 ms baseline) |
| **Online Tracking (1 Object)** | **11.90 ms med (84.0 FPS)** / 22.19 ms mean (45.1 FPS) | CUDA Graph `B=1` + async `_vis_thread` + periodic render consistency & flip watchdog |
| **Online Tracking (3 Objects, cluttered)** | **25.64 ms med (39.0 FPS)** / 37.81 ms mean (26.4 FPS) | `predict_multi` CUDA Graph `B=3` + GPU in-place `0.05 ms` occlusion ROI (**3.04× faster** than single-obj fallback) |
| **Online Tracking (5 Objects, cluttered)** | **41.86 ms med (23.9 FPS)** / 63.93 ms mean (15.6 FPS) | `predict_multi` CUDA Graph `B=5` across 5 YCB-V objects simultaneously |
| **ZeroMQ PUB→SUB E2E Loopback** | **0.227 ms** (1 obj) / **0.293 ms** (3 obj) / **0.382 ms** (5 obj) | Includes JSON serialization + hand-eye `T_base_cam @ T_cam_obj` transform (`p95 < 0.46 ms`) |

---

## Operating Modes & Quick Start

All commands run from the repository root with the `pipeline` conda environment active. On headless Linux servers (or when using EGL offscreen rendering), prefix with `PYOPENGL_PLATFORM=egl` (and `QT_QPA_PLATFORM=offscreen` for headless GUI tests).

### Mode 1: Online Model-Based Real-Time GUI (Single- & Multi-Object)

Place metric CAD models (in **meters**) under `assets/objects/<name>/mesh/mesh.obj` (see [assets/objects/README.md](assets/objects/README.md)):

```bash
# Single-object live RealSense D435:
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-based --width 640 --height 480 --fps 30 --object medbox [--auto_init]

# Multi-object live RealSense D435 (comma-separated object pool):
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-based --objects "tissue,hand_cream" --width 640 --height 480 --fps 30

# Faster SAM 2.1 variant or disable torch.compile if desired:
PYOPENGL_PLATFORM=egl python src/run_online.py --object medbox --sam2-variant base_plus [--no-compile]
```

**GUI Workflow**: Select one or more objects &rarr; **`1. Initialise`** (loads mesh, loads optional `symmetry.json`, renders/caches 162-view templates + DINOv3 descriptors in `cache/templates/<name>/`) &rarr; **`2. Segment`** (in-memory CNOSv2 segmentation) &rarr; **`3. Start Pose`** / **`Stop Pose`** (or one-click **`Segment & Track`**). Auxiliary viewport switches live between **`CNOS Segmentation`**, **`Live Cutie 2D Mask`**, and **`Depth Colormap (m)`**.

### Mode 2: Online Model-Free Onboarding, 3D Reconstruction & Real-Time Tracking

Track brand-new rigid objects with **no pre-existing CAD model**:

```bash
# Interactive GUI (RealSense D435):
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-free --recon-method auto --width 640 --height 480 --fps 30

# Force single-view SAM 3D Objects reconstruction (N == 1 frame):
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-free --recon-method sam3d --allow-single-view --width 640 --height 480 --fps 30

# Headless automated model-free replay with CLI prompt:
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-free --replay offline/medbox_D435 --no-gui \
    --prompt-bbox "180,140,420,360" --recon-method sam3d_hybrid --onboarding-frames 30
```

**Model-Free GUI Workflow**:
1. **Prompt Segmentation**: Draw a 2D bounding box (or left-click foreground / right-click background points) on the live video feed to segment the target with SAM 2.1.
2. **Onboarding Capture**: Click **`Start Onboarding`** and slowly rotate the object/camera while live Cutie tracks the mask. Watch the **360° Azimuth Coverage HUD** (`pb_onb_coverage`, 12 angular sectors) and embedded real-time 3D point-cloud preview. Supports `Pause/Resume Auto`, manual `Capture Frame` (`Space`), and `Add More Views`.
3. **3D Reconstruction & Preview**: Select reconstruction method (`Auto`, `SAM 3D Hybrid`, `SAM 3D Objects (1-View)`, `2DGS`, `TSDF + nvdiffrast`, `BundleSDF`) and click **`Finish & Reconstruct`**. Inspect the reconstructed textured mesh directly inside the **3D Reconstruction Preview** widget (orbit/pan/zoom/Reset View).
4. **Track or Persist**: Click **`Start Tracking`** immediately, **`Save CAD`** (exports to `assets/objects/<name>/mesh/mesh.obj`), or one-click **`Save & Add Multi`** (exports CAD, switches to Model-Based mode, and appends the newly built object to the active multi-object tracking pool).

### Mode 3: Online Camera-Free Replay Debugging (`--replay`)

Replay any recorded `offline/<name>/` RGB-D sequence through the exact online backend & GUI without plugging in a camera:

```bash
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --replay offline/medbox_D435 --object medbox --fps 15 --start_paused
```

Replay-only controls: **`Pause/Resume`**, **`Step`** (single-frame stepping without drifting KF), **`Restart`**, and **`Use Frame-0 Mask`** (bypasses CNOS using `offline/<name>/masks/000000.png`).

### Mode 4: Robot Integration via ZeroMQ (`--pose-pub`) & Hand-Eye Calibration (`--hand-eye`)

Stream real-time 6-DoF poses (in both camera frame and robot base frame) over ZeroMQ `PUB` with `<0.4 ms` latency:

```bash
PYOPENGL_PLATFORM=egl python src/run_online.py \
    --mode model-based --objects "medbox,teabox" \
    --pose-pub "tcp://*:5555" \
    --hand-eye path/to/T_base_cam.npy   # supports .npy, .json ({"T_base_cam": 4x4}), or .txt (4x4)
```

<details>
<summary><b>ZeroMQ multipart message schema &amp; minimal Python subscriber example</b></summary>

Each frame publishes a 2-part message `[b"pose", utf8_json_bytes]`:
```json
{
  "frame_id": "000042",
  "timestamp": 1733328000.123,
  "mode": "model-based",
  "fps": 38.5,
  "has_hand_eye": true,
  "active_objects": ["medbox"],
  "objects": {
    "medbox": {
      "valid": true,
      "fail_count": 0,
      "bbox_2d": [210, 145, 132, 98],
      "position_cam_m": [-0.042, 0.015, 0.612],
      "quat_cam_xyzw": [0.01, -0.02, 0.70, 0.71],
      "T_cam_obj": [[...], [...], [...], [0, 0, 0, 1]],
      "position_base_m": [0.512, -0.104, 0.245],
      "quat_base_xyzw": [0.02, 0.01, 0.00, 0.99],
      "T_base_obj": [[...], [...], [...], [0, 0, 0, 1]]
    }
  }
}
```

```python
import json, zmq
sub = zmq.Context.instance().socket(zmq.SUB)
sub.setsockopt(zmq.SUBSCRIBE, b"pose")
sub.connect("tcp://127.0.0.1:5555")
while True:
    topic, payload = sub.recv_multipart()
    msg = json.loads(payload.decode("utf-8"))
    for name, obj in msg["objects"].items():
        if obj["valid"]:
            print(msg["frame_id"], name, obj.get("position_base_m", obj["position_cam_m"]))
```

</details>

### Mode 5: Offline Single-Object & Multi-Object Tracking (Model-Based & Model-Free)

```bash
# Record a new RealSense RGB-D sequence (Space to record, q to quit):
python src/run_realsense.py --obj_path medbox_D435 --width 640 --height 480 --fps 30

# Optional offline frame-0 CNOS mask generation:
bash cnosv2/src/scripts/render_pipeline.sh medbox_D435
bash cnosv2/src/scripts/inference_pipeline.sh medbox_D435 000000

# Offline Single-Object (Model-Based):
PYOPENGL_PLATFORM=egl python src/run_offline.py --testcase medbox_D435 \
    --est_refine_iter 5 --track_refine_iter 2 --kf_scale 0.05 [--symmetry_file offline/medbox_D435/symmetry.json] [--seed 0] [--no_vis]

# Offline Single-Object (Model-Free):
PYOPENGL_PLATFORM=egl python src/run_offline.py --testcase medbox_D435 --mode model-free \
    --prompt-bbox "180,140,420,360" --recon-method sam3d_hybrid --onboarding-frames 60 [--no_vis]

# Offline Multi-Object (Model-Based or Model-Free):
PYOPENGL_PLATFORM=egl python src/run_offline_multi.py --testcases "medbox_D435,teabox_D435" \
    --est_refine_iter 5 --track_refine_iter 2 --kf_scale 0.05 \
    [--symmetry_files "offline/medbox_D435/symmetry.json,offline/teabox_D435/symmetry.json"] [--mode model-based|model-free] [--seed 0] [--no_vis]

# Encode visualization PNGs to MP4:
python src/run_offline_video.py --testcase medbox_D435 --fps 30
```

### Mode 6: BOP / YCB-Video Evaluation (`cutie` / `gt` / zero-GT `cnos`)

```bash
# Single BOP scene:
PYOPENGL_PLATFORM=egl python src/run_bop_multi.py \
    --dataset_root datasets/ycbv --split test --scene 000048 \
    --mask_source cnos [--obj_ids 1,6] [--max_frames 0] [--seed 0] [--no_vis]

# Full 12-scene batch evaluation with isolated subprocesses, checkpointed --resume, and summary aggregation:
PYOPENGL_PLATFORM=egl python src/eval_bop_all.py \
    --dataset_root datasets/ycbv --split test_all \
    --mask_source cnos --est_refine_iter 5 --track_refine_iter 2 --kf_scale 0.05 \
    [--scenes 000048,000049] [--render_video --fps 30] [--resume]
```

- `--mask_source cnos`: **strict zero-GT mode** (`BopScene(..., load_gt=False)` during inference; discovers targets via `--obj_ids`, `test_targets_bop19.json`, or `models/obj_*.ply`; evaluates against `scene_gt.json` strictly post-inference).
- `--mask_source cutie`: initializes Cutie from frame-0 GT `mask_visib/` and tracks via Cutie + lazy `CnosReDetector` for late-appearing objects.
- `--mask_source gt`: uses GT `mask_visib/` on every frame (isolates 6-DoF pose accuracy from 2D segmentation).

### Mode 7: Model-Free 3D Reconstruction Benchmark (`eval_model_free_recon.py`)

```bash
PYOPENGL_PLATFORM=egl python src/eval_model_free_recon.py \
    --methods sam3d_hybrid,2dgs,tsdf_nvdiffrast \
    --output_dir results/recon_bench \
    [--skip_ycbv] [--skip_realsense] [--skip_hand_cream] [--skip_pose_eval]
```

---

## Repository Layout

| Path | Description | Tracked in Repo? |
|---|---|---|
| `src/` | Core tracking, CLI runners, unified config (`config.py`), VRAM manager (`vram_manager.py`), `multi_tracker.py`, `redetector.py`, `VOT.py`, `eval_bop_all.py`, `eval_model_free_recon.py` | Yes |
| `src/model_free/` | Model-free 3D reconstruction suite (`reconstructor.py`, `sam3d_reconstructor.py`, `hybrid_reconstructor.py`, `gs_reconstructor.py`, `tsdf_reconstructor.py`, `pose_estimator.py`, `texture_baker.py`, `segmentor.py`, `types.py`) | Yes |
| `src/online/` | Real-time online backend (`backend.py`), PySide6 GUI (`gui.py`, `theme.py`), embedded 3D preview (`preview3d.py`), CNOS service (`cnos_service.py`), camera/replay sources (`camera.py`), ZeroMQ publisher (`pose_publisher.py`), asset manager (`assets.py`) | Yes |
| `src/utils/` | `kalman_filter_6d.py`, `pose_utils.py`, `bop_utils.py`, `cnos_utils.py`, `offline_io.py`, `visualization.py` | Yes |
| `scripts/` | Idempotent reconstruction dependency setup/verification script (`setup_recon_deps.sh`) | Yes |
| `tests/` | 620 unique tests across core CPU unit tests, code-review hardening regressions (`test_code_review_hardening.py`), E2E online client (Tier 1–4), model-free E2E, Tier-5 adversarial, determinism, GPU smoke, online GPU, and RealSense D435 hardware tests | Yes |
| `docs/` | `GUIDE_ZH.md`, `PROJECT_MEMORY.md`, README figures (`docs/images/`), CNOS upstream diff patch | Yes |
| `assets/objects/` | Online CAD object library (`<name>/mesh/mesh.obj` + optional `symmetry.json`) | Layout README only |
| `FoundationPose/` | Vendored FoundationPose (CUDA 12.8 / C++17 fixes, C2F registration, LOD rasterization, `B=1..16` CUDA Graphs, `predict_multi` with GPU `occ_roi`, deterministic seeding). NVIDIA non-commercial license | Yes (source only) |
| `Cutie/` | Vendored Cutie VOT (`torch.amp.autocast('cuda')` fixes, AMP/compile support) | Yes (source only) |
| `cnosv2/` | Vendored CNOS adapted to SAM 2.1 + DINOv3 (static `image_encoder` compile, early-IoU decoder pruning, depth/exclude prompt pruning) | Yes (source only) |
| `cnosv2/sam2_repo/`, `cnosv2/dinov3_repo/`, `third_party/sam-3d-objects/` | Unmodified upstream repositories at pinned commits | **No** (clone during setup) |
| `*/weights/`, `*/checkpoints/`, `cache/`, `offline/`, `results/`, `datasets/` | Model weights, template caches, recordings, outputs, datasets | **No** |

---

## Installation & Model Weights

<details>
<summary><b>Step-by-step environment, C++/CUDA extensions, reconstruction deps, and isolated SAM 3D setup</b></summary>

**Prerequisites:** Linux (Ubuntu), NVIDIA GPU supporting CUDA 12.8, CUDA 12.8 toolkit (`nvcc`), `cmake`, GCC 12.4 (C++17), and `conda` or `mamba`.

#### 1. Clone Repository & Pinned Upstream Sub-Repos

```bash
git clone https://github.com/JZhao12/Pose-Pipeline.git
cd Pose-Pipeline

git clone https://github.com/facebookresearch/sam2.git   cnosv2/sam2_repo
git -C cnosv2/sam2_repo   checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
git clone https://github.com/facebookresearch/dinov3.git cnosv2/dinov3_repo
git -C cnosv2/dinov3_repo checkout 54694f7627fd815f62a5dcc82944ffa6153bbb76
```

#### 2. Create `pipeline` Environment (Python 3.10 + CUDA 12.8)

```bash
mamba create -n pipeline python=3.10 pip -y
mamba activate pipeline

export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

#### 3. Segmentation Stack (`cnosv2` + SAM 2.1 + DINOv3)

```bash
cd cnosv2
pip install -r requirements.txt            # pins torch==2.8.0 / torchvision==0.23.0 (cu128)
pip install git+https://github.com/facebookresearch/hand_tracking_toolkit.git
pip install git+https://github.com/facebookresearch/segment-anything.git
pip install --no-build-isolation -e "./sam2_repo[notebooks]"
pip install -r dinov3_repo/requirements.txt
cd ..
```

#### 4. FoundationPose

```bash
mamba install conda-forge::eigen=3.4.0 conda-forge::pybind11 conda-forge::boost-cpp -y
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:+$CMAKE_PREFIX_PATH:}$CONDA_PREFIX"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

cd FoundationPose
pip install "setuptools<70"
python -m pip install -r requirements.txt --no-build-isolation
python -m pip install --no-cache-dir --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
python -m pip install --no-cache-dir kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.8.0_cu128.html
pip install https://github.com/MiroPsota/torch_packages_builder/releases/download/pytorch3d-0.7.9/pytorch3d-0.7.9%2Bpt2.8.0cu128-cp310-cp310-linux_x86_64.whl

# Build C++/CUDA extensions (set TORCH_CUDA_ARCH_LIST=8.6 or 12.0 for your GPU):
CMAKE_PREFIX_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/pybind11/share/cmake/pybind11:$CONDA_PREFIX" \
bash build_all_conda.sh
cd ..
```

#### 5. Cutie, RealSense, GUI, ZeroMQ & 3D Reconstruction Dependencies

```bash
pip install -e Cutie "numpy==1.26.4" "huggingface-hub>=0.34.0,<1.0" "gradio<6" \
    "wandb>=0.19" "warp-lang>=1.7,<2" "ml-dtypes==0.5.4"
pip install pyrealsense2==2.53.1.4623 "PySide6==6.11.3" pyzmq pytest

# Install & verify gsplat==1.5.3 (2DGS) and pre-cache kornia LoFTR without touching core pins:
bash scripts/setup_recon_deps.sh
```

#### 6. Optional Isolated `sam3d` Environment (for `sam3d` & `sam3d_hybrid`)

**Do NOT install SAM 3D Objects into the `pipeline` conda environment** (it requires Python 3.11 and conflicting dependencies). Pose-Pipeline communicates with `sam3d` over a persistent isolated subprocess daemon (`src/model_free/sam3d_reconstructor.py`):

```bash
git clone https://github.com/facebookresearch/sam-3d-objects.git third_party/sam-3d-objects
git -C third_party/sam-3d-objects checkout f91db411c50efee93d8db7aeb323885650f6f722
# Follow third_party/sam-3d-objects/doc/setup.md to create isolated conda env named 'sam3d'
# and download gated HF weights (facebook/sam-3d-objects) into third_party/sam-3d-objects/checkpoints/hf/
```

</details>

<details>
<summary><b>Model Weights &amp; Checkpoint Locations</b></summary>

| Component | Weight File(s) | Target Directory | Source |
|---|---|---|---|
| **SAM 2.1** | `sam2.1_hiera_large.pt` *(optional: `base_plus`, `small`)* | `cnosv2/sam2_repo/checkpoints/` | `cd cnosv2/sam2_repo/checkpoints && ./download_ckpts.sh` |
| **DINOv3** | `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` (`torch.hub` format) | `cnosv2/dinov3_repo/weights/` | [Meta DINOv3 Downloads](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) (`model.safetensors` is incompatible) |
| **FoundationPose** | `2023-10-28-18-33-37/` (refiner) and `2024-01-11-20-02-45/` (scorer) | `FoundationPose/weights/` | [FoundationPose Google Drive](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing) |
| **Cutie** | `cutie-base-mega.pth` | `Cutie/weights/` | `cd Cutie && python cutie/utils/download_models.py` |
| **LoFTR** *(model-free)* | Auto-cached `outdoor` weights | `~/.cache/torch/hub/checkpoints/` | Auto-downloaded via `kornia.feature.LoFTR(pretrained="outdoor")` |
| **SAM 3D Objects** *(optional)* | `pipeline.yaml` + checkpoints | `third_party/sam-3d-objects/checkpoints/hf/` | Gated HuggingFace `facebook/sam-3d-objects` |

</details>

---

## Data Layout & Outputs

<details>
<summary><b>Directory schemas for offline sequences, BOP datasets, online assets, symmetry.json, and outputs</b></summary>

- **Offline Sequences (`offline/<name>/`)**: `rgb/000000.png..`, `depth/000000.png..` (16-bit raw depth), `masks/000000.png` (`0/255`, frame-0 only), `mesh/mesh.obj` (+ `.mtl`/textures, in **meters**), `cam_K.txt` (`3×3`), `depth_scale.txt` (meters per raw unit, e.g., `0.001` for D435), and optional `symmetry.json` (BOP schema with `"unit": "m" | "mm"`, `"symmetries_discrete"`, `"symmetries_continuous"`).
- **Online Assets (`assets/objects/<name>/`)**: `mesh/mesh.obj` (or `.ply`) in **meters** + optional `symmetry.json`. Rendered 162-view CNOS templates & DINOv3 features are fingerprinted and cached under `cache/templates/<name>/` (`meta.json`, `ref_feats.pt`, optional `*.png`).
- **Offline Outputs (`results/<name>/`)**: `ob_in_cam/<frame>.txt` (`4×4`, **original mesh frame**, meters), `pose.npy` (`(N,4,4)`, failed frames `NaN`), `bbox_2d.txt` (`x y w h`, lost = `-1 -1 0 0`), `pose_visualization/`, `reconstructed_model/model.obj` (in model-free mode). Multi-object `run_offline_multi.py` writes combined `pose_visualization/` under the **first** testcase only.
- **BOP Outputs (`results/<prefix><scene>/`)**: per-object `obj_<id>[_<inst>]/`, `bop_results.csv` (official BOP CSV with `t` in mm), `eval.json`, `frame_ids.txt`, `run.log`, optional `pose_vis.mp4`; batch summary under `results/bop_phase3_all12/summary_all12/eval_summary.json` (default `results/<prefix>summary/eval_summary.json` unless overridden via `--summary_dir`).

</details>

---

## Debugging, Tuning & Environment Variables

### Environment Variables Reference

| Variable | Default | Purpose |
|---|---|---|
| `PYOPENGL_PLATFORM` | Auto `egl` when no `DISPLAY` | Set `egl` on headless Linux or when PySide6 OpenGL conflicts with pyrender/EGL. |
| `QT_QPA_PLATFORM` | System default | Set `offscreen` for headless GUI tests or CI runs. |
| `PP_TORCH_COMPILE` | `1` (off in deterministic mode) | Set `0` (or pass `--no-compile`) to disable PyTorch 2.x `torch.compile` on SAM 2.1 `image_encoder`, Cutie, and FoundationPose large-batch paths. |
| `PP_SAM2_VARIANT` | `large` | Switch SAM 2.1 weights (`large` / `base_plus` / `small`) to trade accuracy vs latency. |
| `PP_CNOS_TEMPLATE_BACKEND` | `nvdiffrast` (GPU) | Set `pyrender` to force legacy CPU/EGL template rendering for A/B debugging. |
| `PP_COMPILE_DINOV3` | `0` (eager BF16) | Opt-in `torch.compile` for DINOv3 (kept `0` by default to avoid dynamic-shape compile stalls). |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` (auto-set) | Required by CUDA `>= 10.2` when `--deterministic` / `--seed` strict determinism is enabled. |
| `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` | UID-scoped `/tmp/pose_pipeline_*_cache_<uid>` fallback | Automatically falls back to writable `/tmp` if `$HOME` is read-only. |
| `SAM3D_OBJECTS_DIR` / `SAM3D_CHECKPOINT` / `SAM3D_PYTHON` | Auto-discovered (`third_party/sam-3d-objects`, `sam3d` conda env) | Explicit overrides for isolated SAM 3D Objects repo, `pipeline.yaml`, and Python 3.11 interpreter. |
| `SAM3D_PERSISTENT_WORKER` | `1` | Keep SAM 3D worker daemon warm across reconstructions (`0` spawns a fresh subprocess each time). |
| `SAM3D_WORKER_OFFLOAD_IDLE` / `SAM3D_WORKER_IDLE_TIMEOUT_S` | `1` / `600` | Automatically offloads SAM 3D weights to CPU when idle and terminates worker after timeout. |
| `SAM3D_STAGE1_STEPS` / `SAM3D_STAGE2_STEPS` | Pipeline default | Override SAM 3D diffusion sampling steps for faster prototyping vs higher detail. |
| `PP_GPU_TESTS` | unset | Set `1` to enable opt-in GPU, online GPU, and RealSense hardware pytest suites. |

### Common Debugging Recipes

1. **Camera-Free Online Debugging**: Always reproduce online issues first with `PYOPENGL_PLATFORM=egl python src/run_online.py --replay offline/medbox_D435 --object medbox --start_paused` and use **`Step`** to inspect single-frame masks, 3D alignment, and telemetry without live sensor variance.
2. **Headless OpenGL / Qt Crashes**: Export `PYOPENGL_PLATFORM=egl` (and `QT_QPA_PLATFORM=offscreen` when no X11 display is attached). Note that `run_online.py` automatically detects EGL availability; if GUI exits mid-first-frame `torch.compile` warmup, `backend.stop()` waits up to `15.0 s` for clean CUDA teardown.
3. **3D Reconstruction Preview Blank or Clipped**: Verify `mesh` is non-empty and in **meters** (meshes `> 2.0 m` trigger unit warning; `> 10.0 m` auto-scale mm→m in CNOS). In `preview3d.py`, clicking **Reset View** auto-fits camera distance to mesh bounding sphere.
4. **Slow First Frame / Cold Start**: The first CNOSv2 segmentation (~5 s) and first Cutie tracking frame (~6 s) perform one-time Triton/TorchInductor compilation (cached on disk in `TORCHINDUCTOR_CACHE_DIR`). Pass `--no-compile` or `PP_TORCH_COMPILE=0` for instant cold start when debugging single frames.
5. **SAM 3D OOM on 24 GB GPU**: `src/vram_manager.py` automatically offloads SAM 2.1, DINOv3, Cutie, FoundationPose, and clears LoFTR GPU cache (`clear_loftr_cache()`) before invoking the `sam3d` daemon. If another process occupies GPU memory, set `SAM3D_PERSISTENT_WORKER=0` to release daemon VRAM immediately after each reconstruction.
6. **Glossy / Reflective Objects Jumping to Background**: Check auxiliary viewport **`Depth Colormap (m)`**—if the object surface turns black (`depth == 0`) due to IR specular reflection, the built-in **IR depth-dropout guard** (`depth_valid_ratio < 0.15`) suppresses spurious `reregister` teleports as long as 2D silhouette stays aligned. For severe sensor noise, toggle `--no-depth-filters` vs `--enable-depth-filters` (disparity-domain spatial filter, on by default).
7. **CNOS False Detections or Missing Objects**: Lower `--conf_threshold` (default `0.45`) or `--stability_score_thresh` (default `0.82`), ensure `assets/objects/<name>/mesh/` uses **meters**, or check `Force Re-Render` in GUI to rebuild `cache/templates/<name>/`.
8. **Verifying Cross-Run Determinism**: Use `--seed 0` (offline/BOP) or `--deterministic --seed 0` (online). Note that `--deterministic` intentionally disables `torch.compile`, CUDA Graphs, and `cudnn.benchmark`.

---

## Tests

**620 unique tests** across three non-overlapping partitions (**546 passed, 0 failed** without physical RealSense hardware; hardware-only D435 tests skip cleanly when disconnected):

```bash
# 1. Core CPU unit, offline & hardening regression suite (409 passed, 72 GPU-gated skipped):
QT_QPA_PLATFORM=offscreen python -m pytest -q --tb=short \
    --ignore=tests/test_gpu_smoke.py --ignore=tests/test_online_gpu.py \
    --ignore=tests/test_hardware_realsense.py --ignore=tests/e2e_online_client \
    --ignore=tests/test_determinism.py --ignore=tests/test_phase2_improvements.py \
    --ignore=tests/test_phase3_improvements.py tests/

# 2. Online client E2E suite, Tier 1–4 (93 passed, 1 RealSense-hardware skipped):
QT_QPA_PLATFORM=offscreen python -m pytest -q --tb=short tests/e2e_online_client/

# 3. GPU, determinism, RealSense D435 HW, Phase 2/3 & mycuda GPU suite (44 passed, 2 HW skipped):
PP_GPU_TESTS=1 PYOPENGL_PLATFORM=egl QT_QPA_PLATFORM=offscreen python -m pytest -q --tb=short \
    tests/test_gpu_smoke.py tests/test_online_gpu.py tests/test_hardware_realsense.py \
    tests/test_determinism.py tests/test_phase2_improvements.py tests/test_phase3_improvements.py \
    tests/test_code_review_hardening.py::test_v23_mycuda_rebuilt_extensions_stream_bounds_nan_and_bf16_amp
```

---

## Current Known Issues & Limitations

For the full Chinese engineering breakdown and roadmap, see [docs/GUIDE_ZH.md](docs/GUIDE_ZH.md#七现阶段已知问题与改进方向) and [docs/PROJECT_MEMORY.md](docs/PROJECT_MEMORY.md).

1. **Cold-Start Warmup Latency**: First-time `torch.compile` warmup takes ~5 s (SAM 2.1 `image_encoder`) and ~6 s (Cutie `mask_decoder`) before reaching steady-state speed; the first SAM 3D reconstruction also loads the isolated Python 3.11 daemon (~15–20 s). Warm runs are fast (`<0.4 s` CNOS, `84 FPS` 1-obj median tracking).
2. **Severe IR Depth Dropout & Transparent / Tiny Objects**: Depth-dependent registration and tracking require metric depth (`0.05 < tz < 10.0 m`) and at least `4` valid depth pixels inside the mask. While the IR depth-dropout guard (`<15%` valid depth) prevents background-leakage teleports on glossy surfaces during short dropouts, completely transparent/glass or mirror objects without valid depth over extended periods cannot maintain metric Z accuracy and emit `NaN`.
3. **Weakly Textured & Near-Symmetric Objects**: Purely monochrome or near-symmetric objects viewed only from an ambiguous narrow edge at initial detection (e.g., `000059/obj_000009` on first appearance) may temporarily lock onto a 180°-flipped pose until more discriminative texture rotates into view and triggers the Flip Watchdog. Absolute spin angle around a continuous symmetry axis remains physically unobservable (`5°` discretization in `FoundationPose`).
4. **Model-Free 3D Reconstruction Trade-offs**:
   - `sam3d_hybrid` 2.0 averages **~63 s** on RealSense 360° (and `70–118 s` on YCB-V) on RTX 3090—suitable for interactive onboarding, not real-time SLAM.
   - Single-hemisphere / narrow-arc captures (`<145°` view span) rely heavily on the SAM 3D generative prior for unseen backsides; multi-view geometric refinement intentionally clamps non-360° scale adjustments to avoid distorting unseen faces.
   - `sam3d` / `sam3d_hybrid` require gated HuggingFace weights (`facebook/sam-3d-objects`) and a separate Python 3.11 `sam3d` conda environment; without it, `auto` automatically falls back to `2dgs → tsdf_nvdiffrast`.
5. **Multi-Object Scaling & Occlusion Throughput**: Tracking `1–3` objects runs at `39–84 FPS` median on RTX 3090, while `5+` heavily cluttered objects drop to `~16–24 FPS` due to per-object render-consistency and Cutie decoding overhead. When multiple objects are lost simultaneously online, CNOS re-detection executes sequentially per frame budget.
6. **Offline / BOP & Licensing Constraints**:
   - `run_offline_multi.py` requires matching `cam_K.txt` (`atol=1e-3`), `depth_scale.txt` (`atol=1e-9`), and frame counts across testcases, and writes `pose_visualization/` only under the first testcase.
   - Sparse BOP keyframe splits treat inter-keyframe steps as `dt = 1` in `KalmanFilter6D`.
   - Determinism is hardware/driver-scoped (bit-wise repeatable on a fixed GPU/CUDA stack; minor FP differences can appear across GPU architectures).
   - **Licensing**: `FoundationPose` and `nvdiffrast` carry the **NVIDIA Source Code License (non-commercial)**; `DINOv3` and `SAM 3D Objects` have Meta gated licenses.

---

## License

Pipeline code (`src/`, `tests/`, `scripts/`, `docs/`) is released under the [MIT License](LICENSE). Vendored components and optional dependencies retain their upstream licenses:

| Component | License |
|---|---|
| **FoundationPose** (`nvdiffrast`) | NVIDIA Source Code License — **non-commercial** (research & evaluation only) |
| **Cutie** | MIT |
| **CNOS (`cnosv2/`)** | MIT |
| **SAM 2 / SAM 2.1** | Apache 2.0 |
| **DINOv3** | DINOv3 License (Meta Platforms; gated weights) |
| **SAM 3D Objects** *(optional isolated worker)* | SAM License (Meta Platforms; gated weights) |
| **gsplat** *(2DGS)* / **kornia** *(LoFTR)* / **Open3D** / **xatlas** / **pyzmq** | Apache 2.0 / MIT / BSD |
| **PySide6** *(optional online GUI)* | LGPL-3.0 |

## Acknowledgements

Built upon
[FoundationPose](https://github.com/NVlabs/FoundationPose),
[FoundationPose++](https://github.com/teal024/FoundationPose-plus-plus),
[CNOS](https://github.com/nv-nguyen/cnos),
[SAM 2 / SAM 2.1](https://github.com/facebookresearch/sam2),
[SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects),
[DINOv3](https://github.com/facebookresearch/dinov3),
[Cutie](https://github.com/hkchengrex/Cutie),
[gsplat](https://github.com/nerfstudio-project/gsplat),
[Kornia](https://github.com/kornia/kornia), and the
[BOP Toolkit](https://github.com/thodan/bop_toolkit) format specification.
