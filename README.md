<div align="center">

<h1>Pose-Pipeline</h1>

<p><b>Zero-Shot CAD-Based 6-DoF Object Pose Estimation and Tracking from RGB-D Video</b></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.8.0%20%2B%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.8.0 CUDA 12.8">
  <img src="https://img.shields.io/badge/Code%20License-MIT-10B981" alt="MIT License">
  <img src="https://img.shields.io/badge/FoundationPose-Non--Commercial-F59E0B" alt="FoundationPose Non-Commercial License">
</p>

<p><b>Author:</b> <a href="https://scholar.google.com/citations?user=b6qSMLwAAAAJ&hl=en">Jianyu Zhao</a></p>

<p>
  <a href="#architecture">Architecture</a> &bull;
  <a href="#visualisation-results">Results</a> &bull;
  <a href="#quick-start">Quick Start</a> &bull;
  <a href="#7-online-real-time-gui">Online GUI</a> &bull;
  <a href="#installation">Installation</a> &bull;
  <a href="#how-it-works">How It Works</a> &bull;
  <a href="#tests">Tests</a> &bull;
  <a href="#known-limitations">Limitations</a>
</p>

</div>

---

Given a metric CAD model of a rigid object and an RGB-D sequence (or live Intel RealSense stream), **Pose-Pipeline** localizes the object, registers its initial 6-DoF pose, and tracks it frame by frame through hand occlusion and rapid 3D motion—without any object-specific training. It supports both **offline single-/multi-object & BOP evaluation scripts** and an **interactive PySide6 online real-time GUI**.

## Architecture

<p align="center">
  <img src="docs/images/pipeline_overview.png" alt="Pose-Pipeline Method Overview" width="100%">
</p>

- **Optional Offline Pre-processing (`cnosv2/`)**: Decoupled from offline `src/` scripts by default. Renders CAD templates with `pyrender`, generates proposals with SAM 2.1, matches with DINOv3 ViT-L/16 features (Top-5 cosine similarity), and writes `masks/000000.png`. Any external 0/255 frame-0 mask can be used instead.
- **Frame 0 Initialization (`src/`)**: `FoundationPose.register()` estimates the initial 6-DoF pose from frame 0 RGB-D and the mask, `Cutie.initialize()` registers the foreground target(s), and `KalmanFilter6D` initializes its 12-D tangent-space state in the centered mesh frame.
- **Frames 1..N Tracking & Recovery (`src/`)**: Each frame runs `KF.predict()` &rarr; `Cutie.track_mask()` &rarr; 2D box-center `KF.update_from_xy()` &rarr; `FoundationPose.track_one()` &rarr; full 6-D `KF.update()`, with velocity-zeroing, covariance-clamped recovery, and optional lazy CNOS re-detection (`src/redetector.py`) when targets are lost or re-enter the view.
- **Online Real-Time GUI (`src/run_online.py`, `src/online/`)**: Interactive PySide6 desktop application supporting live Intel RealSense RGB-D streams and camera-free offline replay debugging. Reuses `ObjectTrack` and `Cutie` with a global singleton model pool (SAM 2.1 + DINOv3 + FoundationPose + Cutie loaded once), decoupled camera/GPU threads, in-memory CNOS segmentation, fingerprinted template/feature caching (`cache/templates/`), live parameter tuning, and real-time 6-DoF pose telemetry.

> Tested on Linux (Ubuntu), Python 3.10, PyTorch 2.8.0 + CUDA 12.8, GCC 12.4, NVIDIA RTX 5070 (`sm_120`) and RTX 3090 (`sm_86`).

---

## Visualisation Results

### Animated Sequence Previews

Two hand-held sequences recorded with an Intel RealSense D435 at `640×480` (`teabox_D435`: **455 frames**; `medbox_D435`: **404 frames**), showing continuous 6-DoF pose tracking through full 3D rotation and hand occlusion.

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

### YCB-Video Full-Sequence Benchmark (Zero-GT)

Evaluated on all **12 full video sequences** from [`ycbv_test_all.zip`](https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_test_all.zip) (`datasets/ycbv/test_all/`, `000048`–`000059`, **20,738 frames**, **98,567 object-frames**) using the default zero-GT pipeline (`python src/eval_bop_all.py --dataset_root datasets/ycbv --split test_all --mask_source cnos --render_video`):

| Metric | Overall (12 Sequences &bull; 20,738 Frames &bull; 98,567 Object-Frames) |
|---|---|
| **Valid Rate** | **99.57%** (`98,147 / 98,567`) |
| **`ADD-S@0.1d` Accuracy** | **95.84%** (`0.9584`) |
| **Translation Error (Mean / Median)** | **9.88 mm** / **2.53 mm** |
| **Rotation Error (Mean / Median)** | **7.34°** / **2.68°** |
| **`ADD-S` Error (Mean / Median)** | **9.57 mm** / **3.19 mm** |

<details>
<summary><b>Per-scene breakdown (000048–000059)</b></summary>

| Scene | Frames | Objects | Valid Rate | Trans Err (mm, Mean / Med) | Rot Err (deg, Mean / Med) | ADD-S (mm, Mean / Med) | `ADD-S@0.1d` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `000048` | 2,243 | 5 | 100.00% | 52.08 / 5.27 | 25.51 / 4.94 | 41.19 / 5.11 | 79.05% |
| `000049` | 2,401 | 4 | 99.83% | 13.68 / 2.51 | 19.13 / 2.41 | 19.18 / 3.00 | 89.06% |
| `000050` | 1,916 | 5 | 98.90% | 3.04 / 2.59 | 3.26 / 2.42 | 3.98 / 3.37 | 98.28% |
| `000051` | 2,008 | 5 | 100.00% | 3.12 / 2.64 | 2.59 / 2.24 | 3.60 / 3.50 | 100.00% |
| `000052` | 899 | 3 | 100.00% | 1.73 / 1.71 | 3.04 / 2.77 | 3.13 / 2.95 | 100.00% |
| `000053` | 836 | 3 | 100.00% | 2.94 / 2.02 | 3.41 / 3.00 | 3.24 / 3.31 | 100.00% |
| `000054` | 1,928 | 5 | 100.00% | 3.36 / 2.29 | 2.74 / 2.49 | 3.29 / 3.17 | 100.00% |
| `000055` | 1,829 | 6 | 97.39% | 3.51 / 2.89 | 4.00 / 3.18 | 4.11 / 3.41 | 97.39% |
| `000056` | 1,225 | 4 | 100.00% | 2.56 / 2.56 | 2.96 / 2.36 | 3.51 / 3.09 | 100.00% |
| `000057` | 1,871 | 5 | 100.00% | 3.71 / 3.43 | 2.54 / 2.38 | 3.21 / 3.27 | 100.00% |
| `000058` | 1,719 | 4 | 99.87% | 1.70 / 1.51 | 2.03 / 1.97 | 2.42 / 2.31 | 99.83% |
| `000059` | 1,863 | 6 | 99.96% | 4.81 / 2.16 | 4.96 / 3.04 | 5.63 / 2.85 | 97.84% |

</details>

---

## Quick Start

All commands run from the repository root with the `pipeline` environment active. Tracking scripts open an OpenCV window by default; pass `--no_vis` on headless machines.

### 1. Record an RGB-D Sequence (Intel RealSense)

```bash
python src/run_realsense.py --obj_path <name> --width 640 --height 480 --fps 30
```

Press `Space` to start/stop recording and `q` to quit. Frames are saved to `offline/<name>/rgb/` and `depth/`, alongside `cam_K.txt` and `depth_scale.txt` (an empty `masks/` folder is also created).

### 2. Provide a Metric 3D Mesh

Place the object's metric CAD mesh (units in **meters**) at `offline/<name>/mesh/mesh.obj` (with `.mtl` and textures if textured).

### 3. Generate Frame-0 Mask with CNOS (Optional)

```bash
bash cnosv2/src/scripts/render_pipeline.sh <name>
bash cnosv2/src/scripts/inference_pipeline.sh <name> [000000]
```

This writes `offline/<name>/masks/000000.png` (`0/255`). Note that `inference_pipeline.sh` explicitly passes `--stability_score_thresh 0.8` (overriding the `0.97` default in `sam2.yaml` / `inference_custom.py`). Any externally supplied `0/255` mask at `masks/000000.png` works identically.

### 4. Run Single-Object Tracking & Export Video

```bash
python src/run_offline.py --testcase <name> \
    --est_refine_iter 10 --track_refine_iter 3 --kf_scale 0.05 [--symmetry_file <path.json>] [--seed 0] [--no_vis]

python src/run_offline_video.py --testcase <name> [--fps 30]
```

- **Symmetry**: Automatically loads `offline/<name>/symmetry.json` if present, or overrides it via `--symmetry_file`; omitting symmetry preserves standard asymmetric tracking.
- **Determinism**: `--seed` (default `0`) enforces deterministic initialization across runs (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`).
- **Recovery**: Tracking loss (`NaN`), out-of-view re-entry, and large inter-frame jumps automatically trigger 2D-3D consistency gating, `ObjectTrack.reregister()`, and lazy `CnosReDetector` (`src/redetector.py`) when SAM 2.1 + DINOv3 weights are installed.

### 5. Run Multi-Object Tracking (Shared Sequence)

Prepare one `offline/<name>/` directory per object containing the shared `rgb/`, `depth/`, `cam_K.txt`, `depth_scale.txt`, and each object's own `mesh/` and `masks/000000.png` (plus optional `symmetry.json`):

```bash
python src/run_offline_multi.py --testcases "<name_a>,<name_b>" \
    --est_refine_iter 10 --track_refine_iter 3 --kf_scale 0.05 [--symmetry_files "<sym_a.json>,<sym_b.json>"] [--seed 0] [--no_vis]
```

- `--symmetry_files` accepts a comma-separated list aligned with `--testcases` (an empty entry such as `"<sym_a.json>,"` falls back to `offline/<name>/symmetry.json` if present).
- Single-object loss and recovery use isolated `Cutie.reinitialize_object()` + `reregister()` without disturbing sibling objects.

### 6. Run BOP / YCB-Video Evaluation

```bash
python src/run_bop_multi.py --scene 000048 \
    --dataset_root datasets/ycbv --split test \
    [--obj_ids 1,6] [--max_frames 20] [--mask_source cutie|gt|cnos] [--seed 0] [--no_vis]

# Batch multi-scene evaluation + video rendering + summary aggregation (eval_summary.json & bop_results.csv):
python src/eval_bop_all.py --dataset_root datasets/ycbv --split test_all \
    --mask_source cnos [--scenes 000048,000049] [--render_video --fps 30] [--resume]
```

- `--mask_source cutie` (default): initializes Cutie from ground-truth `mask_visib/` and propagates masks with Cutie for subsequent frames; instances absent from frame 0 are dynamically registered upon first appearance via lazy `CnosReDetector`.
- `--mask_source gt`: skips Cutie entirely and uses ground-truth `mask_visib/` on every frame, including late-appearing instances absent from frame 0.
- `--mask_source cnos`: **zero-GT mode** — never reads `scene_gt.json` or `mask_visib/` during inference (`BopScene(..., load_gt=False)`); initializes frame 0 and recovers lost/late-appearing objects via lazy `CnosReDetector` (discovering target objects from `--obj_ids`, `test_targets_bop19.json`, or `models/obj_*.ply`), and evaluates poses against `scene_gt.json` strictly post-inference via `load_gt_data()` when available.
- `src/eval_bop_all.py` runs each scene in an isolated subprocess (guaranteeing clean CUDA/Cutie memory between scenes), optionally encodes `pose_vis.mp4` (`--render_video`), supports checkpointed restarts (`--resume`), and aggregates all scenes into `results/<prefix>summary/`.
- Across large sparse keyframe jumps, 2D-3D consistency gating and `reregister()` automatically re-acquire poses.

### 7. Online Real-Time GUI

Place metric CAD models in the dedicated object asset library `assets/objects/<name>/mesh/mesh.obj` (see [assets/objects/README.md](assets/objects/README.md)), then launch the PySide6 desktop GUI:

```bash
# Live Intel RealSense RGB-D stream:
python src/run_online.py [--width 640 --height 480 --fps 30] [--object medbox] [--hardware_reset]

# Camera-free replay debugging using any offline/ sequence:
python src/run_online.py --replay offline/medbox_D435 --object medbox --fps 15 --start_paused
```

- **Workflow**: Select an object &rarr; click **`1. Initialise`** (loads CAD mesh, renders/reuses 42-view templates and DINOv3 features under `cache/templates/<name>/`) &rarr; **`2. Segment`** (captures current frame, runs in-memory SAM 2.1 + DINOv3 segmentation, previews overlay) &rarr; **`3. Start Pose`** / **`Stop Pose`** (or one-click **`Segment & Track`**).
- **Dual Viewports**: Main viewport renders live RGB with 3D OBB, XYZ axes, and HUD overlay; auxiliary viewport switches live between **`CNOS Segmentation`**, **`Live Cutie 2D Mask`**, and **`Depth Colormap (m)`**.
- **Replay Debugging (`--replay`)**: Adds `Pause/Resume`, `Step` (exact single-frame stepping without advancing the KF while paused), `Restart`, and `Use Frame-0 Mask` controls.
- **Live Controls & Telemetry**: Hot-adjustable `est_refine_iter`, `track_refine_iter`, `kf_scale`, `conf_threshold`, `stability_score_thresh`, and `template_radius`, with real-time Camera/Tracking FPS, latency (ms), CNOS score, translation (mm), XYZ Euler angles (deg), 2D bbox, and lost-frame streak.

---

## Repository Layout

| Path | Description | Tracked in Repo? |
|---|---|---|
| `src/` | Core offline & online tracking pipeline (`run_offline.py`, `run_offline_multi.py`, `run_bop_multi.py`, `eval_bop_all.py`, `run_offline_video.py`, `run_realsense.py`, `run_online.py`, `online/`, `redetector.py`, `VOT.py`, `multi_tracker.py`, `utils/`) | Yes |
| `tests/` | CPU unit tests, PySide6 offscreen GUI tests, and opt-in GPU / RealSense tests | Yes |
| `docs/` | README figures (`docs/images/`) and CNOS patch (`docs/cnosv2_changes_vs_upstream_298d1f3.patch`) | Yes |
| `assets/objects/` | Dedicated CAD object asset library for online mode (`<name>/mesh/mesh.obj`) | Layout README only |
| `cache/` | Local rendered CNOS template and DINOv3 feature caches for online mode | **No** |
| `FoundationPose/` | Vendored FoundationPose with local build fixes (PR #369, C++17, CUDA 12.8) and deterministic `compute_mesh_diameter()` / `set_seed()`. NVIDIA non-commercial license | Yes (source only) |
| `Cutie/` | Vendored Cutie video object segmentation | Yes (source only) |
| `cnosv2/` | Vendored CNOS adapted to SAM 2.1 + DINOv3 for offline first-frame segmentation | Yes (source only) |
| `cnosv2/sam2_repo/`, `cnosv2/dinov3_repo/` | Unmodified upstream SAM 2 and DINOv3 at pinned commits | **No** (clone during setup) |
| `*/weights/`, `*/checkpoints/` | Pretrained model checkpoints | **No** (download separately) |
| `offline/`, `results/` | Recorded sequences and tracking outputs | **No** |
| `datasets/` | BOP-format datasets (e.g. `datasets/ycbv/`) for `run_bop_multi.py` | **No** |

---

## Installation

<details>
<summary><b>Step-by-step environment, C++/CUDA extensions, and dependency setup</b></summary>

**Prerequisites:** Linux, an NVIDIA GPU supporting CUDA 12.8, CUDA 12.8 toolkit (`nvcc`), `cmake`, a C++17 compiler compatible with CUDA 12.8 (tested with GCC 12.4), and `conda` or `mamba`.

#### 1. Clone Repository and Pinned Upstream Sub-Repos

```bash
git clone https://github.com/JZhao12/Pose-Pipeline.git
cd Pose-Pipeline

git clone https://github.com/facebookresearch/sam2.git   cnosv2/sam2_repo
git -C cnosv2/sam2_repo   checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
git clone https://github.com/facebookresearch/dinov3.git cnosv2/dinov3_repo
git -C cnosv2/dinov3_repo checkout 54694f7627fd815f62a5dcc82944ffa6153bbb76
```

#### 2. Create Conda/Mamba Environment

```bash
mamba create -n pipeline python=3.10 pip -y
mamba activate pipeline

# Pin CUDA 12.8 if multiple toolkits exist on the system:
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
# --no-build-isolation reuses installed torch (cu128) and builds sam2/_C.so against CUDA 12.8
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

# Build C++/CUDA extensions (set TORCH_CUDA_ARCH_LIST explicitly when cross-compiling, e.g. 8.6 or 8.9):
CMAKE_PREFIX_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/pybind11/share/cmake/pybind11:$CONDA_PREFIX" \
bash build_all_conda.sh
cd ..
```

#### 5. Cutie, RealSense Driver, and Test Tools

```bash
# Reconcile cross-subproject dependency constraints:
pip install -e Cutie "numpy==1.26.4" "huggingface-hub>=0.34.0,<1.0" "gradio<6" \
    "wandb>=0.19" "warp-lang>=1.7,<2" "ml-dtypes==0.5.4"
pip install pyrealsense2==2.53.1.4623     # optional: for src/run_realsense.py & src/run_online.py
pip install PySide6                        # optional: for src/run_online.py GUI
pip install pytest                         # optional: for tests/
```

</details>

## Model Weights

<details>
<summary><b>Checkpoint locations and download instructions</b></summary>

| Component | Weight File(s) | Target Directory | Source |
|---|---|---|---|
| **SAM 2.1** | `sam2.1_hiera_large.pt` | `cnosv2/sam2_repo/checkpoints/` | `cd cnosv2/sam2_repo/checkpoints && ./download_ckpts.sh` |
| **DINOv3** | `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` (ViT-L/16 `torch.hub` format) | `cnosv2/dinov3_repo/weights/` | Request access via [Meta DINOv3 Downloads](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) (`wget` signed URL; Hugging Face `model.safetensors` is incompatible) |
| **FoundationPose** | `2023-10-28-18-33-37/` (refiner) and `2024-01-11-20-02-45/` (scorer) | `FoundationPose/weights/` | [Google Drive](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing) from the FoundationPose README |
| **Cutie** | `cutie-base-mega.pth` | `Cutie/weights/` | `cd Cutie && python cutie/utils/download_models.py` |

SAM 2 and DINOv3 repo paths are configured in `cnosv2/configs/user/default.yaml` (`./sam2_repo` and `./dinov3_repo` relative to `cnosv2/`).

</details>

---

## Data Layout

### Offline Sequences (`offline/<name>/`)

```text
offline/<name>/
├── rgb/000000.png, 000001.png, ...     # 8-bit RGB images (sorted lexicographically)
├── depth/000000.png, ...               # 16-bit depth images (raw sensor units)
├── masks/000000.png                    # Frame-0 binary mask (0/255); only frame 0 is needed
├── mesh/mesh.obj (+ .mtl, textures)    # Rigid object CAD model (in meters)
├── cam_K.txt                           # 3x3 color camera intrinsics matrix
├── depth_scale.txt                     # Meters per depth unit (e.g. 0.001 for D435, 0.00025 for L515)
└── symmetry.json                       # Optional BOP-compatible symmetry metadata ("m" default, or "mm")
```

Both depth (after multiplying by `depth_scale`) and mesh coordinates must be in **meters**.

When `symmetry.json` (or `--symmetry_file` / `--symmetry_files`) is provided, it follows the BOP symmetry schema with an explicit unit field:
- `"unit"`: `"m"` (default, meters) or `"mm"` (scales `symmetries_discrete` translation components and `symmetries_continuous` `offset` vectors by `1e-3`).
- `"symmetries_discrete"`: list of `4×4` (or 16-element) rigid transformation matrices.
- `"symmetries_continuous"`: list of `{"axis": [x, y, z], "offset": [x, y, z]}` entries (`offset` optional, defaults to `[0, 0, 0]`); discretized at `5°` steps into `symmetry_tfs` for `FoundationPose` and passed as `continuous_axes` to `KalmanFilter6D` to suppress spin-axis jitter.

```json
{
  "unit": "m",
  "symmetries_discrete": [
    [
      [-1, 0, 0, 0],
      [ 0, 1, 0, 0],
      [ 0, 0,-1, 0],
      [ 0, 0, 0, 1]
    ]
  ],
  "symmetries_continuous": [
    { "axis": [0.0, 1.0, 0.0], "offset": [0.0, 0.0, 0.0] }
  ]
}
```

### BOP Datasets (`datasets/<dataset>/<split>/<scene>/`)

```text
datasets/ycbv/
├── models/             obj_000001.ply + obj_000001.png, ..., models_info.json   (mm, textured)
├── models_eval/        decimated meshes for ADD / ADD-S evaluation              (optional)
├── test/<scene>/       BOP keyframe split (rgb/, depth/, mask_visib/, scene_camera.json, scene_gt.json)
└── test_all/<scene>/   Full video sequences from ycbv_test_all.zip (000048–000059, 20,738 frames)
```

### Online Object Assets & Template Cache (`assets/objects/`, `cache/templates/`)

```text
assets/objects/
└── <name>/
    └── mesh/mesh.obj (+ .mtl, textures)   # Metric CAD model in meters (.obj/.ply also supported)

cache/templates/
└── <name>/
    ├── 000000.png .. 000041.png           # 42-view rendered RGBA templates (auto-rebuilt on mesh/param change)
    ├── meta.json                          # Mesh fingerprint, camera K, resolution, radius, lighting metadata
    └── ref_feats.pt                       # Cached DINOv3 template descriptors
```

---

## Outputs

### Single- and Multi-Object Offline Mode (`results/<name>/`)

| Artifact | Format & Content |
|---|---|
| `ob_in_cam/<frame>.txt` | `4×4` object-to-camera transform (translation in meters, **original mesh frame**); omitted on failed frames |
| `pose.npy` | `(N, 4, 4)` pose array matching frame count; failed frames are `NaN` |
| `bbox_2d.txt` | Per-frame `x y w h` 2D bounding box; `-1 -1 0 0` when the target is lost |
| `mask_visualization/`, `bbox_visualization/`, `pose_visualization/` | Per-frame overlays (`run_offline.py`); `run_offline_video.py` encodes `pose_visualization/` into `pose_vis.mp4` |

> **Multi-object output note (`run_offline_multi.py`):** Each testcase folder receives `ob_in_cam/`, `pose.npy`, and `bbox_2d.txt`. Combined `pose_visualization/*.png` overlays are written **only** under the **first** testcase's output folder, and `mask_visualization/` / `bbox_visualization/` are not generated.

### BOP Evaluation Mode (`results/<dataset>_<scene>/`)

| Artifact | Format & Content |
|---|---|
| `obj_<id>[_<inst>]/` | Per-object `ob_in_cam/<im_id>.txt`, `pose.npy`, and `bbox_2d.txt` (extra suffix `_<inst>` for repeated object IDs) |
| `pose_visualization/<im_id>.png` | Combined multi-object 3D bounding box + axis overlay |
| `frame_ids.txt` | BOP `im_id` corresponding to each row of `pose.npy` |
| `bop_results.csv` | Official BOP CSV (`scene_id,im_id,obj_id,score,R,t,time` with `t` in mm) |
| `eval.json` | Per-frame and summary symmetry-aware translation error (mm), rotation error (deg), `ADD`, `ADD-S` (mm), and `acc_add_s_0.1d` |
| `pose_vis.mp4`, `run.log` | Demo visualization video (`640×480@30fps` via `eval_bop_all.py --render_video`) and per-scene execution log |

### Multi-Scene BOP Batch Summary (`results/<prefix>summary/`, default `results/ycbv_test_all_summary/`)

| Artifact | Format & Content |
|---|---|
| `eval_summary.json` | Aggregated `overall`, per-`scenes`, and `per_object` metrics across all evaluated scenes |
| `bop_results.csv` | Merged official BOP CSV across all scenes |

> **Late-appearing BOP note (`run_bop_multi.py`):** Instances absent from frame 0 have `NaN` rows in `pose.npy` (and `-1 -1 0 0` in `bbox_2d.txt`, with `ob_in_cam/` and `bop_results.csv` entries omitted) prior to their first appearance.

---

## How It Works

### 1. First-Frame Segmentation (`cnosv2/` & `src/online/cnos_service.py`)
Offline scripts keep `cnosv2/` decoupled by default (only lazily loaded when re-detection or online mode is used). When used offline:
- `render_pipeline.sh` renders CAD templates via `pyrender` (`EGL`, `obj_poses_level0.npy`, radius `0.4 m`, auto `0.001` mm-to-m scaling when mesh diameter `> 10.0` for non-hot3d objects).
- `inference_pipeline.sh` runs `inference_custom.py` with `--stability_score_thresh 0.8`: SAM 2.1 (`sam2.1_hiera_l`, width resized to `640px`) extracts mask proposals, DINOv3 (`dinov3_vitl16` `x_norm_clstoken` on `CropResizePad(224)`) scores proposals by **Top-5 template cosine similarity**, filters `scores > 0.5`, and saves `masks/000000.png`.

### 2. Frame-0 Registration & Tracker Initialization (`src/`)
- **3D Registration**: Runners invoke `configure_determinism(seed)` before dataset, predictor, and Cutie initialization, and `FoundationPose/Utils.py` uses a local seeded `compute_mesh_diameter(..., seed=0)` plus `set_seed(0)` (`torch.use_deterministic_algorithms(True)`). `FoundationPose.register()` erodes and bilateral-filters depth (`radius=2`), generates `252` initial hypotheses (`min_n_views=40` yields `42` subdivision-1 icosphere views × `6` `60°` in-plane rolls, clustered via `mycpp.cluster_poses`), seeds translation at the 2D mask center's median valid depth, runs `PoseRefinePredictor` (`--est_refine_iter 10`), and ranks candidates with `ScorePredictor`.
- **2D Tracker**: `Cutie.initialize()` loads `cutie-base-mega.pth` directly with `max_internal_size=-1` and background threshold `cutie_seg_threshold=0.1` (merging multi-object masks into labels `1..K`).
- **Coordinate Frame Contract**: Internally, `FoundationPose.pose_last` and `KalmanFilter6D` operate in the **centered mesh frame** (mesh vertices shifted by `(min_xyz + max_xyz) / 2`). Outputs returned to callers and saved to disk are transformed to the **original mesh frame** via `pose_centered @ get_tf_to_centered_mesh()`.

### 3. Per-Frame Tracking Loop & 12-D Error-State Kalman Filter
For each frame `t >= 1`:
1. **`KF.predict()` (`src/utils/kalman_filter_6d.py`)**: Advances the 12-D nominal state `[t, log(R), v_t, w]` (`dt = 1.0`). Translation uses constant velocity (`vel_alpha_t = 1.0`), whereas rotation uses a random walk (`vel_alpha_rot = 0.0`) with left-perturbation `SO(3)` error covariance. When `continuous_axes` is non-empty, `KalmanFilter6D` projects body-frame symmetry subspaces into the camera frame (`P_par = R @ P_par_obj @ R.T`) with tight process std (`0.3°`) and high measurement std (`max(15°, 10 * kf_scale * meas_std_rot)`) to suppress spin-axis jitter while keeping orthogonal tilt responsive; `ObjectTrack.track()` syncs `est.pose_last` and returns the KF-filtered pose.
2. **2D Mask & Box Extraction**:
   - Single-object (`run_offline.py` &rarr; `Cutie.track_with_mask()`): applies a **`5×5` morphological erosion** (`erosion_size=5, iterations=1`, falling back to raw foreground if eroded empty) to trim boundary bleed before computing `[x, y, w, h]`, and retains the foreground binary mask for 2D-3D consistency checks.
   - Multi-object & BOP (`run_offline_multi.py`, `run_bop_multi.py`): calls `mask_to_bbox()` (`cv2.boundingRect`) **without** morphological erosion (or skips Cutie when `--mask_source gt`).
3. **`KF.update_from_xy()`**: When the 2D box is valid (not `[-1, -1, 0, 0]`), back-projects the box center `(u, v)` at the predicted depth `tz` with noise `xy_std = 0.02 * max(|tz|, 1e-2)`.
4. **`FoundationPose.track_one()`**: Seeded directly from the updated KF mean (`est.pose_last`), runs depth erosion/bilateral filtering and `PoseRefinePredictor` (`--track_refine_iter 3`). Without continuous symmetry axes, the saved pose is the refiner output; with `continuous_axes`, `ObjectTrack.track()` returns the KF-filtered pose.
5. **`KF.update()`**: Performs a full 6-D Joseph-form `SO(3)` measurement update (`--kf_scale 0.05` scales `meas_std_t=0.06 m` and `meas_std_rot=10.0°` down to `~3 mm` / `0.5°`).

### 4. Failure, Occlusion & Large-Jump Recovery (`src/multi_tracker.py`, `src/redetector.py`, `src/VOT.py`)
- **Invalid-Input Fast-Exit**: If `bbox_2d` is `[-1, -1, 0, 0]`, `obj_mask` is empty, or fewer than `4` valid depth pixels fall inside `obj_mask`, `ObjectTrack.track()` skips `track_one()`, restores `pose_last_valid`, zeros the 6-D velocity/angular-velocity components (`kf_mean[6:12] = 0.0`), clamps covariance (`max_var = [0.25]*3 + [1.0]*3 + [0.05]*3 + [0.25]*3`), emits `NaN` in `pose.npy`, and logs a warning once at `LOST_WARN_FRAMES = 30`.
- **2D-3D Consistency & Large-Jump Gating**: When `obj_mask` is available, `ObjectTrack.track()` checks pre-refinement depth/projected-bbox consistency and post-refinement depth, projected bbox, and CUDA `nvdiffrast` silhouette IoU / rendered depth; on severe mismatch, large jump, or post-loss recovery, it invokes `ObjectTrack.reregister()` and arbitrates via `ScorePredictor` + geometric consistency (preserving `KalmanFilter6D` `continuous_axes` across resets).
- **Lazy 2D Re-detection & Isolated Multi-Object Reset**: Prolonged tracking loss, out-of-view re-entry, or late-appearing frame-0-absent BOP instances trigger on-demand `CnosReDetector` (`src/redetector.py` — in-memory `pyrender` templates + SAM 2.1 + DINOv3, throttled to every 5 frames after 10 consecutive misses), followed by `Cutie.reinitialize_object(frame, obj_id, mask)` (`delete_objects([obj_id])` + single-object `step`) so sibling tracked objects remain undisturbed.

### 5. Online Real-Time Pipeline (`src/online/`, `src/run_online.py`)
- **Decoupled Two-Thread Execution**: `FrameSource` (`RealSenseSource` with metric `depth_scale`, or `OfflineReplaySource`) runs on a dedicated capture thread updating a single-slot latest-frame buffer so live preview stays smooth with zero queue lag; a single GPU/EGL worker thread serializes all CNOS, `pyrender`, Cutie, and FoundationPose work to avoid CUDA/Hydra/nvdiffrast thread contention.
- **Global Singleton Model Pool**: `TrackingModelPool` (`ScorePredictor`, `PoseRefinePredictor`, `RasterizeCudaContext`, `Cutie`) and `CNOSService` (SAM 2.1 + DINOv3) are loaded once per process. Switching objects only loads the new mesh and cached/computed template descriptors; restarting tracking resets Cutie memory in milliseconds via `Cutie.reset()`.
- **In-Memory Segmentation & Caching**: `CNOSService` isolates the `cnosv2` `src.*` namespace, renders 42-view templates into `cache/templates/<name>/` with mesh/camera/parameter fingerprinting (`meta.json` + `ref_feats.pt`), applies RGBA alpha premultiplication + ImageNet normalization, and segments live RGB frames purely in memory without temporary disk round-trips.
- **Shared Tracking Core**: Reuses `ObjectTrack` and `Cutie` directly, inheriting the `SO(3)` error-state Kalman filter, Joseph covariance update, and occlusion recovery.

---

## Tests

```bash
# CPU unit tests (Kalman filter, pose utils, BOP utils, online backend/GUI, regression checks):
python -m pytest -q -p no:cacheprovider tests/ --ignore=tests/test_gpu_smoke.py --ignore=tests/test_online_gpu.py

# Full test suite including offline & online GPU + RealSense tests:
PP_GPU_TESTS=1 python -m pytest -q -p no:cacheprovider tests/
```

- **Milestone unit & regression suites**: `tests/test_determinism.py` (cross-run determinism & seeded `compute_mesh_diameter`), `tests/test_symmetry_offline.py` (`offline/<name>/symmetry.json` schema/units & spin-axis jitter suppression), `tests/test_redetection_recovery.py` (`Cutie` mask/reinit, 2D-3D gating, `reregister()`, lazy `CnosReDetector`), `tests/test_cnos_bop_zero_gt.py` (zero-GT `BopScene(load_gt=False)` isolation, `--mask_source cnos` inference without GT files, and `eval_bop_all` aggregation), `tests/test_tier5_adversarial.py` (white-box adversarial & edge-case regressions), and `tests/test_e2e_requirements.py` (4-tier opaque-box E2E suite covering R1–R5).
- **Offline GPU smoke (`tests/test_gpu_smoke.py`)**: Builds an isolated temporary sandbox, runs 6 frames of single- and multi-object tracking without modifying `results/`, and exercises 4 keyframes of `run_bop_multi.py` (`--mask_source cutie` and `gt`) if `datasets/ycbv/test/000048` is present.
- **Online CPU / Offscreen GUI (`tests/test_online_cpu.py`)**: Covers `assets/objects/` discovery & fingerprinting, `OfflineReplaySource` metric depth & pause/step semantics, CNOS filtering guards & namespace isolation, backend state machine / occlusion recovery / singleton reuse, and PySide6 offscreen GUI lifecycle (`QT_QPA_PLATFORM=offscreen`).
- **Online GPU & RealSense (`tests/test_online_gpu.py`)**: End-to-end verification of 42-view rendering/caching + in-memory CNOS segmentation, full-stack online tracking + hot object switching, live Intel RealSense metric depth capture, and PySide6 + GPU coexistence.

---

## Known Limitations

- **Re-detection & large-jump recovery boundaries**: Tracking loss (`NaN`, empty mask, or `< 4` valid depth pixels), out-of-view re-entry, and large inter-frame jumps are automatically recovered via 2D-3D consistency gating, `ObjectTrack.reregister()`, lazy `CnosReDetector` (`src/redetector.py`), and isolated `Cutie.reinitialize_object()`. Re-detection requires `cnosv2` SAM 2.1 + DINOv3 weights (gracefully returns `{}` and emits `NaN` if checkpoints are missing), is throttled to every 5 frames after 10 consecutive misses, requires `>= 4` valid depth pixels inside the mask, and may not trigger jump re-registration on pure in-plane rotations whose 2D bbox/silhouette and depth barely change.
- **Depth & plausibility bounds**: Depth and CAD meshes must be metric (`m`), frames with `< 4` valid depth pixels inside the mask emit `NaN`, and poses outside `0.05 < tz < 10.0` m are rejected as implausible.
- **Symmetry ambiguity & jitter suppression**: Both `offline/` (`symmetry.json` or `--symmetry_file` / `--symmetry_files`) and `run_bop_multi.py` (`models_info.json`) pass `symmetry_tfs` to `FoundationPose` and `continuous_axes` to `KalmanFilter6D` for anisotropic spin-axis jitter suppression (preserving backward-compatible behavior when omitted). Absolute spin angle around a continuous symmetry axis remains physically unobservable, `symmetries_continuous` defaults to `5°` discretization, and discrete symmetries rely on `FoundationPose` scorer disambiguation.
- **Hardware-scoped determinism**: `run_offline.py`, `run_offline_multi.py`, and `run_bop_multi.py` configure `configure_determinism(seed)` (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True, warn_only=False)`, `--seed` default `0`) and deterministic local-RNG `compute_mesh_diameter()` in `FoundationPose/Utils.py` (`FoundationPose.register()` internally calls `set_seed(0)`, and `CnosReDetector` uses `_run_with_det_fallback` `warn_only=True` around non-deterministic ops), yielding bit-wise repeatable poses across runs on a fixed GPU/CUDA/driver stack; cross-architecture floating-point differences may still occur.
- **Multi-object & BOP constraints**: `run_offline_multi.py` requires identical `cam_K.txt` (`atol=1e-3`), `depth_scale.txt` (`atol=1e-9`), and frame counts across testcases, and writes `pose_visualization/` only under the first testcase. `run_bop_multi.py` dynamically registers late-appearing instances absent from frame 0 and recovers across large sparse keyframe jumps, while still treating sparse BOP keyframes as `dt = 1` steps in `KalmanFilter6D`.

---

## License

Pipeline code (`src/`, `tests/`, `docs/`) is released under the [MIT License](LICENSE). Vendored components and optional dependencies retain their upstream licenses:

| Component | License |
|---|---|
| **FoundationPose** (`nvdiffrast`) | NVIDIA Source Code License — **non-commercial** (research & evaluation only) |
| **Cutie** | MIT |
| **CNOS (`cnosv2/`)** | MIT (used for optional frame-0 preprocessing & lazy `CnosReDetector`) |
| **SAM 2 / SAM 2.1** | Apache 2.0 (optional `cc_torch` postprocessing BSD-3-Clause, disabled by default) |
| **DINOv3** | DINOv3 License (Meta Platforms); gated weights, §1(b)(ii) requires research publication acknowledgement |
| **PySide6** *(optional online GUI)* | LGPL-3.0 (`src/run_online.py` only) |

Because FoundationPose (and `nvdiffrast`) is licensed non-commercially, the combined pipeline is restricted to non-commercial use unless FoundationPose is replaced.

## Acknowledgements

Built upon
[CNOS](https://github.com/nv-nguyen/cnos),
[FoundationPose](https://github.com/NVlabs/FoundationPose),
[FoundationPose++](https://github.com/teal024/FoundationPose-plus-plus),
[SAM 2 / SAM 2.1](https://github.com/facebookresearch/sam2),
[DINOv3](https://github.com/facebookresearch/dinov3),
[Cutie](https://github.com/hkchengrex/Cutie), and the
[BOP Toolkit](https://github.com/thodan/bop_toolkit) format specification (`models_info.json` / `symmetry.json` schema and `ADD` / `ADD-S` metrics).
