# Pose-Pipeline Engineering Memory & Architectural Invariants

> Canonical engineering reference for maintainers and AI coding agents working in `Pose-Pipeline`. Captures system architecture invariants, hardware/environment boundaries, solved bug patterns (Phases 1–3 + Full Code Review), benchmark baselines, and verification commands.

---

## 1. Environment & Hardware Boundaries

- **Primary Conda Env (`pipeline`)**: Python `3.10.22`, PyTorch `2.8.0+cu128`, torchvision `0.23.0`, Triton `3.4.0`, CUDA `12.8`, `pytorch3d==0.7.9`, `nvdiffrast==0.4.0`, `kaolin==0.18.0`, `gsplat==1.5.3`, `open3d==0.18.0`, `trimesh==4.2.2`, `kornia==0.7.2`, `hydra==1.3.8`, `numpy==1.26.4`, `PySide6==6.11.3` (runtime guard active if `6.12.x`), `pyzmq`, `pyrealsense2==2.53.1.4623`.
  - **INVARIANT**: Never mutate pinned core packages in `pipeline`. Use `scripts/setup_recon_deps.sh` only for idempotent `gsplat` / `LoFTR` checks.
- **Isolated SAM 3D Env (`sam3d`)**: Separate Python `3.11.0` conda env + unmodified upstream repo `third_party/sam-3d-objects` (commit `f91db411c50efee93d8db7aeb323885650f6f722`, gitignored).
  - **INVARIANT**: Never install `sam-3d-objects` into `pipeline`; always communicate via the persistent subprocess daemon in `src/model_free/sam3d_reconstructor.py`.
- **Upstream Clones (Gitignored)**: `cnosv2/sam2_repo/` (`2b90b9f`), `cnosv2/dinov3_repo/` (`54694f7`), `third_party/sam-3d-objects/` (`f91db41`).
- **Protected Local Assets**: Never overwrite user-saved meshes in `assets/objects/` (e.g., `hand_cream/mesh/`, `tissue/mesh/`).

---

## 2. Core Architectural Invariants

1. **Coordinate Frame Contract**:
   - Internally, `FoundationPose.pose_last` and `KalmanFilter6D` operate in the **centered mesh frame** (vertices shifted by `(min_xyz + max_xyz) / 2`).
   - All public outputs (`ObjectTrack.register/track/reregister`, `pose.npy`, `ob_in_cam/*.txt`, `bop_results.csv`, ZeroMQ `T_cam_obj`) MUST be in the **original mesh frame** via `pose_centered @ get_tf_to_centered_mesh()`.
   - Metric units (**meters**) everywhere for depth and CAD meshes (except official BOP CSV `t` in mm and `models_info.json` / `symmetry.json` when `"unit": "mm"`).
2. **Thread & GPU Serialization (`src/online/backend.py`)**:
   - **Capture Thread**: Reads frames into a single-slot latest buffer (never runs CUDA/EGL).
   - **Single GPU/EGL Worker (`OnlineGPUWorker`)**: Serializes ALL CNOS, SAM 2.1, Cutie, FoundationPose, `nvdiffrast`, and Model-Free reconstruction calls. `backend.stop()` waits up to `15.0 s` so in-flight first-frame `torch.compile`/cuDNN warmup exits cleanly without `SIGABRT`.
   - **Async Vis Thread (`_vis_thread`)**: Single-slot drop-oldest OpenCV/PIL overlay rendering off the tracking hot path (gracefully falls back to synchronous render if thread is not started, e.g., in unit tests).
3. **VRAM Orchestration (`src/vram_manager.py`)**:
   - Before invoking the `sam3d` daemon, offload SAM 2.1, DINOv3, Cutie, FoundationPose to CPU AND call `clear_loftr_cache()` (frees ~1.2 GB LoFTR VRAM to prevent 24 GB GPU OOM).
   - After reconstruction offload, reset Cutie initialization flags in `backend.py` and call `CNOSService.restore_to_gpu()` / actual device checks before inference.
4. **Compilation & CUDA Graph Rules**:
   - **NEVER apply `torch.compile(dynamic=True)` to DINOv3 or SAM 2.1 `MaskDecoder`** — Triton dynamic-shape compilation stalls `67–120+ s`.
   - Keep static `torch.compile` ONLY on `sam2.image_encoder` (`[1,3,1024,1024]`) via non-mutating context manager `_maybe_compiled_image_encoder` (preserves deterministic fallback & avoids double-compiling shared SAM 2.1), paired with eager BF16 DINOv3 and bit-identical `_decode_multimask_early_pruned`.
   - `PoseRefinePredictor` (`B=1..16`) & `ScorePredictor` (`B=2..16`) share `torch.cuda.graph_pool_handle()`, include TF32/dtype/device in graph cache keys, call `replay_event.synchronize()` before cache eviction, and do NOT permanently poison cache on transient OOM.
   - Strict `--deterministic` / `--seed` disables `torch.compile`, CUDA Graphs, and `cudnn.benchmark`; offline/BOP cooldowns are strictly frame-based (no wall-clock `time.monotonic()` nondeterminism).
5. **Single Source of Truth (`src/config.py`)**:
   - Keep `src/config.py` free of heavy imports (`torch`, `cv2`, `open3d`, `PySide6`). All tracking/gating/CNOS/RealSense/Model-Free defaults live here.

---

## 3. Critical Bug Patterns & Lessons Learned (Phases 1–3 + Code Review)

- **Reflective IR Depth Dropout Teleport (`000049/obj_000009`)**: Glossy red boxes lose `85–99.9%` of IR depth pixels (`329/550` frames in `000049`), leaving only background table border leakage (`1.22–1.44 m`). Solved by `ir_depth_dropout` guard (`depth_valid_ratio < 0.15` while 2D bbox & 3D silhouette still align) in both `ObjectTrack.track()` and `track_objects_batch()`, PLUS widening near-in-place 180° flip guard radius to `max(0.10, 0.85 * diam)`.
- **GPU In-Place Occlusion Masking (`predict_multi`)**: Previously `_build_occluder_masked_depth` kicked cluttered objects out of `predict_multi` and re-ran full-frame `640×480` bilateral filter + `depth2xyzmap` per object (`N=3` degraded to `114.86 ms`). Moving occlusion ROI zeroing onto precomputed GPU `(depth_t, xyz_map, xyz_chw)` inside `predict_multi` keeps all objects in a single CUDA Graph batch (`N=3`: `37.81 ms` mean / `25.64 ms` med = `39.0 FPS`, **3.04×–4.15× faster**).
- **`ScorePredictor` `N > 256` Zero-Init Ranking Inversion**: `scores_global` previously initialized to `0.0` with a `-100` offset, inverting rankings when logits `< -100` and corrupting C2F Top-K selection. Fixed to `-inf` init + monotonic round offset.
- **Narrow-Arc vs 360° Multi-View Geometry Refinement (`hybrid_reconstructor.py`)**: Unconstrained 3-axis scale on narrow-arc YCB-V views (`<145°`) distorted unseen backs (`obj_000004` CD-L1 regressed `2.73 → 6.26 mm`). Gating on `max_view_angle_deg >= 145.0` + `0.5 mm` depth commit guard + `<= 2%` face-normal flip ratio brought `obj_000004` to `2.42 mm` and RealSense extent error from `8.4% → 5.7%`.
- **SAM 3D Postprocess 462 s Tail (`ball_D435`)**: Dense raw SAM 3D meshes (`>150k` faces) choked `xatlas` / mesh cleanup. Pre-decimation (keeping largest component + hole fill) + conservative interior-shell removal cut `ball_D435` from `473.7 s → 82.6 s` (**5.73× faster**).
- **Online `symmetry.json` & Camera Undistortion**: Fixed `load_offline_symmetry(..., symmetry_file=sym_path)` (was wrong kwarg `explicit_path=`), and fixed `camera.py` undistortion to use `INTER_LINEAR` for RGB and `INTER_NEAREST` for BOTH `depth_m` and `depth_raw`.
- **360° Coverage Pole Singularity (`backend.py`)**: Uses strict equatorial band (`>= 0.70 * norm`) across XZ / YZ / XY / SVD principal great-circle planes plus narrow-cone span capping in `_compute_azimuth_coverage`, preventing `22°` front-facing cones from falsely reporting `100%` while accurately scoring full vertical YZ 360° flips.
- **Cutie In-Place Sanitization (`VOT.py`)**: Never `obj_v.pop(k)` during `_sanitize_obj_v` (crashes Cutie next frame); sanitize tensors in-place.
- **Mock Compatibility Guardrails**: When adding optional kwargs to `ObjectTrack._render_consistency`, `CNOSService.segment`, `reconstruct_mesh_2dgs`, or `ObjectTrack.draw`, keep positional args / inspect-guarded kwargs so existing unit/E2E mocks never break.

---

## 4. Verified Benchmark Reference (RTX 3090)

- **YCB-V `test_all` 12-Scene Zero-GT CNOS** (`results/bop_phase3_all12/summary_all12/eval_summary.json`):
  - `Valid = 99.79%`, `Acc@0.1d = 99.12% (0.99121)`, `Rot = 3.63° (med 2.71°)`, `ADD-S = 3.80 mm (med 3.16 mm)`, `t = 3.26 mm (med 2.54 mm)`.
- **Model-Free `sam3d_hybrid` 2.0** (`results/recon_phase3_hybrid_final/`):
  - RealSense 360° mean `62.7 s` (`3.21×` faster), extent err `5.7%`, track mask IoU `0.829`, `medbox_D435` CD-L1 `2.04 mm`.
  - YCB-V 3-object downstream `Acc@0.1d = 0.653` (`+10.3%` over Phase 2).
- **CNOSv2 & Online Throughput**:
  - 162-view template prep `0.97–1.83 s` (`17–32×` faster); warm seg `225.5 ms` (excl+depth) / `363.1 ms` (depth).
  - Online tracking (`det=False`): `N=1` `11.90 ms` med (`84.0 FPS`), `N=3` `25.64 ms` med (`39.0 FPS`), `N=5` `41.86 ms` med (`23.9 FPS`).
  - ZeroMQ PUB→SUB E2E loopback: `0.227–0.382 ms`.

---

## 5. Standard Verification Commands

```bash
# 1. Core CPU suite (non-overlapping: 409 passed, 72 GPU-gated skipped)
QT_QPA_PLATFORM=offscreen python -m pytest -q --tb=short \
    --ignore=tests/test_gpu_smoke.py --ignore=tests/test_online_gpu.py \
    --ignore=tests/test_hardware_realsense.py --ignore=tests/e2e_online_client \
    --ignore=tests/test_determinism.py --ignore=tests/test_phase2_improvements.py \
    --ignore=tests/test_phase3_improvements.py tests/

# 2. Online E2E suite (93 passed, 1 RealSense HW skipped when disconnected)
QT_QPA_PLATFORM=offscreen python -m pytest -q --tb=short tests/e2e_online_client/

# 3. GPU + Determinism + RealSense D435 HW + Phase 2/3 + mycuda GPU suite (44 passed, 2 HW skipped)
PP_GPU_TESTS=1 PYOPENGL_PLATFORM=egl QT_QPA_PLATFORM=offscreen python -m pytest -q --tb=short \
    tests/test_gpu_smoke.py tests/test_online_gpu.py tests/test_hardware_realsense.py \
    tests/test_determinism.py tests/test_phase2_improvements.py tests/test_phase3_improvements.py \
    tests/test_code_review_hardening.py::test_v23_mycuda_rebuilt_extensions_stream_bounds_nan_and_bf16_amp
```
