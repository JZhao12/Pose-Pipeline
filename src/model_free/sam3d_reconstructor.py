"""Single-view (N == 1 or recon_method='sam3d') reconstruction via Meta SAM 3D Objects + Sim(3) alignment."""
from __future__ import annotations

import atexit
import gc
from itertools import permutations
import json
import logging
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import trimesh

from .texture_baker import (
    _compute_boundary_weights,
    _get_glctx,
    _GLCAM_IN_CVCAM,
    _inpaint_and_pad_atlas,
    _parametrize_mesh_xatlas,
    _projection_matrix_from_intrinsics_ydown,
    bake_uv_texture,
)
from .tsdf_reconstructor import (
    clean_foreground_depth,
    compute_reproj_mask_iou,
    postprocess_mesh,
)
from .types import OnboardingConfig, ReconstructionCancelledError

try:
    from config import (
        DEFAULT_MF_MAX_FACES,
        DEFAULT_MF_TEX_RES,
        DEFAULT_SAM3D_LOW_VRAM_THRESHOLD_GB,
        DEFAULT_SAM3D_PERSISTENT_WORKER,
        adaptive_tex_res,
    )
except ImportError:
    from src.config import (
        DEFAULT_MF_MAX_FACES,
        DEFAULT_MF_TEX_RES,
        DEFAULT_SAM3D_LOW_VRAM_THRESHOLD_GB,
        DEFAULT_SAM3D_PERSISTENT_WORKER,
        adaptive_tex_res,
    )

logger = logging.getLogger(__name__)

_DEPTH_MIN_M = 0.03
_DEPTH_MAX_M = 5.0
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAM3D_DEFAULT_TIMEOUT_S = 300.0
_SAM3D_LOW_VRAM_THRESHOLD_GB = float(DEFAULT_SAM3D_LOW_VRAM_THRESHOLD_GB)
_SAM3D_DEFAULT_IDLE_TIMEOUT_S = 60.0
_DILATE_K5 = np.ones((5, 5), dtype=np.uint8)

# Meta sam-3d-objects to_glb rotates canonical Z-up vertices to Y-up via: v_glb = v_zup @ _R_Z2Y (det=+1).
_R_Z2Y = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
# PyTorch3D camera (+X left, +Y up, +Z forward) <-> OpenCV camera (+X right, +Y down, +Z forward) (det=+1).
_S_P3D_TO_CV = np.diag([-1.0, -1.0, 1.0]).astype(np.float64)


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ReconstructionCancelledError("Single-view reconstruction cancelled")


def _quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to a (3, 3) proper rotation matrix (matching PyTorch3D)."""
    qv = np.asarray(q, dtype=np.float64).reshape(-1)
    if qv.size != 4:
        raise ValueError(f"Expected 4-element wxyz quaternion, got shape {qv.shape}")
    norm = float(np.linalg.norm(qv))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = qv / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _resolve_sam3d_paths() -> tuple[Optional[Path], Optional[Path], Optional[str]]:
    """Locate sam-3d-objects repo, checkpoint pipeline.yaml, and Python runner."""
    repo_env = os.environ.get("SAM3D_OBJECTS_DIR")
    repo_dir = Path(repo_env) if repo_env else (_REPO_ROOT / "third_party" / "sam-3d-objects")

    ckpt_env = os.environ.get("SAM3D_CHECKPOINT")
    ckpt_candidates: list[Path] = []
    if ckpt_env:
        ckpt_candidates.append(Path(ckpt_env))
    ckpt_candidates.extend(
        [
            repo_dir / "checkpoints" / "hf" / "pipeline.yaml",
            repo_dir / "checkpoints" / "hf" / "checkpoints" / "pipeline.yaml",
            _REPO_ROOT / "checkpoints" / "sam3d" / "pipeline.yaml",
        ]
    )
    ckpt_path = next((p for p in ckpt_candidates if p.is_file()), None)

    py_env = os.environ.get("SAM3D_PYTHON")
    py_runner: Optional[str] = None
    if py_env and Path(py_env).is_file():
        py_runner = py_env
    else:
        sibling_candidates: list[Path] = []
        exe_path = Path(sys.executable).resolve()
        if len(exe_path.parents) >= 3:
            # e.g. <conda_root>/envs/pipeline/bin/python -> <conda_root>/envs/sam3d/bin/python
            sibling_candidates.append(exe_path.parents[2] / "sam3d" / "bin" / "python")
        conda_prefix = os.environ.get("CONDA_PREFIX")
        if conda_prefix:
            sibling_candidates.append(Path(conda_prefix).resolve().parent / "sam3d" / "bin" / "python")
        found_sibling = next((p for p in sibling_candidates if p.is_file()), None)
        if found_sibling is not None:
            py_runner = str(found_sibling)
        else:
            try:
                import sam3d_objects  # noqa: F401

                py_runner = sys.executable
            except ImportError:
                py_runner = None

    return (repo_dir if repo_dir.is_dir() else None), ckpt_path, py_runner


def is_sam3d_available() -> bool:
    """Return True iff sam-3d-objects code, checkpoint, and runner are available."""
    repo_dir, ckpt_path, py_runner = _resolve_sam3d_paths()
    if ckpt_path is None or py_runner is None:
        return False
    if py_runner == sys.executable:
        return True
    return repo_dir is not None


def _build_sam3d_pointmap(
    depth: Optional[np.ndarray],
    mask: np.ndarray,
    K: Optional[np.ndarray],
    *,
    occ_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Build a metric (H, W, 3) float32 pointmap in PyTorch3D camera coords (-X_cv, -Y_cv, +Z_cv).

    Returns None when depth or K is absent or foreground depth has < 25 valid pixels so that
    SAM 3D Objects falls back to its internal MoGe monocular depth estimator.
    """
    if depth is None or K is None:
        return None
    d_raw = np.asarray(depth, dtype=np.float32)
    m_bool = np.asarray(mask) > 0
    if d_raw.ndim != 2 or d_raw.shape != m_bool.shape:
        return None
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        return None

    d_fg_clean, _ = clean_foreground_depth(
        d_raw,
        m_bool,
        occ_mask=occ_mask,
        depth_min=_DEPTH_MIN_M,
        depth_max=_DEPTH_MAX_M,
        erode_boundary=True,
    )
    if int((d_fg_clean > 0.0).sum()) < 25:
        d_fg_clean, _ = clean_foreground_depth(
            d_raw,
            m_bool,
            occ_mask=occ_mask,
            depth_min=_DEPTH_MIN_M,
            depth_max=_DEPTH_MAX_M,
            erode_boundary=False,
        )
    if int((d_fg_clean > 0.0).sum()) < 25:
        return None

    # 裁剪远景背景（如 3-5m 墙面）至前景深度邻域，防止 ObjectCentricSSI 尺度归一化被远景拉偏
    fg_z_vals = d_fg_clean[d_fg_clean > 0.0]
    z_fg_med = float(np.median(fg_z_vals))
    bg_z_min = max(_DEPTH_MIN_M, z_fg_med - 0.50)
    bg_z_max = min(_DEPTH_MAX_M, z_fg_med + 0.80)
    d_bg_clipped = np.where(
        np.isfinite(d_raw) & (d_raw >= bg_z_min) & (d_raw <= bg_z_max),
        d_raw,
        np.float32(0.0),
    )

    # Keep clean foreground depth inside mask and clipped local scene depth outside mask
    d_scene = np.where(m_bool, d_fg_clean, d_bg_clipped)
    valid = np.isfinite(d_scene) & (d_scene >= _DEPTH_MIN_M) & (d_scene <= _DEPTH_MAX_M)
    if int(valid.sum()) < 25:
        return None

    H, W = d_raw.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    z_f = np.where(valid, d_scene, np.float32(0.0))
    x_cv = (uu - np.float32(cx)) * z_f / np.float32(fx)
    y_cv = (vv - np.float32(cy)) * z_f / np.float32(fy)

    pm = np.stack([-x_cv, -y_cv, z_f], axis=-1).astype(np.float32)
    pm[~valid] = np.nan
    return pm


def _release_parent_cuda_cache() -> None:
    """Best-effort release of parent PyTorch CUDA caching allocator & LoFTR cache before spawning SAM 3D worker."""
    try:
        from .pose_estimator import clear_loftr_cache

        clear_loftr_cache()
    except Exception:
        pass
    gc.collect()
    if "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _build_sam3d_worker_env(py_runner: str) -> dict[str, str]:
    """Construct an isolated environment dict for the sam3d conda subprocess."""
    env = os.environ.copy()
    py_path = Path(py_runner).resolve()
    sam3d_prefix = str(py_path.parent.parent)
    env["CONDA_PREFIX"] = sam3d_prefix
    env["CUDA_HOME"] = sam3d_prefix
    env["PATH"] = f"{py_path.parent}:{env.get('PATH', '')}"
    env["LIDRA_SKIP_INIT"] = "true"
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("PYTHONPATH", None)
    return env


def _terminate_process_group(proc: subprocess.Popen[Any]) -> None:
    """Terminate subprocess and its entire process group cleanly."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


_SAM3D_WORKER_SCRIPT = r"""
import gc
import os
import sys
import time
import numpy as np
from PIL import Image
import torch
import trimesh

(
    repo_dir,
    ckpt_path,
    rgb_path,
    mask_path,
    pointmap_path,
    out_mesh_path,
    out_pose_path,
    seed_str,
    low_vram_thresh_str,
) = sys.argv[1:10]
seed = int(seed_str)
low_vram_thresh_gb = float(low_vram_thresh_str)

os.environ["LIDRA_SKIP_INIT"] = "true"
if "CONDA_PREFIX" in os.environ:
    os.environ.setdefault("CUDA_HOME", os.environ["CONDA_PREFIX"])
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

if repo_dir and repo_dir != "NONE":
    for p in (repo_dir, os.path.join(repo_dir, "notebook")):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

from hydra.utils import instantiate
from omegaconf import OmegaConf
import sam3d_objects  # noqa: F401
from inference import BLACKLIST_FILTERS, WHITELIST_FILTERS, check_hydra_safety

t_load0 = time.perf_counter()
config = OmegaConf.load(ckpt_path)
config.rendering_engine = "pytorch3d"
config.compile_model = False
config.workspace_dir = os.path.dirname(ckpt_path)
# Only mesh decoding is required (with full-360 FlexiCubes vertex colors).
config.slat_decoder_gs_config_path = None
config.slat_decoder_gs_ckpt_path = None
config.slat_decoder_gs_4_config_path = None
config.slat_decoder_gs_4_ckpt_path = None
config.decode_formats = ["mesh"]

has_pm = bool(pointmap_path and pointmap_path != "NONE" and os.path.isfile(pointmap_path))
if has_pm:
    # Skip loading MoGe when a metric RealSense RGB-D pointmap is supplied.
    config.depth_model = None

free_gb = 0.0
if torch.cuda.is_available():
    free_bytes, _total_bytes = torch.cuda.mem_get_info()
    free_gb = float(free_bytes) / 1e9
low_vram_staged = bool(torch.cuda.is_available() and free_gb < low_vram_thresh_gb)
if low_vram_staged:
    config.device = "cpu"

check_hydra_safety(config, WHITELIST_FILTERS, BLACKLIST_FILTERS)
# 缓存 instantiate 期间同一权重文件的重复 torch.load（消除上游 ss_generator/slat_generator 双倍 22.6GB 读盘）
_orig_torch_load = torch.load
_ckpt_load_cache = {}
def _cached_torch_load(f, *args, **kwargs):
    if isinstance(f, (str, os.PathLike)):
        key = (os.path.abspath(str(f)), str(kwargs.get("map_location", "cpu")))
        if key in _ckpt_load_cache:
            return _ckpt_load_cache[key]
        obj = _orig_torch_load(f, *args, **kwargs)
        _ckpt_load_cache[key] = obj
        return obj
    return _orig_torch_load(f, *args, **kwargs)
torch.load = _cached_torch_load
try:
    pipe = instantiate(config)
finally:
    torch.load = _orig_torch_load
    _ckpt_load_cache.clear()
    gc.collect()
t_load = float(time.perf_counter() - t_load0)

rgb = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
msk = np.array(Image.open(mask_path).convert("L")) > 0
rgba = np.concatenate([rgb[..., :3], (msk.astype(np.uint8) * 255)[..., None]], axis=-1)

pm_tensor = None
if has_pm:
    pm_np = np.load(pointmap_path).astype(np.float32)
    pm_tensor = torch.from_numpy(pm_np)

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

t_inf0 = time.perf_counter()
pipe.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
with pipe.device:
    if low_vram_staged and pipe.depth_model is not None and pm_tensor is None:
        pipe.depth_model.to(pipe.device)
    pointmap_dict = pipe.compute_pointmap(rgba, pm_tensor)
    if low_vram_staged and pipe.depth_model is not None:
        pipe.depth_model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    pointmap = pointmap_dict["pointmap"]
    ss_input_dict = pipe.preprocess_image(rgba, pipe.ss_preprocessor, pointmap=pointmap)
    slat_input_dict = pipe.preprocess_image(rgba, pipe.slat_preprocessor)
    torch.manual_seed(seed)

    # Stage 1: sparse structure + 6D layout pose prediction
    if low_vram_staged:
        pipe.models["ss_generator"].to(pipe.device)
        pipe.models["ss_decoder"].to(pipe.device)
        if pipe.condition_embedders.get("ss_condition_embedder") is not None:
            pipe.condition_embedders["ss_condition_embedder"].to(pipe.device)
    ss_return_dict = pipe.sample_sparse_structure(ss_input_dict, inference_steps=None)
    if low_vram_staged:
        pipe.models["ss_generator"].to("cpu")
        pipe.models["ss_decoder"].to("cpu")
        if pipe.condition_embedders.get("ss_condition_embedder") is not None:
            pipe.condition_embedders["ss_condition_embedder"].to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    ss_return_dict.update(
        pipe.pose_decoder(
            ss_return_dict,
            scene_scale=ss_input_dict.get("pointmap_scale", None),
            scene_shift=ss_input_dict.get("pointmap_shift", None),
        )
    )
    ss_return_dict["scale"] = ss_return_dict["scale"] * ss_return_dict["downsample_factor"]
    coords = ss_return_dict["coords"]
    rot_np = ss_return_dict["rotation"].detach().float().cpu().numpy().reshape(-1)
    trans_np = ss_return_dict["translation"].detach().float().cpu().numpy().reshape(-1)
    scale_np = ss_return_dict["scale"].detach().float().cpu().numpy().reshape(-1)
    del ss_input_dict, ss_return_dict, pointmap, pointmap_dict
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 2: structured latent sampling
    if low_vram_staged:
        pipe.models["slat_generator"].to(pipe.device)
        if pipe.condition_embedders.get("slat_condition_embedder") is not None:
            pipe.condition_embedders["slat_condition_embedder"].to(pipe.device)
    slat = pipe.sample_slat(slat_input_dict, coords, inference_steps=None)
    del slat_input_dict, coords
    if low_vram_staged:
        pipe.models["slat_generator"].to("cpu")
        if pipe.condition_embedders.get("slat_condition_embedder") is not None:
            pipe.condition_embedders["slat_condition_embedder"].to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Decode FlexiCubes mesh with full-360 vertex colors
    if low_vram_staged:
        pipe.models["slat_decoder_mesh"].to(pipe.device)
    outputs = pipe.decode_slat(slat, ["mesh"])
    mesh_res = outputs["mesh"][0]
    verts_zup = mesh_res.vertices.detach().float().cpu().numpy()
    faces_np = mesh_res.faces.detach().cpu().numpy()
    vcols_np = np.clip(mesh_res.vertex_attrs[:, :3].detach().float().cpu().numpy(), 0.0, 1.0)
    del outputs, mesh_res, slat
    if low_vram_staged:
        pipe.models["slat_decoder_mesh"].to("cpu")

t_infer = float(time.perf_counter() - t_inf0)
peak_vram_gb = (
    float(torch.cuda.max_memory_allocated()) / 1e9 if torch.cuda.is_available() else 0.0
)

# Rotate canonical Z-up to Y-up matching postprocessing_utils.to_glb
verts_glb = verts_zup @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
glb = trimesh.Trimesh(vertices=verts_glb, faces=faces_np, process=False)
glb.visual.vertex_colors = vcols_np
glb.export(out_mesh_path)

np.savez(
    out_pose_path,
    rotation=rot_np,
    translation=trans_np,
    scale=scale_np,
    used_rgbd_pointmap=np.array(has_pm, dtype=np.bool_),
    low_vram_staged=np.array(low_vram_staged, dtype=np.bool_),
    peak_vram_gb=np.array(peak_vram_gb, dtype=np.float64),
    sam3d_load_s=np.array(t_load, dtype=np.float64),
    sam3d_infer_s=np.array(t_infer, dtype=np.float64),
    sam3d_raw_verts=np.array(len(verts_glb), dtype=np.int64),
    sam3d_raw_faces=np.array(len(faces_np), dtype=np.int64),
)
"""


_DEFAULT_SAM3D_WORKER_SCRIPT = _SAM3D_WORKER_SCRIPT

_SAM3D_DAEMON_SCRIPT = r"""
import gc
import json
import os
import sys
import time
import numpy as np
from PIL import Image
import torch
import trimesh

# Reserve original fd 1 exclusively for JSON IPC; route all library stdout noise to stderr.
_proto_fd = os.dup(1)
os.dup2(2, 1)
_proto_out = os.fdopen(_proto_fd, "w", encoding="utf-8", buffering=1)

repo_dir, ckpt_path, low_vram_thresh_str, offload_idle_str, load_depth_model_str = sys.argv[1:6]
low_vram_thresh_gb = float(low_vram_thresh_str)
offload_idle = offload_idle_str.strip().lower() not in ("0", "false", "no")
load_depth_model = load_depth_model_str.strip().lower() in ("1", "true", "yes")

os.environ["LIDRA_SKIP_INIT"] = "true"
if "CONDA_PREFIX" in os.environ:
    os.environ.setdefault("CUDA_HOME", os.environ["CONDA_PREFIX"])
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

if repo_dir and repo_dir != "NONE":
    for p in (repo_dir, os.path.join(repo_dir, "notebook")):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

from hydra.utils import instantiate
from omegaconf import OmegaConf
import sam3d_objects  # noqa: F401
from inference import BLACKLIST_FILTERS, WHITELIST_FILTERS, check_hydra_safety


def _offload_all_to_cpu(pipe_obj):
    if getattr(pipe_obj, "depth_model", None) is not None:
        pipe_obj.depth_model.to("cpu")
    models = getattr(pipe_obj, "models", None)
    if models is not None:
        for k in ("ss_generator", "ss_decoder", "slat_generator", "slat_decoder_mesh"):
            if k in models and models[k] is not None:
                models[k].to("cpu")
    embedders = getattr(pipe_obj, "condition_embedders", None)
    if embedders is not None:
        for k in ("ss_condition_embedder", "slat_condition_embedder"):
            if k in embedders and embedders[k] is not None:
                embedders[k].to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


t_load0 = time.perf_counter()
config = OmegaConf.load(ckpt_path)
config.rendering_engine = "pytorch3d"
config.compile_model = False
config.workspace_dir = os.path.dirname(ckpt_path)
config.slat_decoder_gs_config_path = None
config.slat_decoder_gs_ckpt_path = None
config.slat_decoder_gs_4_config_path = None
config.slat_decoder_gs_4_ckpt_path = None
config.decode_formats = ["mesh"]
if not load_depth_model:
    config.depth_model = None
# Always instantiate on CPU when offload_idle is enabled so idle VRAM stays minimal
if offload_idle:
    config.device = "cpu"
else:
    free_gb_init = 0.0
    if torch.cuda.is_available():
        fb, _ = torch.cuda.mem_get_info()
        free_gb_init = float(fb) / 1e9
    if torch.cuda.is_available() and free_gb_init < low_vram_thresh_gb:
        config.device = "cpu"

check_hydra_safety(config, WHITELIST_FILTERS, BLACKLIST_FILTERS)
# 缓存 instantiate 期间重复权重读取（22.6 GB -> 11.3 GB，大幅缩短常驻子进程首次冷启动耗时）
_orig_torch_load = torch.load
_ckpt_load_cache = {}
def _cached_torch_load(f, *args, **kwargs):
    if isinstance(f, (str, os.PathLike)):
        key = (os.path.abspath(str(f)), str(kwargs.get("map_location", "cpu")))
        if key in _ckpt_load_cache:
            return _ckpt_load_cache[key]
        obj = _orig_torch_load(f, *args, **kwargs)
        _ckpt_load_cache[key] = obj
        return obj
    return _orig_torch_load(f, *args, **kwargs)
torch.load = _cached_torch_load
try:
    pipe = instantiate(config)
finally:
    torch.load = _orig_torch_load
    _ckpt_load_cache.clear()
    gc.collect()
init_load_s = float(time.perf_counter() - t_load0)
models_on_cpu = str(config.device) == "cpu"

def _move_all_to_gpu(pipe_obj, dev):
    models = getattr(pipe_obj, "models", None)
    if models is not None:
        for k in ("ss_generator", "ss_decoder", "slat_generator", "slat_decoder_mesh"):
            if k in models and models[k] is not None:
                models[k].to(dev)
    embedders = getattr(pipe_obj, "condition_embedders", None)
    if embedders is not None:
        for k in ("ss_condition_embedder", "slat_condition_embedder"):
            if k in embedders and embedders[k] is not None:
                embedders[k].to(dev)

_proto_out.write(json.dumps({"ready": True, "init_load_s": init_load_s}) + "\n")
first_req = True

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "shutdown":
        _offload_all_to_cpu(pipe)
        _proto_out.write(json.dumps({"ok": True, "shutdown": True}) + "\n")
        break

    try:
        rgb_path = req["rgb_path"]
        mask_path = req["mask_path"]
        pointmap_path = req.get("pointmap_path", "NONE")
        out_mesh_path = req["out_mesh_path"]
        out_pose_path = req["out_pose_path"]
        seed = int(req.get("seed", 42))

        has_pm = bool(pointmap_path and pointmap_path != "NONE" and os.path.isfile(pointmap_path))
        if (not has_pm) and getattr(pipe, "depth_model", None) is None:
            _proto_out.write(json.dumps({"ok": False, "error": "RELOAD_NEEDED_DEPTH_MODEL"}) + "\n")
            continue

        free_gb = 0.0
        own_reserved_gb = 0.0
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            free_gb = float(free_bytes) / 1e9
            own_reserved_gb = float(torch.cuda.memory_reserved()) / 1e9
        # 当主进程已完成 VRAM 卸载使有效空闲显存充足时，一次性迁入 GPU 全速运行（不做 3 阶段 CPU<->GPU 慢搬运）
        effective_free_gb = free_gb + own_reserved_gb
        low_vram_staged = bool(
            torch.cuda.is_available() and (effective_free_gb < low_vram_thresh_gb)
        )
        if low_vram_staged and not models_on_cpu:
            _offload_all_to_cpu(pipe)
            models_on_cpu = True
        elif (not low_vram_staged) and models_on_cpu and torch.cuda.is_available():
            _move_all_to_gpu(pipe, torch.device("cuda"))
            models_on_cpu = False

        rgb = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        msk = np.array(Image.open(mask_path).convert("L")) > 0
        rgba = np.concatenate([rgb[..., :3], (msk.astype(np.uint8) * 255)[..., None]], axis=-1)

        pm_tensor = None
        if has_pm:
            pm_np = np.load(pointmap_path).astype(np.float32)
            pm_tensor = torch.from_numpy(pm_np)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_inf0 = time.perf_counter()
        pipe.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with pipe.device:
            if getattr(pipe, "depth_model", None) is not None and pm_tensor is None:
                pipe.depth_model.to(pipe.device)
            pointmap_dict = pipe.compute_pointmap(rgba, pm_tensor)
            if getattr(pipe, "depth_model", None) is not None:
                pipe.depth_model.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()

            pointmap = pointmap_dict["pointmap"]
            ss_input_dict = pipe.preprocess_image(rgba, pipe.ss_preprocessor, pointmap=pointmap)
            slat_input_dict = pipe.preprocess_image(rgba, pipe.slat_preprocessor)
            torch.manual_seed(seed)

            if low_vram_staged:
                pipe.models["ss_generator"].to(pipe.device)
                pipe.models["ss_decoder"].to(pipe.device)
                if pipe.condition_embedders.get("ss_condition_embedder") is not None:
                    pipe.condition_embedders["ss_condition_embedder"].to(pipe.device)
            _s1_env = os.environ.get("SAM3D_STAGE1_STEPS", "").strip()
            _s1_steps = int(_s1_env) if _s1_env.isdigit() and int(_s1_env) > 0 else None
            ss_return_dict = pipe.sample_sparse_structure(ss_input_dict, inference_steps=_s1_steps)
            if low_vram_staged:
                pipe.models["ss_generator"].to("cpu")
                pipe.models["ss_decoder"].to("cpu")
                if pipe.condition_embedders.get("ss_condition_embedder") is not None:
                    pipe.condition_embedders["ss_condition_embedder"].to("cpu")
                gc.collect()
                torch.cuda.empty_cache()

            ss_return_dict.update(
                pipe.pose_decoder(
                    ss_return_dict,
                    scene_scale=ss_input_dict.get("pointmap_scale", None),
                    scene_shift=ss_input_dict.get("pointmap_shift", None),
                )
            )
            ss_return_dict["scale"] = ss_return_dict["scale"] * ss_return_dict["downsample_factor"]
            coords = ss_return_dict["coords"]
            rot_np = ss_return_dict["rotation"].detach().float().cpu().numpy().reshape(-1)
            trans_np = ss_return_dict["translation"].detach().float().cpu().numpy().reshape(-1)
            scale_np = ss_return_dict["scale"].detach().float().cpu().numpy().reshape(-1)
            del ss_input_dict, ss_return_dict, pointmap, pointmap_dict
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if low_vram_staged:
                pipe.models["slat_generator"].to(pipe.device)
                if pipe.condition_embedders.get("slat_condition_embedder") is not None:
                    pipe.condition_embedders["slat_condition_embedder"].to(pipe.device)
            _s2_env = os.environ.get("SAM3D_STAGE2_STEPS", "").strip()
            _s2_steps = int(_s2_env) if _s2_env.isdigit() and int(_s2_env) > 0 else None
            slat = pipe.sample_slat(slat_input_dict, coords, inference_steps=_s2_steps)
            del slat_input_dict, coords
            if low_vram_staged:
                pipe.models["slat_generator"].to("cpu")
                if pipe.condition_embedders.get("slat_condition_embedder") is not None:
                    pipe.condition_embedders["slat_condition_embedder"].to("cpu")
                gc.collect()
                torch.cuda.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()

            if low_vram_staged:
                pipe.models["slat_decoder_mesh"].to(pipe.device)
            outputs = pipe.decode_slat(slat, ["mesh"])
            mesh_res = outputs["mesh"][0]
            verts_zup = mesh_res.vertices.detach().float().cpu().numpy()
            faces_np = mesh_res.faces.detach().cpu().numpy()
            vcols_np = np.clip(mesh_res.vertex_attrs[:, :3].detach().float().cpu().numpy(), 0.0, 1.0)
            del outputs, mesh_res, slat
            if low_vram_staged or offload_idle:
                _offload_all_to_cpu(pipe)
                models_on_cpu = True

        t_infer = float(time.perf_counter() - t_inf0)
        peak_vram_gb = (
            float(torch.cuda.max_memory_allocated()) / 1e9 if torch.cuda.is_available() else 0.0
        )

        verts_glb = verts_zup @ np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32
        )
        if str(out_mesh_path).lower().endswith(".npz"):
            vc_u8_out = np.clip(np.round(vcols_np * 255.0), 0, 255).astype(np.uint8)
            np.savez(
                out_mesh_path,
                vertices=np.ascontiguousarray(verts_glb, dtype=np.float32),
                faces=np.ascontiguousarray(faces_np, dtype=np.int32),
                vertex_colors=np.ascontiguousarray(vc_u8_out, dtype=np.uint8),
            )
        else:
            glb = trimesh.Trimesh(vertices=verts_glb, faces=faces_np, process=False)
            glb.visual.vertex_colors = vcols_np
            glb.export(out_mesh_path)

        np.savez(
            out_pose_path,
            rotation=rot_np,
            translation=trans_np,
            scale=scale_np,
            used_rgbd_pointmap=np.array(has_pm, dtype=np.bool_),
            low_vram_staged=np.array(low_vram_staged, dtype=np.bool_),
            peak_vram_gb=np.array(peak_vram_gb, dtype=np.float64),
            sam3d_load_s=np.array(init_load_s if first_req else 0.0, dtype=np.float64),
            sam3d_infer_s=np.array(t_infer, dtype=np.float64),
            sam3d_raw_verts=np.array(len(verts_glb), dtype=np.int64),
            sam3d_raw_faces=np.array(len(faces_np), dtype=np.int64),
        )
        first_req = False
        _proto_out.write(json.dumps({"ok": True}) + "\n")
    except Exception as exc:
        if torch.cuda.is_available():
            try:
                _offload_all_to_cpu(pipe)
                models_on_cpu = True
            except Exception:
                pass
        _proto_out.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
"""


class _Sam3DPersistentWorker:
    """Optional persistent SAM 3D worker with idle auto-shutdown and CPU offload between calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._key: Optional[tuple[str, str, str, bool]] = None
        self._stderr_path: Optional[Path] = None
        self._stderr_fh: Optional[Any] = None
        self._idle_timer: Optional[threading.Timer] = None
        self._timer_gen: int = 0
        self._active_inferences: int = 0
        self._read_buf = bytearray()

    def _cancel_timer_locked(self) -> None:
        self._timer_gen += 1
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _on_idle_timer(self, expected_gen: int) -> None:
        with self._lock:
            if expected_gen != self._timer_gen or self._active_inferences > 0:
                return
            self._kill_locked()

    def _schedule_idle_shutdown_locked(self, idle_timeout_s: float) -> None:
        self._cancel_timer_locked()
        if idle_timeout_s <= 0.0:
            return
        gen = self._timer_gen
        timer = threading.Timer(idle_timeout_s, self._on_idle_timer, args=(gen,))
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _kill_locked(self) -> None:
        self._cancel_timer_locked()
        proc = self._proc
        self._proc = None
        self._key = None
        self._read_buf.clear()
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            _terminate_process_group(proc)
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except Exception:
                pass
            self._stderr_fh = None
        if self._stderr_path is not None:
            try:
                self._stderr_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._stderr_path = None

    def shutdown(self) -> None:
        """Synchronously terminate the persistent SAM 3D worker and release all VRAM/RAM."""
        with self._lock:
            self._kill_locked()

    def _read_line_cancellable(
        self,
        proc: subprocess.Popen[bytes],
        deadline: float,
        cancel_event: Optional[threading.Event],
    ) -> str:
        nl_idx = self._read_buf.find(b"\n")
        if nl_idx != -1:
            raw_line = bytes(self._read_buf[: nl_idx + 1])
            del self._read_buf[: nl_idx + 1]
            return raw_line.decode("utf-8", errors="replace")

        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise ReconstructionCancelledError("SAM 3D Objects inference cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError("SAM 3D persistent worker timed out")
            poller = select.poll()
            poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
            ready = poller.poll(max(1, int(min(0.1, remaining) * 1000.0)))
            if ready:
                chunk = os.read(fd, 4096)
                if not chunk:
                    if self._read_buf:
                        raw_line = bytes(self._read_buf)
                        self._read_buf.clear()
                        return raw_line.decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"SAM 3D persistent worker exited unexpectedly (rc={proc.poll()})"
                    )
                self._read_buf.extend(chunk)
                nl_idx = self._read_buf.find(b"\n")
                if nl_idx != -1:
                    raw_line = bytes(self._read_buf[: nl_idx + 1])
                    del self._read_buf[: nl_idx + 1]
                    return raw_line.decode("utf-8", errors="replace")
            elif proc.poll() is not None:
                while True:
                    r_fin = poller.poll(0)
                    if not r_fin:
                        break
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        break
                    self._read_buf.extend(chunk)
                if self._read_buf:
                    nl_idx = self._read_buf.find(b"\n")
                    if nl_idx != -1:
                        raw_line = bytes(self._read_buf[: nl_idx + 1])
                        del self._read_buf[: nl_idx + 1]
                        return raw_line.decode("utf-8", errors="replace")
                    raw_line = bytes(self._read_buf)
                    self._read_buf.clear()
                    return raw_line.decode("utf-8", errors="replace")
                raise RuntimeError(f"SAM 3D persistent worker exited with rc={proc.returncode}")

    def _ensure_started_locked(
        self,
        repo_dir: Optional[Path],
        ckpt_path: Path,
        py_runner: str,
        load_depth_model: bool,
        deadline: float,
        cancel_event: Optional[threading.Event],
    ) -> subprocess.Popen[bytes]:
        key = (str(repo_dir) if repo_dir is not None else "NONE", str(ckpt_path), py_runner, bool(load_depth_model))
        if self._proc is not None and self._proc.poll() is None and self._key == key:
            return self._proc
        if self._proc is not None and self._proc.poll() is None and self._key is not None:
            # Reuse existing worker if it already has depth_model loaded and we don't need it
            if self._key[:3] == key[:3] and self._key[3] and (not load_depth_model):
                return self._proc

        self._kill_locked()
        offload_idle = os.environ.get("SAM3D_WORKER_OFFLOAD_IDLE", "1")
        try:
            fd_err, err_name = tempfile.mkstemp(prefix="sam3d_daemon_", suffix=".log")
            self._stderr_path = Path(err_name)
            self._stderr_fh = os.fdopen(fd_err, "w", encoding="utf-8")

            cmd = [
                py_runner,
                "-c",
                _SAM3D_DAEMON_SCRIPT,
                key[0],
                key[1],
                str(float(_SAM3D_LOW_VRAM_THRESHOLD_GB)),
                str(offload_idle),
                "1" if load_depth_model else "0",
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_fh,
                env=_build_sam3d_worker_env(py_runner),
                bufsize=0,
                start_new_session=True,
            )
            self._proc = proc
            self._key = key
            ready_line = self._read_line_cancellable(proc, deadline, cancel_event)
            msg = json.loads(ready_line)
            if not msg.get("ready"):
                raise RuntimeError(f"SAM 3D persistent worker failed handshake: {msg}")
        except ReconstructionCancelledError:
            self._kill_locked()
            raise
        except BaseException as exc_start:
            err_tail = ""
            if self._stderr_path is not None and self._stderr_path.is_file():
                try:
                    err_tail = self._stderr_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                except Exception:
                    err_tail = ""
            self._kill_locked()
            if err_tail and isinstance(exc_start, Exception):
                raise RuntimeError(f"SAM 3D persistent worker startup failed ({exc_start}): {err_tail}") from exc_start
            raise
        return proc

    def infer(
        self,
        repo_dir: Optional[Path],
        ckpt_path: Path,
        py_runner: str,
        req: dict[str, Any],
        *,
        need_depth_model: bool,
        timeout_s: float,
        cancel_event: Optional[threading.Event],
    ) -> None:
        idle_timeout_s = float(
            os.environ.get("SAM3D_WORKER_IDLE_TIMEOUT_S", str(_SAM3D_DEFAULT_IDLE_TIMEOUT_S))
        )
        with self._lock:
            self._active_inferences += 1
            self._cancel_timer_locked()
            deadline = time.monotonic() + float(timeout_s)
            force_depth_reload = False
            try:
                for attempt in range(2):
                    was_reused = (self._proc is not None and self._proc.poll() is None)
                    proc = self._ensure_started_locked(
                        repo_dir,
                        ckpt_path,
                        py_runner,
                        load_depth_model=bool(need_depth_model or force_depth_reload),
                        deadline=deadline,
                        cancel_event=cancel_event,
                    )
                    try:
                        assert proc.stdin is not None
                        proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
                        proc.stdin.flush()
                        resp_line = self._read_line_cancellable(proc, deadline, cancel_event)
                        resp = json.loads(resp_line)
                    except ReconstructionCancelledError:
                        self._kill_locked()
                        raise
                    except Exception as exc:
                        err_tail = ""
                        if self._stderr_path is not None and self._stderr_path.is_file():
                            err_tail = self._stderr_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                        self._kill_locked()
                        if was_reused and attempt == 0 and isinstance(exc, (BrokenPipeError, ConnectionResetError, RuntimeError)):
                            logger.warning("Reused SAM 3D persistent worker died (%s); restarting once...", exc)
                            continue
                        raise RuntimeError(f"SAM 3D persistent worker failed ({exc}): {err_tail}") from exc
                    except BaseException:
                        self._kill_locked()
                        raise

                    if resp.get("ok"):
                        return
                    if resp.get("error") == "RELOAD_NEEDED_DEPTH_MODEL" and attempt == 0:
                        force_depth_reload = True
                        self._kill_locked()
                        continue
                    raise RuntimeError(f"SAM 3D Objects inference failed: {resp.get('error', 'unknown error')}")
            finally:
                self._active_inferences = max(0, self._active_inferences - 1)
                if (
                    self._active_inferences == 0
                    and self._proc is not None
                    and self._proc.poll() is None
                    and self._idle_timer is None
                ):
                    self._schedule_idle_shutdown_locked(idle_timeout_s)


_S3D_SIBLING_NAME = (
    "model_free.sam3d_reconstructor"
    if __name__ == "src.model_free.sam3d_reconstructor"
    else ("src.model_free.sam3d_reconstructor" if __name__ == "model_free.sam3d_reconstructor" else None)
)
_S3D_SIBLING_MOD = sys.modules.get(_S3D_SIBLING_NAME) if _S3D_SIBLING_NAME else None
if _S3D_SIBLING_MOD is not None and hasattr(_S3D_SIBLING_MOD, "_SAM3D_PERSISTENT_WORKER"):
    _SAM3D_PERSISTENT_WORKER = _S3D_SIBLING_MOD._SAM3D_PERSISTENT_WORKER
else:
    _SAM3D_PERSISTENT_WORKER = _Sam3DPersistentWorker()
    atexit.register(_SAM3D_PERSISTENT_WORKER.shutdown)


def shutdown_sam3d_worker() -> None:
    """Cleanly stop any resident SAM 3D persistent worker daemon and free its VRAM/RAM."""
    _SAM3D_PERSISTENT_WORKER.shutdown()


def _use_persistent_sam3d_worker(persistent_worker: Optional[bool]) -> bool:
    if _SAM3D_WORKER_SCRIPT != _DEFAULT_SAM3D_WORKER_SCRIPT:
        return False
    if persistent_worker is not None:
        return bool(persistent_worker)
    default_flag = "1" if DEFAULT_SAM3D_PERSISTENT_WORKER else "0"
    return os.environ.get("SAM3D_PERSISTENT_WORKER", default_flag).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _run_sam3d_inference(
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    depth: Optional[np.ndarray] = None,
    K: Optional[np.ndarray] = None,
    occ_mask: Optional[np.ndarray] = None,
    seed: int = 42,
    timeout_s: float = _SAM3D_DEFAULT_TIMEOUT_S,
    cancel_event: Optional[threading.Event] = None,
    persistent_worker: Optional[bool] = None,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Invoke Meta SAM 3D Objects in its isolated conda env to predict a 360° mesh + 6D layout pose."""
    _check_cancel(cancel_event)
    repo_dir, ckpt_path, py_runner = _resolve_sam3d_paths()
    if ckpt_path is None or py_runner is None:
        raise RuntimeError(
            "SAM 3D Objects requested, but sam-3d-objects or its checkpoint was not found. "
            "facebook/sam-3d-objects is manually gated on HuggingFace: request access, "
            "clone https://github.com/facebookresearch/sam-3d-objects to third_party/sam-3d-objects "
            "in an isolated conda env (e.g. $CONDA_PREFIX/../sam3d), and download weights to "
            "third_party/sam-3d-objects/checkpoints/hf/pipeline.yaml (or set SAM3D_CHECKPOINT / SAM3D_PYTHON)."
        )

    _release_parent_cuda_cache()
    use_daemon = _use_persistent_sam3d_worker(persistent_worker)

    with tempfile.TemporaryDirectory(prefix="sam3d_worker_") as tmp:
        tmp_dir = Path(tmp)
        rgb_path = tmp_dir / "rgb.png"
        mask_path = tmp_dir / "mask.png"
        pm_path = tmp_dir / "pointmap.npy"
        out_mesh_path = tmp_dir / ("sam3d_out.npz" if use_daemon else "sam3d_out.glb")
        out_pose_path = tmp_dir / "sam3d_pose.npz"
        stdout_path = tmp_dir / "stdout.log"
        stderr_path = tmp_dir / "stderr.log"

        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(rgb_path)
        Image.fromarray(((np.asarray(mask) > 0).astype(np.uint8) * 255)).save(mask_path)

        pm_arr = _build_sam3d_pointmap(depth, mask, K, occ_mask=occ_mask)
        pm_arg = "NONE"
        if pm_arr is not None:
            np.save(pm_path, pm_arr)
            pm_arg = str(pm_path)

        # 释放父进程 PyTorch 缓存池未占用显存，确保 SAM 3D 子进程可见真实可用 VRAM 避免误触 staged CPU 换出
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        if use_daemon:
            _SAM3D_PERSISTENT_WORKER.infer(
                repo_dir,
                ckpt_path,
                py_runner,
                {
                    "rgb_path": str(rgb_path),
                    "mask_path": str(mask_path),
                    "pointmap_path": pm_arg,
                    "out_mesh_path": str(out_mesh_path),
                    "out_pose_path": str(out_pose_path),
                    "seed": int(seed),
                },
                need_depth_model=(pm_arr is None),
                timeout_s=float(timeout_s),
                cancel_event=cancel_event,
            )
            _check_cancel(cancel_event)
            if not out_mesh_path.is_file():
                raise RuntimeError("SAM 3D persistent worker finished without producing output mesh")
        else:
            cmd = [
                py_runner,
                "-c",
                _SAM3D_WORKER_SCRIPT,
                str(repo_dir) if repo_dir is not None else "NONE",
                str(ckpt_path),
                str(rgb_path),
                str(mask_path),
                pm_arg,
                str(out_mesh_path),
                str(out_pose_path),
                str(int(seed)),
                str(float(_SAM3D_LOW_VRAM_THRESHOLD_GB)),
            ]
            env = _build_sam3d_worker_env(py_runner)
            deadline = time.monotonic() + float(timeout_s)

            with open(stdout_path, "w", encoding="utf-8") as f_out, open(
                stderr_path, "w", encoding="utf-8"
            ) as f_err:
                proc = subprocess.Popen(
                    cmd,
                    stdout=f_out,
                    stderr=f_err,
                    env=env,
                    start_new_session=True,
                )
                try:
                    while True:
                        rc = proc.poll()
                        if rc is not None:
                            break
                        if cancel_event is not None and cancel_event.is_set():
                            _terminate_process_group(proc)
                            raise ReconstructionCancelledError("SAM 3D Objects inference cancelled")
                        if time.monotonic() >= deadline:
                            _terminate_process_group(proc)
                            err_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                            raise RuntimeError(
                                f"SAM 3D Objects inference timed out after {timeout_s:.0f}s: {err_tail}"
                            )
                        time.sleep(0.1)
                except BaseException:
                    _terminate_process_group(proc)
                    raise

            _check_cancel(cancel_event)
            err_text = stderr_path.read_text(encoding="utf-8", errors="replace")
            if proc.returncode != 0 or not out_mesh_path.is_file():
                raise RuntimeError(
                    f"SAM 3D Objects inference failed (rc={proc.returncode}): {err_text[-1200:]}"
                )

        if str(out_mesh_path).lower().endswith(".npz"):
            with np.load(out_mesh_path) as mdata:
                v_np = np.asarray(mdata["vertices"], dtype=np.float32)
                f_np = np.asarray(mdata["faces"], dtype=np.int64)
                loaded = trimesh.Trimesh(vertices=v_np, faces=f_np, process=False)
                if "vertex_colors" in mdata:
                    vc_raw = np.asarray(mdata["vertex_colors"])
                    if vc_raw.ndim == 2 and len(vc_raw) == len(v_np):
                        if vc_raw.dtype == np.uint8:
                            vc_u8 = vc_raw[:, :3]
                        else:
                            vc_f = vc_raw.astype(np.float32)
                            vc_u8 = np.clip(np.round(vc_f[:, :3] * 255.0), 0, 255).astype(np.uint8)
                        vc_rgba = np.concatenate([vc_u8, np.full((len(v_np), 1), 255, dtype=np.uint8)], axis=1)
                        loaded.visual.vertex_colors = vc_rgba
        else:
            loaded = trimesh.load(str(out_mesh_path), force="mesh")
        if not isinstance(loaded, trimesh.Trimesh) or len(loaded.vertices) == 0:
            raise RuntimeError("SAM 3D Objects produced an empty mesh")

        meta: dict[str, Any] = {"sam3d_persistent_worker": bool(use_daemon)}
        if out_pose_path.is_file():
            with np.load(out_pose_path) as data:
                meta["rotation"] = np.asarray(data["rotation"], dtype=np.float64).reshape(4)
                meta["translation"] = np.asarray(data["translation"], dtype=np.float64).reshape(3)
                meta["scale"] = np.asarray(data["scale"], dtype=np.float64).reshape(3)
                meta["sam3d_used_rgbd_pointmap"] = bool(data["used_rgbd_pointmap"])
                meta["sam3d_low_vram_staged"] = bool(data["low_vram_staged"])
                meta["sam3d_peak_vram_gb"] = float(data["peak_vram_gb"])
                meta["sam3d_load_s"] = float(data["sam3d_load_s"])
                meta["sam3d_infer_s"] = float(data["sam3d_infer_s"])
                meta["sam3d_raw_verts"] = int(data["sam3d_raw_verts"])
                meta["sam3d_raw_faces"] = int(data["sam3d_raw_faces"])
        return loaded, meta


def _pca_axes_so3(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return centroid, right-handed PCA basis U (cols, det=+1), and std extents."""
    p = np.asarray(pts, dtype=np.float64)
    center = p.mean(axis=0)
    centered = p - center[None, :]
    cov = np.cov(centered, rowvar=False) if len(p) >= 3 else np.eye(3)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 1e-10)
    U = eigvecs[:, order]
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1.0
    stds = np.sqrt(eigvals)
    return center, U, stds


def _sam3d_pose_to_cv_sim3(
    c_mesh: np.ndarray,
    sam3d_pose: dict[str, Any],
) -> Optional[tuple[float, np.ndarray, np.ndarray]]:
    """Convert SAM 3D predicted (rotation, translation, scale) into OpenCV cam Sim(3) on centered GLB verts.

    Maps centered Y-up GLB vertices v_c = v_glb - c_mesh via:
        v_cv = (v_c * s) @ R.T + t
    which equals:
        v_zup = v_glb @ _R_Z2Y.T
        v_p3d = (v_zup * scale) @ R_l2c + translation
        v_cv  = v_p3d @ _S_P3D_TO_CV
    """
    if not sam3d_pose:
        return None
    rot = sam3d_pose.get("rotation")
    trans = sam3d_pose.get("translation")
    scale = sam3d_pose.get("scale")
    if rot is None or trans is None or scale is None:
        return None

    rot_arr = np.asarray(rot, dtype=np.float64).reshape(-1)
    trans_arr = np.asarray(trans, dtype=np.float64).reshape(-1)
    scale_arr = np.asarray(scale, dtype=np.float64).reshape(-1)
    if rot_arr.size != 4 or trans_arr.size != 3 or scale_arr.size not in (1, 3):
        return None
    if not (
        np.all(np.isfinite(rot_arr))
        and np.all(np.isfinite(trans_arr))
        and np.all(np.isfinite(scale_arr))
    ):
        return None

    s_pred = float(np.mean(scale_arr))
    if s_pred <= 1e-5 or s_pred > 100.0:
        return None

    R_l2c = _quat_wxyz_to_matrix(rot_arr)
    # Row-vector combined rotation: v_glb @ (_R_Z2Y.T @ R_l2c @ _S_P3D_TO_CV)
    M_row = _R_Z2Y.T @ R_l2c @ _S_P3D_TO_CV
    # Ensure exact SO(3) via SVD
    U, _, Vt = np.linalg.svd(M_row)
    M_row = U @ Vt
    if np.linalg.det(M_row) < 0:
        U[:, -1] *= -1.0
        M_row = U @ Vt

    R_cv = M_row.T  # Column-vector rotation so v @ R_cv.T == v @ M_row
    t_cv = (c_mesh * s_pred) @ M_row + trans_arr @ _S_P3D_TO_CV
    if not np.all(np.isfinite(t_cv)) or float(t_cv[2]) <= _DEPTH_MIN_M * 0.5:
        return None
    return s_pred, R_cv, t_cv


def _score_sim3_candidate(
    v_sample: np.ndarray,
    v_tree_unit: cKDTree,
    pts_obs_sub: np.ndarray,
    m_clean: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    H: int,
    W: int,
    s_cand: float,
    R_cand: np.ndarray,
    t_cand: np.ndarray,
    *,
    occ_mask_b: Optional[np.ndarray] = None,
    rast_ctx: Optional[dict[str, Any]] = None,
) -> tuple[float, float, float]:
    """Return (score, chamfer_o2m, sil_iou) for a candidate Sim(3) transform.

    使用真实三角形光栅化（GPU nvdiffrast 半分辨率优先，CPU 自适应填洞兜底）计算轮廓 IoU，
    彻底消除 2000 稀疏点投影在大物体上误算低 IoU 并退化为 24-way PCA 的 Bug；同时排除手部遮挡区域。
    """
    pts_in_canon = ((pts_obs_sub - t_cand[None, :]) @ R_cand) / max(s_cand, 1e-8)
    dists_unit, _ = v_tree_unit.query(pts_in_canon)
    chamfer_o2m = float(np.mean(dists_unit)) * s_cand

    iou = None
    if rast_ctx is not None:
        try:
            import nvdiffrast.torch as dr
            import torch

            device = rast_ctx["device"]
            v_all = rast_ctx["v_all"]
            faces_t = rast_ctx["faces_t"]
            proj_gl = rast_ctx["proj_gl"]
            ones_v = rast_ctx["ones_v"]
            Hs, Ws = rast_ctx["Hs"], rast_ctx["Ws"]
            m_s = rast_ctx["m_s"]
            not_occ_s = rast_ctx["not_occ_s"]
            R_t = torch.as_tensor(R_cand, dtype=torch.float32, device=device)
            t_t = torch.as_tensor(t_cand, dtype=torch.float32, device=device)
            with torch.no_grad():
                vc = (v_all * float(s_cand)) @ R_t.T + t_t.unsqueeze(0)
                vh = torch.cat([vc, ones_v], dim=-1)
                pc = (vh @ proj_gl.T).unsqueeze(0).contiguous()
                ro, _ = dr.rasterize(rast_ctx["glctx"], pc, faces_t, resolution=[Hs, Ws])
                fg_r = torch.flip(ro[0, ..., -1] > 0, dims=[0]) & not_occ_s
                uni = (m_s | fg_r).sum()
                iou = float((m_s & fg_r).sum().item() / max(int(uni.item()), 1)) if int(uni.item()) > 0 else 0.0
        except Exception:
            iou = None

    if iou is None:
        v_cam = (v_sample * s_cand) @ R_cand.T + t_cand[None, :]
        z_v = v_cam[:, 2]
        in_f = z_v >= _DEPTH_MIN_M
        if not np.any(in_f):
            return float("inf"), chamfer_o2m, 0.0
        u_p = np.round(fx * v_cam[in_f, 0] / z_v[in_f] + cx).astype(np.int64)
        v_p = np.round(fy * v_cam[in_f, 1] / z_v[in_f] + cy).astype(np.int64)
        in_b = (u_p >= 0) & (u_p < W) & (v_p >= 0) & (v_p < H)
        if not np.any(in_b):
            return float("inf"), chamfer_o2m, 0.0
        u_valid = u_p[in_b]
        v_valid = v_p[in_b]
        sil = np.zeros((H, W), dtype=np.uint8)
        sil[v_valid, u_valid] = 1
        # 自适应核半径：根据投影面积相对点数计算填缝半径，并做闭运算防止大近距物体筛孔失真
        bw = max(1, int(u_valid.max()) - int(u_valid.min()) + 1)
        bh = max(1, int(v_valid.max()) - int(v_valid.min()) + 1)
        est_spacing = int(np.clip(np.ceil(np.sqrt((bw * bh) / max(len(u_valid), 1))) + 1, 3, 15))
        if est_spacing % 2 == 0:
            est_spacing += 1
        k_dil = np.ones((est_spacing, est_spacing), dtype=np.uint8)
        pad = est_spacing // 2 + 1
        y0 = max(0, int(v_valid.min()) - pad)
        y1 = min(H, int(v_valid.max()) + pad + 1)
        x0 = max(0, int(u_valid.min()) - pad)
        x1 = min(W, int(u_valid.max()) + pad + 1)
        sil[y0:y1, x0:x1] = cv2.morphologyEx(
            cv2.dilate(sil[y0:y1, x0:x1], k_dil, iterations=1),
            cv2.MORPH_CLOSE,
            k_dil,
        )
        sil_b = sil > 0
        if occ_mask_b is not None:
            sil_b = sil_b & (~occ_mask_b)
        union = int(np.logical_or(m_clean, sil_b).sum())
        iou = float(np.logical_and(m_clean, sil_b).sum()) / float(union) if union > 0 else 0.0

    score = chamfer_o2m - 0.15 * iou
    return score, chamfer_o2m, iou


def align_canonical_mesh_sim3(
    canon_mesh: trimesh.Trimesh,
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    *,
    occ_mask: Optional[np.ndarray] = None,
    sam3d_pose: Optional[dict[str, Any]] = None,
    refine_steps: int = 80,
    znear: float = 0.005,
    zfar: float = 10.0,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[trimesh.Trimesh, np.ndarray, dict[str, Any]]:
    """Align a canonical mesh into frame-0 metric camera coordinates via Sim(3), then center to ob frame.

    When `sam3d_pose` (rotation, translation, scale from Meta SAM 3D Objects) is supplied, it
    initializes orientation and metric pose directly in OpenCV camera coordinates before
    differentiable nvdiffrast silhouette + depth Sim(3) refinement. Otherwise (or if SAM 3D's
    initial silhouette overlap is poor), it searches all 24 proper octahedral PCA alignments.

    Returns:
        mesh_ob: trimesh.Trimesh in anchor-centered object coordinates (meters)
        cam_in_ob: (4, 4) float64 OpenCV camera-in-object pose [[I, -c], [0, 1]]
        align_info: diagnostic dict (sim3_scale, sim3_sil_iou, n_valid_depth, sam3d_pose_init_used)
    """
    _check_cancel(cancel_event)
    verts_raw = np.asarray(canon_mesh.vertices, dtype=np.float64)
    faces_raw = np.asarray(canon_mesh.faces, dtype=np.int64)
    if len(verts_raw) == 0 or len(faces_raw) == 0:
        raise ValueError("Canonical mesh is empty")

    H, W = np.asarray(mask).shape[:2]
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    d_clean, m_clean = clean_foreground_depth(
        depth,
        mask,
        occ_mask=occ_mask,
        depth_min=_DEPTH_MIN_M,
        depth_max=_DEPTH_MAX_M,
        erode_boundary=True,
    )
    valid_d = d_clean > 0.0
    n_valid = int(valid_d.sum())

    c_mesh, U_mesh, _std_mesh = _pca_axes_so3(verts_raw)
    verts_centered = verts_raw - c_mesh[None, :]
    mesh_max_span = max(float(np.max(canon_mesh.extents)), 1e-6)
    sam3d_sim3 = _sam3d_pose_to_cv_sim3(c_mesh, sam3d_pose) if sam3d_pose else None

    if n_valid < 25:
        logger.warning(
            "Single-view depth has only %d valid foreground pixels (<25); using 0.15m nominal extent prior at z=0.60m",
            n_valid,
        )
        ys, xs = np.nonzero(m_clean if np.any(m_clean) else (np.asarray(mask) > 0))
        if len(xs) == 0:
            raise ValueError("Single-view mask is empty")
        u_c = float(xs.mean())
        v_c = float(ys.mean())
        z_prior = 0.60
        c_cam = np.array(
            [
                (u_c - K_arr[0, 2]) * z_prior / K_arr[0, 0],
                (v_c - K_arr[1, 2]) * z_prior / K_arr[1, 1],
                z_prior,
            ],
            dtype=np.float64,
        )
        R_prior = sam3d_sim3[1] if sam3d_sim3 is not None else np.eye(3, dtype=np.float64)
        s_init = 0.15 / mesh_max_span
        verts_cam = (verts_centered * s_init) @ R_prior.T + c_cam[None, :]
        c_ob = 0.5 * (verts_cam.min(axis=0) + verts_cam.max(axis=0))
        verts_ob = verts_cam - c_ob[None, :]
        cam_in_ob = np.eye(4, dtype=np.float64)
        cam_in_ob[:3, 3] = -c_ob
        mesh_ob = canon_mesh.copy()
        mesh_ob.vertices = verts_ob
        return mesh_ob, cam_in_ob, {
            "sim3_scale": float(s_init),
            "n_valid_depth": n_valid,
            "sim3_sil_iou": 0.0,
            "sam3d_pose_init_used": bool(sam3d_sim3 is not None),
            "used_nominal_prior": True,
        }

    # Back-project observed metric foreground points in OpenCV camera frame
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
    vv, uu = np.nonzero(valid_d)
    z_pts = d_clean[vv, uu].astype(np.float64)
    pts_obs = np.stack(
        [(uu - cx) * z_pts / fx, (vv - cy) * z_pts / fy, z_pts],
        axis=-1,
    )
    if len(pts_obs) > 4000:
        step = max(1, len(pts_obs) // 4000)
        pts_obs_sub = pts_obs[::step]
    else:
        pts_obs_sub = pts_obs

    c_obs, U_obs, _std_obs = _pca_axes_so3(pts_obs_sub)
    obs_p02 = np.percentile(pts_obs_sub, 2.0, axis=0)
    obs_p98 = np.percentile(pts_obs_sub, 98.0, axis=0)
    obs_xy_span = max(float(np.linalg.norm(obs_p98[:2] - obs_p02[:2])), 1e-4)
    z_front_obs = float(np.median(pts_obs_sub[:, 2]))

    if len(verts_centered) > 2000:
        idx_sample = np.linspace(0, len(verts_centered) - 1, 2000).astype(int)
        v_sample = verts_centered[idx_sample]
    else:
        v_sample = verts_centered
    v_tree_unit = cKDTree(v_sample)

    occ_mask_b = (np.asarray(occ_mask) > 0) if occ_mask is not None else None
    m_sil_full = np.asarray(mask) > 0
    if occ_mask_b is not None:
        m_sil_eval = m_sil_full & (~occ_mask_b)
    else:
        m_sil_eval = m_sil_full
    if not np.any(m_sil_eval):
        m_sil_eval = m_clean

    # 可选 GPU 半分辨率光栅化器，用于精确评估初始候选轮廓 IoU（消除稀疏点筛孔）
    rast_ctx: Optional[dict[str, Any]] = None
    try:
        import nvdiffrast.torch as dr
        import torch

        if torch.cuda.is_available():
            dev_r = torch.device("cuda")
            scale_r = 0.5 if max(H, W) >= 320 else 1.0
            Hs = max(32, int(round(H * scale_r)))
            Ws = max(32, int(round(W * scale_r)))
            K_s = K_arr.astype(np.float32).copy()
            K_s[0, 0] *= float(Ws) / float(W)
            K_s[0, 2] *= float(Ws) / float(W)
            K_s[1, 1] *= float(Hs) / float(H)
            K_s[1, 2] *= float(Hs) / float(H)
            glcam_r = torch.as_tensor(_GLCAM_IN_CVCAM, device=dev_r)
            proj_r = torch.as_tensor(
                _projection_matrix_from_intrinsics_ydown(K_s, Hs, Ws, znear=znear, zfar=zfar),
                device=dev_r,
            )
            m_s_np = cv2.resize(m_sil_eval.astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0
            not_occ_np = (
                cv2.resize((~occ_mask_b).astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0
                if occ_mask_b is not None
                else np.ones((Hs, Ws), dtype=bool)
            )
            rast_ctx = {
                "device": dev_r,
                "glctx": _get_glctx(dev_r),
                "v_all": torch.as_tensor(verts_centered, dtype=torch.float32, device=dev_r),
                "faces_t": torch.as_tensor(faces_raw.astype(np.int32), device=dev_r).contiguous(),
                "proj_gl": proj_r @ glcam_r,
                "ones_v": torch.ones((len(verts_centered), 1), dtype=torch.float32, device=dev_r),
                "Hs": Hs,
                "Ws": Ws,
                "m_s": torch.as_tensor(m_s_np, device=dev_r),
                "not_occ_s": torch.as_tensor(not_occ_np, device=dev_r),
            }
    except Exception:
        rast_ctx = None

    def _front_half_z_median(v_rot_arr: np.ndarray) -> float:
        zs = v_rot_arr[:, 2]
        z_mid = float(np.median(zs))
        front = zs[zs <= z_mid]
        return float(np.median(front)) if front.size > 0 else z_mid

    best_score = float("inf")
    best_iou_init = 0.0
    best_R = np.eye(3, dtype=np.float64)
    best_t = c_obs.copy()
    best_s = obs_xy_span / mesh_max_span
    sam3d_pose_init_used = False

    # 1. Try SAM 3D predicted 6D orientation + metric pose first (preserves true front/back orientation!)
    if sam3d_sim3 is not None:
        s_pred, R_pred, t_pred = sam3d_sim3
        cand_list: list[tuple[float, np.ndarray, np.ndarray]] = [(s_pred, R_pred, t_pred)]

        v_rot_unit = v_sample @ R_pred.T
        rot_p02 = np.percentile(v_rot_unit, 2.0, axis=0)
        rot_p98 = np.percentile(v_rot_unit, 98.0, axis=0)
        rot_xy_span = max(float(np.linalg.norm(rot_p98[:2] - rot_p02[:2])), 1e-6)
        s_reanchor = float(np.clip(obs_xy_span / rot_xy_span, 1e-3, 50.0))
        v_rot_re = v_rot_unit * s_reanchor
        z_front_mesh = _front_half_z_median(v_rot_re)
        t_reanchor = np.array([c_obs[0], c_obs[1], z_front_obs - z_front_mesh], dtype=np.float64)
        cand_list.append((s_reanchor, R_pred, t_reanchor))

        for s_c, R_c, t_c in cand_list:
            sc, _cd, iou_c = _score_sim3_candidate(
                v_sample, v_tree_unit, pts_obs_sub, m_sil_eval, fx, fy, cx, cy, H, W, s_c, R_c, t_c,
                occ_mask_b=occ_mask_b, rast_ctx=rast_ctx,
            )
            if sc < best_score:
                best_score = sc
                best_iou_init = iou_c
                best_s = s_c
                best_R = R_c
                best_t = t_c
                sam3d_pose_init_used = True

    # 2. Fallback to 24 proper octahedral PCA alignments if no SAM 3D pose or genuinely poor IoU
    if (not sam3d_pose_init_used) or best_iou_init < 0.45:
        octahedral_mats: list[np.ndarray] = []
        for perm in permutations((0, 1, 2)):
            P = np.zeros((3, 3), dtype=np.float64)
            for row_i, col_i in enumerate(perm):
                P[row_i, col_i] = 1.0
            for s0 in (-1.0, 1.0):
                for s1 in (-1.0, 1.0):
                    for s2 in (-1.0, 1.0):
                        M_oct = P * np.array([s0, s1, s2])[None, :]
                        if np.linalg.det(M_oct) > 0:
                            octahedral_mats.append(M_oct)

        for D_oct in octahedral_mats:
            _check_cancel(cancel_event)
            R_cand = U_obs @ D_oct @ U_mesh.T
            if np.linalg.det(R_cand) < 0:
                continue
            v_rot_unit = v_sample @ R_cand.T
            rot_p02 = np.percentile(v_rot_unit, 2.0, axis=0)
            rot_p98 = np.percentile(v_rot_unit, 98.0, axis=0)
            rot_xy_span = max(float(np.linalg.norm(rot_p98[:2] - rot_p02[:2])), 1e-6)
            s_cand = float(np.clip(obs_xy_span / rot_xy_span, 1e-3, 50.0))

            v_rot = v_rot_unit * s_cand
            z_front_mesh = _front_half_z_median(v_rot)
            t_cand = np.array([c_obs[0], c_obs[1], z_front_obs - z_front_mesh], dtype=np.float64)

            sc, _cd, iou_c = _score_sim3_candidate(
                v_sample, v_tree_unit, pts_obs_sub, m_sil_eval, fx, fy, cx, cy, H, W, s_cand, R_cand, t_cand,
                occ_mask_b=occ_mask_b, rast_ctx=rast_ctx,
            )
            if sc < best_score:
                best_score = sc
                best_iou_init = iou_c
                best_R = R_cand
                best_t = t_cand
                best_s = s_cand
                sam3d_pose_init_used = False

    # 3. Differentiable GPU nvdiffrast Sim(3) refinement (silhouette + foreground depth)
    s_opt = best_s
    R_opt = best_R
    t_opt = best_t
    final_iou = best_iou_init

    if refine_steps > 0:
        try:
            import nvdiffrast.torch as dr
            import torch

            if torch.cuda.is_available():
                from .gs_reconstructor import _axis_angle_to_se3

                device = torch.device("cuda")
                glctx = _get_glctx(device)

                v_base = torch.as_tensor(verts_centered @ best_R.T, device=device, dtype=torch.float32)
                faces_t = torch.as_tensor(faces_raw.astype(np.int32), device=device).contiguous()
                glcam = torch.as_tensor(_GLCAM_IN_CVCAM, device=device)
                proj = torch.as_tensor(
                    _projection_matrix_from_intrinsics_ydown(
                        K_arr.astype(np.float32), H, W, znear=znear, zfar=zfar
                    ),
                    device=device,
                )
                proj_gl = proj @ glcam

                # Use un-eroded clean mask AND explicit non-occluded evaluation mask (~occ_mask)
                # 防止手部遮挡区域被当成“必须为空的背景”惩罚，导致优化器缩小/畸变物体尺度
                m_sil = np.asarray(mask) > 0
                not_occ_np = (
                    ~(np.asarray(occ_mask) > 0)
                    if occ_mask is not None
                    else np.ones((H, W), dtype=bool)
                )
                m_sil = m_sil & not_occ_np
                if not np.any(m_sil):
                    m_sil = m_clean
                    not_occ_np = np.ones((H, W), dtype=bool)
                mask_t = torch.as_tensor(m_sil.astype(np.float32), device=device)
                not_occ_t = torch.as_tensor(not_occ_np.astype(np.float32), device=device)
                not_occ_b = not_occ_t > 0.5
                m_sil_b = mask_t > 0.5
                depth_t = torch.as_tensor(d_clean, device=device, dtype=torch.float32)
                valid_d_t = torch.as_tensor(valid_d, device=device)
                ones_v = torch.ones((v_base.shape[0], 1), device=device, dtype=torch.float32)
                zeros_trans = torch.zeros((1, 3), device=device, dtype=torch.float32)
                fallback_dep_l1 = torch.tensor(0.1, device=device, dtype=torch.float32)

                def _eval_gpu_metrics(s_val: float, rot_vec: torch.Tensor, t_vec: torch.Tensor) -> tuple[float, float]:
                    with torch.no_grad():
                        T_d = _axis_angle_to_se3(rot_vec, zeros_trans)[0]
                        vc = (v_base * float(s_val)) @ T_d[:3, :3].T + t_vec[0].unsqueeze(0)
                        vh = torch.cat([vc, ones_v], dim=-1)
                        pc = (vh @ proj_gl.T).unsqueeze(0).contiguous()
                        ro, _ = dr.rasterize(glctx, pc, faces_t, resolution=[H, W])
                        fg_r = torch.flip(ro[0, ..., -1] > 0, dims=[0])
                        fg_r_eval = fg_r & not_occ_b
                        zm, _ = dr.interpolate(vc[:, 2:3].contiguous(), ro, faces_t)
                        zi = torch.flip(zm[0, ..., 0], dims=[0])
                        # Pure GPU branchless IoU + depth L1 strictly outside occluded regions
                        uni_g = (m_sil_b | fg_r_eval).sum()
                        iou_t = torch.where(
                            uni_g > 0,
                            (m_sil_b & fg_r_eval).sum().float() / uni_g.clamp(min=1).float(),
                            torch.tensor(0.0, device=device, dtype=torch.float32),
                        )
                        de_f = (valid_d_t & fg_r).float()
                        de_cnt = de_f.sum()
                        dep_l1_t = torch.where(
                            de_cnt > 0.5,
                            (torch.abs(zi - depth_t) * de_f).sum() / de_cnt.clamp(min=1.0),
                            fallback_dep_l1,
                        )
                        iou_v, dep_l1 = torch.stack([iou_t, dep_l1_t]).tolist()
                        return float(iou_v), float(dep_l1)

                init_iou_gpu, init_dep_l1 = _eval_gpu_metrics(
                    best_s,
                    zeros_trans,
                    torch.as_tensor(best_t.astype(np.float32)[None, :], device=device),
                )
                final_iou = init_iou_gpu

                log_s = torch.nn.Parameter(
                    torch.tensor(np.log(max(best_s, 1e-4)), device=device, dtype=torch.float32)
                )
                d_rot = torch.nn.Parameter(torch.zeros((1, 3), device=device, dtype=torch.float32))
                d_trans = torch.nn.Parameter(
                    torch.as_tensor(best_t.astype(np.float32)[None, :], device=device)
                )

                obj_ext_m = max(float(best_s * mesh_max_span), 0.05)
                rot_lr = 0.006 if sam3d_pose_init_used else 0.015
                rot_reg_w = 0.08 if sam3d_pose_init_used else 0.0
                opt = torch.optim.Adam(
                    [
                        {"params": [log_s], "lr": 0.010},
                        {"params": [d_rot], "lr": rot_lr},
                        {"params": [d_trans], "lr": 0.008 * obj_ext_m},
                    ]
                )
                s_min = max(1e-3, best_s * (0.70 if sam3d_pose_init_used else 0.5))
                s_max = min(50.0, best_s * (1.45 if sam3d_pose_init_used else 2.0))
                mask_sum = torch.sum(mask_t) + 1e-6

                best_step_obj = init_dep_l1 - 0.15 * init_iou_gpu
                best_step_state: Optional[tuple[float, np.ndarray, np.ndarray, float]] = None

                for step in range(int(refine_steps)):
                    if step % 10 == 0:
                        _check_cancel(cancel_event)
                    opt.zero_grad(set_to_none=True)
                    T_delta = _axis_angle_to_se3(d_rot, zeros_trans)[0]
                    s_cur = torch.exp(log_s).clamp(s_min, s_max)
                    v_cam = (v_base * s_cur) @ T_delta[:3, :3].T + d_trans[0].unsqueeze(0)
                    v_homo = torch.cat([v_cam, ones_v], dim=-1)
                    pos_clip = (v_homo @ proj_gl.T).unsqueeze(0).contiguous()

                    rast_out, _ = dr.rasterize(glctx, pos_clip, faces_t, resolution=[H, W])
                    alpha_raw = (rast_out[..., -1:] > 0).float().contiguous()
                    alpha_aa = dr.antialias(alpha_raw, rast_out, pos_clip, faces_t)
                    alpha_img = torch.flip(alpha_aa[0, ..., 0], dims=[0])

                    z_map, _ = dr.interpolate(v_cam[:, 2:3].contiguous(), rast_out, faces_t)
                    z_img = torch.flip(z_map[0, ..., 0], dims=[0])

                    # Occlusion-aware silhouette loss (遮挡区不参与轮廓惩罚，避免手部遮挡把物体压扁)
                    alpha_eval = alpha_img * not_occ_t
                    inter = torch.sum(alpha_eval * mask_t)
                    loss_dice = 1.0 - (2.0 * inter + 1e-6) / (torch.sum(alpha_eval) + mask_sum)
                    loss_l1_fg = torch.sum(torch.abs(alpha_eval - mask_t) * not_occ_t) / mask_sum
                    loss_sil = 1.0 * loss_dice + 0.5 * loss_l1_fg

                    # Foreground depth L1 with detached overlap mask so shrinking cannot cheat denominator
                    d_eval_f = (valid_d_t & (torch.flip(rast_out[0, ..., -1], dims=[0]) > 0)).float()
                    loss_depth = torch.sum(torch.abs(z_img - depth_t) * d_eval_f) / (
                        torch.sum(d_eval_f).detach() + 1e-6
                    )
                    loss_reg = rot_reg_w * torch.sum(d_rot * d_rot)

                    loss = 1.0 * loss_sil + 2.5 * loss_depth + loss_reg
                    loss.backward()
                    opt.step()

                    if (step + 1) % 20 == 0 or (step + 1) == int(refine_steps):
                        cand_s = float(torch.exp(log_s).clamp(s_min, s_max).item())
                        opt_iou_gpu, opt_dep_l1 = _eval_gpu_metrics(cand_s, d_rot.detach(), d_trans.detach())
                        opt_obj = opt_dep_l1 - 0.15 * opt_iou_gpu
                        if opt_obj < best_step_obj:
                            best_step_obj = opt_obj
                            with torch.no_grad():
                                T_delta_np = _axis_angle_to_se3(
                                    d_rot.detach(), torch.zeros_like(d_trans)
                                )[0].cpu().numpy()
                                best_step_state = (
                                    cand_s,
                                    T_delta_np[:3, :3] @ best_R,
                                    d_trans.detach()[0].cpu().numpy().astype(np.float64),
                                    opt_iou_gpu,
                                )

                if best_step_state is not None:
                    s_opt, R_opt, t_opt, final_iou = best_step_state
                else:
                    logger.info(
                        "Keeping initial Sim(3) pose (init iou=%.3f depth=%.4fm)",
                        init_iou_gpu,
                        init_dep_l1,
                    )
        except ReconstructionCancelledError:
            raise
        except Exception as exc:
            logger.debug("Sim(3) nvdiffrast refinement skipped (%s)", exc)

    verts_cam_final = (verts_centered * s_opt) @ R_opt.T + t_opt[None, :]
    c_ob = 0.5 * (verts_cam_final.min(axis=0) + verts_cam_final.max(axis=0))
    verts_ob = verts_cam_final - c_ob[None, :]
    cam_in_ob = np.eye(4, dtype=np.float64)
    cam_in_ob[:3, 3] = -c_ob

    mesh_ob = canon_mesh.copy()
    mesh_ob.vertices = verts_ob
    return mesh_ob, cam_in_ob, {
        "sim3_scale": float(s_opt),
        "n_valid_depth": n_valid,
        "sim3_sil_iou": float(final_iou),
        "sam3d_pose_init_used": bool(sam3d_pose_init_used),
        "used_nominal_prior": False,
    }


def _extract_vertex_rgb_float(mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
    """Extract per-vertex RGB float32 [0, 1] colors from a mesh if non-trivial colors exist."""
    visual = getattr(mesh, "visual", None)
    if visual is None:
        return None
    vcols: Optional[np.ndarray] = None
    kind = getattr(visual, "kind", None)
    if kind == "vertex" and getattr(visual, "vertex_colors", None) is not None:
        vc = np.asarray(visual.vertex_colors)
        if len(vc) == len(mesh.vertices) and vc.ndim == 2 and vc.shape[1] >= 3:
            vcols = vc[:, :3].astype(np.float32)
    elif kind == "texture":
        try:
            col_vis = visual.to_color()
            vc = np.asarray(getattr(col_vis, "vertex_colors", None))
            if len(vc) == len(mesh.vertices) and vc.ndim == 2 and vc.shape[1] >= 3:
                vcols = vc[:, :3].astype(np.float32)
        except Exception:
            vcols = None

    if vcols is None or len(vcols) == 0:
        return None
    if float(np.nanmax(vcols)) > 1.0 + 1e-4:
        vcols = vcols / 255.0
    vcols = np.clip(np.nan_to_num(vcols, nan=0.5), 0.0, 1.0)
    # Treat constant uniform gray/white meshes (e.g. untextured synthetic overrides) as no color prior
    if float(np.std(vcols)) < 1e-3:
        return None
    return vcols


def _rasterize_vertex_colors_to_uv_atlas(
    uvs: np.ndarray,
    faces: np.ndarray,
    vcols_rgb: np.ndarray,
    tex_res: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize per-vertex 360° RGB colors into a (tex_res, tex_res, 3) UV atlas."""
    uv_gl_x = np.asarray(uvs[:, 0], dtype=np.float32)
    uv_gl_y = 1.0 - np.asarray(uvs[:, 1], dtype=np.float32)

    try:
        import nvdiffrast.torch as dr
        import torch

        if torch.cuda.is_available():
            device = torch.device("cuda")
            glctx = _get_glctx(device)
            pos_clip = np.stack(
                [
                    uv_gl_x * 2.0 - 1.0,
                    uv_gl_y * 2.0 - 1.0,
                    np.zeros_like(uv_gl_x),
                    np.ones_like(uv_gl_x),
                ],
                axis=-1,
            ).astype(np.float32)
            pos_t = torch.as_tensor(pos_clip, device=device)[None].contiguous()
            tri_t = torch.as_tensor(np.asarray(faces, dtype=np.int32), device=device).contiguous()
            col_t = torch.as_tensor(np.asarray(vcols_rgb, dtype=np.float32), device=device).contiguous()
            with torch.no_grad():
                rast, _ = dr.rasterize(glctx, pos_t, tri_t, resolution=[tex_res, tex_res])
                atlas_t, _ = dr.interpolate(col_t, rast, tri_t)
                valid_t = rast[0, ..., -1] > 0
                atlas_np = atlas_t[0].cpu().numpy().astype(np.float32)
                valid_np = valid_t.cpu().numpy()
            return np.clip(atlas_np, 0.0, 1.0), valid_np
    except Exception as exc:
        logger.debug("GPU UV vertex-color rasterization skipped (%s); using CPU fallback", exc)

    # Deterministic CPU fallback: scatter vertex colors into UV texels
    px = np.clip(np.round(uv_gl_x * (tex_res - 1)).astype(np.int64), 0, tex_res - 1)
    py = np.clip(np.round(uv_gl_y * (tex_res - 1)).astype(np.int64), 0, tex_res - 1)
    flat = py * tex_res + px
    accum = np.zeros((tex_res * tex_res, 3), dtype=np.float64)
    counts = np.zeros((tex_res * tex_res,), dtype=np.float64)
    np.add.at(accum, flat, vcols_rgb.astype(np.float64))
    np.add.at(counts, flat, 1.0)
    valid_np = counts.reshape(tex_res, tex_res) > 0
    atlas_np = np.zeros((tex_res, tex_res, 3), dtype=np.float32)
    if np.any(valid_np):
        atlas_np[valid_np] = (
            accum.reshape(tex_res, tex_res, 3)[valid_np]
            / counts.reshape(tex_res, tex_res)[valid_np, None]
        ).astype(np.float32)
    return np.clip(atlas_np, 0.0, 1.0), valid_np


def _bake_sam3d_uv_texture(
    mesh_clean: trimesh.Trimesh,
    src_verts: np.ndarray,
    src_vcols_rgb: Optional[np.ndarray],
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    cam_in_ob: np.ndarray,
    *,
    occ_mask: Optional[np.ndarray] = None,
    tex_res: int = 1024,
    opt_steps: int = 40,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[trimesh.Trimesh, bool]:
    """Bake a FoundationPose-compatible UV texture combining SAM 3D's 360° prior with real observed RGB.

    Unseen/back/occluded surfaces keep SAM 3D's full-360° predicted appearance instead of blurry
    inpaint fill, while directly visible surfaces are densely pulled via UV-space projection +
    Z-buffer visibility + bilinear sampling (eliminating forward-splat holes/checkerboard artifacts).
    """
    _check_cancel(cancel_event)
    occ_arr = (occ_mask[None] > 0) if occ_mask is not None else None
    if src_vcols_rgb is None or len(src_verts) == 0:
        mesh_tex = bake_uv_texture(
            mesh_clean,
            rgb[None],
            depth[None],
            mask[None],
            K,
            cam_in_ob[None],
            occ_masks=occ_arr,
            tex_res=tex_res,
            opt_steps=max(40, int(opt_steps)),
            cancel_event=cancel_event,
        )
        return mesh_tex, False

    mesh_uv, uvs = _parametrize_mesh_xatlas(mesh_clean)
    _check_cancel(cancel_event)

    # Transfer SAM 3D 360° vertex colors onto xatlas-parametrized mesh vertices via nearest neighbor
    tree_src = cKDTree(np.asarray(src_verts, dtype=np.float64))
    _, nn_idx = tree_src.query(np.asarray(mesh_uv.vertices, dtype=np.float64), workers=-1)
    vcols_uv = np.asarray(src_vcols_rgb[nn_idx], dtype=np.float32)

    tex_prior_raw, valid_uv = _rasterize_vertex_colors_to_uv_atlas(
        uvs, np.asarray(mesh_uv.faces, dtype=np.int32), vcols_uv, tex_res
    )
    tex_prior = _inpaint_and_pad_atlas(tex_prior_raw, valid_uv, pad_iters=8)
    _check_cancel(cancel_event)

    tex_final = tex_prior
    try:
        import nvdiffrast.torch as dr
        import torch
        import torch.nn.functional as F

        if torch.cuda.is_available():
            device = torch.device("cuda")
            glctx = _get_glctx(device)
            H, W = rgb.shape[:2]
            K_f = np.asarray(K, dtype=np.float32).reshape(3, 3)
            fx, fy = float(K_f[0, 0]), float(K_f[1, 1])
            cx, cy = float(K_f[0, 2]), float(K_f[1, 2])

            # 在未切 UV 缝的焊接网格上计算平滑法向，消除 xatlas 碎岛边界法向跳变与接缝伪影
            welded_n_mesh = trimesh.Trimesh(vertices=mesh_clean.vertices, faces=mesh_clean.faces, process=True)
            tree_w = cKDTree(np.asarray(welded_n_mesh.vertices, dtype=np.float64))
            _, w_idx = tree_w.query(np.asarray(mesh_uv.vertices, dtype=np.float64), workers=-1)
            smooth_vnormals = np.asarray(welded_n_mesh.vertex_normals[w_idx], dtype=np.float32)

            pos = torch.as_tensor(np.asarray(mesh_uv.vertices, dtype=np.float32), device=device)
            pos_idx = torch.as_tensor(np.asarray(mesh_uv.faces, dtype=np.int32), device=device).contiguous()
            vnormals = torch.as_tensor(smooth_vnormals, device=device)

            ob_in_cam = torch.as_tensor(
                np.linalg.inv(np.asarray(cam_in_ob, dtype=np.float64)).astype(np.float32),
                device=device,
            )
            glcam = torch.as_tensor(_GLCAM_IN_CVCAM, device=device)
            proj = torch.as_tensor(
                _projection_matrix_from_intrinsics_ydown(K_f, H, W, znear=0.005, zfar=10.0),
                device=device,
            )
            mtx = proj @ (glcam @ ob_in_cam)
            pos_homo = torch.cat([pos, torch.ones((pos.shape[0], 1), device=device)], dim=-1)

            with torch.no_grad():
                pts_cam = (pos @ ob_in_cam[:3, :3].T + ob_in_cam[:3, 3][None, :]).contiguous()
                vn_cam = F.normalize(vnormals @ ob_in_cam[:3, :3].T, dim=-1).contiguous()

                # 1. Render camera-view Z-buffer for exact self-occlusion visibility testing
                pos_clip_cam = (pos_homo @ mtx.T).unsqueeze(0).contiguous()
                rast_cam, _ = dr.rasterize(glctx, pos_clip_cam, pos_idx, resolution=[H, W])
                z_buf_raw, _ = dr.interpolate(pts_cam[:, 2:3].unsqueeze(0).contiguous(), rast_cam, pos_idx)
                z_buf = torch.flip(z_buf_raw[0, ..., 0], dims=[0])  # (H, W)
                cam_hit = torch.flip(rast_cam[0, ..., -1] > 0, dims=[0])  # (H, W)

                # 2. Rasterize mesh in UV space and interpolate 3D camera-space position & normal per texel
                uv_gl_x = np.asarray(uvs[:, 0], dtype=np.float32)
                uv_gl_y = 1.0 - np.asarray(uvs[:, 1], dtype=np.float32)
                pos_uv_clip = np.stack(
                    [
                        uv_gl_x * 2.0 - 1.0,
                        uv_gl_y * 2.0 - 1.0,
                        np.zeros_like(uv_gl_x),
                        np.ones_like(uv_gl_x),
                    ],
                    axis=-1,
                ).astype(np.float32)
                pos_uv_t = torch.as_tensor(pos_uv_clip, device=device)[None].contiguous()
                rast_uv, _ = dr.rasterize(glctx, pos_uv_t, pos_idx, resolution=[tex_res, tex_res])
                uv_hit = rast_uv[0, ..., -1] > 0  # (tex_res, tex_res)
                xyz_uv, _ = dr.interpolate(pts_cam.unsqueeze(0), rast_uv, pos_idx)
                n_uv, _ = dr.interpolate(vn_cam.unsqueeze(0), rast_uv, pos_idx)
                xyz_uv = xyz_uv[0]  # (tex_res, tex_res, 3)
                n_uv = F.normalize(n_uv[0], dim=-1)  # (tex_res, tex_res, 3)

                # 3. Project every UV texel into the camera image and pull real RGB bilinearly
                z_uv = xyz_uv[..., 2].clamp(min=1e-4)
                u_uv = fx * xyz_uv[..., 0] / z_uv + cx
                v_uv = fy * xyz_uv[..., 1] / z_uv + cy

                # Normalized grid for image bilinear sampling (align_corners=True) and nvdiffrast Z-buffer (align_corners=False)
                gx = (2.0 * u_uv / max(float(W - 1), 1.0)) - 1.0
                gy = (2.0 * v_uv / max(float(H - 1), 1.0)) - 1.0
                grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # (1, tex_res, tex_res, 2)
                gx_r = (2.0 * u_uv / max(float(W), 1.0)) - 1.0
                gy_r = (2.0 * v_uv / max(float(H), 1.0)) - 1.0
                grid_rast = torch.stack([gx_r, gy_r], dim=-1).unsqueeze(0)

                rgb_chw = (
                    torch.as_tensor(rgb, device=device)
                    .float()
                    .mul_(1.0 / 255.0)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                )
                m_bool = np.asarray(mask) > 0
                if occ_mask is not None:
                    m_eval = m_bool & (~(np.asarray(occ_mask) > 0))
                else:
                    m_eval = m_bool
                dt_w_np = _compute_boundary_weights(m_eval[None])[0]
                dt_chw = torch.as_tensor(dt_w_np, device=device).unsqueeze(0).unsqueeze(0)
                zbuf_chw = torch.where(cam_hit, z_buf, torch.full_like(z_buf, 1e4)).unsqueeze(0).unsqueeze(0)
                dep_t = torch.as_tensor(depth.astype(np.float32), device=device)
                d_valid_img = torch.isfinite(dep_t) & (dep_t >= _DEPTH_MIN_M) & (dep_t <= _DEPTH_MAX_M)
                dep_safe = torch.where(d_valid_img, dep_t, torch.zeros_like(dep_t)).unsqueeze(0).unsqueeze(0)
                dval_chw = d_valid_img.float().unsqueeze(0).unsqueeze(0)

                sampled_rgb = F.grid_sample(
                    rgb_chw, grid, mode="bilinear", padding_mode="border", align_corners=True
                )[0].permute(1, 2, 0)  # (tex_res, tex_res, 3)
                sampled_dt = F.grid_sample(
                    dt_chw, grid, mode="bilinear", padding_mode="zeros", align_corners=True
                )[0, 0]
                sampled_zbuf = F.grid_sample(
                    zbuf_chw, grid_rast, mode="nearest", padding_mode="border", align_corners=False
                )[0, 0]
                sampled_dep = F.grid_sample(
                    dep_safe, grid, mode="nearest", padding_mode="zeros", align_corners=True
                )[0, 0]
                sampled_dval = (
                    F.grid_sample(
                        dval_chw, grid, mode="nearest", padding_mode="zeros", align_corners=True
                    )[0, 0]
                    > 0.5
                )

                in_img = (u_uv >= 1.0) & (u_uv <= float(W - 2)) & (v_uv >= 1.0) & (v_uv <= float(H - 2))
                ray_dir = F.normalize(xyz_uv, dim=-1)
                cos_theta = torch.sum((-ray_dir) * n_uv, dim=-1)

                # Self-occlusion check against camera Z-buffer + 严格前景遮挡深度守卫（收紧至 15mm 阻断贴面手指烘焙）
                z_tol = max(0.006, 0.025 * float(np.linalg.norm(mesh_uv.extents)))
                not_self_occ = (xyz_uv[..., 2] <= sampled_zbuf + z_tol) & (sampled_zbuf < 100.0)
                fg_dep_cov = float((d_valid_img & torch.as_tensor(m_eval, device=device)).sum().item()) / max(float(m_eval.sum()), 1.0)
                if fg_dep_cov >= 0.30:
                    depth_ok = sampled_dval & (torch.abs(xyz_uv[..., 2] - sampled_dep) <= 0.015)
                else:
                    depth_ok = (~sampled_dval) | (torch.abs(xyz_uv[..., 2] - sampled_dep) <= 0.015)

                vis_angle = ((cos_theta - 0.25) / 0.35).clamp(0.0, 1.0)
                valid_pull = (
                    uv_hit
                    & in_img
                    & (xyz_uv[..., 2] >= _DEPTH_MIN_M)
                    & (xyz_uv[..., 2] <= _DEPTH_MAX_M)
                    & not_self_occ
                    & depth_ok
                    & (sampled_dt > 0.05)
                    & (vis_angle > 0.0)
                )
                blend_w = (vis_angle * sampled_dt * valid_pull.float()).clamp(0.0, 1.0).unsqueeze(-1)
                prior_t = torch.as_tensor(tex_prior, device=device, dtype=torch.float32)
                blended = (1.0 - blend_w) * prior_t + blend_w * sampled_rgb
                tex_blended = blended.clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
                # Pad UV chart seams so bilinear filtering across chart edges stays artifact-free
                tex_final = _inpaint_and_pad_atlas(tex_blended, valid_uv, pad_iters=6)
    except ReconstructionCancelledError:
        raise
    except Exception as exc:
        logger.warning("GPU front-RGB blending onto SAM 3D 360° atlas skipped (%s); keeping 360° prior", exc)

    tex_u8 = np.clip(np.round(tex_final * 255.0), 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(tex_u8)
    material = trimesh.visual.material.SimpleMaterial(image=pil_img)
    mesh_uv.visual = trimesh.visual.texture.TextureVisuals(
        uv=uvs.astype(np.float32),
        image=pil_img,
        material=material,
    )
    return mesh_uv, True


def reconstruct_depth_extrusion_hull(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    cfg: OnboardingConfig,
    *,
    occ_mask: Optional[np.ndarray] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[trimesh.Trimesh, np.ndarray, dict[str, Any]]:
    """Deterministic symmetric RGB-D depth-extrusion visual-hull fallback for N=1."""
    from skimage.measure import marching_cubes

    _check_cancel(cancel_event)
    t_start = time.perf_counter()

    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    depth_f = np.asarray(depth, dtype=np.float32)
    mask_raw = np.asarray(mask) > 0
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    H, W = rgb_u8.shape[:2]

    d_clean, m_clean = clean_foreground_depth(
        depth_f,
        mask_raw,
        occ_mask=occ_mask,
        depth_min=_DEPTH_MIN_M,
        depth_max=_DEPTH_MAX_M,
        erode_boundary=False,
    )
    valid_d = d_clean > 0.0
    n_valid = int(valid_d.sum())
    if n_valid < 25:
        raise ValueError(
            "Single-view reconstruction without SAM 3D requires >= 25 valid foreground depth pixels "
            f"in [{_DEPTH_MIN_M}, {_DEPTH_MAX_M}] m, got {n_valid}"
        )

    # Fill missing depth pixels inside foreground mask with nearest valid depth
    z_vals = d_clean[valid_d].astype(np.float64)
    z_med = float(np.median(z_vals))
    z_p05 = float(np.percentile(z_vals, 5.0))
    z_p95 = float(np.percentile(z_vals, 95.0))

    d_filled = d_clean.copy()
    missing_fg = m_clean & (~valid_d)
    if np.any(missing_fg):
        vy, vx = np.nonzero(valid_d)
        my, mx = np.nonzero(missing_fg)
        tree = cKDTree(np.stack([vy, vx], axis=-1))
        _, nn = tree.query(np.stack([my, mx], axis=-1))
        d_filled[my, mx] = d_clean[vy[nn], vx[nn]]

    # Estimate symmetric depth mid-plane from lateral extent and front depth relief
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
    vy, vx = np.nonzero(valid_d)
    xs_cam = (vx - cx) * z_vals / fx
    ys_cam = (vy - cy) * z_vals / fy
    dx_span = float(np.percentile(xs_cam, 95.0) - np.percentile(xs_cam, 5.0))
    dy_span = float(np.percentile(ys_cam, 95.0) - np.percentile(ys_cam, 5.0))
    half_thickness = float(np.clip(max(z_p95 - z_p05, 0.45 * min(dx_span, dy_span)), 0.015, 0.20))
    z_mid = z_med + 0.5 * half_thickness

    # Smooth silhouette distance field so the extruded hull tapers smoothly to edges
    dist_px = cv2.distanceTransform(m_clean.astype(np.uint8), cv2.DIST_L2, 5)
    max_dist_px = max(float(dist_px.max()), 1.0)
    taper = np.sqrt(np.clip(dist_px / max(6.0, 0.35 * max_dist_px), 0.0, 1.0))

    # Build 3D camera-space occupancy grid over bounding box of mask + [z_front, z_back]
    z_min_box = max(_DEPTH_MIN_M * 0.5, z_p05 - 0.015)
    z_max_box = z_mid + (z_mid - z_p05) + 0.015
    ys_m, xs_m = np.nonzero(m_clean)
    u_min, u_max = int(xs_m.min()), int(xs_m.max())
    v_min, v_max = int(ys_m.min()), int(ys_m.max())

    x_min = min((u_min - 4 - cx) * z_min_box / fx, (u_min - 4 - cx) * z_max_box / fx)
    x_max = max((u_max + 4 - cx) * z_min_box / fx, (u_max + 4 - cx) * z_max_box / fx)
    y_min = min((v_min - 4 - cy) * z_min_box / fy, (v_min - 4 - cy) * z_max_box / fy)
    y_max = max((v_max + 4 - cy) * z_min_box / fy, (v_max + 4 - cy) * z_max_box / fy)

    grid_n = 72
    xs_g = np.linspace(x_min, x_max, grid_n, dtype=np.float32)
    ys_g = np.linspace(y_min, y_max, grid_n, dtype=np.float32)
    zs_g = np.linspace(z_min_box, z_max_box, grid_n, dtype=np.float32)
    Xg, Yg, Zg = np.meshgrid(xs_g, ys_g, zs_g, indexing="ij")

    ug = np.round(fx * Xg / np.maximum(Zg, 1e-4) + cx).astype(np.int32)
    vg = np.round(fy * Yg / np.maximum(Zg, 1e-4) + cy).astype(np.int32)
    in_img = (ug >= 0) & (ug < W) & (vg >= 0) & (vg < H)
    ug_c = np.clip(ug, 0, W - 1)
    vg_c = np.clip(vg, 0, H - 1)

    fg_voxel = in_img & m_clean[vg_c, ug_c]
    z_front_v = np.where(fg_voxel, d_filled[vg_c, ug_c], z_mid)
    taper_v = np.where(fg_voxel, taper[vg_c, ug_c], 0.0)
    local_half_depth = np.maximum(0.004, (z_mid - z_front_v) * (0.25 + 0.75 * taper_v))
    z_back_v = z_front_v + 2.0 * local_half_depth

    occ = fg_voxel & (Zg >= z_front_v) & (Zg <= z_back_v)
    occ_padded = np.pad(occ.astype(np.float32), pad_width=2, mode="constant", constant_values=0.0)
    occ_smooth = gaussian_filter(occ_padded, sigma=1.1)

    if float(occ_smooth.max()) <= 0.5:
        raise RuntimeError("Single-view depth-extrusion hull occupancy grid is empty")

    dx_vox = float(xs_g[1] - xs_g[0])
    dy_vox = float(ys_g[1] - ys_g[0])
    dz_vox = float(zs_g[1] - zs_g[0])
    verts_idx, faces_mc, _, _ = marching_cubes(occ_smooth, level=0.45, spacing=(dx_vox, dy_vox, dz_vox))

    origin = np.array(
        [x_min - 2.0 * dx_vox, y_min - 2.0 * dy_vox, z_min_box - 2.0 * dz_vox],
        dtype=np.float64,
    )
    verts_cam = verts_idx.astype(np.float64) + origin[None, :]
    faces_mc = faces_mc.astype(np.int64)

    # Center in anchor-aligned object frame: T_cam_in_ob[0] = [[I, -c], [0, 1]]
    c_ob = 0.5 * (verts_cam.min(axis=0) + verts_cam.max(axis=0))
    verts_ob = verts_cam - c_ob[None, :]
    cam_in_ob = np.eye(4, dtype=np.float64)
    cam_in_ob[:3, 3] = -c_ob

    max_faces = int(getattr(cfg, "max_faces", 40000))
    mesh_clean, health = postprocess_mesh(
        verts_ob,
        faces_mc,
        max_faces=max_faces,
        taubin_iters=4,
        cancel_event=cancel_event,
    )
    recon_elapsed = float(time.perf_counter() - t_start)

    _check_cancel(cancel_event)
    t_bake = time.perf_counter()
    tex_res = int(getattr(cfg, "tex_res", 1024))
    occ_arr = (occ_mask[None] > 0) if occ_mask is not None else None
    mesh_textured = bake_uv_texture(
        mesh_clean,
        rgb_u8[None],
        depth_f[None],
        m_clean[None],
        K_arr,
        cam_in_ob[None],
        occ_masks=occ_arr,
        tex_res=tex_res,
        opt_steps=40,
        cancel_event=cancel_event,
    )
    bake_elapsed = float(time.perf_counter() - t_bake)
    reproj_iou = compute_reproj_mask_iou(
        mesh_textured, m_clean[None], K_arr, cam_in_ob[None], occ_masks=occ_arr
    )

    metrics: dict[str, Any] = {
        "recon_method": "single_view_depth_hull",
        "sam3d_used": False,
        "n_valid_depth": n_valid,
        "n_components": int(health["n_components"]),
        "is_watertight": bool(health["is_watertight"]),
        "reproj_mask_iou": float(reproj_iou),
        "recon_elapsed_s": recon_elapsed,
        "bake_elapsed_s": bake_elapsed,
    }
    return mesh_textured, cam_in_ob[None], metrics


def _predecimate_dense_mesh(mesh: trimesh.Trimesh, max_raw_faces: int = 80000) -> trimesh.Trimesh:
    """Fast C++ Open3D pre-decimation for ultra-dense FlexiCubes outputs (>80k faces, e.g. 1.2M faces),
    preserving outer-shell vertex colors and geometry with sub-millimeter fidelity."""
    n_faces = int(len(mesh.faces))
    if n_faces <= max_raw_faces:
        return mesh
    try:
        import open3d as o3d

        v_np = np.asarray(mesh.vertices, dtype=np.float64)
        f_np = np.asarray(mesh.faces, dtype=np.int32)
        src_vcols = _extract_vertex_rgb_float(mesh)

        o3m = o3d.geometry.TriangleMesh()
        o3m.vertices = o3d.utility.Vector3dVector(v_np)
        o3m.triangles = o3d.utility.Vector3iVector(f_np)
        has_vc = src_vcols is not None and len(src_vcols) == len(v_np)
        if has_vc:
            o3m.vertex_colors = o3d.utility.Vector3dVector(np.clip(src_vcols[:, :3], 0.0, 1.0).astype(np.float64))

        # Ultra-dense (>200k): fast O(N) C++ vertex clustering (~0.08s on 1.2M faces) -> ~50-80k faces
        if len(o3m.triangles) > 200000:
            max_span = max(float(np.max(v_np.max(axis=0) - v_np.min(axis=0))), 1e-4)
            vox = max_span / 150.0
            o3m = o3m.simplify_vertex_clustering(
                voxel_size=vox,
                contraction=o3d.geometry.SimplificationContraction.Average,
            )
            o3m.remove_degenerate_triangles()
            o3m.remove_duplicated_triangles()
            o3m.remove_non_manifold_edges()
            o3m.remove_unreferenced_vertices()

        if len(o3m.triangles) > max_raw_faces:
            o3m = o3m.simplify_quadric_decimation(target_number_of_triangles=int(max_raw_faces))
            o3m.remove_degenerate_triangles()
            o3m.remove_duplicated_triangles()
            o3m.remove_non_manifold_edges()
            o3m.remove_unreferenced_vertices()

        # Keep only the primary connected component so vertex-clustering never leaves micro-slivers
        tc, cn, _ = o3m.cluster_connected_triangles()
        cn_arr = np.asarray(cn, dtype=np.int64)
        if len(cn_arr) > 1:
            tc_arr = np.asarray(tc, dtype=np.int32)
            main_cid = int(np.argmax(cn_arr))
            drop_mask = (tc_arr != main_cid).tolist()
            o3m.remove_triangles_by_mask(drop_mask)
            o3m.remove_unreferenced_vertices()

        out_v = np.asarray(o3m.vertices, dtype=np.float32)
        out_f = np.asarray(o3m.triangles, dtype=np.int64)
        if len(out_v) < 4 or len(out_f) < 4:
            return mesh
        out = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
        if has_vc and len(o3m.vertex_colors) == len(out_v):
            vc_u8 = np.clip(np.round(np.asarray(o3m.vertex_colors, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
            out.visual.vertex_colors = np.concatenate([vc_u8, np.full((len(out_v), 1), 255, dtype=np.uint8)], axis=1)
        if not out.is_watertight:
            try:
                trimesh.repair.fill_holes(out)
            except Exception:
                pass
        logger.debug("Pre-decimated dense SAM 3D mesh: %d -> %d faces", n_faces, len(out_f))
        return out
    except Exception as exc:
        logger.debug("Pre-decimation skipped (%s)", exc)
        return mesh


def _remove_enclosed_interior_shells(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Drop hidden interior cavity shells enclosed inside a larger outer shell (common in FlexiCubes),
    using C++ Open3D connected-component clustering + Embree occupancy (200x+ faster than CPU trimesh.contains)
    while preserving outer-shell vertex colors."""
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return mesh
    src_vcols = _extract_vertex_rgb_float(mesh)
    has_vc = src_vcols is not None and len(src_vcols) == len(mesh.vertices)

    # Fast C++ path via Open3D (eliminates 70-350s pure-Python trimesh.split + contains stall on 1.2M-face meshes)
    try:
        import open3d as o3d

        v_np = np.asarray(mesh.vertices, dtype=np.float64)
        f_np = np.asarray(mesh.faces, dtype=np.int32)
        o3m = o3d.geometry.TriangleMesh()
        o3m.vertices = o3d.utility.Vector3dVector(v_np)
        o3m.triangles = o3d.utility.Vector3iVector(f_np)
        if has_vc:
            o3m.vertex_colors = o3d.utility.Vector3dVector(np.clip(src_vcols[:, :3], 0.0, 1.0).astype(np.float64))
        o3m.remove_duplicated_vertices()
        o3m.remove_degenerate_triangles()
        o3m.remove_duplicated_triangles()

        tri_clusters, cluster_n_tris, _ = o3m.cluster_connected_triangles()
        tri_clusters_np = np.asarray(tri_clusters, dtype=np.int32)
        n_tris_arr = np.asarray(cluster_n_tris, dtype=np.int64)
        n_comps = len(n_tris_arr)
        if n_comps <= 1:
            return mesh

        verts_w = np.asarray(o3m.vertices, dtype=np.float64)
        faces_w = np.asarray(o3m.triangles, dtype=np.int32)
        vcols_w = np.asarray(o3m.vertex_colors, dtype=np.float32) if (has_vc and len(o3m.vertex_colors) == len(verts_w)) else None
        total_tris = int(len(faces_w))
        max_comp_tris = int(n_tris_arr.max())
        # Drop tiny disconnected dust fragments immediately (< 0.2% of largest shell and < 64 tris)
        min_keep_tris = min(64, max(12, int(0.002 * max_comp_tris)))

        comp_records: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for cid in range(n_comps):
            if int(n_tris_arr[cid]) < min_keep_tris and int(n_tris_arr[cid]) < max_comp_tris:
                continue
            f_mask = tri_clusters_np == cid
            f_c = faces_w[f_mask]
            v_ids = np.unique(f_c)
            pts_c = verts_w[v_ids]
            b_min = pts_c.min(axis=0)
            b_max = pts_c.max(axis=0)
            ext = np.maximum(b_max - b_min, 1e-9)
            bvol = float(ext[0] * ext[1] * ext[2])
            comp_records.append((bvol, cid, b_min, b_max, v_ids))

        if not comp_records:
            return mesh
        comp_records.sort(key=lambda r: r[0], reverse=True)

        kept_cids: list[int] = []
        kept_meta: list[tuple[np.ndarray, np.ndarray, Any]] = []  # (b_min, b_max, ray_scene_or_None)
        for _bvol, cid, b_min, b_max, v_ids in comp_records:
            is_enclosed = False
            for o_idx, (o_min, o_max, rscene) in enumerate(kept_meta):
                if np.all(b_min >= o_min - 1e-4) and np.all(b_max <= o_max + 1e-4):
                    if rscene is None:
                        # Build fast C++ Embree RaycastingScene lazily only when AABB containment hits
                        o_cid = kept_cids[o_idx]
                        o_faces = faces_w[tri_clusters_np == o_cid]
                        if len(o_faces) > 30000:
                            # Pre-decimate proxy for instant BVH build
                            sub_o = o3d.geometry.TriangleMesh()
                            sub_o.vertices = o3d.utility.Vector3dVector(verts_w)
                            sub_o.triangles = o3d.utility.Vector3iVector(o_faces)
                            sub_o.remove_unreferenced_vertices()
                            max_sp = max(float(np.max(o_max - o_min)), 1e-4)
                            sub_o = sub_o.simplify_vertex_clustering(voxel_size=max_sp / 64.0)
                            ov = np.asarray(sub_o.vertices, dtype=np.float32)
                            of = np.asarray(sub_o.triangles, dtype=np.uint32)
                        else:
                            ov = verts_w.astype(np.float32)
                            of = o_faces.astype(np.uint32)
                        try:
                            t_mesh = o3d.t.geometry.TriangleMesh(
                                o3d.core.Tensor(ov, dtype=o3d.core.float32),
                                o3d.core.Tensor(of, dtype=o3d.core.uint32),
                            )
                            rscene = o3d.t.geometry.RaycastingScene()
                            rscene.add_triangles(t_mesh)
                        except Exception:
                            rscene = False
                        kept_meta[o_idx] = (o_min, o_max, rscene)

                    if rscene is False:
                        is_enclosed = False
                        continue
                    sample_ids = v_ids[np.linspace(0, len(v_ids) - 1, min(32, len(v_ids))).astype(int)]
                    pts_q = verts_w[sample_ids].astype(np.float32)
                    try:
                        occ = rscene.compute_occupancy(o3d.core.Tensor(pts_q, dtype=o3d.core.float32)).numpy()
                        if float(np.mean(occ > 0.5)) >= 0.7:
                            is_enclosed = True
                            break
                    except Exception:
                        is_enclosed = False
                        continue
            if not is_enclosed:
                kept_cids.append(cid)
                kept_meta.append((b_min, b_max, None))

        if len(kept_cids) == n_comps and int(sum(n_tris_arr[c] for c in kept_cids)) == total_tris:
            return mesh

        keep_face_mask = np.isin(tri_clusters_np, np.asarray(kept_cids, dtype=np.int32))
        kept_faces_raw = faces_w[keep_face_mask]
        if len(kept_faces_raw) == 0:
            return mesh
        used_v, inv_idx = np.unique(kept_faces_raw, return_inverse=True)
        out_v = verts_w[used_v].astype(np.float32)
        out_f = inv_idx.reshape(-1, 3).astype(np.int64)
        out_mesh = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
        if vcols_w is not None:
            vc_u8 = np.clip(np.round(vcols_w[used_v, :3] * 255.0), 0, 255).astype(np.uint8)
            out_mesh.visual.vertex_colors = np.concatenate([vc_u8, np.full((len(out_v), 1), 255, dtype=np.uint8)], axis=1)
        return out_mesh
    except Exception as exc:
        logger.debug("Open3D fast cavity removal fallback to trimesh (%s)", exc)

    src_verts = np.asarray(mesh.vertices, dtype=np.float64) if has_vc else None
    welded = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
    comps = welded.split(only_watertight=False)
    if len(comps) <= 1:
        return mesh

    def _bbox_vol(c: trimesh.Trimesh) -> float:
        ext = np.asarray(c.extents, dtype=np.float64)
        return float(ext[0] * ext[1] * ext[2])

    comps_sorted = sorted(comps, key=_bbox_vol, reverse=True)
    kept: list[trimesh.Trimesh] = []
    for comp in comps_sorted:
        b_min, b_max = comp.bounds[0], comp.bounds[1]
        is_enclosed = False
        for outer in kept:
            o_min, o_max = outer.bounds[0], outer.bounds[1]
            if np.all(b_min >= o_min - 1e-4) and np.all(b_max <= o_max + 1e-4):
                if outer.is_watertight:
                    sample_v = np.asarray(comp.vertices, dtype=np.float64)
                    if len(sample_v) > 32:
                        idx = np.linspace(0, len(sample_v) - 1, 32).astype(int)
                        sample_v = sample_v[idx]
                    try:
                        if float(np.mean(outer.contains(sample_v))) >= 0.7:
                            is_enclosed = True
                            break
                    except Exception:
                        is_enclosed = True
                        break
                else:
                    is_enclosed = True
                    break
        if not is_enclosed:
            kept.append(comp)

    if len(kept) == len(comps):
        return mesh
    out_mesh = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    if src_vcols is not None and src_verts is not None and len(out_mesh.vertices) > 0:
        tree_vc = cKDTree(src_verts)
        _, nn = tree_vc.query(np.asarray(out_mesh.vertices, dtype=np.float64), workers=-1)
        out_mesh.visual.vertex_colors = np.clip(np.round(src_vcols[nn] * 255.0), 0, 255).astype(np.uint8)
    return out_mesh


def reconstruct_single_view(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    cfg: Optional[OnboardingConfig] = None,
    *,
    occ_mask: Optional[np.ndarray] = None,
    sam3d_mesh_override: Optional[trimesh.Trimesh] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[trimesh.Trimesh, np.ndarray, dict[str, Any]]:
    """Reconstruct a textured metric mesh from a single RGB-D + mask view (N == 1)."""
    _check_cancel(cancel_event)
    if cfg is None:
        cfg = OnboardingConfig()

    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    depth_f = np.asarray(depth, dtype=np.float32)
    mask_b = np.asarray(mask) > 0
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)

    recon_method = str(getattr(cfg, "recon_method", "auto"))
    if recon_method not in ("auto", "sam3d", "sam3d_hybrid"):
        raise ValueError(
            f"Single-view reconstruction (N=1) only supports recon_method in ('auto', 'sam3d', 'sam3d_hybrid'), got {recon_method!r}"
        )

    use_sam3d = sam3d_mesh_override is not None or is_sam3d_available()
    if recon_method in ("sam3d", "sam3d_hybrid") and not use_sam3d:
        # Triggers the actionable RuntimeError with exact setup instructions
        _run_sam3d_inference(rgb_u8, mask_b, depth=depth_f, K=K_arr, occ_mask=occ_mask, cancel_event=cancel_event)

    if use_sam3d:
        t_start = time.perf_counter()
        sam3d_meta: dict[str, Any] = {}
        if sam3d_mesh_override is not None:
            canon_mesh = sam3d_mesh_override.copy()
        else:
            raw_res = _run_sam3d_inference(
                rgb_u8,
                mask_b,
                depth=depth_f,
                K=K_arr,
                occ_mask=occ_mask,
                cancel_event=cancel_event,
            )
            if isinstance(raw_res, tuple):
                canon_mesh, sam3d_meta = raw_res
            else:
                canon_mesh = raw_res

        # 先剔除 FlexiCubes 内部封闭空腔壳（早于 Sim(3) 对齐与顶点色提取，避免内壳干扰 PCA/深度分位与薄壁杂色串扰）
        canon_outer = _remove_enclosed_interior_shells(canon_mesh)
        # 超高面数 FlexiCubes 输出（如 1.2M 面）先做 C++ 无损预简化至 <=80K 面，消除 Sim(3)/postprocess/KDTree 瓶颈
        canon_outer = _predecimate_dense_mesh(canon_outer, max_raw_faces=80000)

        mesh_ob, cam_in_ob, align_info = align_canonical_mesh_sim3(
            canon_outer,
            depth_f,
            mask_b,
            K_arr,
            occ_mask=occ_mask,
            sam3d_pose=sam3d_meta if sam3d_meta else None,
            refine_steps=80,
            cancel_event=cancel_event,
        )

        # Preserve outer-shell SAM 3D 360° vertex colors across decimation
        src_verts_ob = np.asarray(mesh_ob.vertices, dtype=np.float64).copy()
        src_vcols_rgb = _extract_vertex_rgb_float(mesh_ob)

        max_faces_cfg = int(getattr(cfg, "max_faces", DEFAULT_MF_MAX_FACES))
        target_faces = max_faces_cfg if max_faces_cfg > 0 else DEFAULT_MF_MAX_FACES
        mesh_clean, health = postprocess_mesh(
            mesh_ob.vertices,
            mesh_ob.faces,
            max_faces=target_faces,
            taubin_iters=0,
            cancel_event=cancel_event,
        )
        recon_elapsed = float(time.perf_counter() - t_start)

        t_bake = time.perf_counter()
        diam_m = float(np.linalg.norm(mesh_clean.extents))
        tex_res = adaptive_tex_res(diam_m, default_res=int(getattr(cfg, "tex_res", DEFAULT_MF_TEX_RES)))
        occ_arr = (occ_mask[None] > 0) if occ_mask is not None else None
        mesh_textured, used_color_prior = _bake_sam3d_uv_texture(
            mesh_clean,
            src_verts_ob,
            src_vcols_rgb,
            rgb_u8,
            depth_f,
            mask_b,
            K_arr,
            cam_in_ob,
            occ_mask=occ_mask,
            tex_res=tex_res,
            opt_steps=40,
            cancel_event=cancel_event,
        )
        bake_elapsed = float(time.perf_counter() - t_bake)
        reproj_iou = compute_reproj_mask_iou(
            mesh_textured, mask_b[None], K_arr, cam_in_ob[None], occ_masks=occ_arr
        )
        metrics: dict[str, Any] = {
            "recon_method": "sam3d",
            "sam3d_used": True,
            "sam3d_used_rgbd_pointmap": bool(sam3d_meta.get("sam3d_used_rgbd_pointmap", False)),
            "sam3d_low_vram_staged": bool(sam3d_meta.get("sam3d_low_vram_staged", False)),
            "sam3d_persistent_worker": bool(sam3d_meta.get("sam3d_persistent_worker", False)),
            "sam3d_load_s": float(sam3d_meta.get("sam3d_load_s", 0.0)),
            "sam3d_infer_s": float(sam3d_meta.get("sam3d_infer_s", 0.0)),
            "sam3d_peak_vram_gb": float(sam3d_meta.get("sam3d_peak_vram_gb", 0.0)),
            "sam3d_raw_verts": int(sam3d_meta.get("sam3d_raw_verts", len(canon_mesh.vertices))),
            "sam3d_raw_faces": int(sam3d_meta.get("sam3d_raw_faces", len(canon_mesh.faces))),
            "sam3d_360_color_prior_used": bool(used_color_prior),
            **align_info,
            "n_components": int(health["n_components"]),
            "is_watertight": bool(health["is_watertight"]),
            "reproj_mask_iou": float(reproj_iou),
            "recon_elapsed_s": recon_elapsed,
            "bake_elapsed_s": bake_elapsed,
        }
        return mesh_textured, cam_in_ob[None], metrics

    # Graceful fallback for recon_method == "auto" when sam-3d-objects is unavailable
    logger.warning(
        "sam-3d-objects unavailable; falling back to deterministic RGB-D depth-extrusion visual hull for N=1."
    )
    return reconstruct_depth_extrusion_hull(
        rgb_u8,
        depth_f,
        mask_b,
        K_arr,
        cfg,
        occ_mask=occ_mask,
        cancel_event=cancel_event,
    )


# 将 'model_free.sam3d_reconstructor' 与 'src.model_free.sam3d_reconstructor' 延迟收敛为同一模块对象，
# 防止双路径导入实例化两个 _SAM3D_PERSISTENT_WORKER 导致 11+ GB 守护进程孤儿驻留。
_S3D_SELF_MOD = sys.modules.get(__name__)
if _S3D_SELF_MOD is not None and _S3D_SIBLING_MOD is not None and _S3D_SIBLING_MOD is not _S3D_SELF_MOD:
    sys.modules[__name__] = _S3D_SIBLING_MOD
