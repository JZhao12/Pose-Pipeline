"""Pose-Pipeline 全仓统一默认配置与几何自适应工具（唯一配置真源）。

保持零重型依赖（不导入 torch/cv2/open3d/PySide6），可供在线后端、GUI、离线脚本、
BOP 评测、CNOSv2 与 Model-Free 3D 重建子进程安全导入。
"""
from __future__ import annotations

import math
import os
import tempfile

# ---------------------------------------------------------------------------
# Phase 2 推理引擎加速与编译配置（确定性模式下自动安全关闭非确定性优化）
# ---------------------------------------------------------------------------
DEFAULT_ENABLE_TORCH_COMPILE: bool = True
DEFAULT_FP_COARSE_TO_FINE: bool = True
DEFAULT_FP_C2F_COARSE_ITERS: int = 4
DEFAULT_FP_C2F_TOP_K: int = 48
DEFAULT_FP_C2F_MIN_POSES: int = 64
DEFAULT_FP_RASTER_LOD_MAX_FACES: int = 30000
DEFAULT_FP_RASTER_LOD_TARGET_FACES: int = 20000

# SAM 2.1 预设（支持 large / base_plus / small）
SAM2_VARIANT_SPECS = {
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
}
DEFAULT_CNOS_SAM2_VARIANT: str = "large"

# Phase 2 抗 180° 伪对称翻转配置
DEFAULT_FLIP_WATCHDOG_ENABLED: bool = True
DEFAULT_FLIP_WATCHDOG_INTERVAL: int = 45
DEFAULT_FLIP_WATCHDOG_MIN_SIL_COV: float = 0.72
DEFAULT_FLIP_WATCHDOG_SCORE_MARGIN: float = 0.25
DEFAULT_FLIP_WATCHDOG_PHOTO_MARGIN: float = 0.04
DEFAULT_FLIP_WATCHDOG_CONFIRM_COUNT: int = 2
DEFAULT_PSEUDO_SYM_CHAMFER_RATIO: float = 0.06
DEFAULT_REG_APPEARANCE_RERANK: bool = True
DEFAULT_REG_APPEARANCE_TOP_K: int = 6


def ensure_writable_compile_cache() -> None:
    """确保 Triton / TorchInductor 缓存目录可写，避免只读 $HOME 或多用户/多进程冲突。"""
    uid_tag = str(os.getuid()) if hasattr(os, "getuid") else "user"
    home_triton = os.path.expanduser("~/.triton")
    if not os.environ.get("TRITON_CACHE_DIR"):
        need_fallback = False
        try:
            os.makedirs(home_triton, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=home_triton, prefix=".pp_probe_", delete=True) as fh:
                fh.write(b"ok")
        except OSError:
            need_fallback = True
        if need_fallback:
            fallback_triton = os.path.join(tempfile.gettempdir(), f"pose_pipeline_triton_cache_{uid_tag}")
            os.makedirs(fallback_triton, exist_ok=True)
            os.environ["TRITON_CACHE_DIR"] = fallback_triton
    if not os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        fallback_ind = os.path.join(tempfile.gettempdir(), f"pose_pipeline_inductor_cache_{uid_tag}")
        os.makedirs(fallback_ind, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = fallback_ind


def is_torch_compile_enabled(deterministic: bool = False) -> bool:
    """判断是否应启用 PyTorch 2.x torch.compile（确定性模式或环境变量禁用时返回 False）。"""
    if deterministic:
        return False
    env_flag = os.environ.get("PP_TORCH_COMPILE", "").strip().lower()
    if env_flag in ("0", "false", "no", "off"):
        return False
    if env_flag in ("1", "true", "yes", "on"):
        return True
    return bool(DEFAULT_ENABLE_TORCH_COMPILE)


def resolve_sam2_variant(
    variant: str | None = None,
    checkpoints_dir: str | None = None,
) -> tuple[str, str]:
    """根据预设名称返回 (model_cfg, checkpoint_path)；若所选权重缺失则自动回退至可用权重。"""
    key = (variant or os.environ.get("PP_SAM2_VARIANT") or DEFAULT_CNOS_SAM2_VARIANT).strip().lower()
    if key in ("b+", "base+"):
        key = "base_plus"
    elif key == "l":
        key = "large"
    elif key == "s":
        key = "small"
    if key not in SAM2_VARIANT_SPECS:
        key = DEFAULT_CNOS_SAM2_VARIANT
    cfg_rel, ckpt_name = SAM2_VARIANT_SPECS[key]
    if checkpoints_dir is None:
        return cfg_rel, ckpt_name
    ckpt_path = os.path.join(checkpoints_dir, ckpt_name)
    if os.path.isfile(ckpt_path):
        return cfg_rel, ckpt_path
    for fb_key in ("large", "base_plus", "small"):
        fb_cfg, fb_name = SAM2_VARIANT_SPECS[fb_key]
        fb_path = os.path.join(checkpoints_dir, fb_name)
        if os.path.isfile(fb_path):
            return fb_cfg, fb_path
    return cfg_rel, ckpt_path

# ---------------------------------------------------------------------------
# 深度、单位与尺度约定
# ---------------------------------------------------------------------------
MIN_DEPTH_M: float = 0.05
MAX_DEPTH_M: float = 10.0

# CAD 网格尺度自动检查约定
MESH_UNIT_WARN_EXTENT_M: float = 2.0
MESH_UNIT_MM_AUTO_SCALE_DIAMETER: float = 10.0

# ---------------------------------------------------------------------------
# 位姿追踪、门控与三级渐进恢复
# ---------------------------------------------------------------------------
DEFAULT_EST_REFINE_ITER: int = 5
DEFAULT_TRACK_REFINE_ITER: int = 2
DEFAULT_KF_SCALE: float = 0.05
DEFAULT_KF_VEL_ALPHA_T: float = 0.85
DEFAULT_KF_DT_MIN_S: float = 1.0 / 120.0
DEFAULT_KF_DT_MAX_S: float = 0.25
DEFAULT_KF_NOMINAL_DT_S: float = 1.0 / 30.0
DEFAULT_MASK_EROSION_KSIZE: int = 3

# 追踪异常触发阈值（严格宽松于 reregister 接受阈值，彻底消除滞回反转死循环）
TRACK_DERR_MIN_M: float = 0.045
TRACK_DERR_DIAM_RATIO: float = 0.30
TRACK_SIL_COV_FAIL: float = 0.55
TRACK_SIL_IOU_WITH_COV_FAIL: float = 0.35
TRACK_SIL_COV_SOFT: float = 0.70

# 重注册/首帧验收阈值（严格收紧于追踪触发阈值）
REREG_DERR_MIN_M: float = 0.035
REREG_DERR_DIAM_RATIO: float = 0.25
REREG_SIL_IOU_MIN: float = 0.50
REREG_SIL_COV_MIN: float = 0.65

# 防抖、冷却与分数改进边际
REREG_DEBOUNCE_FRAMES: int = 2
REREG_COOLDOWN_FRAMES: int = 15
REREG_COOLDOWN_S: float = 1.5
REREG_SCORE_MARGIN: float = 0.15

# Tier-1 局部多假设快速恢复（~15-30 ms）
TIER1_LOCAL_ITERS: int = 3

# _render_consistency 降采样与稳态节流
RENDER_CONSISTENCY_SCALE: float = 0.5
RENDER_CONSISTENCY_STEADY_INTERVAL: int = 2

# ---------------------------------------------------------------------------
# Cutie 2D VOT 默认配置
# ---------------------------------------------------------------------------
DEFAULT_CUTIE_SEG_THRESHOLD: float = 0.10
DEFAULT_CUTIE_USE_LONG_TERM: bool = True
DEFAULT_CUTIE_MAX_MEM_FRAMES: int = 5
DEFAULT_CUTIE_MEM_EVERY: int = 5
DEFAULT_CUTIE_MAX_INTERNAL_SIZE: int = 480

# ---------------------------------------------------------------------------
# RealSense D435 采集与视差域滤波默认配置
# ---------------------------------------------------------------------------
DEFAULT_RS_ENABLE_SPATIAL_FILTER: bool = True
DEFAULT_RS_ENABLE_TEMPORAL_FILTER: bool = False
DEFAULT_RS_ENABLE_HOLE_FILLING: bool = False
DEFAULT_RS_SPATIAL_MAGNITUDE: float = 1.0
DEFAULT_RS_SPATIAL_ALPHA: float = 0.5
DEFAULT_RS_SPATIAL_DELTA: float = 12.0
DEFAULT_RS_FRAMES_QUEUE_SIZE: int = 2
DEFAULT_RS_WARMUP_FRAMES: int = 20

# ---------------------------------------------------------------------------
# CNOSv2 检测/模板渲染默认配置
# ---------------------------------------------------------------------------
DEFAULT_CNOS_CONF_THRESHOLD: float = 0.45
DEFAULT_CNOS_STABILITY_SCORE_THRESH: float = 0.82
DEFAULT_CNOS_POINTS_PER_SIDE: int = 24
DEFAULT_CNOS_MIN_MASK_REGION_AREA: int = 200
DEFAULT_CNOS_TEMPLATE_LEVEL: int = 1  # level1 = 162 视角
DEFAULT_CNOS_TOP_K_AGG: int = 3
DEFAULT_CNOS_PATCH_RERANK_TOP_K: int = 8
DEFAULT_CNOS_PATCH_RERANK_WEIGHT: float = 0.35
DEFAULT_CNOS_NMS_IOU_THRESH: float = 0.25
DEFAULT_CNOS_CROSS_OBJ_IOU_THRESH: float = 0.50
DEFAULT_CNOS_LIGHT_INTENSITY: float = 1.0
DEFAULT_CNOS_AMBIENT_LIGHT: float = 0.35
DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M: float = 0.40

# ---------------------------------------------------------------------------
# Model-Free 3D 重建默认配置
# ---------------------------------------------------------------------------
DEFAULT_MF_MAX_ONBOARDING_FRAMES: int = 60
DEFAULT_MF_NUM_KEYFRAMES: int = 36
DEFAULT_MF_NOM_STEPS: int = 800
DEFAULT_MF_MESH_RESOLUTION: float = 0.003
DEFAULT_MF_MAX_FACES: int = 12000
DEFAULT_MF_TEX_RES: int = 512
DEFAULT_SAM3D_PERSISTENT_WORKER: bool = True
DEFAULT_SAM3D_LOW_VRAM_THRESHOLD_GB: float = 18.5


def adaptive_template_radius(diameter_m: float, min_radius_m: float = DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M) -> float:
    """按物体直径自适应计算模板渲染相机半径，避免大物体裁切与小物体过度模糊。"""
    d = float(diameter_m)
    if not math.isfinite(d) or d <= 0.0:
        return float(min_radius_m)
    return float(max(float(min_radius_m), 2.0 * d))


def adaptive_voxel_resolution(
    diameter_m: float,
    requested_res: float = DEFAULT_MF_MESH_RESOLUTION,
    min_res: float = 0.0015,
    max_res: float = 0.004,
) -> float:
    """按物体直径自适应缩放 TSDF 体素边长，防止细薄物体被过粗截断穿透。"""
    d = float(diameter_m)
    if not math.isfinite(d) or d <= 0.0:
        return float(requested_res)
    auto_res = min(max(d / 60.0, min_res), max_res)
    if math.isfinite(requested_res) and requested_res > 0.0:
        return float(min(requested_res, auto_res) if d < 0.14 else max(min(requested_res, max_res), min_res))
    return float(auto_res)


def adaptive_sdf_trunc(voxel_length_m: float, diameter_m: float | None = None) -> float:
    """计算安全的 TSDF 截断宽度（默认 3×体素，且不超过物体直径的 18%）。"""
    trunc = 3.0 * float(voxel_length_m)
    if diameter_m is not None and math.isfinite(float(diameter_m)) and float(diameter_m) > 0.0:
        trunc = min(trunc, max(2.2 * float(voxel_length_m), 0.18 * float(diameter_m)))
    return float(trunc)


def adaptive_tex_res(diameter_m: float | None = None, default_res: int = DEFAULT_MF_TEX_RES) -> int:
    """小/中等物体默认 512 避免过度欠采样与棋盘噪声，大物体（>=0.25m）自动提升至 1024。"""
    if diameter_m is not None and math.isfinite(float(diameter_m)) and float(diameter_m) >= 0.25:
        return max(int(default_res), 1024)
    return int(default_res)
