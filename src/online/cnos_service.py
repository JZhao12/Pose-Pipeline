"""内存态 CNOS (SAM 2.1 + DINOv3) 在线分割与模板渲染服务。

相比早期 myenv2.0 的关键改进：
1. 全局单次加载 SAM 2.1 + DINOv3 模型并常驻显存，切换物体只加载/计算模板特征。
2. 全程使用 Pose-Pipeline 修复后的 cnosv2 逻辑：
   - 模板渲染在 mm->m 自动缩放后计算居中变换；
   - 模板特征计算施加 RGBA alpha 预乘与 ImageNet 归一化（与查询分支严格一致）；
   - 先挂载 scores 再按 conf_threshold 过滤，杜绝长度错位；
   - 0-proposal 与 0-detection 显式报错并提示最高得分；
   - 通过 Hydra `initialize_config_dir` + overrides 传绝对路径，无需 `os.chdir` 或软链接 hack。
3. 零磁盘中转实时分割：直接输入内存 RGB 数组，返回内存 mask 与可视化叠加图。
4. 模板图片与参考特征按物体名缓存到 `cache/templates/<obj>/` 并带指纹校验，避免重复渲染。
"""
import concurrent.futures
import contextlib
import glob
import hashlib
import inspect
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .assets import (
    DEFAULT_CACHE_DIR,
    REPO_ROOT,
    load_mesh_as_trimesh,
    mesh_fingerprint,
    validate_object_name,
)
from utils.pose_utils import LOST_BBOX, mask_to_bbox
from utils.cnos_utils import (
    compute_patch_match_score,
    get_predefined_poses_path,
    mesh_visual_digest,
    preprocess_rgba_templates_to_norm_tensors,
)

try:
    from config import (
        DEFAULT_CNOS_CONF_THRESHOLD,
        DEFAULT_CNOS_MIN_MASK_REGION_AREA,
        DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M,
        DEFAULT_CNOS_PATCH_RERANK_TOP_K,
        DEFAULT_CNOS_PATCH_RERANK_WEIGHT,
        DEFAULT_CNOS_STABILITY_SCORE_THRESH,
        DEFAULT_CNOS_TEMPLATE_LEVEL,
        DEFAULT_CNOS_TOP_K_AGG,
        adaptive_template_radius,
    )
except ImportError:
    from src.config import (
        DEFAULT_CNOS_CONF_THRESHOLD,
        DEFAULT_CNOS_MIN_MASK_REGION_AREA,
        DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M,
        DEFAULT_CNOS_PATCH_RERANK_TOP_K,
        DEFAULT_CNOS_PATCH_RERANK_WEIGHT,
        DEFAULT_CNOS_STABILITY_SCORE_THRESH,
        DEFAULT_CNOS_TEMPLATE_LEVEL,
        DEFAULT_CNOS_TOP_K_AGG,
        adaptive_template_radius,
    )

# 确保 pyrender 默认走无头 EGL，不影响 Qt GUI 平台插件
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

_MORPH_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)
_U8_RAMP = np.arange(256, dtype=np.uint16)[:, None]

CNOS_DIR = os.path.join(REPO_ROOT, "cnosv2")
PREDEFINED_POSES_PATH = get_predefined_poses_path(CNOS_DIR, DEFAULT_CNOS_TEMPLATE_LEVEL)
# 当模型或预处理版本升级时递增，自动使旧特征缓存失效（v3: 归一化域修复 + 162视角 + patch特征）
FEATURE_CACHE_SCHEMA_VERSION = 3

DEFAULT_RENDER_K = np.array(
    [
        [572.4114, 0.0, 325.2611],
        [0.0, 573.57043, 242.04899],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class TemplateRenderConfig:
    """模板渲染参数。"""
    radius: float = 0.4
    light_intensity: float = 1.0
    img_size: Tuple[int, int] = (480, 640)  # (H, W)


@dataclass
class SegmentResult:
    """单次在线 CNOS 分割的内存返回结果。"""
    mask: np.ndarray                # H×W uint8 (0/1 二值掩码)
    overlay_rgb: np.ndarray         # H×W×3 uint8 RGB 分割叠加图
    best_score: float               # 最高分检测的余弦相似度
    bbox_xywh: List[int]            # [x, y, w, h]
    num_proposals: int              # SAM 2.1 产生的总提案数
    num_matched: int                # 超过 conf_threshold 的检测数
    elapsed_ms: float               # 本次分割耗时 (ms)


@contextlib.contextmanager
def _cnos_import_context(cnos_dir: str = CNOS_DIR):
    """临时将 `cnosv2` 置于导入搜索首位，并剔除主仓库根路径，彻底避免 PEP 420 `src.utils` 命名空间冲突。

    说明：主仓库 `src/utils/` 含 `__init__.py`（regular package），而 `cnosv2/src/utils/` 无 `__init__.py`
    （namespace package）。按 PEP 420 规则，只要 `REPO_ROOT`（或指向它的 `""`/`.`）还在 `sys.path` 中，
    `import src.utils.inout` 就会错误命中主仓库的 `src/utils`；在导入阶段临时剔除主仓库根路径即可根治。
    """
    import importlib

    abs_cnos = os.path.abspath(cnos_dir)
    abs_repo = os.path.abspath(REPO_ROOT)
    if not os.path.isdir(abs_cnos):
        raise FileNotFoundError(f"找不到 cnosv2 目录：{abs_cnos}")

    saved_path = list(sys.path)
    saved_src_modules: Dict[str, object] = {}

    existing_src = sys.modules.get("src")
    need_swap = False
    if existing_src is not None:
        src_file = getattr(existing_src, "__file__", "") or ""
        src_paths = [os.path.abspath(p) for p in (getattr(existing_src, "__path__", []) or [])]
        belongs_only_to_cnos = (
            os.path.abspath(src_file).startswith(abs_cnos)
            if src_file
            else (len(src_paths) > 0 and all(p.startswith(abs_cnos) for p in src_paths))
        )
        if not belongs_only_to_cnos:
            need_swap = True
            for k in list(sys.modules.keys()):
                if k == "src" or k.startswith("src."):
                    saved_src_modules[k] = sys.modules.pop(k)

    # 剔除指向主仓库根的条目（含 "" 和 "."）与重复的 abs_cnos，防止 PEP 420 合并到主仓库 src/
    filtered_path = []
    for p in sys.path:
        ap = os.path.abspath(p or ".")
        if ap in (abs_repo, abs_cnos):
            continue
        filtered_path.append(p)
    sys.path = [abs_cnos] + filtered_path
    importlib.invalidate_caches()
    try:
        yield
    finally:
        sys.path = saved_path
        importlib.invalidate_caches()
        if need_swap:
            for k in list(sys.modules.keys()):
                if k == "src" or k.startswith("src."):
                    sys.modules.pop(k, None)
            sys.modules.update(saved_src_modules)


def _cuda_bf16_autocast(device):
    """在支持 CUDA 的设备上启用 bf16（或回退 fp16）自动混合精度，CPU 返回空上下文。"""
    import torch

    if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        dtype = (
            torch.bfloat16
            if (hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def _build_valid_prompt_mask(
    H: int,
    W: int,
    *,
    depth_m: Optional[np.ndarray] = None,
    exclude_mask: Optional[np.ndarray] = None,
    max_depth_m: float = 10.0,
) -> Optional[np.ndarray]:
    """构建 SAM 2.1 点提示前景裁剪掩码（跳过无效/远背景深度及已稳态追踪物体的内部区域，纯 RGB 场景返回 None）。"""
    valid: Optional[np.ndarray] = None
    if depth_m is not None:
        d = np.asarray(depth_m, dtype=np.float32)
        if d.ndim == 3:
            d = d[..., 0]
        if d.ndim == 2 and d.shape == (H, W):
            fg = np.isfinite(d) & (d >= 0.05) & (d <= float(max_depth_m))
            if np.any(fg):
                # 适度膨胀 15px 保留物体边界与反光深度空洞的点提示召回
                k15 = np.ones((15, 15), dtype=np.uint8)
                valid = cv2.dilate(fg.astype(np.uint8), k15, iterations=1) > 0
    if exclude_mask is not None:
        ex = np.asarray(exclude_mask)
        if ex.ndim == 3:
            ex = np.any(ex > 0, axis=-1)
        else:
            ex = ex > 0
        if ex.ndim == 2 and ex.shape == (H, W) and np.any(ex):
            # 腐蚀 11px 仅排除已追踪物体内部，避免紧邻物体边界被误排
            k11 = np.ones((11, 11), dtype=np.uint8)
            ex_inner = cv2.erode(ex.astype(np.uint8), k11, iterations=1) > 0
            if np.any(ex_inner):
                if valid is None:
                    valid = ~ex_inner
                else:
                    valid = valid & (~ex_inner)
    if valid is None:
        return None
    # 安全阀：若剩余有效区过小（<4%），回退全图网格防止零提案
    if float(np.count_nonzero(valid)) < 0.04 * float(H * W):
        return None
    return valid


def _call_generate_masks(segmentor_model, rgb: np.ndarray, valid_prompt_mask: Optional[np.ndarray] = None):
    """兼容旧/Mock segmentor_model.generate_masks 签名，支持可选 valid_prompt_mask。"""
    if valid_prompt_mask is not None:
        try:
            sig = inspect.signature(segmentor_model.generate_masks)
            if "valid_prompt_mask" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return segmentor_model.generate_masks(rgb, valid_prompt_mask=valid_prompt_mask)
        except (TypeError, ValueError):
            pass
    return segmentor_model.generate_masks(rgb)


def _render_templates_nvdiffrast(
    mesh,
    obj_poses: np.ndarray,
    img_size: List[int],
    intrinsic: np.ndarray,
    light_intensity: float,
    re_center_transform: np.ndarray,
) -> Optional[List[np.ndarray]]:
    """纯 GPU nvdiffrast 批量渲染 162 视角 RGBA 模板（~0.15s，较 pyrender 提速 ~80×），失败返回 None 自动回退 pyrender。"""
    if os.environ.get("PP_CNOS_TEMPLATE_BACKEND", "").strip().lower() == "pyrender":
        return None
    try:
        import nvdiffrast.torch as dr
        import torch
        import torch.nn.functional as F
        try:
            from model_free.texture_baker import (
                _GLCAM_IN_CVCAM,
                _get_glctx,
                _projection_matrix_from_intrinsics_ydown,
            )
        except ImportError:
            from src.model_free.texture_baker import (
                _GLCAM_IN_CVCAM,
                _get_glctx,
                _projection_matrix_from_intrinsics_ydown,
            )
        if not torch.cuda.is_available():
            return None
    except Exception:
        return None

    try:
        m_tri = _coerce_trimesh(mesh)
        if len(m_tri.vertices) < 3 or len(m_tri.faces) < 1:
            return None
        H, W = int(img_size[0]), int(img_size[1])
        if (H % 8) != 0 or (W % 8) != 0:
            return None

        device = torch.device("cuda")
        glctx = _get_glctx(device)

        v_np = np.asarray(m_tri.vertices, dtype=np.float32)
        rc = np.asarray(re_center_transform, dtype=np.float32)
        v_np = v_np @ rc[:3, :3].T + rc[:3, 3][None, :]
        f_np = np.asarray(m_tri.faces, dtype=np.int32)
        n_np = np.asarray(m_tri.vertex_normals, dtype=np.float32)
        if n_np.shape != v_np.shape:
            n_np = np.zeros_like(v_np)
            n_np[:, 2] = 1.0
        else:
            n_np = n_np @ rc[:3, :3].T

        pos_t = torch.as_tensor(np.ascontiguousarray(v_np), dtype=torch.float32, device=device)
        pos_h = torch.cat([pos_t, torch.ones((pos_t.shape[0], 1), dtype=torch.float32, device=device)], dim=-1)
        faces_t = torch.as_tensor(np.ascontiguousarray(f_np), dtype=torch.int32, device=device)
        vnorm_t = F.normalize(torch.as_tensor(np.ascontiguousarray(n_np), dtype=torch.float32, device=device), dim=-1)

        vis = getattr(m_tri, "visual", None)
        tex_t = None
        uv_t = None
        vcol_t = None
        if vis is not None and getattr(vis, "uv", None) is not None and len(np.asarray(vis.uv)) == len(v_np):
            img_pil = getattr(vis, "image", None)
            mat = getattr(vis, "material", None)
            if img_pil is None and mat is not None:
                img_pil = getattr(mat, "image", None)
                if img_pil is None:
                    img_pil = getattr(mat, "baseColorTexture", None)
            if img_pil is not None:
                tex_np = np.asarray(img_pil.convert("RGB"), dtype=np.float32) / 255.0
                tex_t = torch.as_tensor(np.ascontiguousarray(tex_np), dtype=torch.float32, device=device).unsqueeze(0)
                uv_raw = np.nan_to_num(np.asarray(vis.uv, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
                uv_gl = np.stack([uv_raw[:, 0], 1.0 - uv_raw[:, 1]], axis=-1)
                uv_t = torch.as_tensor(np.ascontiguousarray(uv_gl), dtype=torch.float32, device=device)
        if tex_t is None and vis is not None and getattr(vis, "vertex_colors", None) is not None:
            vc_raw = np.asarray(vis.vertex_colors)
            vc = vc_raw.astype(np.float32)
            if vc.ndim == 2 and len(vc) == len(v_np) and vc.shape[1] >= 3:
                if np.issubdtype(vc_raw.dtype, np.integer) or float(vc.max()) > 1.5:
                    vc = vc / 255.0
                vcol_t = torch.as_tensor(np.ascontiguousarray(vc[:, :3]), dtype=torch.float32, device=device)
        if tex_t is None and vcol_t is None:
            base_rgb = np.array([0.75, 0.75, 0.75], dtype=np.float32)
            mat = getattr(vis, "material", None) if vis is not None else None
            bcf = getattr(mat, "baseColorFactor", None) if mat is not None else None
            if bcf is None and mat is not None:
                bcf = getattr(mat, "diffuse", None)
            if bcf is not None and len(bcf) >= 3:
                arr_raw = np.asarray(bcf[:3])
                arr_c = arr_raw.astype(np.float32)
                base_rgb = arr_c / 255.0 if (np.issubdtype(arr_raw.dtype, np.integer) or float(arr_c.max()) > 1.5) else arr_c
            vcol_t = torch.as_tensor(base_rgb, dtype=torch.float32, device=device).view(1, 3).expand(len(v_np), 3).contiguous()

        K_f = np.asarray(intrinsic, dtype=np.float32).reshape(3, 3)
        proj_gl = torch.as_tensor(
            _projection_matrix_from_intrinsics_ydown(K_f, H, W, znear=0.05, zfar=100.0) @ _GLCAM_IN_CVCAM,
            dtype=torch.float32,
            device=device,
        )
        poses_t = torch.as_tensor(np.asarray(obj_poses, dtype=np.float32), device=device)
        N = int(poses_t.shape[0])

        li = float(light_intensity)
        ambient = float(np.clip(0.35 * max(li, 0.2), 0.20, 0.45))
        ang = np.deg2rad(35.0)
        # OpenCV 相机系下（X 右、Y 下、Z 前）与 pyrender 补光灯同侧对齐
        l_fill = torch.tensor([float(np.sin(ang)), 0.0, -float(np.cos(ang))], dtype=torch.float32, device=device).view(1, 1, 1, 3)

        out_rgba: List[np.ndarray] = []
        # 按分辨率自适应分块，避免 720p/1080p 下显存峰值过高
        chunk = max(8, min(54, int(18_000_000 // max(H * W, 1))))
        with torch.inference_mode():
            for s in range(0, N, chunk):
                e = min(N, s + chunk)
                ob_c = poses_t[s:e]
                v_cam = torch.einsum("bij,vj->bvi", ob_c[:, :3, :], pos_h)
                v_cam_h = torch.cat([v_cam, torch.ones_like(v_cam[..., :1])], dim=-1)
                v_clip = torch.einsum("ij,bvj->bvi", proj_gl, v_cam_h).contiguous()
                n_cam = F.normalize(torch.einsum("bij,vj->bvi", ob_c[:, :3, :3], vnorm_t), dim=-1).contiguous()

                rast, rast_db = dr.rasterize(glctx, v_clip, faces_t, resolution=[H, W])
                hit = (rast[..., 3:4] > 0)
                if tex_t is not None and uv_t is not None:
                    uv_i, uv_da = dr.interpolate(uv_t.unsqueeze(0), rast, faces_t, rast_db=rast_db, diff_attrs="all")
                    albedo = dr.texture(tex_t, uv_i, uv_da=uv_da, filter_mode="linear")
                else:
                    albedo, _ = dr.interpolate(vcol_t.unsqueeze(0), rast, faces_t)

                pts_i, _ = dr.interpolate(v_cam.contiguous(), rast, faces_t)
                n_i, _ = dr.interpolate(n_cam, rast, faces_t)
                n_i = F.normalize(n_i, dim=-1)
                view_dir = F.normalize(-pts_i, dim=-1)
                dot_main = (n_i * view_dir).sum(dim=-1, keepdim=True)
                n_i = torch.where(dot_main < 0.0, -n_i, n_i)
                diff_main = dot_main.abs().clamp(0.0, 1.0)
                diff_fill = (n_i * l_fill).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)

                shade = (ambient + 0.58 * li * diff_main + 0.32 * li * diff_fill).clamp(0.0, 1.35)
                rgb = (albedo * shade).clamp(0.0, 1.0) * hit.float()
                alpha = hit.float()
                rgba = torch.cat([rgb, alpha], dim=-1)
                rgba = torch.flip(rgba, dims=[1])
                rgba_u8 = (rgba * 255.0).round().clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
                for b_i in range(e - s):
                    out_rgba.append(np.ascontiguousarray(rgba_u8[b_i]))
        return out_rgba
    except Exception as exc:
        logging.debug("GPU nvdiffrast 模板渲染跳过，回退 pyrender：%s", exc)
        return None


def _pyrender_capabilities(render_fn) -> Tuple[bool, bool]:
    """检测 pyrender.render 是否支持可选内存返回与落盘控制参数（每次渲染仅调用一次，零 id 复用风险）。"""
    try:
        params = inspect.signature(render_fn).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        return (
            has_varkw or ("return_images" in params),
            has_varkw or ("save_to_disk" in params),
        )
    except (TypeError, ValueError):
        return (False, False)


def render_mask_overlay(
    rgb: np.ndarray,
    masks: List[np.ndarray],
    scores: Optional[List[float]] = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """纯内存生成高对比度分割叠加预览图（ROI uint8 混合 + 形态学轮廓 + 分数标注）。"""
    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    h, w = rgb_u8.shape[:2]
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    palette = (
        (0, 230, 255),
        (50, 255, 100),
        (255, 180, 0),
        (255, 80, 180),
        (140, 140, 255),
    )

    a_f = float(np.clip(alpha, 0.0, 1.0))
    a_q = int(round(a_f * 256.0))
    ia_q = 256 - a_q
    g_scaled = _U8_RAMP * ia_q
    first_bbox: Optional[Tuple[int, int, int, int]] = None

    for idx, raw_mask in enumerate(masks):
        arr = np.asarray(raw_mask)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.dtype == np.uint8 and arr.ndim == 2:
            m_src = arr
        else:
            m_src = (arr > 0).astype(np.uint8)
        bx, by, bw, bh = cv2.boundingRect(m_src)
        if bw <= 0 or bh <= 0:
            continue
        if idx == 0:
            first_bbox = (bx, by, bw, bh)

        # 扩展 1px 边界，使 3×3 形态学梯度轮廓与全图结果严格等价
        x0 = max(0, bx - 1)
        y0 = max(0, by - 1)
        x1 = min(w, bx + bw + 1)
        y1 = min(h, by + bh + 1)

        m_roi_u8 = m_src[y0:y1, x0:x1]
        out_roi = out[y0:y1, x0:x1]
        col = palette[idx % len(palette)]
        if idx == 0:
            col_scaled = np.array(
                (col[0] * a_q + 128, col[1] * a_q + 128, col[2] * a_q + 128),
                dtype=np.uint16,
            )
            lut = ((g_scaled + col_scaled) >> 8).astype(np.uint8).reshape(256, 1, 3)
            blended = cv2.LUT(out_roi, lut)
        else:
            blended = np.empty_like(out_roi)
            blended[:] = col
            cv2.addWeighted(blended, a_f, out_roi, 1.0 - a_f, 0.0, dst=blended)
        cv2.copyTo(blended, m_roi_u8, out_roi)

        # 仅在紧凑 ROI 上执行 3×3 形态学梯度，并用位或直接写入 255 白色轮廓（零布尔索引拷贝）
        m_255 = cv2.compare(m_roi_u8, 0, cv2.CMP_GT)
        edge_255 = cv2.morphologyEx(m_255, cv2.MORPH_GRADIENT, _MORPH_KERNEL_3X3)
        out_roi |= edge_255[..., None]

    if masks and scores:
        if first_bbox is not None:
            x, y, bw, bh = first_bbox
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
            label = f"score={scores[0]:.3f}"
            ty = max(20, y - 6)
            cv2.putText(
                out,
                label,
                (x, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                out,
                label,
                (x, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return out


@contextlib.contextmanager
def _relaxed_determinism():
    """在 SAM 2.1 / DINOv3 推理期间放宽严格确定性告警。

    原因：FoundationPose.register() 内部会调用 set_seed(0) 开启全局
    `torch.use_deterministic_algorithms(True, warn_only=False)`；若用户之后再次点击
    Segment，SAM 2.1 某些非确定性算子可能触发 RuntimeError。
    """
    import torch

    if not hasattr(torch, "are_deterministic_algorithms_enabled"):
        yield
        return
    was_enabled = bool(torch.are_deterministic_algorithms_enabled())
    was_warn_only = bool(
        torch.is_deterministic_algorithms_warn_only_enabled()
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
        else False
    )
    if was_enabled and not was_warn_only:
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        if was_enabled and not was_warn_only:
            torch.use_deterministic_algorithms(True, warn_only=False)


def _coerce_trimesh(mesh) -> "trimesh.Trimesh":
    """将输入 `trimesh.Trimesh` / `trimesh.Scene` 规范化为独立拷贝的非空 `trimesh.Trimesh`。"""
    import trimesh

    if isinstance(mesh, trimesh.Scene):
        dumped = mesh.dump()
        if not dumped:
            raise ValueError("输入 trimesh.Scene 不包含任何几何体")
        mesh_obj = trimesh.util.concatenate(dumped)
    elif isinstance(mesh, trimesh.Trimesh):
        mesh_obj = mesh.copy()
    else:
        raise TypeError(f"期望 trimesh.Trimesh 或 trimesh.Scene，收到 {type(mesh).__name__}")

    if not isinstance(mesh_obj, trimesh.Trimesh) or len(mesh_obj.vertices) == 0 or len(mesh_obj.faces) == 0:
        raise ValueError("输入 mesh 无效（顶点数或面数为 0）")
    if not np.all(np.isfinite(mesh_obj.vertices)):
        raise ValueError("输入 mesh 顶点包含 NaN/Inf")
    return mesh_obj


def _in_memory_mesh_fingerprint(mesh_obj: "trimesh.Trimesh") -> Dict[str, object]:
    """为内存态 trimesh 生成包含几何与外观纹理的稳定指纹，用于模板缓存失效校验。"""
    verts = np.asarray(mesh_obj.vertices)
    faces = np.asarray(mesh_obj.faces)
    return {
        "in_memory": True,
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "sha256": mesh_visual_digest(mesh_obj),
    }


def _norm_json_like(obj):
    if isinstance(obj, (list, tuple)):
        return [_norm_json_like(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _norm_json_like(v) for k, v in obj.items()}
    return obj


def _meta_matches(existing: Dict, expected: Dict) -> bool:
    if not isinstance(existing, dict):
        return False
    if existing.get("schema_version") != expected.get("schema_version"):
        return False
    if _norm_json_like(existing.get("mesh")) != _norm_json_like(expected.get("mesh")):
        return False
    if abs(float(existing.get("radius", -1.0)) - float(expected["radius"])) > 1e-6:
        return False
    if abs(float(existing.get("light_intensity", -1.0)) - float(expected["light_intensity"])) > 1e-6:
        return False
    if list(existing.get("img_size", [])) != list(expected["img_size"]):
        return False
    if "num_views" in existing or "num_views" in expected:
        try:
            if int(existing.get("num_views", -1)) != int(expected.get("num_views", -2)):
                return False
        except (TypeError, ValueError):
            return False
    old_K = existing.get("K")
    new_K = expected.get("K")
    if old_K is None or new_K is None:
        return False
    return bool(np.allclose(np.asarray(old_K, dtype=np.float64), np.asarray(new_K, dtype=np.float64), atol=1e-2))


class CNOSService:
    """常驻内存的 CNOS (SAM 2.1 + DINOv3) 模板管理与实时分割服务。"""

    def __init__(
        self,
        *,
        cnos_dir: str = CNOS_DIR,
        cache_dir: str = DEFAULT_CACHE_DIR,
        default_stability_score_thresh: float = DEFAULT_CNOS_STABILITY_SCORE_THRESH,
        device: Optional[str] = None,
        template_level: int = DEFAULT_CNOS_TEMPLATE_LEVEL,
    ):
        self.cnos_dir = os.path.abspath(cnos_dir)
        self.cache_dir = os.path.abspath(cache_dir)
        self.default_stability_score_thresh = float(default_stability_score_thresh)
        self.template_level = int(template_level)
        self._preferred_device = device

        self._model = None
        self._metric = None
        self._device = None
        self._detections_cls = None
        self._crop_resize_pad_cls = None
        self._offloaded = False
        self._ref_feats_cache: Dict[str, Tuple[Dict, object]] = {}
        self._ref_patch_cache: Dict[str, Tuple[Dict, object, object]] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def offload_to_cpu(self) -> None:
        """将 CNOS (SAM 2.1 + DINOv3 + 缓存特征) 卸载至 CPU 内存，释放 24 GB 显存供 3D 重建使用。"""
        if self._model is None or getattr(self, "_offloaded", False):
            return
        import torch
        try:
            self._model.descriptor_model = self._model.descriptor_model.to("cpu")
            self._model.descriptor_model.model = self._model.descriptor_model.model.to("cpu")
            self._model.descriptor_model.model.device = torch.device("cpu")
            if hasattr(self._model.segmentor_model, "predictor"):
                self._model.segmentor_model.predictor.model = (
                    self._model.segmentor_model.predictor.model.to("cpu")
                )
            for k, (meta, feats) in list(self._ref_feats_cache.items()):
                if torch.is_tensor(feats):
                    self._ref_feats_cache[k] = (meta, feats.detach().cpu())
            for k, (meta, pf, fg) in list(self._ref_patch_cache.items()):
                self._ref_patch_cache[k] = (
                    meta,
                    pf.detach().cpu() if torch.is_tensor(pf) else pf,
                    fg.detach().cpu() if torch.is_tensor(fg) else fg,
                )
            self._offloaded = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logging.warning(f"CNOSService 卸载至 CPU 失败：{exc}")

    def _submodules_drifted_off_device(self, target_dev) -> bool:
        """检查共享 SAM 2.1 或 DINOv3 子模块是否已被外部组件迁移离目标设备。"""
        if self._model is None:
            return False
        t_type = target_dev.type
        for sub in (
            getattr(getattr(self._model, "descriptor_model", None), "model", None),
            getattr(getattr(getattr(self._model, "segmentor_model", None), "predictor", None), "model", None),
        ):
            if sub is None or not callable(getattr(sub, "parameters", None)):
                continue
            try:
                p = next(sub.parameters())
                if p.device.type != t_type:
                    return True
            except StopIteration:
                continue
        return False

    def restore_to_gpu(self, *, force: bool = False) -> None:
        """将已卸载或设备漂移的 CNOS 模型与特征恢复至目标设备。"""
        if self._model is None:
            return
        import torch
        dev = self._device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not force and not getattr(self, "_offloaded", False) and not self._submodules_drifted_off_device(dev):
            return
        self._model.descriptor_model = self._model.descriptor_model.to(dev).eval()
        self._model.descriptor_model.model = self._model.descriptor_model.model.to(dev).eval()
        self._model.descriptor_model.model.device = dev
        if hasattr(self._model.segmentor_model, "predictor"):
            self._model.segmentor_model.predictor.model = (
                self._model.segmentor_model.predictor.model.to(dev).eval()
            )
        for k, (meta, feats) in list(self._ref_feats_cache.items()):
            if torch.is_tensor(feats):
                self._ref_feats_cache[k] = (meta, feats.to(dev))
        for k, (meta, pf, fg) in list(self._ref_patch_cache.items()):
            self._ref_patch_cache[k] = (
                meta,
                pf.to(dev) if torch.is_tensor(pf) else pf,
                fg.to(dev) if torch.is_tensor(fg) else fg,
            )
        self._offloaded = False

    def ensure_loaded(self, status_cb: Optional[Callable[[str], None]] = None) -> None:
        """懒加载 SAM 2.1 + DINOv3 模型（整个进程只执行一次）。"""
        if self._model is not None:
            return

        if status_cb:
            status_cb("正在加载 CNOS 模型 (SAM 2.1 + DINOv3)...")

        import torch
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from hydra.utils import instantiate

        sam2_repo = os.path.join(self.cnos_dir, "sam2_repo")
        dinov3_repo = os.path.join(self.cnos_dir, "dinov3_repo")
        config_dir = os.path.join(self.cnos_dir, "configs")
        if not os.path.isdir(sam2_repo):
            raise FileNotFoundError(f"缺少 SAM2 仓库：{sam2_repo}")
        if not os.path.isdir(dinov3_repo):
            raise FileNotFoundError(f"缺少 DINOv3 仓库：{dinov3_repo}")
        try:
            from config import resolve_sam2_variant
        except ImportError:
            from src.config import resolve_sam2_variant
        sam2_cfg, sam2_ckpt = resolve_sam2_variant(
            checkpoints_dir=os.path.join(sam2_repo, "checkpoints")
        )

        with _cnos_import_context(self.cnos_dir):
            from src.model.loss import Similarity
            from src.model.utils import Detections
            from src.utils.bbox_utils import CropResizePad

            gh = GlobalHydra.instance()
            prev_hydra = gh.hydra if gh.is_initialized() else None
            if prev_hydra is not None:
                gh.clear()
            try:
                with initialize_config_dir(
                    version_base=None,
                    config_dir=config_dir,
                    job_name="cnos_online",
                ):
                    cfg = compose(
                        config_name="run_inference.yaml",
                        overrides=[
                            f"user.sam2_repo={sam2_repo}",
                            f"user.dinov3_repo={dinov3_repo}",
                            f"model.segmentor_model.sam.model_cfg={sam2_cfg}",
                            f"model.segmentor_model.sam.checkpoint_path={sam2_ckpt}",
                        ],
                    )
                if "fast_sam" not in str(cfg.model.segmentor_model._target_):
                    cfg.model.segmentor_model.stability_score_thresh = self.default_stability_score_thresh
                model = instantiate(cfg.model)
            finally:
                gh.clear()
                if prev_hydra is not None:
                    gh.initialize(prev_hydra)

        if self._preferred_device is not None:
            device = torch.device(self._preferred_device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model.descriptor_model = model.descriptor_model.to(device).eval()
        model.descriptor_model.model = model.descriptor_model.model.to(device).eval()
        model.descriptor_model.model.device = device
        if hasattr(model.segmentor_model, "predictor"):
            model.segmentor_model.predictor.model = (
                model.segmentor_model.predictor.model.to(device).eval()
            )
        else:
            model.segmentor_model.model.setup_model(device=device, verbose=True)

        self._model = model
        self._metric = Similarity()
        self._device = device
        self._detections_cls = Detections
        self._crop_resize_pad_cls = CropResizePad
        logging.info(f"CNOS 模型已加载到 {device}")

    def _render_templates_impl(
        self,
        obj_name: str,
        mesh_meta: Dict,
        mesh_loader: Callable[[], Tuple[object, float]],
        *,
        K: Optional[np.ndarray] = None,
        render_cfg: Optional[TemplateRenderConfig] = None,
        force: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
        _return_in_memory: bool = False,
    ):
        """共享模板渲染实现：按需渲染 42 视角模板到 `cache/templates/<obj_name>/`。"""
        obj_name = validate_object_name(obj_name)
        cfg = render_cfg or TemplateRenderConfig()
        intrinsic = DEFAULT_RENDER_K.copy() if K is None else np.asarray(K, dtype=np.float64).reshape(3, 3)

        cache_root_real = os.path.realpath(self.cache_dir)
        template_dir = os.path.join(self.cache_dir, obj_name)
        if os.path.islink(template_dir):
            raise ValueError(f"禁止使用符号链接作为模板缓存目录：{template_dir!r}")
        template_dir_real = os.path.realpath(template_dir)
        if (
            os.path.commonpath([cache_root_real, template_dir_real]) != cache_root_real
            or template_dir_real == cache_root_real
        ):
            raise ValueError(f"非法模板缓存路径（越界）：{template_dir!r}")

        meta_path = os.path.join(template_dir, "meta.json")
        poses_path = get_predefined_poses_path(self.cnos_dir, getattr(self, "template_level", DEFAULT_CNOS_TEMPLATE_LEVEL))
        poses = np.load(poses_path)
        n_views = int(poses.shape[0])

        expected_meta = {
            "schema_version": FEATURE_CACHE_SCHEMA_VERSION,
            "mesh": mesh_meta,
            "radius": float(cfg.radius),
            "light_intensity": float(cfg.light_intensity),
            "img_size": [int(cfg.img_size[0]), int(cfg.img_size[1])],
            "K": intrinsic.tolist(),
            "num_views": n_views,
        }

        if not force and os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    existing_meta = json.load(f)
                pngs = sorted(glob.glob(os.path.join(template_dir, "*.png")))
                if len(pngs) == n_views and _meta_matches(existing_meta, expected_meta):
                    if status_cb:
                        status_cb(f"复用模板缓存 ({n_views} 视角): {obj_name}")
                    if _return_in_memory:
                        return template_dir, expected_meta, None, None
                    return template_dir, expected_meta
            except Exception as e:
                logging.warning(f"读取模板缓存元信息失败，将重新渲染：{e}")

        if status_cb:
            status_cb(f"正在渲染 {obj_name} 的 {n_views} 个视角模板...")

        # 安全清理旧缓存目录（已完成 obj_name + commonpath 越界与软链校验，绝不使用 os.system rm -rf）
        if os.path.isdir(template_dir):
            shutil.rmtree(template_dir)
        os.makedirs(template_dir, exist_ok=True)

        import pyrender

        with _cnos_import_context(self.cnos_dir):
            from src.poses.pyrender import render as pyrender_render
            from src.utils.trimesh_utils import as_mesh

        mesh, diameter = mesh_loader()
        if diameter > 10.0:
            logging.info(f"{obj_name}: 网格直径 {diameter:.1f} > 10，模板渲染自动按 mm->m (×0.001) 缩放")
            mesh.apply_scale(0.001)
            diameter *= 0.001

        # 自适应模板渲染半径：确保大物体（直径>0.2m）在 0.4m 处不被裁切，同时尊重显式更大的 cfg.radius
        eff_radius = max(float(cfg.radius), adaptive_template_radius(diameter, min_radius_m=DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M))
        poses = poses.copy()
        poses[:, :3, 3] = (poses[:, :3, 3] / 1000.0) * eff_radius

        re_center_transform = np.eye(4, dtype=np.float64)
        re_center_transform[:3, 3] = -mesh.bounding_box.centroid

        rendered_rgba: Optional[List[np.ndarray]] = None
        flush_save_fn: Optional[Callable[..., None]] = None

        # Phase 3: 优先走 GPU nvdiffrast 批量模板渲染（162 视角 ~0.15s，较 pyrender 提速 ~80×），失败自动回退 pyrender
        gpu_rgba = _render_templates_nvdiffrast(
            mesh=as_mesh(mesh),
            obj_poses=poses,
            img_size=[int(cfg.img_size[0]), int(cfg.img_size[1])],
            intrinsic=intrinsic,
            light_intensity=float(cfg.light_intensity),
            re_center_transform=re_center_transform,
        )
        if gpu_rgba is not None and len(gpu_rgba) == len(poses):
            rendered_rgba = gpu_rgba
            pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=min(4, max(1, os.cpu_count() or 2)),
                thread_name_prefix="cnos_tpl_io",
            )

            def _write_one_gpu_png(idx_and_rgba: Tuple[int, np.ndarray]) -> None:
                i, arr = idx_and_rgba
                arr_u8 = np.asarray(arr, dtype=np.uint8)
                out_path = os.path.join(template_dir, f"{i:06d}.png")
                bgra = cv2.cvtColor(arr_u8, cv2.COLOR_RGBA2BGRA)
                if not cv2.imwrite(out_path, bgra):
                    Image.fromarray(arr_u8).save(out_path)
                    if not os.path.isfile(out_path):
                        raise OSError(f"写入模板 PNG 失败：{out_path}")

            try:
                futures = [pool.submit(_write_one_gpu_png, (i, img)) for i, img in enumerate(rendered_rgba)]
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise

            def _flush_gpu_disk_cache(*, write_meta: bool = True, raise_on_error: bool = True) -> None:
                first_err: Optional[BaseException] = None
                try:
                    for fut in futures:
                        try:
                            fut.result()
                        except BaseException as exc:
                            if first_err is None:
                                first_err = exc
                    if first_err is None and write_meta:
                        with open(meta_path, "w", encoding="utf-8") as f:
                            json.dump(expected_meta, f, indent=2)
                finally:
                    pool.shutdown(wait=True)
                if first_err is not None:
                    if raise_on_error:
                        raise first_err
                    logging.warning(f"后台保存模板缓存失败（保留上游异常）：{first_err}")

            if _return_in_memory:
                flush_save_fn = _flush_gpu_disk_cache
                return template_dir, expected_meta, rendered_rgba, flush_save_fn
            _flush_gpu_disk_cache(write_meta=True, raise_on_error=True)
            if status_cb:
                status_cb(f"模板渲染完成 ({len(rendered_rgba)} 视角, GPU): {obj_name}")
            return template_dir, expected_meta

        pymesh = pyrender.Mesh.from_trimesh(as_mesh(mesh))
        has_ret_imgs, has_save_flag = _pyrender_capabilities(pyrender_render)

        if _return_in_memory and has_ret_imgs and has_save_flag:
            rendered_rgba = pyrender_render(
                mesh=pymesh,
                output_dir=None,
                obj_poses=poses,
                img_size=[int(cfg.img_size[0]), int(cfg.img_size[1])],
                intrinsic=intrinsic,
                light_itensity=float(cfg.light_intensity),
                re_center_transform=re_center_transform,
                return_images=True,
                save_to_disk=False,
            )
            if not rendered_rgba:
                raise RuntimeError(f"pyrender 未返回任何渲染模板：{obj_name}")

            # 后台线程并行用 cv2.imwrite 落盘，与 GPU DINOv3 特征提取完全重叠；返回前校验结果并按 feats_ok 决定是否写 meta.json
            pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=min(4, max(1, os.cpu_count() or 2)),
                thread_name_prefix="cnos_tpl_io",
            )

            def _write_one_png(idx_and_rgba: Tuple[int, np.ndarray]) -> None:
                i, arr = idx_and_rgba
                arr_u8 = np.asarray(arr, dtype=np.uint8)
                out_path = os.path.join(template_dir, f"{i:06d}.png")
                bgra = cv2.cvtColor(arr_u8, cv2.COLOR_RGBA2BGRA)
                if not cv2.imwrite(out_path, bgra):
                    Image.fromarray(arr_u8).save(out_path)
                    if not os.path.isfile(out_path):
                        raise OSError(f"写入模板 PNG 失败：{out_path}")

            try:
                futures = [
                    pool.submit(_write_one_png, (i, img)) for i, img in enumerate(rendered_rgba)
                ]
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise

            def _flush_disk_cache(*, write_meta: bool = True, raise_on_error: bool = True) -> None:
                first_err: Optional[BaseException] = None
                try:
                    for fut in futures:
                        try:
                            fut.result()
                        except BaseException as exc:
                            if first_err is None:
                                first_err = exc
                    if first_err is None and write_meta:
                        with open(meta_path, "w", encoding="utf-8") as f:
                            json.dump(expected_meta, f, indent=2)
                finally:
                    pool.shutdown(wait=True)
                if first_err is not None:
                    if raise_on_error:
                        raise first_err
                    logging.warning(f"后台保存模板缓存失败（保留上游异常）：{first_err}")

            flush_save_fn = _flush_disk_cache
        elif _return_in_memory and has_ret_imgs:
            rendered_rgba = pyrender_render(
                mesh=pymesh,
                output_dir=template_dir,
                obj_poses=poses,
                img_size=[int(cfg.img_size[0]), int(cfg.img_size[1])],
                intrinsic=intrinsic,
                light_itensity=float(cfg.light_intensity),
                re_center_transform=re_center_transform,
                return_images=True,
            )

            def _flush_meta_only(*, write_meta: bool = True, raise_on_error: bool = True) -> None:
                if not write_meta:
                    return
                try:
                    with open(meta_path, "w", encoding="utf-8") as f:
                        json.dump(expected_meta, f, indent=2)
                except BaseException as exc:
                    if raise_on_error:
                        raise
                    logging.warning(f"写入模板 meta.json 失败（保留上游异常）：{exc}")

            flush_save_fn = _flush_meta_only
        else:
            pyrender_render(
                mesh=pymesh,
                output_dir=template_dir,
                obj_poses=poses,
                img_size=[int(cfg.img_size[0]), int(cfg.img_size[1])],
                intrinsic=intrinsic,
                light_itensity=float(cfg.light_intensity),
                re_center_transform=re_center_transform,
            )
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(expected_meta, f, indent=2)

        if status_cb:
            status_cb(f"模板渲染完成 ({n_views} 视角): {obj_name}")
        if _return_in_memory:
            return template_dir, expected_meta, rendered_rgba, flush_save_fn
        return template_dir, expected_meta

    def render_templates(
        self,
        obj_name: str,
        mesh_path: str,
        *,
        K: Optional[np.ndarray] = None,
        render_cfg: Optional[TemplateRenderConfig] = None,
        force: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
        preloaded_mesh=None,
    ) -> Tuple[str, Dict]:
        """按需渲染 42 视角模板到 `cache/templates/<obj_name>/`，命中缓存则跳过。"""
        obj_name = validate_object_name(obj_name)
        def _load_from_disk():
            with _cnos_import_context(self.cnos_dir):
                from src.utils.trimesh_utils import as_mesh

            if preloaded_mesh is not None:
                mesh = _coerce_trimesh(preloaded_mesh)
            else:
                import trimesh

                mesh = trimesh.load_mesh(mesh_path)
            diameter = float(np.linalg.norm(as_mesh(mesh).extents))
            return mesh, diameter

        return self._render_templates_impl(
            obj_name=obj_name,
            mesh_meta=mesh_fingerprint(mesh_path),
            mesh_loader=_load_from_disk,
            K=K,
            render_cfg=render_cfg,
            force=force,
            status_cb=status_cb,
        )

    def _prepare_feats_from_templates(
        self,
        obj_name: str,
        template_dir: str,
        expected_meta: Dict,
        *,
        force_rerender: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
        templates_rgba: Optional[List[np.ndarray]] = None,
    ):
        # 1. 命中进程内显存缓存（仅当未强制重渲染且未传入新渲染内存模板时复用）
        cached = self._ref_feats_cache.get(obj_name)
        if not force_rerender and templates_rgba is None and cached is not None:
            cached_meta, cached_feats = cached
            if _meta_matches(cached_meta, expected_meta):
                if status_cb:
                    status_cb(f"复用内存模板特征: {obj_name} {tuple(cached_feats.shape)}")
                return cached_feats

        import torch
        import torchvision.transforms as T

        # 2. 命中磁盘特征缓存
        feats_path = os.path.join(template_dir, "ref_feats.pt")
        if not force_rerender and templates_rgba is None and os.path.isfile(feats_path):
            try:
                payload = torch.load(feats_path, map_location=self._device, weights_only=False)
                if (
                    isinstance(payload, dict)
                    and _meta_matches(payload.get("meta", {}), expected_meta)
                    and torch.is_tensor(payload.get("feats"))
                ):
                    ref_feats = payload["feats"].to(self._device)
                    self._ref_feats_cache[obj_name] = (expected_meta, ref_feats)
                    if torch.is_tensor(payload.get("patch_feats")) and torch.is_tensor(payload.get("patch_fg")):
                        self._ref_patch_cache[obj_name] = (
                            expected_meta,
                            payload["patch_feats"].to(self._device),
                            payload["patch_fg"].to(self._device),
                        )
                    if status_cb:
                        status_cb(f"复用磁盘模板特征缓存: {obj_name} {tuple(ref_feats.shape)}")
                    return ref_feats
            except Exception as e:
                logging.warning(f"读取特征缓存失败，将重新提取：{e}")

        # 3. 提取 DINOv3 参考特征（与查询分支严格一致：先 ImageNet 归一化再按 alpha 屏蔽背景并 0.0 补边）
        self.restore_to_gpu()
        if status_cb:
            status_cb(f"正在提取 {obj_name} 的 DINOv3 模板特征...")

        rgba_sources: List[np.ndarray] = []
        if templates_rgba is not None:
            rgba_sources = [np.asarray(arr, dtype=np.uint8) for arr in templates_rgba]
        else:
            template_paths = sorted(glob.glob(os.path.join(template_dir, "*.png")))
            if not template_paths:
                raise FileNotFoundError(f"模板目录为空：{template_dir}")
            for path in template_paths:
                with Image.open(path) as image:
                    if image.mode in ("RGBA", "LA"):
                        rgba_sources.append(np.array(image.convert("RGBA"), dtype=np.uint8))
                    else:
                        rgba_sources.append(np.array(image.convert("RGB"), dtype=np.uint8))

        proposal_processor = self._crop_resize_pad_cls(224)
        templates_norm = preprocess_rgba_templates_to_norm_tensors(
            rgba_sources, proposal_processor, self._device
        )
        if templates_norm is None or templates_norm.shape[0] == 0:
            raise RuntimeError(f"{template_dir} 中所有渲染模板均为空，请检查 CAD mesh 与渲染半径")

        patch_feats = None
        patch_fg = None
        with torch.inference_mode(), _relaxed_determinism(), _cuda_bf16_autocast(self._device):
            if callable(getattr(self._model.descriptor_model, "compute_cls_and_patch_features", None)):
                ref_feats_raw, patch_feats_raw, patch_fg_raw = (
                    self._model.descriptor_model.compute_cls_and_patch_features(templates_norm)
                )
                if patch_feats_raw is not None:
                    patch_feats = patch_feats_raw.detach().clone()
                    patch_fg = patch_fg_raw.detach().clone()
            else:
                ref_feats_raw = self._model.descriptor_model.compute_features(
                    templates_norm, token_name="x_norm_clstoken"
                )
        ref_feats = ref_feats_raw.detach().float().clone()

        self._ref_feats_cache[obj_name] = (expected_meta, ref_feats)
        if patch_feats is not None and patch_fg is not None:
            self._ref_patch_cache[obj_name] = (expected_meta, patch_feats, patch_fg)
            # 限制 patch 缓存上限防止长时间切换多物体导致显存无界增长
            while len(self._ref_patch_cache) > 16:
                oldest_k = next(iter(self._ref_patch_cache))
                if oldest_k == obj_name:
                    break
                self._ref_patch_cache.pop(oldest_k, None)
        else:
            self._ref_patch_cache.pop(obj_name, None)
        try:
            save_payload = {"meta": expected_meta, "feats": ref_feats.detach().cpu()}
            if patch_feats is not None and patch_fg is not None:
                save_payload["patch_feats"] = patch_feats.detach().cpu()
                save_payload["patch_fg"] = patch_fg.detach().cpu()
            torch.save(save_payload, feats_path)
        except Exception as e:
            logging.warning(f"保存特征缓存失败（不影响运行）：{e}")

        if status_cb:
            status_cb(f"模板特征就绪: {obj_name} {tuple(ref_feats.shape)}")
        return ref_feats

    def prepare_object(
        self,
        obj_name: str,
        mesh_path: str,
        *,
        K: Optional[np.ndarray] = None,
        render_cfg: Optional[TemplateRenderConfig] = None,
        force_rerender: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
        preloaded_mesh=None,
    ):
        """确保物体模板已渲染且 DINOv3 参考特征已在显存就绪。"""
        obj_name = validate_object_name(obj_name)
        self.ensure_loaded(status_cb=status_cb)
        if getattr(self, "_offloaded", False):
            self.restore_to_gpu()

        def _load_from_disk():
            with _cnos_import_context(self.cnos_dir):
                from src.utils.trimesh_utils import as_mesh

            if preloaded_mesh is not None:
                mesh = _coerce_trimesh(preloaded_mesh)
            else:
                import trimesh

                mesh = trimesh.load_mesh(mesh_path)
            diameter = float(np.linalg.norm(as_mesh(mesh).extents))
            return mesh, diameter

        obj_name = validate_object_name(obj_name)
        template_dir, expected_meta, rendered_rgba, flush_save_fn = self._render_templates_impl(
            obj_name=obj_name,
            mesh_meta=mesh_fingerprint(mesh_path),
            mesh_loader=_load_from_disk,
            K=K,
            render_cfg=render_cfg,
            force=force_rerender,
            status_cb=status_cb,
            _return_in_memory=True,
        )
        feats_ok = False
        try:
            feats = self._prepare_feats_from_templates(
                obj_name=obj_name,
                template_dir=template_dir,
                expected_meta=expected_meta,
                force_rerender=force_rerender,
                status_cb=status_cb,
                templates_rgba=rendered_rgba,
            )
            feats_ok = True
            return feats
        finally:
            if flush_save_fn is not None:
                flush_save_fn(write_meta=feats_ok, raise_on_error=feats_ok)

    def prepare_object_from_mesh(
        self,
        obj_name: str,
        mesh,
        *,
        K: Optional[np.ndarray] = None,
        render_cfg: Optional[TemplateRenderConfig] = None,
        force_rerender: bool = True,
        status_cb: Optional[Callable[[str], None]] = None,
    ):
        """从内存 `trimesh.Trimesh` / `trimesh.Scene` 渲染 42 视角模板并提取 DINOv3 参考特征。

        用于 model-free 重建完成后的可选重检测模板准备，无需预先存在 `assets/objects/<name>/`。
        """
        obj_name = validate_object_name(obj_name)
        if isinstance(mesh, (str, os.PathLike)):
            mesh_obj = load_mesh_as_trimesh(str(mesh))
        else:
            mesh_obj = _coerce_trimesh(mesh)

        self.ensure_loaded(status_cb=status_cb)
        if getattr(self, "_offloaded", False):
            self.restore_to_gpu()
        mesh_meta = _in_memory_mesh_fingerprint(mesh_obj)

        def _load_in_memory():
            diameter = float(np.linalg.norm(mesh_obj.extents))
            return mesh_obj.copy(), diameter

        template_dir, expected_meta, rendered_rgba, flush_save_fn = self._render_templates_impl(
            obj_name=obj_name,
            mesh_meta=mesh_meta,
            mesh_loader=_load_in_memory,
            K=K,
            render_cfg=render_cfg,
            force=force_rerender,
            status_cb=status_cb,
            _return_in_memory=True,
        )
        feats_ok = False
        try:
            feats = self._prepare_feats_from_templates(
                obj_name=obj_name,
                template_dir=template_dir,
                expected_meta=expected_meta,
                force_rerender=force_rerender,
                status_cb=status_cb,
                templates_rgba=rendered_rgba,
            )
            feats_ok = True
            return feats
        finally:
            if flush_save_fn is not None:
                flush_save_fn(write_meta=feats_ok, raise_on_error=feats_ok)

    def segment(
        self,
        color_rgb: np.ndarray,
        obj_name: str,
        *,
        conf_threshold: float = DEFAULT_CNOS_CONF_THRESHOLD,
        stability_score_thresh: Optional[float] = None,
        num_max_dets: int = 1,
        depth_m: Optional[np.ndarray] = None,
    ) -> SegmentResult:
        """纯内存实时分割当前帧 RGB 图像，返回最高分物体的 0/1 mask 与叠加图。"""
        if self._model is None:
            raise RuntimeError("CNOS 模型尚未加载，请先调用 prepare_object()")
        need_gpu = bool(getattr(self, "_offloaded", False))
        if not need_gpu and str(self._device).startswith("cuda"):
            try:
                seg_m = getattr(getattr(self._model.segmentor_model, "predictor", None), "model", None)
                if seg_m is not None and next(seg_m.parameters()).device.type != "cuda":
                    need_gpu = True
            except StopIteration:
                pass
        if need_gpu:
            self.restore_to_gpu(force=True)
        if obj_name not in self._ref_feats_cache:
            raise RuntimeError(f"物体 {obj_name} 尚未准备模板特征，请先点击 Initialise")
        if int(num_max_dets) < 1:
            raise ValueError(f"num_max_dets 必须 >= 1，收到 {num_max_dets}")

        rgb = np.asarray(color_rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"期望 H×W×3 uint8 RGB 图像，收到 shape={rgb.shape}")

        import torch

        t0 = time.perf_counter()
        _, ref_feats = self._ref_feats_cache[obj_name]
        patch_entry = self._ref_patch_cache.get(obj_name)

        # 动态更新 SAM2 stability_score_thresh；传 None 时显式重置为默认阈值防止跨调用状态污染
        has_stab = hasattr(self._model.segmentor_model, "stability_score_thresh")
        if has_stab:
            self._model.segmentor_model.stability_score_thresh = (
                float(stability_score_thresh)
                if stability_score_thresh is not None
                else float(self.default_stability_score_thresh)
            )

        H_in, W_in = rgb.shape[:2]
        vpm = _build_valid_prompt_mask(H_in, W_in, depth_m=depth_m)
        with torch.inference_mode(), _relaxed_determinism():
            with _cuda_bf16_autocast(self._device):
                raw_proposals = _call_generate_masks(self._model.segmentor_model, rgb, valid_prompt_mask=vpm)
                detections = self._detections_cls(raw_proposals)
                num_proposals = len(detections)
                if num_proposals == 0:
                    raise RuntimeError(
                        "SAM 2.1 未生成任何有效候选掩码；请尝试降低 stability_score_thresh 或改善光照"
                    )
                # 过滤极小噪点碎片，避免无谓 DINOv3 计算
                H, W = rgb.shape[:2]
                min_area = max(DEFAULT_CNOS_MIN_MASK_REGION_AREA, int(1e-4 * H * W))
                if hasattr(detections, "masks") and detections.masks is not None and len(detections) > 0:
                    areas = detections.masks.reshape(len(detections), -1).sum(dim=-1)
                    valid_idx = torch.nonzero(areas >= min_area, as_tuple=False).reshape(-1)
                    if len(valid_idx) > 0 and len(valid_idx) < len(detections):
                        detections.filter(valid_idx)
                descriptors = self._model.descriptor_model.forward(rgb, detections)
            scores = self._metric(
                descriptors.float()[:, None, :],
                ref_feats.float()[None, :, :],
            )
            k_tpl = min(DEFAULT_CNOS_TOP_K_AGG, int(ref_feats.shape[0]))
            topk_vals, topk_tpl_idx = torch.topk(scores, k=k_tpl, dim=-1)
            score_per_det = topk_vals.mean(dim=-1)

            # Top-K 局部 DINOv3 Patch 精排（仅对前 K 个候选做单次前向，开销 <15ms）
            if (
                patch_entry is not None
                and callable(getattr(self._model.descriptor_model, "process_rgb_proposals", None))
                and callable(getattr(self._model.descriptor_model, "compute_cls_and_patch_features", None))
                and len(detections) > 0
            ):
                _, ref_patches, ref_fg = patch_entry
                k_rerank = min(DEFAULT_CNOS_PATCH_RERANK_TOP_K, len(score_per_det))
                _, rerank_idx = torch.topk(score_per_det, k=k_rerank, dim=-1)
                try:
                    with _cuda_bf16_autocast(self._device):
                        sub_masks = detections.masks[rerank_idx]
                        sub_boxes = detections.boxes[rerank_idx]
                        sub_crops = self._model.descriptor_model.process_rgb_proposals(rgb, sub_masks, sub_boxes)
                        _, q_patches, q_fg = self._model.descriptor_model.compute_cls_and_patch_features(sub_crops)
                    if q_patches is not None:
                        w_p = float(DEFAULT_CNOS_PATCH_RERANK_WEIGHT)
                        blended = score_per_det.clone()
                        for local_i, prop_i in enumerate(rerank_idx.tolist()):
                            p_score = compute_patch_match_score(
                                q_patches[local_i], q_fg[local_i],
                                ref_patches, ref_fg, topk_tpl_idx[prop_i],
                            )
                            blended[prop_i] = (1.0 - w_p) * score_per_det[prop_i] + w_p * p_score
                        score_per_det = blended
                except Exception as exc:
                    logging.debug(f"CNOSService patch 精排跳过：{exc}")

            max_score_overall = float(score_per_det.max().item())
            k_det = min(int(num_max_dets), len(score_per_det))
            top_scores, top_indices = torch.topk(score_per_det, k=k_det, dim=-1)

            # 正确顺序：先选 top-k 并挂载 scores，再按阈值过滤，避免字段长度错位
            detections.filter(top_indices)
            detections.add_attribute("scores", top_scores)
            detections.add_attribute("object_ids", torch.zeros_like(top_scores, dtype=torch.long))
            detections.filter(top_scores > float(conf_threshold))

            if len(detections) == 0:
                raise RuntimeError(
                    f"未检测到置信度 > {conf_threshold:.2f} 的目标（当前最高分 {max_score_overall:.3f}，共 {num_proposals} 个提案）；"
                    f"请调整物体姿态或适当降低 conf_threshold"
                )

            detections.to_numpy()

        # 按得分降序排列
        order = np.argsort(-detections.scores)
        masks_sorted = [
            (np.asarray(detections.masks[i]) > 0).astype(np.uint8)
            for i in order
        ]
        scores_sorted = [float(detections.scores[i]) for i in order]

        best_mask = masks_sorted[0]
        best_score = scores_sorted[0]
        bbox_xywh = mask_to_bbox(best_mask)
        overlay_rgb = render_mask_overlay(rgb, masks_sorted, scores_sorted)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return SegmentResult(
            mask=best_mask,
            overlay_rgb=overlay_rgb,
            best_score=best_score,
            bbox_xywh=bbox_xywh,
            num_proposals=num_proposals,
            num_matched=len(masks_sorted),
            elapsed_ms=elapsed_ms,
        )

    def segment_multi(
        self,
        color_rgb: np.ndarray,
        obj_names: List[str],
        *,
        conf_threshold: float = DEFAULT_CNOS_CONF_THRESHOLD,
        stability_score_thresh: Optional[float] = None,
        exclude_mask: Optional[np.ndarray] = None,
        catalog_obj_names: Optional[List[str]] = None,
        depth_m: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, SegmentResult], np.ndarray, float]:
        """单次 SAM 2.1 + DINOv3 全景多物体检测（含全局 argmax 竞争、Top-K Patch 精排、跨物体 IoU 互斥与排斥掩码）。

        Returns:
            (results_by_obj, combined_overlay_rgb, elapsed_ms)
        """
        if self._model is None:
            raise RuntimeError("CNOS 模型尚未加载，请先调用 prepare_object()")
        need_gpu = bool(getattr(self, "_offloaded", False))
        if not need_gpu and str(self._device).startswith("cuda"):
            try:
                seg_m = getattr(getattr(self._model.segmentor_model, "predictor", None), "model", None)
                if seg_m is not None and next(seg_m.parameters()).device.type != "cuda":
                    need_gpu = True
            except StopIteration:
                pass
        if need_gpu:
            self.restore_to_gpu(force=True)
        targets = [n for n in obj_names if n in self._ref_feats_cache]
        if not targets:
            raise RuntimeError(f"目标物体尚未准备模板特征：{obj_names}")
        if len(targets) == 1 and exclude_mask is None and not catalog_obj_names:
            t_single0 = time.perf_counter()
            try:
                r = self.segment(
                    color_rgb,
                    targets[0],
                    conf_threshold=conf_threshold,
                    stability_score_thresh=stability_score_thresh,
                    num_max_dets=1,
                    depth_m=depth_m,
                )
                return {targets[0]: r}, r.overlay_rgb, r.elapsed_ms
            except RuntimeError as exc_s:
                if "未检测到置信度" in str(exc_s) or "未生成任何有效候选掩码" in str(exc_s):
                    return {}, np.asarray(color_rgb, dtype=np.uint8).copy(), (time.perf_counter() - t_single0) * 1000.0
                raise

        rgb = np.asarray(color_rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"期望 H×W×3 uint8 RGB 图像，收到 shape={rgb.shape}")

        import torch

        t0 = time.perf_counter()
        H, W = rgb.shape[:2]

        # 参与全局 argmax 竞争的候选库（默认使用全部已缓存场景物体 + targets，防丢目标误抢活跃兄弟物体）
        catalog: List[str] = list(targets)
        if catalog_obj_names:
            for cn in catalog_obj_names:
                if cn in self._ref_feats_cache and cn not in catalog:
                    catalog.append(cn)
        target_set = set(targets)

        has_stab = hasattr(self._model.segmentor_model, "stability_score_thresh")
        if has_stab:
            self._model.segmentor_model.stability_score_thresh = (
                float(stability_score_thresh)
                if stability_score_thresh is not None
                else float(self.default_stability_score_thresh)
            )

        vpm_multi = _build_valid_prompt_mask(H, W, depth_m=depth_m, exclude_mask=exclude_mask)
        with torch.inference_mode(), _relaxed_determinism():
            with _cuda_bf16_autocast(self._device):
                raw_proposals = _call_generate_masks(
                    self._model.segmentor_model, rgb, valid_prompt_mask=vpm_multi
                )
                detections = self._detections_cls(raw_proposals)
                num_proposals = len(detections)
                if num_proposals == 0:
                    return {}, rgb.copy(), (time.perf_counter() - t0) * 1000.0
                min_area = max(DEFAULT_CNOS_MIN_MASK_REGION_AREA, int(1e-4 * H * W))
                if hasattr(detections, "masks") and detections.masks is not None and len(detections) > 0:
                    areas = detections.masks.reshape(len(detections), -1).sum(dim=-1)
                    valid_idx = torch.nonzero(areas >= min_area, as_tuple=False).reshape(-1)
                    if len(valid_idx) > 0 and len(valid_idx) < len(detections):
                        detections.filter(valid_idx)
                descriptors = self._model.descriptor_model.forward(rgb, detections)

            # 对 catalog 中每个物体计算 [N_prop] 得分矩阵
            n_prop = len(detections)
            score_mat = torch.full((len(catalog), n_prop), -1e4, dtype=torch.float32, device=descriptors.device)
            topk_tpl_by_obj: Dict[str, torch.Tensor] = {}
            for ci, cname in enumerate(catalog):
                _, ref_feats = self._ref_feats_cache[cname]
                sc = self._metric(
                    descriptors.float()[:, None, :],
                    ref_feats.float()[None, :, :],
                )
                k_tpl = min(DEFAULT_CNOS_TOP_K_AGG, int(ref_feats.shape[0]))
                topk_vals, topk_tpl_idx = torch.topk(sc, k=k_tpl, dim=-1)
                score_mat[ci] = topk_vals.mean(dim=-1)
                topk_tpl_by_obj[cname] = topk_tpl_idx

            # 对每个目标物体的 Top-K 提案做局部 DINOv3 Patch 精排
            can_patch = (
                callable(getattr(self._model.descriptor_model, "process_rgb_proposals", None))
                and callable(getattr(self._model.descriptor_model, "compute_cls_and_patch_features", None))
                and n_prop > 0
            )
            if can_patch:
                rerank_union: List[int] = []
                rerank_per_obj: Dict[int, List[int]] = {}
                for ci, cname in enumerate(catalog):
                    if cname not in target_set or cname not in self._ref_patch_cache:
                        continue
                    k_r = min(DEFAULT_CNOS_PATCH_RERANK_TOP_K, n_prop)
                    _, ridx = torch.topk(score_mat[ci], k=k_r, dim=-1)
                    rlist = ridx.tolist()
                    rerank_per_obj[ci] = rlist
                    for p in rlist:
                        if p not in rerank_union:
                            rerank_union.append(p)
                if rerank_union:
                    try:
                        with _cuda_bf16_autocast(self._device):
                            u_idx_t = torch.as_tensor(rerank_union, dtype=torch.long, device=descriptors.device)
                            sub_crops = self._model.descriptor_model.process_rgb_proposals(
                                rgb, detections.masks[u_idx_t], detections.boxes[u_idx_t]
                            )
                            _, q_patches, q_fg = self._model.descriptor_model.compute_cls_and_patch_features(sub_crops)
                        if q_patches is not None:
                            pos_map = {p: idx for idx, p in enumerate(rerank_union)}
                            w_p = float(DEFAULT_CNOS_PATCH_RERANK_WEIGHT)
                            for ci, rlist in rerank_per_obj.items():
                                cname = catalog[ci]
                                _, ref_patches, ref_fg = self._ref_patch_cache[cname]
                                tpl_idx = topk_tpl_by_obj[cname]
                                for prop_i in rlist:
                                    li = pos_map[prop_i]
                                    p_sc = compute_patch_match_score(
                                        q_patches[li], q_fg[li], ref_patches, ref_fg, tpl_idx[prop_i]
                                    )
                                    score_mat[ci, prop_i] = (1.0 - w_p) * score_mat[ci, prop_i] + w_p * p_sc
                    except Exception as exc:
                        logging.debug(f"CNOSService.segment_multi patch 精排跳过：{exc}")

            score_np = score_mat.detach().cpu().numpy()  # (C, N_prop)
            masks_np = (detections.masks.detach().cpu().numpy() > 0)  # (N_prop, H, W)

        # 排斥掩码过滤（>0.65 重叠剔除，用于 Tier-3 保护正常追踪中的兄弟物体）
        prop_allowed = np.ones(n_prop, dtype=bool)
        if exclude_mask is not None:
            ex_b = np.asarray(exclude_mask) > 0
            if ex_b.shape[:2] == (H, W) and np.any(ex_b):
                for p in range(n_prop):
                    area_p = int(np.count_nonzero(masks_np[p]))
                    if area_p > 0:
                        ov = int(np.count_nonzero(masks_np[p] & ex_b)) / float(area_p)
                        if ov > 0.65:
                            prop_allowed[p] = False

        # 收集所有过阈值且未被非目标 catalog 胜出的 (score, obj_name, prop_idx) 候选，全局贪心互斥分配
        best_cat_for_prop = np.argmax(score_np, axis=0)
        cand_list: List[Tuple[float, str, int]] = []
        for ci, cname in enumerate(catalog):
            if cname not in target_set:
                continue
            for p in range(n_prop):
                if not prop_allowed[p]:
                    continue
                sc_val = float(score_np[ci, p])
                if sc_val <= float(conf_threshold):
                    continue
                # 若某非目标活跃物体在同提案上得分更高，禁止目标误抢该提案
                win_ci = int(best_cat_for_prop[p])
                if catalog[win_ci] not in target_set and score_np[win_ci, p] > sc_val + 0.02:
                    continue
                cand_list.append((sc_val, cname, p))

        cand_list.sort(key=lambda x: -x[0])
        assigned_masks: List[np.ndarray] = []
        chosen: Dict[str, Tuple[np.ndarray, float]] = {}
        for sc_val, cname, p in cand_list:
            if cname in chosen:
                continue
            m_p = masks_np[p]
            # 跨物体掩码 IoU 互斥抑制（>0.50 禁止两物体抢同一实例）
            conflict = False
            for prev_m in assigned_masks:
                inter = int(np.count_nonzero(m_p & prev_m))
                union = int(np.count_nonzero(m_p | prev_m))
                if union > 0 and (inter / float(union)) > 0.50:
                    conflict = True
                    break
            if conflict:
                continue
            chosen[cname] = (m_p.astype(np.uint8), sc_val)
            assigned_masks.append(m_p)
            if len(chosen) == len(targets):
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # 渲染多物体彩色总览图
        palette = [
            (0, 255, 0), (255, 64, 64), (0, 160, 255), (255, 220, 0),
            (255, 64, 255), (0, 255, 220), (255, 140, 0), (160, 80, 255),
        ]
        overlay = rgb.copy()
        results: Dict[str, SegmentResult] = {}
        for idx_o, cname in enumerate(targets):
            if cname not in chosen:
                continue
            m_u8, sc_val = chosen[cname]
            bbox = mask_to_bbox(m_u8)
            col = palette[idx_o % len(palette)]
            fg = m_u8 > 0
            overlay[fg] = (0.55 * overlay[fg].astype(np.float32) + 0.45 * np.array(col, dtype=np.float32)).astype(np.uint8)
            if bbox[2] > 0 and bbox[3] > 0:
                x, y, w_b, h_b = bbox
                cv2.rectangle(overlay, (x, y), (x + w_b, y + h_b), col, 2)
                cv2.putText(
                    overlay, f"{cname}:{sc_val:.2f}", (x, max(16, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2,
                )
            single_ov = render_mask_overlay(rgb, [m_u8], [sc_val])
            results[cname] = SegmentResult(
                mask=m_u8,
                overlay_rgb=single_ov,
                best_score=sc_val,
                bbox_xywh=bbox,
                num_proposals=num_proposals,
                num_matched=1,
                elapsed_ms=elapsed_ms,
            )

        return results, overlay, elapsed_ms

    def clear_object_cache(self, obj_name: Optional[str] = None) -> None:
        if obj_name is None:
            self._ref_feats_cache.clear()
            self._ref_patch_cache.clear()
        else:
            self._ref_feats_cache.pop(obj_name, None)
            self._ref_patch_cache.pop(obj_name, None)
