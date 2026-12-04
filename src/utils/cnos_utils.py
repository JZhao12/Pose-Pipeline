"""CNOSv2 (CNOSService & CnosReDetector) 共享预处理、局部 Patch 精排与外观指纹工具。

确保模板分支与查询分支在 ImageNet 归一化空间背景严格一致（均为 0.0），彻底消除 ~2σ 域差。
"""
from __future__ import annotations

import hashlib
import os
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

try:
    from config import DEFAULT_CNOS_TEMPLATE_LEVEL
except ImportError:
    from src.config import DEFAULT_CNOS_TEMPLATE_LEVEL

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_predefined_poses_path(cnos_dir: str, level: int = DEFAULT_CNOS_TEMPLATE_LEVEL) -> str:
    """按视角层级返回模板相机姿态文件路径，缺失时回退 level0。"""
    poses_dir = os.path.join(cnos_dir, "src", "poses", "predefined_poses")
    cand = os.path.join(poses_dir, f"obj_poses_level{int(level)}.npy")
    if os.path.isfile(cand):
        return cand
    return os.path.join(poses_dir, "obj_poses_level0.npy")


def mesh_visual_digest(mesh_obj: Any) -> str:
    """对网格顶点、面以及外观信息（顶点色 / UV / 贴图图像字节）计算稳定 SHA-256 指纹。"""
    h = hashlib.sha256()
    verts = np.ascontiguousarray(np.asarray(mesh_obj.vertices, dtype=np.float32))
    faces = np.ascontiguousarray(np.asarray(mesh_obj.faces, dtype=np.int64))
    h.update(verts.tobytes())
    h.update(faces.tobytes())
    vis = getattr(mesh_obj, "visual", None)
    if vis is not None:
        h.update(type(vis).__name__.encode("utf-8"))
        uv = getattr(vis, "uv", None)
        if uv is not None:
            try:
                h.update(np.ascontiguousarray(np.asarray(uv, dtype=np.float32)).tobytes())
            except Exception:
                pass
        vcols = getattr(vis, "vertex_colors", None)
        if vcols is not None:
            try:
                vc = np.ascontiguousarray(np.asarray(vcols, dtype=np.uint8))
                # 抽样大数组避免超大贴图拖慢哈希，同时覆盖全局变化
                h.update(vc[:: max(1, len(vc) // 4096)].tobytes())
            except Exception:
                pass
        mat = getattr(vis, "material", None)
        img = getattr(mat, "image", None) if mat is not None else None
        if img is not None:
            try:
                arr = np.asarray(img)
                h.update(str(arr.shape).encode("utf-8"))
                h.update(arr[:: max(1, arr.shape[0] // 64), :: max(1, arr.shape[1] // 64)].tobytes())
            except Exception:
                pass
    return h.hexdigest()


def preprocess_rgba_templates_to_norm_tensors(
    rgba_list: List[np.ndarray],
    proposal_processor: Any,
    device: Any,
):
    """将内存 RGBA/RGB 模板列表转为与查询分支严格一致的归一化 224x224 张量 [V, 3, 224, 224]。

    关键：先在 [0, 1] RGB 上执行 ImageNet 归一化 `(rgb - mean) / std`，再用 alpha 掩码屏蔽背景，
    再送入 CropResizePad(pad_value=0.0)，保证背景与补边在归一化空间严格为 0.0（与 dinov3.py 查询分支完全一致）。
    """
    import torch

    mean_t = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    inv255 = np.float32(1.0 / 255.0)
    cropped_list = []

    for arr in rgba_list:
        rgba_u8 = np.asarray(arr, dtype=np.uint8)
        if rgba_u8.ndim != 3 or rgba_u8.shape[2] < 3:
            continue
        if rgba_u8.shape[2] >= 4:
            alpha = rgba_u8[..., 3]
            rows = np.any(alpha > 0, axis=1)
            if not np.any(rows):
                continue
            cols = np.any(alpha > 0, axis=0)
            y_idx = np.nonzero(rows)[0]
            x_idx = np.nonzero(cols)[0]
            x1, x2 = int(x_idx[0]), int(x_idx[-1]) + 1
            y1, y2 = int(y_idx[0]), int(y_idx[-1]) + 1
            roi_rgb = rgba_u8[y1:y2, x1:x2, :3].astype(np.float32) * inv255
            roi_alpha = (alpha[y1:y2, x1:x2].astype(np.float32) * inv255)
        else:
            bx, by, bw, bh = cv2.boundingRect(rgba_u8.max(axis=2))
            if bw <= 0 or bh <= 0:
                continue
            x1, y1, x2, y2 = bx, by, bx + bw, by + bh
            roi_rgb = rgba_u8[y1:y2, x1:x2, :3].astype(np.float32) * inv255
            roi_alpha = (rgba_u8[y1:y2, x1:x2, :3].max(axis=2) > 0).astype(np.float32)

        rgb_t = torch.from_numpy(np.ascontiguousarray(roi_rgb)).permute(2, 0, 1)  # [3, h, w]
        norm_t = (rgb_t - mean_t) / std_t
        mask_t = torch.from_numpy(np.ascontiguousarray(roi_alpha)).unsqueeze(0)  # [1, h, w]
        box_t = torch.tensor([[0, 0, x2 - x1, y2 - y1]], dtype=torch.long)
        cropped = proposal_processor(images=norm_t.unsqueeze(0), boxes=box_t, masks=mask_t.unsqueeze(0))[0]
        cropped_list.append(cropped)

    if not cropped_list:
        return None
    return torch.stack(cropped_list, dim=0).to(device=device, non_blocking=True)


def compute_patch_match_score(
    q_patch: Any,
    q_fg: Any,
    t_patches: Any,
    t_fg: Any,
    tpl_indices: Any,
) -> float:
    """对单个候选提案与匹配度最高的 top-k 模板计算抗遮挡局部 Patch 余弦相似度。

    - q_patch: [P, D] L2-normalized tensor
    - q_fg: [P] bool tensor
    - t_patches: [V, P, D] L2-normalized tensor
    - t_fg: [V, P] bool tensor
    - tpl_indices: 1D long tensor of top-k template indices
    """
    import torch

    q_idx = torch.nonzero(q_fg, as_tuple=False).reshape(-1)
    if q_idx.numel() == 0:
        q_sel = q_patch.float()
    else:
        q_sel = q_patch[q_idx].float()  # [Mq, D]

    best_scores: List[float] = []
    for ti in tpl_indices.tolist():
        ti_int = int(ti)
        t_mask = t_fg[ti_int]
        t_idx = torch.nonzero(t_mask, as_tuple=False).reshape(-1)
        t_sel = t_patches[ti_int, t_idx].float() if t_idx.numel() > 0 else t_patches[ti_int].float()
        # sim: [Mq, Mt]
        sim = torch.matmul(q_sel, t_sel.T)
        # 0.75 * query->template（抗遮挡：每个可见查询 patch 找最佳模板 patch） + 0.25 * template->query（抑误匹配）
        s_q2t = float(sim.max(dim=1).values.mean().item())
        s_t2q = float(sim.max(dim=0).values.mean().item())
        best_scores.append(0.75 * s_q2t + 0.25 * s_t2q)
    return float(sum(best_scores) / max(len(best_scores), 1))
