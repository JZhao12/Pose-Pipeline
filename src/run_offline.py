#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 11:25:27 2026

@author: Jianyu Zhao
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
import logging
import os
import shutil
import sys
if "torch" not in sys.modules or not (
    hasattr(sys.modules["torch"], "cuda") and sys.modules["torch"].cuda.is_initialized()
):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if sys.platform.startswith("linux") and not os.environ.get("PYOPENGL_PLATFORM") and not os.environ.get("DISPLAY"):
    os.environ["PYOPENGL_PLATFORM"] = "egl"
from typing import Any

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.dirname(os.path.abspath(__file__))
foundationpose_path = os.path.join(src_path, "FoundationPose")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)
if src_path not in sys.path:
    sys.path.append(src_path)
if foundationpose_path not in sys.path:
    sys.path.append(foundationpose_path)

import cv2
import numpy as np
import torch
import trimesh

from VOT import Cutie
from config import (
    DEFAULT_EST_REFINE_ITER,
    DEFAULT_KF_SCALE,
    DEFAULT_MF_MAX_ONBOARDING_FRAMES,
    DEFAULT_MF_MESH_RESOLUTION,
    DEFAULT_MF_NOM_STEPS,
    DEFAULT_MF_NUM_KEYFRAMES,
    DEFAULT_TRACK_REFINE_ITER,
)
from multi_tracker import ObjectTrack
from utils import visualize_mask, visualize_bbox
from utils.offline_io import (
    AsyncWriter as _AsyncWriter,
    offload_cutie_to_cpu as _offload_cutie_to_cpu,
    restore_cutie_device as _restore_cutie_device,
    write_rgb_png as _write_rgb_png,
)
from utils.pose_utils import (
    LOST_BBOX, is_valid_bbox, mask_to_bbox,
    read_depth_m, read_mask, normalize_binary_mask, check_sequence_dir, validate_tracking_params,
    configure_determinism, load_offline_symmetry,
)


def _parse_prompt_bbox(raw: str | tuple | list | np.ndarray):
    from model_free.types import PromptSpec

    if raw is None or isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"prompt_bbox 格式无效，需要 'x1,y1,x2,y2'，收到 {raw!r}")

    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 4 or any(not p for p in parts):
            raise ValueError(f"prompt_bbox 需要 4 个逗号分隔数值 'x1,y1,x2,y2'，收到 {raw!r}")
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"prompt_bbox 包含非数值项: {raw!r}") from exc
    elif isinstance(raw, (tuple, list, np.ndarray)):
        arr = list(raw) if not isinstance(raw, np.ndarray) else raw.reshape(-1).tolist()
        if len(arr) != 4:
            raise ValueError(f"prompt_bbox 需要 4 个元素 (x1,y1,x2,y2)，收到 {raw!r}")
        if any(isinstance(v, (bool, np.bool_)) for v in arr):
            raise ValueError(f"prompt_bbox 不接受布尔值: {raw!r}")
        try:
            vals = [float(v) for v in arr]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"prompt_bbox 包含非数值元素: {raw!r}") from exc
    else:
        raise ValueError(f"不支持的 prompt_bbox 类型: {type(raw).__name__}")

    if not all(np.isfinite(vals)):
        raise ValueError(f"prompt_bbox 必须全部为有限数值: {vals!r}")
    x1, y1, x2, y2 = vals
    if x1 < 0.0 or y1 < 0.0 or x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"prompt_bbox 必须满足 x1 >= 0, y1 >= 0 且 x2 > x1, y2 > y1，收到 {(x1, y1, x2, y2)!r}"
        )
    return PromptSpec(mode="bbox", bbox_xyxy=(x1, y1, x2, y2))


def _parse_prompt_points(raw: str):
    from model_free.types import PromptSpec

    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"prompt_points 需要非空字符串 'x1,y1,1;x2,y2,0'，收到 {raw!r}")

    segments = [seg.strip() for seg in raw.split(";")]
    if any(not seg for seg in segments):
        raise ValueError(f"prompt_points 包含空点段: {raw!r}")

    pts: list[list[float]] = []
    lbls: list[int] = []
    for seg in segments:
        fields = [f.strip() for f in seg.split(",")]
        if len(fields) != 3 or any(not f for f in fields):
            raise ValueError(f"prompt_points 每个点必须为 'x,y,label'，收到 {seg!r}")
        try:
            x = float(fields[0])
            y = float(fields[1])
            lbl_int = int(fields[2])
        except ValueError as exc:
            raise ValueError(f"prompt_points 点坐标或标签解析失败: {seg!r}") from exc
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError(f"prompt_points 包含非有限坐标: {seg!r}")
        if x < 0.0 or y < 0.0:
            raise ValueError(f"prompt_points 坐标不能为负数: {seg!r}")
        if lbl_int not in (0, 1):
            raise ValueError(f"prompt_points 标签必须为 0 或 1，收到 {lbl_int} ({seg!r})")
        pts.append([x, y])
        lbls.append(lbl_int)

    if not any(lbl == 1 for lbl in lbls):
        raise ValueError(f"prompt_points 至少需要一个前景点 (label=1)，收到 {raw!r}")

    return PromptSpec(
        mode="points",
        points_xy=np.asarray(pts, dtype=np.float32),
        point_labels=np.asarray(lbls, dtype=np.int32),
    )


def _validate_points_bounds(
    pts: np.ndarray,
    image_shape: tuple[int, int] | None,
    source_name: str,
) -> None:
    pts_raw = np.asarray(pts)
    if (
        np.issubdtype(pts_raw.dtype, np.complexfloating)
        or np.issubdtype(pts_raw.dtype, np.bool_)
        or not np.issubdtype(pts_raw.dtype, np.number)
    ):
        raise ValueError(f"{source_name} 必须为有限实数数组，收到 dtype={pts_raw.dtype}")
    pts_f64 = np.asarray(pts_raw, dtype=np.float64)
    pts_f32 = np.asarray(pts_raw, dtype=np.float32)
    if np.any(pts_f64 < 0.0) or np.any(pts_f32 < 0.0):
        raise ValueError(f"{source_name} 坐标不能为负数: {pts_f64.tolist()!r}")
    if image_shape is not None:
        h, w = int(image_shape[0]), int(image_shape[1])
        oob = (
            (pts_f64[:, 0] >= float(w))
            | (pts_f64[:, 1] >= float(h))
            | (pts_f32[:, 0] >= float(w))
            | (pts_f32[:, 1] >= float(h))
        )
        if np.any(oob):
            bad = pts_f64[oob].tolist()
            raise ValueError(f"{source_name} 坐标 {bad!r} 超出图像边界 [0, {w}) x [0, {h})")


def _resolve_model_free_prompt(
    video_dir: str,
    first_frame_name: str,
    *,
    prompt: Any | None = None,
    prompt_bbox: str | tuple[float, float, float, float] | list[float] | None = None,
    prompt_points: str | None = None,
    mask_path: str | None = None,
    search_root: str | None = None,
    image_shape: tuple[int, int] | None = None,
):
    from model_free.types import PromptSpec

    _prompt_classes: list[type] = [PromptSpec]
    try:
        from src.model_free.types import PromptSpec as _SrcPromptSpec
    except ImportError:
        _SrcPromptSpec = None
    if _SrcPromptSpec is not None and _SrcPromptSpec not in _prompt_classes:
        _prompt_classes.append(_SrcPromptSpec)

    provided = [
        name
        for name, val in (
            ("prompt", prompt),
            ("prompt_bbox", prompt_bbox),
            ("prompt_points", prompt_points),
            ("mask_path", mask_path),
        )
        if val is not None
    ]
    if len(provided) > 1:
        raise ValueError(f"只能指定一种 model-free 提示来源，当前同时传入: {provided}")

    root_dir = src_path if search_root is None else search_root

    if prompt is not None:
        if not isinstance(prompt, tuple(_prompt_classes)):
            raise ValueError(f"prompt 必须为 PromptSpec 实例，收到 {type(prompt).__name__}")
        if prompt.mode == "bbox":
            spec = _parse_prompt_bbox(prompt.bbox_xyxy)
            if image_shape is not None:
                h, w = int(image_shape[0]), int(image_shape[1])
                x1, y1, x2, y2 = spec.bbox_xyxy
                if x1 < 0.0 or y1 < 0.0 or x2 > float(w) or y2 > float(h) or x2 <= x1 or y2 <= y1:
                    raise ValueError(f"prompt.bbox_xyxy {spec.bbox_xyxy!r} 超出图像边界 [0, {w}] x [0, {h}]")
            return spec, None
        if prompt.mode == "points":
            if prompt.points_xy is None or prompt.point_labels is None:
                raise ValueError("prompt.mode == 'points' 时必须同时提供 points_xy 与 point_labels")
            pts = np.asarray(prompt.points_xy)
            if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 1:
                raise ValueError(f"points_xy 形状必须为 (N, 2) 且 N>=1，收到 {pts.shape}")
            if (
                np.issubdtype(pts.dtype, np.complexfloating)
                or np.issubdtype(pts.dtype, np.bool_)
                or not np.issubdtype(pts.dtype, np.number)
                or not np.all(np.isfinite(pts))
            ):
                raise ValueError(f"points_xy 必须为有限实数数组，收到 dtype={pts.dtype}")
            lbls = np.asarray(prompt.point_labels)
            if lbls.ndim != 1 or lbls.shape[0] != pts.shape[0]:
                raise ValueError(f"point_labels 形状必须为 ({pts.shape[0]},)，收到 {lbls.shape}")
            if lbls.dtype == np.bool_ or not np.issubdtype(lbls.dtype, np.integer):
                raise ValueError(f"point_labels 必须为整型，收到 {lbls.dtype}")
            if not np.all((lbls == 0) | (lbls == 1)) or not np.any(lbls == 1):
                raise ValueError("point_labels 仅允许 {0, 1} 且至少包含一个前景点 1")
            _validate_points_bounds(pts, image_shape, "prompt.points_xy")
            out_prompt = (
                prompt
                if isinstance(prompt, PromptSpec)
                else PromptSpec(
                    mode="points",
                    points_xy=prompt.points_xy,
                    point_labels=prompt.point_labels,
                )
            )
            return out_prompt, None
        if prompt.mode == "mask":
            if prompt.mask is None:
                raise ValueError("prompt.mode == 'mask' 时必须提供 mask")
            m_arr = np.asarray(prompt.mask)
            if (
                np.issubdtype(m_arr.dtype, np.complexfloating)
                or (m_arr.dtype != np.bool_ and not np.issubdtype(m_arr.dtype, np.number))
            ):
                raise ValueError(f"prompt.mask 必须为数值或布尔数组，收到 dtype={m_arr.dtype}")
            m_chk = np.squeeze(m_arr) if m_arr.ndim > 2 else m_arr
            if not (m_chk.ndim == 2 or (m_chk.ndim == 3 and m_chk.shape[2] in (1, 3, 4))):
                raise ValueError(
                    f"prompt.mask 必须为 2D (H, W) 或 3D (H, W, 1/3/4) 数组，收到 shape={m_arr.shape}"
                )
            if not np.any(m_arr > 0):
                raise ValueError("prompt.mask 不能为空掩码")
            out_prompt = prompt if isinstance(prompt, PromptSpec) else PromptSpec(mode="mask", mask=prompt.mask)
            return out_prompt, None
        raise ValueError(f"不支持的 PromptSpec.mode: {prompt.mode!r}")

    if prompt_bbox is not None:
        spec = _parse_prompt_bbox(prompt_bbox)
        if image_shape is not None:
            h, w = int(image_shape[0]), int(image_shape[1])
            x1, y1, x2, y2 = spec.bbox_xyxy
            if x1 < 0.0 or y1 < 0.0 or x2 > float(w) or y2 > float(h) or x2 <= x1 or y2 <= y1:
                raise ValueError(f"prompt_bbox {spec.bbox_xyxy!r} 超出图像边界 [0, {w}] x [0, {h}]")
        return spec, None

    if prompt_points is not None:
        spec = _parse_prompt_points(prompt_points)
        _validate_points_bounds(spec.points_xy, image_shape, "prompt_points")
        return spec, None

    if mask_path is not None:
        if not isinstance(mask_path, (str, os.PathLike)):
            raise ValueError(f"mask_path 类型无效: {type(mask_path).__name__}")
        mp = os.fspath(mask_path).strip()
        if not mp:
            raise ValueError("mask_path 不能为空字符串")
        if not os.path.isabs(mp) and not os.path.exists(mp):
            cand = os.path.join(root_dir, mp)
            if os.path.exists(cand):
                mp = cand
        if not os.path.isfile(mp):
            raise FileNotFoundError(f"mask_path 文件不存在: {mask_path}")
        m = read_mask(mp)
        if not np.any(m):
            raise ValueError(f"mask_path 为全空掩码: {mp}")
        return None, mp

    fallback_mask = os.path.join(video_dir, "masks", first_frame_name)
    if not os.path.isfile(fallback_mask):
        raise ValueError(
            "model-free 模式未提供 prompt (--prompt_bbox / --prompt_points / --mask_path)，"
            f"且默认首帧掩码不存在: {fallback_mask}"
        )
    m = read_mask(fallback_mask)
    if not np.any(m):
        raise ValueError(f"默认首帧掩码为空: {fallback_mask}")
    return None, fallback_mask


def _snapshot_missing_dirs(target_dir: str, stop_at: str | None = None) -> list[str]:
    cur = os.path.abspath(os.path.normpath(target_dir))
    stop = os.path.abspath(os.path.normpath(stop_at)) if stop_at else None
    missing: list[str] = []
    while True:
        if os.path.exists(cur):
            break
        missing.append(cur)
        if stop is not None and cur == stop:
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return missing


def pose_track(
        video_dir: str,
        results_dir: str,
        est_refine_iter: int,
        track_refine_iter: int,
        kf_measurement_noise_scale: float,
        show_vis: bool = True,
        seed: int = 0,
        symmetry_file: str | None = None,
        redetector: Any | None = None,
        mode: str = "model-based",
        prompt: Any | None = None,
        prompt_bbox: str | tuple[float, float, float, float] | None = None,
        prompt_points: str | None = None,
        mask_path: str | None = None,
        onboarding_frames: int = DEFAULT_MF_MAX_ONBOARDING_FRAMES,
        nom_steps: int = DEFAULT_MF_NOM_STEPS,
        mesh_resolution: float = DEFAULT_MF_MESH_RESOLUTION,
        save_reconstructed_mesh: bool = True,
        recon_method: str = "auto",
        pose_method: str = "auto",
        onboarding_keyframes: int = DEFAULT_MF_NUM_KEYFRAMES,
        allow_single_view: bool = False,
):
    if mode not in ("model-based", "model-free"):
        raise ValueError(f"mode 必须为 'model-based' 或 'model-free'，收到 {mode!r}")
    validate_tracking_params(est_refine_iter, track_refine_iter, kf_measurement_noise_scale)
    if show_vis and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        logging.warning("未检测到 DISPLAY，自动关闭 cv2 窗口（等价于 --no_vis）")
        show_vis = False

    min_req_frames = 2
    if mode == "model-free":
        if not isinstance(recon_method, str) or recon_method not in (
            "auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "sam3d_hybrid", "bundlesdf"
        ):
            raise ValueError(
                f"recon_method 必须为 'auto'/'2dgs'/'tsdf_nvdiffrast'/'sam3d'/'sam3d_hybrid'/'bundlesdf'，收到 {recon_method!r}"
            )
        if not isinstance(pose_method, str) or pose_method not in (
            "auto", "vggt", "loftr_icp", "icp_sift"
        ):
            raise ValueError(
                f"pose_method 必须为 'auto'/'vggt'/'loftr_icp'/'icp_sift'，收到 {pose_method!r}"
            )
        if not isinstance(allow_single_view, (bool, np.bool_)):
            raise ValueError(f"allow_single_view 必须为布尔值，收到 {allow_single_view!r}")
        if (
            isinstance(onboarding_keyframes, (bool, np.bool_))
            or not isinstance(onboarding_keyframes, (int, np.integer))
            or int(onboarding_keyframes) < 2
        ):
            raise ValueError(f"onboarding_keyframes 必须为 >= 2 的整数，收到 {onboarding_keyframes!r}")

        single_view_allowed = (recon_method in ("sam3d", "sam3d_hybrid")) or bool(allow_single_view)
        min_req_frames = 1 if single_view_allowed else 2

        if (
            isinstance(onboarding_frames, (bool, np.bool_))
            or not isinstance(onboarding_frames, (int, np.integer))
            or int(onboarding_frames) < min_req_frames
        ):
            raise ValueError(
                f"onboarding_frames 必须为 >= {min_req_frames} 的整数，收到 {onboarding_frames!r}"
            )
        if (
            isinstance(nom_steps, (bool, np.bool_))
            or not isinstance(nom_steps, (int, np.integer))
            or int(nom_steps) < 1
        ):
            raise ValueError(f"nom_steps 必须为 >= 1 的整数，收到 {nom_steps!r}")
        if (
            isinstance(mesh_resolution, (bool, np.bool_))
            or not isinstance(mesh_resolution, (int, float, np.number))
            or not np.isfinite(float(mesh_resolution))
            or float(mesh_resolution) <= 0.0
        ):
            raise ValueError(f"mesh_resolution 必须为有限正数，收到 {mesh_resolution!r}")

    n_frames_checked = check_sequence_dir(
        video_dir,
        require_mesh=(mode == "model-based"),
        require_mask=(mode == "model-based"),
    )
    if mode == "model-free" and n_frames_checked < min_req_frames:
        raise ValueError(
            f"model-free 模式至少需要 {min_req_frames} 帧进行重建，当前仅 {n_frames_checked} 帧: {video_dir}"
        )

    configure_determinism(seed)
    symmetry_tfs, continuous_axes = load_offline_symmetry(video_dir, symmetry_file=symmetry_file)
    if mode == "model-free" and symmetry_tfs is not None:
        logging.warning(
            "model-free 模式下 symmetry_tfs/continuous_axes 将直接应用于 NOM 重建模型的局部坐标系"
            "（即首帧锚点 OpenCV 相机坐标轴方向，而非 CAD 规范坐标轴）"
        )
    from FoundationPose.datareader import YcbineoatReader
    reader = YcbineoatReader(video_dir=video_dir, shorter_side=None, zfar=np.inf)
    cam_K = reader.K
    depth_scale = float(np.loadtxt(os.path.join(video_dir, "depth_scale.txt")))
    total_frames = len(reader)

    resolved_prompt = None
    resolved_mask_path = None
    if mode == "model-free":
        if total_frames < min_req_frames:
            raise ValueError(
                f"model-free 模式至少需要 {min_req_frames} 帧进行重建，当前仅 {total_frames} 帧: {video_dir}"
            )
        frame0_rgb = reader.get_color(0)
        resolved_prompt, resolved_mask_path = _resolve_model_free_prompt(
            video_dir,
            f"{reader.id_strs[0]}.png",
            prompt=prompt,
            prompt_bbox=prompt_bbox,
            prompt_points=prompt_points,
            mask_path=mask_path,
            image_shape=frame0_rgb.shape[:2],
        )
        del frame0_rgb

    pose_output_path = os.path.join(results_dir, "pose.npy")
    mask_visualization_path = os.path.join(results_dir, "mask_visualization")
    bbox_visualization_path = os.path.join(results_dir, "bbox_visualization")
    pose_visualization_path = os.path.join(results_dir, "pose_visualization")

    init_mask_mf = None
    tracker_2D = None
    cutie_saved_dev = None
    if mode == "model-based":
        mesh_file = os.path.join(video_dir, "mesh", "mesh.obj")
        mesh = trimesh.load(mesh_file, force="mesh")
    else:
        import model_free.reconstructor as mf_rec
        import model_free.segmentor as mf_seg
        from model_free.types import OnboardingConfig

        n_onb = min(total_frames, int(onboarding_frames))
        if n_onb >= 4:
            def _load_onb_pair(k: int):
                c = reader.get_color(k)
                d = read_depth_m(os.path.join(video_dir, "depth", f"{reader.id_strs[k]}.png"), depth_scale)
                return c, d

            with ThreadPoolExecutor(max_workers=4) as io_pool:
                onb_pairs = list(io_pool.map(_load_onb_pair, range(n_onb)))
            onb_rgbs = [p[0] for p in onb_pairs]
            onb_depths = [p[1] for p in onb_pairs]
            del onb_pairs
        else:
            onb_rgbs = [reader.get_color(k) for k in range(n_onb)]
            onb_depths = [
                read_depth_m(os.path.join(video_dir, "depth", f"{reader.id_strs[k]}.png"), depth_scale)
                for k in range(n_onb)
            ]

        recon_dir = os.path.join(results_dir, "reconstructed_model") if save_reconstructed_mesh else None
        missing_result_ancestors = _snapshot_missing_dirs(
            results_dir,
            stop_at=os.path.join(src_path, "results"),
        )
        recon_existed = recon_dir is not None and os.path.exists(recon_dir)

        try:
            if resolved_prompt is not None and resolved_prompt.mode in ("bbox", "points"):
                seg = mf_seg.Sam2PromptSegmentor()
                try:
                    raw_m0 = seg.segment(onb_rgbs[0], resolved_prompt)
                finally:
                    seg.cleanup()
                del seg
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                init_mask_255 = (
                    normalize_binary_mask(raw_m0, onb_rgbs[0].shape[:2]).astype(np.uint8) * 255
                )
            elif resolved_prompt is not None and resolved_prompt.mode == "mask":
                init_mask_255 = (
                    normalize_binary_mask(resolved_prompt.mask, onb_rgbs[0].shape[:2]).astype(np.uint8) * 255
                )
            else:
                raw_m0 = read_mask(resolved_mask_path)
                init_mask_255 = (
                    normalize_binary_mask(raw_m0, onb_rgbs[0].shape[:2]).astype(np.uint8) * 255
                )

            if not np.any(init_mask_255):
                raise RuntimeError("model-free 首帧分割掩码为空，无法进行 onboarding 与位姿追踪")

            init_mask_mf = (init_mask_255 > 0).astype(np.uint8)
            if n_onb > 1:
                tracker_2D = Cutie()
                onb_masks = mf_seg.propagate_masks_cutie(
                    onb_rgbs,
                    init_mask_255,
                    tracker=tracker_2D,
                    empty_cuda_cache=False,
                )
                cutie_saved_dev = _offload_cutie_to_cpu(tracker_2D)
            else:
                onb_masks = mf_seg.propagate_masks_cutie(onb_rgbs, init_mask_255)

            onb_cfg_kwargs: dict[str, Any] = {
                "max_onboarding_frames": max(2, n_onb),
                "n_step": int(nom_steps),
                "mesh_resolution": float(mesh_resolution),
                "save_dir": recon_dir,
            }
            try:
                cfg_sig = inspect.signature(OnboardingConfig)
                cfg_params = cfg_sig.parameters
                cfg_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in cfg_params.values()
                )
                if "num_keyframes" in cfg_params or cfg_varkw:
                    onb_cfg_kwargs["num_keyframes"] = int(onboarding_keyframes)
                if "recon_method" in cfg_params or cfg_varkw:
                    onb_cfg_kwargs["recon_method"] = str(recon_method)
                if "pose_method" in cfg_params or cfg_varkw:
                    onb_cfg_kwargs["pose_method"] = str(pose_method)
            except (TypeError, ValueError):
                pass
            onb_cfg = OnboardingConfig(**onb_cfg_kwargs)
            # 重建前统一卸载共享 SAM 2.1 与 LoFTR 缓存，释放 RTX 3090 显存供 SAM 3D / 2DGS 运行
            try:
                try:
                    from src.vram_manager import offload_components_for_reconstruction
                except ImportError:
                    from vram_manager import offload_components_for_reconstruction
                offload_components_for_reconstruction()
            except Exception as _vram_exc:
                logging.debug(f"离线 model-free 重建前 VRAM 卸载跳过：{_vram_exc}")
            recon_res = mf_rec.reconstruct_object_mesh(
                onb_rgbs,
                onb_depths,
                onb_masks,
                cam_K,
                cfg=onb_cfg,
            )
            mesh = recon_res.mesh
        except Exception:
            tracker_2D = None
            cutie_saved_dev = None
            if recon_dir is not None and not recon_existed and os.path.exists(recon_dir):
                shutil.rmtree(recon_dir, ignore_errors=True)
            for d in missing_result_ancestors:
                if os.path.isdir(d):
                    try:
                        os.rmdir(d)
                    except OSError:
                        pass
            raise

        del onb_rgbs, onb_depths, onb_masks
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        configure_determinism(seed)

    os.makedirs(mask_visualization_path, exist_ok=True)
    os.makedirs(bbox_visualization_path, exist_ok=True)
    os.makedirs(pose_visualization_path, exist_ok=True)
    os.makedirs(os.path.join(results_dir, "ob_in_cam"), exist_ok=True)

    from FoundationPose.estimater import ScorePredictor, PoseRefinePredictor, dr

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    track = ObjectTrack(
        name=os.path.basename(os.path.normpath(video_dir)),
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        glctx=glctx,
        kf_scale=kf_measurement_noise_scale,
        debug_dir=results_dir,
        symmetry_tfs=symmetry_tfs,
        continuous_axes=continuous_axes,
    )
    logging.info("Estimator initialization done")

    if tracker_2D is None:
        tracker_2D = Cutie()
    else:
        _restore_cutie_device(tracker_2D, cutie_saved_dev)
    meshes_by_id = {1: mesh}
    redetector_inst = redetector
    miss_streak = 0

    def _get_redetector():
        nonlocal redetector_inst
        if redetector_inst is None:
            import redetector as _redetector
            redetector_inst = _redetector.CnosReDetector()
        return redetector_inst

    pose_seq = np.full((total_frames, 4, 4), np.nan, dtype=np.float64)
    bbox_seq = np.tile(np.array(LOST_BBOX, dtype=np.int64), (total_frames, 1))

    def _load_frame(idx: int):
        fid = reader.id_strs[idx]
        fname = f"{fid}.png"
        c = reader.get_color(idx)
        d = read_depth_m(os.path.join(video_dir, "depth", fname), depth_scale)   # 米
        return fid, fname, c, d

    async_writer = _AsyncWriter(max_workers=3, max_pending=16)
    prefetch_pool: ThreadPoolExecutor | None = None
    loop_failed = False
    try:
        prefetch_pool = ThreadPoolExecutor(max_workers=1)
        next_frame_fut = prefetch_pool.submit(_load_frame, 0) if total_frames > 0 else None
        for i in range(total_frames):
            frame_id, frame_filename, color, depth = next_frame_fut.result()
            if i + 1 < total_frames:
                next_frame_fut = prefetch_pool.submit(_load_frame, i + 1)
            else:
                next_frame_fut = None

            mask_vis_file = os.path.join(mask_visualization_path, frame_filename)
            bbox_vis_file = os.path.join(bbox_visualization_path, frame_filename)

            if i == 0:
                if mode == "model-free":
                    init_mask = init_mask_mf
                else:
                    init_mask = read_mask(os.path.join(video_dir, "masks", frame_filename))   # 0/1 标签图
                    init_mask = normalize_binary_mask(init_mask, color.shape[:2]).astype(np.uint8)
                pose = track.register(color, depth, cam_K, init_mask, est_refine_iter)
                bbox_2d = tracker_2D.initialize(
                    color, init_info={"mask": init_mask},
                    mask_visualization_path=mask_vis_file, bbox_visualization_path=bbox_vis_file,
                )
            else:
                bbox_2d, obj_mask = tracker_2D.track_with_mask(color)
                prev_fail = int(getattr(track, "fail_count", 0))
                pose = track.track(
                    color, depth, cam_K, bbox_2d, track_refine_iter, frame_id,
                    obj_mask=obj_mask, est_refine_iter=est_refine_iter,
                )
                if pose is not None:
                    miss_streak = 0
                    if (
                        hasattr(track, "build_3d_corrected_mask")
                        and hasattr(tracker_2D, "reinitialize_object")
                    ):
                        corr_m = track.build_3d_corrected_mask(pose, cam_K, depth, obj_mask)
                        if corr_m is not None:
                            try:
                                tracker_2D.reinitialize_object(color, obj_id=1, mask=corr_m)
                                obj_mask = corr_m.astype(np.uint8)
                                bbox_2d = mask_to_bbox(corr_m > 0)
                            except torch.cuda.OutOfMemoryError:
                                raise
                            except Exception as exc_c:
                                logging.debug(f"frame {frame_id}: 3D->2D Cutie 校正跳过：{exc_c}")
                elif not is_valid_bbox(bbox_2d) or not np.any(obj_mask) or track.fail_count >= 2:
                    # 防止同帧内 track() 刚做完 reregister 失败后立即二次重注册：fail_count 由 0/1 首次跃升或每 5 帧才调 CNOS
                    should_detect = (miss_streak < 5) or (miss_streak % 5 == 0)
                    miss_streak += 1
                    if should_detect and not (prev_fail == 1 and track.fail_count == 2 and np.any(obj_mask)):
                        det_masks = _get_redetector().detect(color, [1], meshes_by_id, cam_K=cam_K)
                        det_mask = det_masks.get(1)
                        if det_mask is not None and np.any(det_mask):
                            det_bin = normalize_binary_mask(det_mask, color.shape[:2])
                            if np.any(det_bin):
                                pose = track.reregister(color, depth, cam_K, det_bin, est_refine_iter)
                                if pose is not None:
                                    tracker_2D.reinitialize_object(color, obj_id=1, mask=det_bin)
                                    obj_mask = det_bin.astype(np.uint8)
                                    bbox_2d = mask_to_bbox(det_bin)
                                    miss_streak = 0
                async_writer.submit(visualize_mask, color, obj_mask, mask_vis_file)
                async_writer.submit(visualize_bbox, color, list(bbox_2d), bbox_vis_file)

            bbox_seq[i] = np.asarray(bbox_2d, dtype=np.int64)
            vis_color = color
            if pose is not None:
                pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                pose_seq[i] = pose
                async_writer.submit(
                    np.savetxt,
                    os.path.join(results_dir, "ob_in_cam", f"{frame_id}.txt"),
                    pose,
                )
                vis_color = track.draw(cam_K, color.copy(), pose)
            async_writer.submit(
                _write_rgb_png,
                os.path.join(pose_visualization_path, frame_filename),
                vis_color,
            )
            if show_vis:
                cv2.imshow('pose visualisation', vis_color[..., ::-1])
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logging.warning("用户按 q 中断，剩余帧将记为 NaN")
                    break
    except BaseException:
        loop_failed = True
        raise
    finally:
        cleanup_failed = loop_failed
        try:
            try:
                if prefetch_pool is not None:
                    prefetch_pool.shutdown(wait=True)
            except BaseException:
                cleanup_failed = True
                raise
            finally:
                if show_vis:
                    try:
                        cv2.destroyAllWindows()
                    except BaseException:
                        cleanup_failed = True
                        raise
        finally:
            async_writer.close(raise_on_error=not cleanup_failed)

    n_nan = int(np.isnan(pose_seq).any(axis=(1, 2)).sum())
    logging.info(f"{video_dir}: {total_frames} 帧，其中 {n_nan} 帧无有效位姿")
    np.save(pose_output_path, pose_seq)
    np.savetxt(os.path.join(results_dir, "bbox_2d.txt"), bbox_seq, fmt="%d")
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FoundationPose with Cutie and KF")

    parser.add_argument("--testcase", type=str, required=True, help="path to the testcase relative to project root")

    parser.add_argument("--est_refine_iter", type=int, default=DEFAULT_EST_REFINE_ITER, help="initial refine iterations")
    parser.add_argument("--track_refine_iter", type=int, default=DEFAULT_TRACK_REFINE_ITER, help="tracking refine iterations")
    parser.add_argument("--kf_scale", type=float, default=DEFAULT_KF_SCALE, help="kalman filter noise scale")
    parser.add_argument("--no_vis", action="store_true", help="不弹出 cv2 窗口")
    parser.add_argument("--seed", type=int, default=0, help="random seed for deterministic registration and tracking")
    parser.add_argument(
        "--symmetry_file",
        type=str,
        default=None,
        help="optional symmetry JSON path (defaults to offline/<testcase>/symmetry.json)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="model-based",
        choices=["model-based", "model-free"],
        help="inference mode: 'model-based' (requires mesh/mesh.obj) or 'model-free' (SAM2 + NOM reconstruction)",
    )
    parser.add_argument(
        "--prompt_bbox", "--prompt-bbox",
        dest="prompt_bbox",
        type=str,
        default=None,
        help="model-free frame-0 bbox prompt as 'x1,y1,x2,y2'",
    )
    parser.add_argument(
        "--prompt_points", "--prompt-points",
        dest="prompt_points",
        type=str,
        default=None,
        help="model-free frame-0 points prompt as 'x1,y1,1;x2,y2,0'",
    )
    parser.add_argument(
        "--mask_path", "--mask-path",
        dest="mask_path",
        type=str,
        default=None,
        help="model-free frame-0 binary mask image path",
    )
    parser.add_argument(
        "--onboarding_frames", "--onboarding-frames",
        dest="onboarding_frames",
        type=int,
        default=DEFAULT_MF_MAX_ONBOARDING_FRAMES,
        help="maximum number of frames used for model-free onboarding & NOM reconstruction",
    )
    parser.add_argument(
        "--nom_steps", "--nom-steps",
        dest="nom_steps",
        type=int,
        default=DEFAULT_MF_NOM_STEPS,
        help="Neural Object Modeling optimization steps",
    )
    parser.add_argument(
        "--mesh_resolution", "--mesh-resolution",
        dest="mesh_resolution",
        type=float,
        default=DEFAULT_MF_MESH_RESOLUTION,
        help="marching cubes voxel resolution in meters for model-free mesh extraction",
    )
    parser.add_argument(
        "--save_reconstructed_mesh", "--save-reconstructed-mesh",
        dest="save_reconstructed_mesh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save reconstructed mesh to results/<testcase>/reconstructed_model/model.obj",
    )
    parser.add_argument(
        "--recon_method", "--recon-method",
        dest="recon_method",
        type=str,
        default="auto",
        choices=["auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "sam3d_hybrid", "bundlesdf"],
        help="model-free 3D reconstruction method (default: auto)",
    )
    parser.add_argument(
        "--pose_method", "--pose-method",
        dest="pose_method",
        type=str,
        default="auto",
        choices=["auto", "vggt", "loftr_icp", "icp_sift"],
        help="model-free onboarding pose estimation method (default: auto)",
    )
    parser.add_argument(
        "--onboarding_keyframes", "--onboarding-keyframes",
        dest="onboarding_keyframes",
        type=int,
        default=DEFAULT_MF_NUM_KEYFRAMES,
        help="maximum number of keyframes selected for model-free reconstruction",
    )
    parser.add_argument(
        "--allow_single_view", "--allow-single-view",
        dest="allow_single_view",
        action="store_true",
        default=False,
        help="allow single-frame (N == 1) model-free reconstruction",
    )

    args = parser.parse_args()
    configure_determinism(args.seed)

    video_dir = os.path.join(src_path, "offline", args.testcase)
    results_dir = os.path.join(src_path, "results", args.testcase)
    sym_file = args.symmetry_file
    if sym_file is not None and sym_file.strip():
        if not os.path.isabs(sym_file) and not os.path.exists(sym_file):
            cand = os.path.join(src_path, sym_file)
            if os.path.exists(cand):
                sym_file = cand

    pose_track(
        video_dir=video_dir,
        results_dir=results_dir,
        est_refine_iter=args.est_refine_iter,
        track_refine_iter=args.track_refine_iter,
        kf_measurement_noise_scale=args.kf_scale,
        show_vis=not args.no_vis,
        seed=args.seed,
        symmetry_file=sym_file,
        mode=args.mode,
        prompt_bbox=args.prompt_bbox,
        prompt_points=args.prompt_points,
        mask_path=args.mask_path,
        onboarding_frames=args.onboarding_frames,
        nom_steps=args.nom_steps,
        mesh_resolution=args.mesh_resolution,
        save_reconstructed_mesh=args.save_reconstructed_mesh,
        recon_method=args.recon_method,
        pose_method=args.pose_method,
        onboarding_keyframes=args.onboarding_keyframes,
        allow_single_view=args.allow_single_view,
    )

    torch.cuda.empty_cache()
