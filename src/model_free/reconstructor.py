"""Unposed RGB-D onboarding pose estimation and hybrid multi-view / single-view reconstruction."""
from __future__ import annotations

import inspect
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import trimesh

from .pose_estimator import (
    _DEPTH_MAX_M,
    _DEPTH_MIN_M,
    _filter_masks_and_build_occluders,
    _orthogonalize_se3,
    _select_diverse_keyframes,
    _validate_pose_graph_solution,
    estimate_onboarding_poses as _estimate_onboarding_poses_impl,
)
from .types import OnboardingConfig, ReconstructionCancelledError, ReconstructionResult

logger = logging.getLogger(__name__)

__all__ = [
    "ReconstructionCancelledError",
    "estimate_onboarding_poses",
    "reconstruct_object_mesh",
]

_VALID_RECON_METHODS = {"auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "sam3d_hybrid", "bundlesdf"}
_VALID_POSE_METHODS = {"auto", "vggt", "loftr_icp", "icp_sift"}


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ReconstructionCancelledError("Onboarding reconstruction cancelled")


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_FP_DIR = os.path.join(_REPO_ROOT, "FoundationPose")


def _ensure_paths() -> None:
    for p in (_REPO_ROOT, _FP_DIR):
        if p not in sys.path:
            sys.path.append(p)


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _validate_config(cfg: OnboardingConfig) -> None:
    if not isinstance(cfg, OnboardingConfig):
        raise TypeError(f"cfg must be OnboardingConfig, got {type(cfg)}")
    if int(cfg.n_step) < 1:
        raise ValueError(f"cfg.n_step must be >= 1, got {cfg.n_step}")
    if not np.isfinite(cfg.mesh_resolution) or float(cfg.mesh_resolution) <= 0.0:
        raise ValueError(
            f"cfg.mesh_resolution must be finite and > 0, got {cfg.mesh_resolution}"
        )
    recon_method = getattr(cfg, "recon_method", "auto")
    if recon_method not in _VALID_RECON_METHODS:
        raise ValueError(
            f"cfg.recon_method must be one of {sorted(_VALID_RECON_METHODS)}, got {recon_method!r}"
        )
    min_cfg_frames = 1 if recon_method in ("sam3d", "sam3d_hybrid") else 2
    if int(cfg.num_keyframes) < min_cfg_frames:
        raise ValueError(f"cfg.num_keyframes must be >= {min_cfg_frames}, got {cfg.num_keyframes}")
    if int(cfg.max_onboarding_frames) < min_cfg_frames:
        raise ValueError(
            f"cfg.max_onboarding_frames must be >= {min_cfg_frames}, got {cfg.max_onboarding_frames}"
        )
    if int(cfg.sample_stride) < 1:
        raise ValueError(f"cfg.sample_stride must be >= 1, got {cfg.sample_stride}")
    if int(cfg.min_mask_pixels) < 1:
        raise ValueError(
            f"cfg.min_mask_pixels must be >= 1, got {cfg.min_mask_pixels}"
        )
    if not np.isfinite(cfg.min_rot_deg) or float(cfg.min_rot_deg) < 0.0:
        raise ValueError(
            f"cfg.min_rot_deg must be finite and >= 0, got {cfg.min_rot_deg}"
        )
    if not np.isfinite(cfg.min_trans_m) or float(cfg.min_trans_m) < 0.0:
        raise ValueError(
            f"cfg.min_trans_m must be finite and >= 0, got {cfg.min_trans_m}"
        )

    pose_method = getattr(cfg, "pose_method", "auto")
    if pose_method not in _VALID_POSE_METHODS:
        raise ValueError(
            f"cfg.pose_method must be one of {sorted(_VALID_POSE_METHODS)}, got {pose_method!r}"
        )

    tex_res = getattr(cfg, "tex_res", 1024)
    if not _is_non_bool_int(tex_res) or not (64 <= int(tex_res) <= 4096):
        raise ValueError(
            f"cfg.tex_res must be a non-bool integer in [64, 4096], got {tex_res!r}"
        )

    max_faces = getattr(cfg, "max_faces", 40000)
    if not _is_non_bool_int(max_faces) or int(max_faces) < 100:
        raise ValueError(
            f"cfg.max_faces must be a non-bool integer >= 100, got {max_faces!r}"
        )

    refine_poses_render = getattr(cfg, "refine_poses_render", True)
    if not isinstance(refine_poses_render, (bool, np.bool_)):
        raise ValueError(
            f"cfg.refine_poses_render must be a boolean, got {refine_poses_render!r}"
        )


def _normalize_rgb(rgb: Any) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Each RGB frame must have shape (H, W, 3|4), got {arr.shape}")
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.nanmax(arr)) if arr.size > 0 else 0.0
        scale = 255.0 if max_val <= 1.0 + 1e-6 else 1.0
        return np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    return np.array(arr, dtype=np.uint8, copy=True)


def _normalize_depth(depth: Any) -> np.ndarray:
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Each depth frame must have shape (H, W), got {arr.shape}")
    return np.array(arr, dtype=np.float32, copy=True)


def _normalize_mask(mask: Any) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[2] == 1 else arr.any(axis=-1)
    if arr.ndim != 2:
        raise ValueError(f"Each mask frame must have shape (H, W), got {arr.shape}")
    return np.array(arr > 0, dtype=bool, copy=True)


def _validate_inputs(
    rgbs: Sequence[np.ndarray] | np.ndarray,
    depths: Sequence[np.ndarray] | np.ndarray,
    masks: Sequence[np.ndarray] | np.ndarray,
    K: np.ndarray,
    *,
    min_frames: int = 2,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray]:
    K_arr = np.asarray(K, dtype=np.float64)
    if K_arr.shape == (1, 3, 3):
        K_arr = K_arr[0]
    if K_arr.shape != (3, 3) or not np.all(np.isfinite(K_arr)):
        raise ValueError(f"Camera intrinsics K must be finite (3, 3), got {K_arr.shape}")
    if K_arr[0, 0] <= 0.0 or K_arr[1, 1] <= 0.0:
        raise ValueError(
            f"Camera focal lengths must be > 0, got fx={K_arr[0, 0]}, fy={K_arr[1, 1]}"
        )

    n_rgb = len(rgbs)
    n_dep = len(depths)
    n_msk = len(masks)
    if not (n_rgb == n_dep == n_msk):
        raise ValueError(
            f"Sequence lengths must match: len(rgbs)={n_rgb}, len(depths)={n_dep}, len(masks)={n_msk}"
        )
    if n_rgb < int(min_frames):
        raise ValueError(
            f"At least {int(min_frames)} frames are required for onboarding, got {n_rgb}"
        )

    rgb_list: list[np.ndarray] = []
    dep_list: list[np.ndarray] = []
    msk_list: list[np.ndarray] = []
    hw: Optional[tuple[int, int]] = None

    for i in range(n_rgb):
        r = _normalize_rgb(rgbs[i])
        d = _normalize_depth(depths[i])
        m = _normalize_mask(masks[i])
        if r.shape[:2] != d.shape or r.shape[:2] != m.shape:
            raise ValueError(
                f"Frame {i} spatial shape mismatch: rgb={r.shape[:2]}, depth={d.shape}, mask={m.shape}"
            )
        if r.shape[0] == 0 or r.shape[1] == 0:
            raise ValueError(f"Frame {i} has zero spatial dimension: {r.shape}")
        if hw is None:
            hw = r.shape[:2]
        elif r.shape[:2] != hw:
            raise ValueError(
                f"Frame {i} shape {r.shape[:2]} differs from frame 0 shape {hw}"
            )
        rgb_list.append(r)
        dep_list.append(d)
        msk_list.append(m)

    return rgb_list, dep_list, msk_list, K_arr.copy()


def _validate_cam_in_obs(cam_in_obs: np.ndarray, expected_len: int) -> np.ndarray:
    poses_arr = np.asarray(cam_in_obs, dtype=np.float64)
    if poses_arr.ndim != 3 or poses_arr.shape[1:] != (4, 4) or not np.all(
        np.isfinite(poses_arr)
    ):
        raise ValueError(
            f"cam_in_obs must be finite (N, 4, 4), got shape={poses_arr.shape}"
        )
    if len(poses_arr) != expected_len:
        raise ValueError(
            f"cam_in_obs length ({len(poses_arr)}) must match rgbs length ({expected_len})"
        )
    for i, T in enumerate(poses_arr):
        if not np.allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-3):
            raise ValueError(
                f"cam_in_obs[{i}] bottom row must be close to [0, 0, 0, 1], got {T[3, :].tolist()}"
            )
        R = T[:3, :3]
        det = float(np.linalg.det(R))
        svals = np.linalg.svd(R, compute_uv=False)
        if not np.isfinite(det) or det <= 0.0 or float(svals[-1]) <= 1e-3:
            raise ValueError(
                f"cam_in_obs[{i}] rotation block must be proper non-singular SO(3)-like "
                f"(det={det:.6g}, min_sv={float(svals[-1]):.6g})"
            )
    return poses_arr


def estimate_onboarding_poses(
    rgbs: Sequence[np.ndarray] | np.ndarray,
    depths: Sequence[np.ndarray] | np.ndarray,
    masks: Sequence[np.ndarray] | np.ndarray,
    K: np.ndarray,
    cfg: OnboardingConfig,
    *,
    occ_masks: Optional[Sequence[np.ndarray] | np.ndarray] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[list[int], np.ndarray, dict[str, Any]]:
    """Select diverse onboarding keyframes and estimate consistent OpenCV cam_in_obs poses."""
    _check_cancel(cancel_event)
    _validate_config(cfg)
    rgb_list, dep_list, msk_list, K_arr = _validate_inputs(
        rgbs, depths, masks, K, min_frames=2
    )
    return _estimate_onboarding_poses_impl(
        rgb_list,
        dep_list,
        msk_list,
        K_arr,
        cfg,
        occ_masks=occ_masks,
        cancel_event=cancel_event,
    )


def _run_bundlesdf_backend(
    rgbs_kf: np.ndarray,
    depths_kf: np.ndarray,
    masks_kf: np.ndarray,
    poses_kf: np.ndarray,
    K_arr: np.ndarray,
    cfg: OnboardingConfig,
    *,
    occ_masks_kf: Optional[np.ndarray],
    cancel_event: Optional[threading.Event],
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    if (
        sys.platform.startswith("linux")
        and not os.environ.get("PYOPENGL_PLATFORM")
        and not os.environ.get("DISPLAY")
    ):
        os.environ["PYOPENGL_PLATFORM"] = "egl"
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_initialized():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    _ensure_paths()
    import yaml
    from bundlesdf.run_nerf import run_neural_object_field

    cfg_path = os.path.join(_FP_DIR, "bundlesdf", "config_ycbv.yml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        nerf_cfg = yaml.safe_load(f)

    nerf_cfg["n_step"] = int(cfg.n_step)
    nerf_cfg["mesh_resolution"] = float(cfg.mesh_resolution)
    nerf_cfg["save_octree_clouds"] = False
    nerf_cfg["near"] = min(float(nerf_cfg.get("near", 0.05)), 0.05)
    nerf_cfg["far"] = max(float(nerf_cfg.get("far", 5.0)), 5.0)

    nom_extra_kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(run_neural_object_field)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if occ_masks_kf is not None and ("occ_masks" in params or has_varkw):
            nom_extra_kwargs["occ_masks"] = occ_masks_kf
        if cancel_event is not None and ("cancel_event" in params or has_varkw):
            nom_extra_kwargs["cancel_event"] = cancel_event
        if cancel_event is not None and ("cancel_exc_cls" in params or has_varkw):
            nom_extra_kwargs["cancel_exc_cls"] = ReconstructionCancelledError
    except (TypeError, ValueError):
        pass

    t_nom = time.perf_counter()
    mesh = run_neural_object_field(
        nerf_cfg,
        K_arr.astype(np.float32),
        rgbs_kf,
        depths_kf,
        masks_kf,
        poses_kf,
        debug=0,
        save_dir=None,
        **nom_extra_kwargs,
    )
    nom_elapsed = float(time.perf_counter() - t_nom)
    _check_cancel(cancel_event)

    if (
        mesh is None
        or not isinstance(mesh, trimesh.Trimesh)
        or len(mesh.vertices) == 0
        or len(mesh.faces) == 0
    ):
        raise RuntimeError("Neural Object Field reconstruction produced an empty mesh")
    if not np.all(np.isfinite(mesh.vertices)):
        raise RuntimeError("Reconstructed mesh contains non-finite vertices")

    n_components = len(mesh.split(only_watertight=False))
    is_watertight = bool(mesh.is_watertight)
    reproj_iou = 0.0
    try:
        from .tsdf_reconstructor import compute_reproj_mask_iou

        reproj_iou = float(
            compute_reproj_mask_iou(
                mesh, masks_kf > 0, K_arr, poses_kf, occ_masks=occ_masks_kf
            )
        )
    except Exception as exc:
        logger.debug("BundleSDF reproj_mask_iou computation skipped: %s", exc)

    recon_metrics: dict[str, Any] = {
        "recon_method": "bundlesdf",
        "n_components": int(n_components),
        "is_watertight": is_watertight,
        "reproj_mask_iou": reproj_iou,
        "nom_elapsed_s": nom_elapsed,
        "recon_elapsed_s": nom_elapsed,
        "bake_elapsed_s": 0.0,
    }
    return mesh, recon_metrics


def _select_best_single_view_frame(
    rgb_list: Sequence[np.ndarray],
    dep_list: Sequence[np.ndarray],
    msk_list: Sequence[np.ndarray],
    cfg: OnboardingConfig,
) -> int:
    """Pick the cleanest, sharpest, least-occluded, highest-visibility frame for single-view SAM 3D."""
    N = len(msk_list)
    if N <= 1:
        return 0

    import cv2

    mask_areas = [int(m.sum()) for m in msk_list]
    eligible = [i for i, a in enumerate(mask_areas) if a >= int(cfg.min_mask_pixels)]
    if not eligible:
        eligible = [i for i, a in enumerate(mask_areas) if a > 0]
    if not eligible:
        return 0
    if len(eligible) == 1:
        return eligible[0]

    # Evenly subsample if a very long sequence is supplied
    if len(eligible) > 60:
        pick = np.linspace(0, len(eligible) - 1, 60).astype(int)
        pool = [eligible[int(p)] for p in pick]
    else:
        pool = eligible

    H, W = msk_list[0].shape[:2]
    max_area = float(max(mask_areas[i] for i in pool))
    raw_stats: list[tuple[int, float, float, float, float, float]] = []
    sharp_vals: list[float] = []

    for i in pool:
        m = msk_list[i]
        d = dep_list[i]
        area = float(mask_areas[i])
        valid_mask_d = m & np.isfinite(d) & (d >= _DEPTH_MIN_M) & (d <= _DEPTH_MAX_M)
        d_valid = float(valid_mask_d.sum())
        depth_cov = d_valid / max(1.0, area)

        # 惩罚掩码内背景深度泄漏/飞点（如 p90-p10 > 0.35m）
        depth_clean_w = 1.0
        if d_valid >= 20:
            dv = d[valid_mask_d]
            p10, p50, p90 = np.percentile(dv, [10.0, 50.0, 90.0])
            z_span = float(p90 - p10)
            if z_span > 0.35:
                depth_clean_w = float(np.exp(-2.0 * (z_span - 0.35)))
            # 额外惩罚明显离群远背景点比例
            outlier_ratio = float(np.mean(np.abs(dv - p50) > 0.25))
            depth_clean_w *= float(max(0.15, 1.0 - 2.0 * outlier_ratio))

        ys, xs = np.nonzero(m)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        touches_border = (y0 <= 2) or (y1 >= H - 3) or (x0 <= 2) or (x1 >= W - 3)
        border_w = 0.35 if touches_border else 1.0

        # 仅在前景掩码内部计算 Laplacian 清晰度，避免桌面/键盘/手指背景虚高清晰度分
        roi_rgb = rgb_list[i][y0 : y1 + 1, x0 : x1 + 1]
        roi_m = m[y0 : y1 + 1, x0 : x1 + 1]
        roi_gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(roi_gray, cv2.CV_64F)
        lap_fg = lap[roi_m]
        sharp = float(lap_fg.var()) if lap_fg.size > 4 else 0.0
        sharp_vals.append(sharp)
        raw_stats.append((i, area / max(1.0, max_area), depth_cov, depth_clean_w, sharp, border_w))

    sharp_p90 = max(float(np.percentile(sharp_vals, 90.0)), 1e-3)
    scored: list[tuple[float, int]] = []
    for i, area_n, depth_cov, depth_clean_w, sharp, border_w in raw_stats:
        sharp_n = min(1.0, sharp / sharp_p90)
        # 亚线性面积权重（防止漂移外扩掩码靠大面积压倒干净首帧），并对干净第 0 帧（SAM2 人工提示）给轻微加成
        area_w = float(area_n ** 0.35)
        anchor_bonus = 1.08 if i == 0 else 1.0
        base_score = (
            area_w
            * (0.35 + 0.65 * depth_cov)
            * depth_clean_w
            * (0.65 + 0.35 * sharp_n)
            * border_w
            * anchor_bonus
        )
        scored.append((base_score, i))
    scored.sort(key=lambda x: x[0], reverse=True)

    # 检查 Top-20（强制包含干净第 0 帧）以过滤手部遮挡帧
    if bool(getattr(cfg, "enable_hand_occlusion_filter", True)):
        top_cands = scored[: min(20, len(scored))]
        if 0 in pool and all(idx_c != 0 for _, idx_c in top_cands):
            for sc_0, idx_0 in scored:
                if idx_0 == 0:
                    top_cands.append((sc_0, idx_0))
                    break
        cand_idxs = [i for _, i in top_cands]
        rgbs_sub = np.stack([rgb_list[i] for i in cand_idxs], axis=0)
        deps_sub = np.stack([dep_list[i] for i in cand_idxs], axis=0)
        msks_sub = np.stack([msk_list[i] for i in cand_idxs], axis=0)
        try:
            masks_f, occ_f = _filter_masks_and_build_occluders(rgbs_sub, deps_sub, msks_sub, cv2)
            best_idx = cand_idxs[0]
            best_final = -1.0
            for j, (base_s, idx_c) in enumerate(top_cands):
                orig_area = max(1, mask_areas[idx_c])
                kept_ratio = float((masks_f[j] > 0).sum()) / float(orig_area)
                occ_ratio = float((occ_f[j] > 0).sum()) / float(orig_area)
                occ_w = float(np.clip(kept_ratio, 0.1, 1.0)) * float(
                    np.exp(-1.8 * min(occ_ratio, 2.0))
                )
                final_s = base_s * occ_w
                if final_s > best_final:
                    best_final = final_s
                    best_idx = idx_c
            return best_idx
        except Exception as exc:
            logger.debug("Single-view occlusion-aware frame selection fallback: %s", exc)

    return scored[0][1]


def reconstruct_object_mesh(
    rgbs: Sequence[np.ndarray] | np.ndarray,
    depths: Sequence[np.ndarray] | np.ndarray,
    masks: Sequence[np.ndarray] | np.ndarray,
    K: np.ndarray,
    cam_in_obs: Optional[np.ndarray] = None,
    cfg: Optional[OnboardingConfig] = None,
    *,
    cancel_event: Optional[threading.Event] = None,
) -> ReconstructionResult:
    """Estimate onboarding poses (if unposed) and reconstruct a metric textured mesh."""
    _check_cancel(cancel_event)
    if cfg is None:
        cfg = OnboardingConfig()
    _validate_config(cfg)

    recon_method = str(cfg.recon_method)
    pose_method = str(cfg.pose_method)
    min_frames = 1 if recon_method in ("auto", "sam3d", "sam3d_hybrid") else 2
    rgb_list, dep_list, msk_list, K_arr = _validate_inputs(
        rgbs, depths, masks, K, min_frames=min_frames
    )
    N = len(rgb_list)

    poses_arr: Optional[np.ndarray] = None
    if cam_in_obs is not None:
        poses_arr = _validate_cam_in_obs(cam_in_obs, N)

    # Single-view path (N == 1, or explicit recon_method == "sam3d")
    if N == 1 or recon_method == "sam3d":
        from .sam3d_reconstructor import reconstruct_single_view

        if N == 1:
            best_idx = 0
        else:
            best_idx = _select_best_single_view_frame(rgb_list, dep_list, msk_list, cfg)

        if int(msk_list[best_idx].sum()) == 0:
            raise ValueError("Foreground mask is empty for single-view reconstruction")

        # 单视角保留未腐蚀的完整物体轮廓给 SAM 3D（避免双重腐蚀咬出缺口），同时将手部遮挡图 occ_single 传给 Sim(3) 与贴图剔除
        mask_single = msk_list[best_idx]
        occ_single: Optional[np.ndarray] = None
        if bool(getattr(cfg, "enable_hand_occlusion_filter", True)):
            import cv2

            masks_f, occ_f = _filter_masks_and_build_occluders(
                rgb_list[best_idx][None],
                dep_list[best_idx][None],
                mask_single[None],
                cv2,
            )
            if np.any(occ_f[0] > 0):
                occ_single = occ_f[0]
            # 接入背景飞点与手部泄露剪枝后的有效前景掩码；仅在剪枝意外全空时回退原始掩码
            pruned_single = masks_f[0] > 0
            if np.any(pruned_single):
                mask_single = pruned_single
            else:
                mask_single = msk_list[best_idx] > 0

        mesh, cam_single, recon_metrics = reconstruct_single_view(
            rgb_list[best_idx],
            dep_list[best_idx],
            mask_single,
            K_arr,
            cfg,
            occ_mask=occ_single,
            cancel_event=cancel_event,
        )
        if poses_arr is not None:
            T_target = _orthogonalize_se3(poses_arr[best_idx])
            T_align = T_target @ np.linalg.inv(cam_single[0])
            mesh = mesh.copy()
            mesh.apply_transform(T_align)
            used_poses = T_target[None]
        else:
            used_poses = np.asarray(cam_single, dtype=np.float64)

        kf_indices = [best_idx]
        fe_metrics: dict[str, Any] = {
            "pose_method": pose_method,
            "n_candidates": N,
            "n_valid_frames": 1,
            "n_keyframes": 1,
            "pose_inliers": 1,
            "pose_elapsed_s": 0.0,
        }
    else:
        # Multi-view path (N >= 2)
        # 手部/前景遮挡过滤前置到位姿估计之前，避免手指点云直接参与 SIFT/LoFTR/ICP/PoseGraph 刚体配准
        occ_masks_all: Optional[np.ndarray] = None
        msk_list_for_pose = msk_list
        if poses_arr is None:
            if bool(getattr(cfg, "enable_hand_occlusion_filter", True)):
                try:
                    import cv2

                    rgbs_all_arr = np.stack(rgb_list, axis=0)
                    deps_all_arr = np.stack(dep_list, axis=0)
                    msks_all_arr = np.stack(msk_list, axis=0)
                    masks_filt_all, occ_all = _filter_masks_and_build_occluders(
                        rgbs_all_arr, deps_all_arr, msks_all_arr, cv2
                    )
                    if np.any(occ_all > 0):
                        occ_masks_all = occ_all
                    msk_list_for_pose = [
                        (masks_filt_all[idx_m] > 0) if int((masks_filt_all[idx_m] > 0).sum()) >= 32 else msk_list[idx_m]
                        for idx_m in range(N)
                    ]
                except Exception as exc:
                    logger.debug("Pre-pose hand occlusion filter skipped: %s", exc)
            pose_kw: dict[str, Any] = {}
            if cancel_event is not None:
                pose_kw["cancel_event"] = cancel_event
            if occ_masks_all is not None:
                pose_kw["occ_masks"] = occ_masks_all
            kf_indices, used_poses, fe_metrics = estimate_onboarding_poses(
                rgb_list, dep_list, msk_list_for_pose, K_arr, cfg, **pose_kw
            )
        else:
            valid_idxs = [
                i
                for i in range(N)
                if int(msk_list[i].sum()) >= int(cfg.min_mask_pixels)
                and int(
                    (
                        msk_list[i]
                        & np.isfinite(dep_list[i])
                        & (dep_list[i] >= _DEPTH_MIN_M)
                        & (dep_list[i] <= _DEPTH_MAX_M)
                    ).sum()
                )
                >= 40
            ]
            if len(valid_idxs) < 2:
                raise ValueError(
                    "Insufficient valid foreground frames (< 2) with provided cam_in_obs; "
                    "check masks and depth coverage."
                )
            if len(valid_idxs) > int(cfg.num_keyframes):
                pose_list_valid = [_orthogonalize_se3(poses_arr[i]) for i in range(N)]
                kf_indices = _select_diverse_keyframes(
                    valid_idxs,
                    pose_list_valid,
                    num_keyframes=int(cfg.num_keyframes),
                    min_rot_deg=0.0,
                    min_trans_m=0.0,
                )
            else:
                kf_indices = valid_idxs
            used_poses = np.stack(
                [_orthogonalize_se3(poses_arr[i]) for i in kf_indices], axis=0
            )
            fe_metrics = {
                "pose_method": pose_method,
                "n_candidates": N,
                "n_valid_frames": len(valid_idxs),
                "n_keyframes": len(kf_indices),
                "pose_inliers": len(kf_indices),
                "pose_elapsed_s": 0.0,
            }

        _check_cancel(cancel_event)

        rgbs_kf = np.stack([rgb_list[i] for i in kf_indices], axis=0).astype(np.uint8, copy=True)
        depths_kf = np.stack([dep_list[i] for i in kf_indices], axis=0).astype(
            np.float32, copy=True
        )
        masks_kf_bool = np.stack([msk_list[i] for i in kf_indices], axis=0)
        poses_kf = np.asarray(used_poses, dtype=np.float64).copy()

        occ_masks_kf: Optional[np.ndarray] = None
        if bool(getattr(cfg, "enable_hand_occlusion_filter", True)):
            import cv2

            masks_kf, occ_masks_kf = _filter_masks_and_build_occluders(
                rgbs_kf, depths_kf, masks_kf_bool, cv2
            )
            if not np.any(occ_masks_kf > 0):
                occ_masks_kf = None
        else:
            masks_kf = (masks_kf_bool.astype(np.uint8) * 255).copy()

        _check_cancel(cancel_event)

        if recon_method == "bundlesdf":
            mesh, recon_metrics = _run_bundlesdf_backend(
                rgbs_kf,
                depths_kf,
                masks_kf,
                poses_kf,
                K_arr,
                cfg,
                occ_masks_kf=occ_masks_kf,
                cancel_event=cancel_event,
            )
        elif recon_method == "sam3d_hybrid":
            from .hybrid_reconstructor import reconstruct_sam3d_hybrid

            anchor_pos = _select_best_single_view_frame(
                list(rgbs_kf), list(depths_kf), [m > 0 for m in masks_kf_bool], cfg
            )
            mesh, recon_metrics = reconstruct_sam3d_hybrid(
                rgbs_kf,
                depths_kf,
                masks_kf,
                K_arr,
                poses_kf,
                cfg,
                occ_masks_kf=occ_masks_kf,
                anchor_pos=anchor_pos,
                poses_provided=(poses_arr is not None),
                cancel_event=cancel_event,
            )
        elif recon_method == "tsdf_nvdiffrast":
            from .tsdf_reconstructor import reconstruct_mesh_tsdf

            mesh, recon_metrics = reconstruct_mesh_tsdf(
                rgbs_kf,
                depths_kf,
                masks_kf,
                K_arr,
                poses_kf,
                cfg,
                occ_masks=occ_masks_kf,
                cancel_event=cancel_event,
            )
        elif recon_method == "2dgs":
            from .gs_reconstructor import is_2dgs_available, reconstruct_mesh_2dgs

            if not is_2dgs_available():
                raise RuntimeError(
                    "recon_method='2dgs' requested, but 'gsplat' 2DGS or CUDA is unavailable. "
                    "Run scripts/setup_recon_deps.sh or use recon_method='tsdf_nvdiffrast'."
                )
            gs_kwargs = {"occ_masks": occ_masks_kf, "cancel_event": cancel_event}
            try:
                _gs_sig = inspect.signature(reconstruct_mesh_2dgs)
                if "poses_provided" in _gs_sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in _gs_sig.parameters.values()
                ):
                    gs_kwargs["poses_provided"] = (poses_arr is not None)
            except (TypeError, ValueError):
                gs_kwargs["poses_provided"] = (poses_arr is not None)
            mesh, recon_metrics = reconstruct_mesh_2dgs(
                rgbs_kf,
                depths_kf,
                masks_kf,
                K_arr,
                poses_kf,
                cfg,
                **gs_kwargs,
            )
        else:
            # recon_method == "auto": prefer sam3d_hybrid on real-resolution multi-view captures when SAM 3D is available,
            # falling back gracefully to 2dgs -> tsdf_nvdiffrast (tiny synthetic unit tests keep fast 2dgs/tsdf path)
            from .sam3d_reconstructor import is_sam3d_available

            H_kf, W_kf = rgbs_kf.shape[1:3]
            use_auto_hybrid = (
                is_sam3d_available()
                and min(int(H_kf), int(W_kf)) >= 240
                and int(getattr(cfg, "n_step", 800)) >= 200
            )
            mesh = None
            recon_metrics = {}
            if use_auto_hybrid:
                try:
                    from .hybrid_reconstructor import reconstruct_sam3d_hybrid

                    anchor_pos = _select_best_single_view_frame(
                        list(rgbs_kf), list(depths_kf), [m > 0 for m in masks_kf_bool], cfg
                    )
                    mesh, recon_metrics = reconstruct_sam3d_hybrid(
                        rgbs_kf,
                        depths_kf,
                        masks_kf,
                        K_arr,
                        poses_kf,
                        cfg,
                        occ_masks_kf=occ_masks_kf,
                        anchor_pos=anchor_pos,
                        poses_provided=(poses_arr is not None),
                        cancel_event=cancel_event,
                    )
                except ReconstructionCancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "auto sam3d_hybrid failed (%s); falling back to 2dgs/tsdf_nvdiffrast.", exc
                    )
                    mesh = None
                    try:
                        import gc, torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

            if mesh is None:
                from .gs_reconstructor import is_2dgs_available, reconstruct_mesh_2dgs

                if is_2dgs_available():
                    try:
                        gs_kwargs_auto = {"occ_masks": occ_masks_kf, "cancel_event": cancel_event}
                        try:
                            _gs_sig_auto = inspect.signature(reconstruct_mesh_2dgs)
                            if "poses_provided" in _gs_sig_auto.parameters or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD for p in _gs_sig_auto.parameters.values()
                            ):
                                gs_kwargs_auto["poses_provided"] = (poses_arr is not None)
                        except (TypeError, ValueError):
                            gs_kwargs_auto["poses_provided"] = (poses_arr is not None)
                        mesh, recon_metrics = reconstruct_mesh_2dgs(
                            rgbs_kf,
                            depths_kf,
                            masks_kf,
                            K_arr,
                            poses_kf,
                            cfg,
                            **gs_kwargs_auto,
                        )
                    except ReconstructionCancelledError:
                        raise
                    except Exception as exc_2dgs:
                        logger.warning(
                            "auto 2dgs failed (%s); falling back to tsdf_nvdiffrast.", exc_2dgs
                        )
                        mesh = None
                        try:
                            import gc, torch
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                if mesh is None:
                    logger.warning(
                        "Falling back to tsdf_nvdiffrast reconstruction."
                    )
                    from .tsdf_reconstructor import reconstruct_mesh_tsdf

                    mesh, recon_metrics = reconstruct_mesh_tsdf(
                        rgbs_kf,
                        depths_kf,
                        masks_kf,
                        K_arr,
                        poses_kf,
                        cfg,
                        occ_masks=occ_masks_kf,
                        cancel_event=cancel_event,
                    )

        # 若重建引擎精修或居中重定了相机位姿，回传一致的 cam_in_obs（修复 2DGS 丢弃精修位姿导致渲染 RGB L1 劣化 2.5×）
        refined_poses = recon_metrics.pop("cam_in_obs_refined", None)
        if refined_poses is not None:
            rp = np.asarray(refined_poses, dtype=np.float64)
            if rp.shape == used_poses.shape and np.all(np.isfinite(rp)):
                used_poses = rp

        # 无外部真值位姿（cam_in_obs is None）时将网格按 AABB 居中并同步平移 cam_in_obs，
        # 使多视角与单视角 SAM 3D 共享一致的物体原点约定（FoundationPose 旋转网格 & CNOS 模板球心居中）。
        if (
            cam_in_obs is None
            and mesh is not None
            and isinstance(mesh, trimesh.Trimesh)
            and len(mesh.vertices) > 0
            and np.all(np.isfinite(mesh.vertices))
        ):
            c_aabb = 0.5 * (
                np.asarray(mesh.bounds[0], dtype=np.float64)
                + np.asarray(mesh.bounds[1], dtype=np.float64)
            )
            if np.all(np.isfinite(c_aabb)) and float(np.linalg.norm(c_aabb)) > 1e-5:
                mesh.apply_translation(-c_aabb)
                used_poses = np.asarray(used_poses, dtype=np.float64).copy()
                used_poses[:, :3, 3] -= c_aabb[None, :]

    _check_cancel(cancel_event)

    if (
        mesh is None
        or not isinstance(mesh, trimesh.Trimesh)
        or len(mesh.vertices) == 0
        or len(mesh.faces) == 0
    ):
        raise RuntimeError("Mesh reconstruction produced an empty mesh")
    if not np.all(np.isfinite(mesh.vertices)):
        raise RuntimeError("Reconstructed mesh contains non-finite vertices")

    mesh_path: Optional[Path] = None
    if cfg.save_dir is not None:
        from .texture_baker import save_textured_mesh

        mesh_path = save_textured_mesh(mesh, Path(cfg.save_dir))

    extents = [float(v) for v in mesh.extents]
    bounds = [
        [float(v) for v in mesh.bounds[0]],
        [float(v) for v in mesh.bounds[1]],
    ]
    metrics: dict[str, Any] = {
        **fe_metrics,
        **recon_metrics,
        "pose_method": fe_metrics.get("pose_method", pose_method),
        "pose_elapsed_s": float(fe_metrics.get("pose_elapsed_s", 0.0)),
        "recon_elapsed_s": float(recon_metrics.get("recon_elapsed_s", 0.0)),
        "bake_elapsed_s": float(recon_metrics.get("bake_elapsed_s", 0.0)),
        "n_verts": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
        "extents": extents,
        "diameter": float(np.linalg.norm(mesh.extents)),
        "bounds": bounds,
    }

    return ReconstructionResult(
        mesh=mesh,
        mesh_path=mesh_path,
        cam_in_obs=np.asarray(used_poses, dtype=np.float64),
        keyframe_indices=list(kf_indices),
        metrics=metrics,
    )
