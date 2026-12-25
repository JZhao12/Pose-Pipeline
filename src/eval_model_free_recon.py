#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated A/B benchmark for model-free 3D reconstruction (BundleSDF vs TSDF+nvdiffrast vs 2DGS vs Single-View).

Implements SPEC.md §7.2 (YCB-V zero-leakage multi-view + single-view + downstream 6-DoF pose)
and §7.3 (360-deg RealSense D435 sequences + hand_cream slender-tube case study & asset protection).

CRITICAL ASSET PROTECTION:
    This script NEVER writes to or overwrites `assets/objects/hand_cream/mesh/` or
    `cache/templates/hand_cream/`. All benchmark meshes, CNOS caches, JSON, and Markdown
    reports are written strictly under `--output_dir` (default: `results/recon_benchmark/`).
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import gc
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence

if "torch" not in sys.modules or not (
    hasattr(sys.modules["torch"], "cuda") and sys.modules["torch"].cuda.is_initialized()
):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if sys.platform.startswith("linux") and not os.environ.get("PYOPENGL_PLATFORM") and not os.environ.get("DISPLAY"):
    os.environ["PYOPENGL_PLATFORM"] = "egl"

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
FP_DIR = REPO_ROOT / "FoundationPose"
HAND_CREAM_ASSET_DIR = REPO_ROOT / "assets" / "objects" / "hand_cream"
HAND_CREAM_ASSET_MESH = HAND_CREAM_ASSET_DIR / "mesh" / "mesh.obj"
HAND_CREAM_CACHE_DIR = REPO_ROOT / "cache" / "templates" / "hand_cream"
TISSUE_ASSET_DIR = REPO_ROOT / "assets" / "objects" / "tissue"
TISSUE_CACHE_DIR = REPO_ROOT / "cache" / "templates" / "tissue"
PROTECTED_HAND_CREAM_DIRS = (
    HAND_CREAM_ASSET_DIR,
    HAND_CREAM_CACHE_DIR,
    TISSUE_ASSET_DIR,
    TISSUE_CACHE_DIR,
)

for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

logger = logging.getLogger("eval_model_free_recon")

# Representative 8 YCB-V objects across scenes 000048, 000050, 000051 (SPEC.md §3.4 & §7.2)
DEFAULT_YCBV_OBJECT_SCENE_MAP: dict[int, str] = {
    1: "000048",   # 002_master_chef_can (textured cylinder, discrete 180° sym)
    14: "000048",  # 025_mug (concave w/ handle)
    2: "000050",   # 003_cracker_box (large box)
    4: "000050",   # 005_tomato_soup_can (small smooth cylinder)
    5: "000050",   # 006_mustard_bottle (curved bottle)
    10: "000050",  # 011_banana (low-texture curved)
    15: "000050",  # 035_power_drill (non-convex)
    12: "000051",  # 021_bleach_cleanser (slender squeeze bottle)
}
DEFAULT_YCBV_OBJECTS = (1, 2, 4, 5, 10, 12, 14, 15)
DEFAULT_REALSENSE_SEQS = (
    "offline/teabox_D435",
    "offline/medbox_D435",
    "offline/ball_D435",
)
VALID_MULTI_VIEW_METHODS = ("bundlesdf", "tsdf_nvdiffrast", "2dgs", "auto", "sam3d", "sam3d_hybrid")

_DEPTH_MIN_M = 0.03
_DEPTH_MAX_M = 5.0


def _ensure_fp_path() -> None:
    fp_str = str(FP_DIR)
    if fp_str not in sys.path:
        sys.path.append(fp_str)


@contextlib.contextmanager
def _relaxed_determinism_for_recon():
    """Allow non-deterministic CUDA scatter/rasterization ops during reconstruction after FoundationPose."""
    if "torch" not in sys.modules:
        yield
        return
    import torch

    if not hasattr(torch, "are_deterministic_algorithms_enabled"):
        yield
        return
    was_det = bool(torch.are_deterministic_algorithms_enabled())
    was_warn = (
        bool(torch.is_deterministic_algorithms_warn_only_enabled())
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
        else False
    )
    if was_det:
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass
    try:
        yield
    finally:
        if was_det:
            try:
                torch.use_deterministic_algorithms(True, warn_only=was_warn)
            except TypeError:
                torch.use_deterministic_algorithms(True)


def _cleanup_cuda() -> None:
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _orthogonalize_se3(T: np.ndarray) -> np.ndarray:
    out = np.asarray(T, dtype=np.float64).reshape(4, 4).copy()
    U, _, Vt = np.linalg.svd(out[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    out[:3, :3] = R
    out[3, :] = [0.0, 0.0, 0.0, 1.0]
    return out


def _pose_delta_deg_m(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    T_rel = np.linalg.inv(T_a) @ T_b
    cos_theta = float(np.clip((np.trace(T_rel[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
    rot_deg = float(np.degrees(np.arccos(cos_theta)))
    trans_m = float(np.linalg.norm(T_rel[:3, 3]))
    return rot_deg, trans_m


def _load_mesh(mesh_or_path: trimesh.Trimesh | str | Path) -> trimesh.Trimesh:
    if isinstance(mesh_or_path, (str, Path)):
        loaded = trimesh.load(str(mesh_or_path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            dumped = loaded.dump()
            loaded = trimesh.util.concatenate(dumped) if dumped else trimesh.Trimesh()
        return loaded
    return mesh_or_path


def _sorted_obb_extents(mesh: trimesh.Trimesh) -> np.ndarray:
    try:
        _, extents = trimesh.bounds.oriented_bounds(mesh)
        return np.sort(np.asarray(extents, dtype=np.float64))
    except Exception:
        return np.sort(np.asarray(mesh.extents, dtype=np.float64))


def audit_mesh_health(mesh_or_path: trimesh.Trimesh | str | Path) -> dict[str, Any]:
    """Inspect structural health & texture attributes of a mesh without mutating it."""
    mesh = _load_mesh(mesh_or_path)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return {
            "n_verts": 0,
            "n_faces": 0,
            "n_components": 0,
            "is_watertight": False,
            "extents": [0.0, 0.0, 0.0],
            "obb_extents_sorted": [0.0, 0.0, 0.0],
            "diameter_m": 0.0,
            "has_uv_texture": False,
            "tex_size": None,
        }

    comps_raw = mesh.split(only_watertight=False)
    geom_mesh = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
        process=True,
    )
    comps_geom = geom_mesh.split(only_watertight=False)
    visual = getattr(mesh, "visual", None)
    has_uv = isinstance(visual, trimesh.visual.texture.TextureVisuals) and getattr(visual, "uv", None) is not None
    tex_size = None
    if has_uv:
        mat = getattr(visual, "material", None)
        img = getattr(mat, "image", None)
        if img is None and mat is not None:
            img = getattr(mat, "baseColorTexture", None)
        if img is not None:
            tex_size = [int(img.size[0]), int(img.size[1])]
    extents = np.asarray(mesh.extents, dtype=np.float64)
    return {
        "n_verts": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
        "n_components": int(len(comps_geom)),
        "is_watertight": bool(geom_mesh.is_watertight),
        "raw_uv_components": int(len(comps_raw)),
        "raw_is_watertight": bool(mesh.is_watertight),
        "extents": [float(v) for v in extents],
        "obb_extents_sorted": [float(v) for v in _sorted_obb_extents(mesh)],
        "diameter_m": float(np.linalg.norm(extents)),
        "has_uv_texture": bool(has_uv),
        "tex_size": tex_size,
    }


def _sample_surface_points(mesh: trimesh.Trimesh, n_samples: int, seed: int = 0) -> np.ndarray:
    if len(mesh.faces) > 0:
        pts, _ = trimesh.sample.sample_surface(mesh, int(n_samples), seed=int(seed))
        return np.asarray(pts, dtype=np.float64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) <= n_samples:
        return verts
    idx = np.random.default_rng(seed).choice(len(verts), size=n_samples, replace=False)
    return verts[idx]


def compute_mesh_metrics(
    mesh_recon: trimesh.Trimesh,
    mesh_gt_aligned: trimesh.Trimesh,
    *,
    n_samples: int = 20000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute one-way Recon->GT, bidirectional CD-L1, F-scores, and mesh health metrics."""
    health = audit_mesh_health(mesh_recon)
    pts_r = _sample_surface_points(mesh_recon, n_samples=n_samples, seed=seed)
    pts_g = _sample_surface_points(mesh_gt_aligned, n_samples=n_samples, seed=seed + 1)

    d_r2g, _ = cKDTree(pts_g).query(pts_r, k=1)
    d_g2r, _ = cKDTree(pts_r).query(pts_g, k=1)

    oneway_mean_mm = float(np.mean(d_r2g) * 1000.0)
    oneway_median_mm = float(np.median(d_r2g) * 1000.0)
    oneway_f5 = float(np.mean(d_r2g <= 0.005))
    oneway_f10 = float(np.mean(d_r2g <= 0.010))

    cd_l1_mm = float(0.5 * (np.mean(d_r2g) + np.mean(d_g2r)) * 1000.0)

    def _fscore(tau_m: float) -> float:
        prec = float(np.mean(d_r2g <= tau_m))
        rec = float(np.mean(d_g2r <= tau_m))
        denom = prec + rec
        return float(2.0 * prec * rec / denom) if denom > 1e-12 else 0.0

    ext_r_obb = _sorted_obb_extents(mesh_recon)
    ext_g_obb = _sorted_obb_extents(mesh_gt_aligned)
    extent_err_pct = float(
        np.mean(np.abs(ext_r_obb - ext_g_obb) / np.maximum(ext_g_obb, 1e-6)) * 100.0
    )

    ext_r_aabb = np.sort(np.asarray(mesh_recon.extents, dtype=np.float64))
    ext_g_aabb = np.sort(np.asarray(mesh_gt_aligned.extents, dtype=np.float64))
    aabb_err_pct = float(
        np.mean(np.abs(ext_r_aabb - ext_g_aabb) / np.maximum(ext_g_aabb, 1e-6)) * 100.0
    )

    return {
        "oneway_mean_mm": oneway_mean_mm,
        "oneway_median_mm": oneway_median_mm,
        "oneway_fscore_5mm": oneway_f5,
        "oneway_fscore_10mm": oneway_f10,
        "cd_l1_mm": cd_l1_mm,
        "fscore_5mm": _fscore(0.005),
        "fscore_10mm": _fscore(0.010),
        "n_verts": health["n_verts"],
        "n_faces": health["n_faces"],
        "n_components": health["n_components"],
        "is_watertight": health["is_watertight"],
        "raw_uv_components": health["raw_uv_components"],
        "raw_is_watertight": health["raw_is_watertight"],
        "extent_error_pct": extent_err_pct,
        "aabb_extent_error_pct": aabb_err_pct,
        "extents_recon": health["extents"],
        "extents_gt_aligned": [float(v) for v in mesh_gt_aligned.extents],
    }


def _octahedral_rotations() -> list[np.ndarray]:
    from itertools import permutations

    mats: list[np.ndarray] = []
    for perm in permutations((0, 1, 2)):
        P = np.zeros((3, 3), dtype=np.float64)
        for r_i, c_i in enumerate(perm):
            P[r_i, c_i] = 1.0
        for s0 in (-1.0, 1.0):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    M = P * np.array([s0, s1, s2])[None, :]
                    if np.linalg.det(M) > 0:
                        mats.append(M)
    return mats


def _pca_basis_so3(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    centered = pts - c[None, :]
    cov = np.cov(centered, rowvar=False) if len(pts) >= 3 else np.eye(3)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    U = eigvecs[:, order]
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1.0
    return c, U


def rigid_icp_align_fixed_scale(
    mesh_src: trimesh.Trimesh,
    mesh_tgt: trimesh.Trimesh,
    T_init: Optional[np.ndarray] = None,
    *,
    n_samples: int = 6000,
    max_delta_rot_deg: float = 25.0,
    max_delta_trans_m: float = 0.06,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rigidly align `mesh_src` (GT CAD) onto `mesh_tgt` (reconstructed) with scale=1.0 strictly fixed.

    When `T_init` is given (e.g., from YCB-V anchor pose), runs constrained small-step rigid ICP
    so symmetric cylinders do not jump to local minima. When `T_init` is None (360° RealSense),
    searches over 24 proper octahedral PCA alignments + multi-scale rigid ICP.
    """
    import open3d as o3d

    pts_src = _sample_surface_points(mesh_src, n_samples=n_samples, seed=seed)
    pts_tgt = _sample_surface_points(mesh_tgt, n_samples=n_samples, seed=seed + 1)

    pcd_src = o3d.geometry.PointCloud()
    pcd_src.points = o3d.utility.Vector3dVector(pts_src)
    pcd_tgt = o3d.geometry.PointCloud()
    pcd_tgt.points = o3d.utility.Vector3dVector(pts_tgt)

    est_p2p = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False)

    if T_init is not None:
        T0 = _orthogonalize_se3(T_init)
        T_cur = T0.copy()
        for dist, max_iter in ((0.025, 45), (0.012, 45)):
            reg = o3d.pipelines.registration.registration_icp(
                pcd_src,
                pcd_tgt,
                max_correspondence_distance=dist,
                init=T_cur,
                estimation_method=est_p2p,
                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iter),
            )
            T_cand = _orthogonalize_se3(reg.transformation)
            d_rot, d_trans = _pose_delta_deg_m(T0, T_cand)
            if d_rot <= max_delta_rot_deg and d_trans <= max_delta_trans_m:
                T_cur = T_cand

        d_rot_final, d_trans_final = _pose_delta_deg_m(T0, T_cur)
        return T_cur, {
            "mode": "constrained_icp_from_init",
            "delta_rot_deg": float(d_rot_final),
            "delta_trans_m": float(d_trans_final),
        }

    # Global rigid alignment (scale=1.0) via 24 octahedral PCA candidates + multi-scale ICP
    c_src, U_src = _pca_basis_so3(pts_src)
    c_tgt, U_tgt = _pca_basis_so3(pts_tgt)

    pts_src_sub = pts_src[:: max(1, len(pts_src) // 1500)]
    pts_tgt_sub = pts_tgt[:: max(1, len(pts_tgt) // 1500)]
    tree_tgt = cKDTree(pts_tgt_sub)

    cands: list[tuple[float, np.ndarray]] = []
    for D_oct in _octahedral_rotations():
        R = U_tgt @ D_oct @ U_src.T
        t = c_tgt - R @ c_src
        T_c = np.eye(4, dtype=np.float64)
        T_c[:3, :3] = R
        T_c[:3, 3] = t
        p_t = pts_src_sub @ R.T + t[None, :]
        d1, _ = tree_tgt.query(p_t, k=1)
        d2, _ = cKDTree(p_t).query(pts_tgt_sub, k=1)
        cd = 0.5 * (float(np.mean(d1)) + float(np.mean(d2)))
        cands.append((cd, _orthogonalize_se3(T_c)))

    cands.sort(key=lambda x: x[0])

    best_cd = float("inf")
    best_T = cands[0][1]
    for _, T_start in cands[:6]:
        T_cur = T_start
        for dist, max_iter in ((0.04, 40), (0.015, 45), (0.008, 45)):
            reg = o3d.pipelines.registration.registration_icp(
                pcd_src,
                pcd_tgt,
                max_correspondence_distance=dist,
                init=T_cur,
                estimation_method=est_p2p,
                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iter),
            )
            T_cur = _orthogonalize_se3(reg.transformation)
        p_t = pts_src_sub @ T_cur[:3, :3].T + T_cur[:3, 3][None, :]
        d1, _ = tree_tgt.query(p_t, k=1)
        d2, _ = cKDTree(p_t).query(pts_tgt_sub, k=1)
        cd = 0.5 * (float(np.mean(d1)) + float(np.mean(d2)))
        if cd < best_cd:
            best_cd = cd
            best_T = T_cur

    return best_T, {
        "mode": "global_pca_octahedral_icp",
        "coarse_cd_m": float(best_cd),
    }


def transform_symmetries_to_ob(
    sym_tfs_cad: Optional[np.ndarray],
    cont_axes_cad: Optional[np.ndarray],
    T_cad_in_ob: np.ndarray,
) -> tuple[Optional[np.ndarray], np.ndarray]:
    """Map CAD-frame discrete symmetry transforms & continuous axes into reconstructed object frame."""
    T_c2o = _orthogonalize_se3(T_cad_in_ob)
    T_o2c = np.linalg.inv(T_c2o)

    sym_ob: Optional[np.ndarray] = None
    if sym_tfs_cad is not None:
        sym_arr = np.asarray(sym_tfs_cad, dtype=np.float64).reshape(-1, 4, 4)
        if len(sym_arr) > 1:
            sym_ob = np.stack([T_c2o @ S @ T_o2c for S in sym_arr], axis=0)

    axes_ob = np.zeros((0, 3), dtype=np.float64)
    if cont_axes_cad is not None:
        ax_arr = np.asarray(cont_axes_cad, dtype=np.float64).reshape(-1, 3)
        if len(ax_arr) > 0:
            rot_ax = (T_c2o[:3, :3] @ ax_arr.T).T
            norms = np.linalg.norm(rot_ax, axis=-1, keepdims=True).clip(min=1e-12)
            axes_ob = rot_ax / norms
    return sym_ob, axes_ob


def compute_render_consistency_metrics(
    mesh: trimesh.Trimesh,
    rgbs: np.ndarray,
    depths: np.ndarray,
    masks: np.ndarray,
    K: np.ndarray,
    cam_in_obs: np.ndarray,
    *,
    occ_masks: Optional[np.ndarray] = None,
    T_mesh_transform: Optional[np.ndarray] = None,
    glctx: Any = None,
) -> dict[str, Any]:
    """Measure multi-view silhouette IoU, depth L1 (mm), and RGB L1 consistency via nvdiffrast."""
    rgbs_arr = np.asarray(rgbs, dtype=np.uint8)
    depths_arr = np.asarray(depths, dtype=np.float32)
    masks_bool = np.asarray(masks) > 0
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    poses_arr = np.asarray(cam_in_obs, dtype=np.float64)
    M, H, W = rgbs_arr.shape[:3]
    occ_bool = (np.asarray(occ_masks) > 0) if occ_masks is not None else np.zeros((M, H, W), dtype=bool)

    mesh_eval = mesh.copy()
    if T_mesh_transform is not None:
        mesh_eval.apply_transform(np.asarray(T_mesh_transform, dtype=np.float64))

    try:
        import torch

        if torch.cuda.is_available():
            _ensure_fp_path()
            from FoundationPose.Utils import dr, make_mesh_tensors, nvdiffrast_render

            ctx = glctx if glctx is not None else dr.RasterizeCudaContext()
            mesh_tensors = make_mesh_tensors(mesh_eval)
            ob_in_cams_np = np.linalg.inv(poses_arr).astype(np.float32)

            ious: list[float] = []
            depth_errs_mm: list[float] = []
            rgb_l1s: list[float] = []
            chunk = min(16, max(1, M))

            with torch.no_grad():
                for start in range(0, M, chunk):
                    end = min(M, start + chunk)
                    ob_t = torch.as_tensor(ob_in_cams_np[start:end], device="cuda", dtype=torch.float32)
                    ren_rgb, ren_depth, _ = nvdiffrast_render(
                        K=K_arr.astype(np.float32),
                        H=H,
                        W=W,
                        ob_in_cams=ob_t,
                        glctx=ctx,
                        mesh_tensors=mesh_tensors,
                        use_light=False,
                    )
                    ren_rgb_np = ren_rgb.detach().cpu().numpy()
                    ren_d_np = ren_depth.detach().cpu().numpy()
                    for j in range(end - start):
                        idx = start + j
                        eval_reg = ~occ_bool[idx]
                        gt_m = masks_bool[idx] & eval_reg
                        pr_m = (ren_d_np[j] > 0.01) & eval_reg
                        union = int(np.logical_or(gt_m, pr_m).sum())
                        if union > 0:
                            ious.append(float(np.logical_and(gt_m, pr_m).sum()) / float(union))

                        overlap = gt_m & pr_m
                        if int(overlap.sum()) >= 20:
                            obs_rgb_f = rgbs_arr[idx].astype(np.float32) / 255.0
                            rgb_l1s.append(float(np.mean(np.abs(ren_rgb_np[j][overlap] - obs_rgb_f[overlap]))))
                            d_gt = depths_arr[idx]
                            d_ok = overlap & np.isfinite(d_gt) & (d_gt >= _DEPTH_MIN_M) & (d_gt <= _DEPTH_MAX_M)
                            if int(d_ok.sum()) >= 15:
                                depth_errs_mm.append(float(np.median(np.abs(ren_d_np[j][d_ok] - d_gt[d_ok])) * 1000.0))

            return {
                "reproj_mask_iou": float(np.mean(ious)) if ious else 0.0,
                "render_depth_l1_mm": float(np.median(depth_errs_mm)) if depth_errs_mm else None,
                "render_rgb_l1": float(np.mean(rgb_l1s)) if rgb_l1s else None,
            }
    except Exception as exc:
        logger.debug("GPU render consistency fallback to silhouette-only: %s", exc)

    from src.model_free.tsdf_reconstructor import compute_reproj_mask_iou

    iou = compute_reproj_mask_iou(mesh_eval, masks_bool, K_arr, poses_arr, occ_masks=occ_masks)
    return {
        "reproj_mask_iou": float(iou),
        "render_depth_l1_mm": None,
        "render_rgb_l1": None,
    }


def _create_textured_slender_tube_mesh() -> trimesh.Trimesh:
    """Create a 0.045m x 0.134m x 0.047m textured squeeze-tube CAD mesh matching hand_cream extents."""
    from PIL import Image

    # Build tapered body (z in [-0.045, +0.067]) + cylindrical cap (z in [-0.067, -0.045])
    # oriented along Y in CAD coordinates -> extents ~ [0.045, 0.134, 0.047]
    n_theta = 48
    n_h = 36
    height = 0.134
    y_vals = np.linspace(-height * 0.5, height * 0.5, n_h)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)

    verts: list[list[float]] = []
    uvs: list[list[float]] = []

    for j, y in enumerate(y_vals):
        t = j / max(1, n_h - 1)  # 0=bottom cap, 1=top crimp
        if t < 0.16:
            # Cap cylinder
            rx, rz = 0.0155, 0.0155
        elif t < 0.22:
            # Shoulder taper
            s = (t - 0.16) / 0.06
            rx = 0.0155 + s * (0.0225 - 0.0155)
            rz = 0.0155 + s * (0.0225 - 0.0155)
        else:
            # Squeeze tube body: flares slightly wider in X (0.045m) and flattens in Z toward top crimp
            s = (t - 0.22) / 0.78
            rx = 0.0225 * (1.0 - 0.04 * (s ** 2))
            rz = 0.0235 * (1.0 - 0.72 * s)
            if t > 0.94:
                rz = max(0.004, rz * 0.7)

        for i, th in enumerate(thetas):
            x = rx * np.cos(th)
            z = rz * np.sin(th)
            verts.append([float(x), float(y), float(z)])
            uvs.append([float(i) / float(n_theta), float(t)])

    faces: list[list[int]] = []
    for j in range(n_h - 1):
        for i in range(n_theta):
            ni = (i + 1) % n_theta
            v00 = j * n_theta + i
            v10 = j * n_theta + ni
            v01 = (j + 1) * n_theta + i
            v11 = (j + 1) * n_theta + ni
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])

    # Bottom and top end caps
    bot_center_idx = len(verts)
    verts.append([0.0, float(y_vals[0]), 0.0])
    uvs.append([0.5, 0.0])
    for i in range(n_theta):
        ni = (i + 1) % n_theta
        faces.append([bot_center_idx, ni, i])

    top_center_idx = len(verts)
    verts.append([0.0, float(y_vals[-1]), 0.0])
    uvs.append([0.5, 1.0])
    top_row = (n_h - 1) * n_theta
    for i in range(n_theta):
        ni = (i + 1) % n_theta
        faces.append([top_center_idx, top_row + i, top_row + ni])

    # Generate rich asymmetric front/back texture (512x512): front brand art vs back barcode
    tex_w, tex_h = 512, 512
    tex = np.full((tex_h, tex_w, 3), 235, dtype=np.uint8)
    # Note: PIL row 0 is top (v=1 in OpenGL), row tex_h-1 is bottom (v=0)
    cap_row_start = int(tex_h * (1.0 - 0.17))
    tex[cap_row_start:, :] = (245, 245, 248)  # Specular white cap
    crimp_row_end = int(tex_h * 0.07)
    tex[:crimp_row_end, :] = (205, 212, 222)  # Crimp border

    # Front half (u in [0, 0.5)): bold teal & coral brand bands + large navy emblem
    front_end = tex_w // 2
    tex[int(tex_h * 0.18):int(tex_h * 0.34), :front_end] = (38, 152, 140)
    tex[int(tex_h * 0.65):int(tex_h * 0.74), :front_end] = (218, 96, 62)
    tex[int(tex_h * 0.40):int(tex_h * 0.58), int(tex_w * 0.10):int(tex_w * 0.40)] = (26, 46, 84)
    tex[int(tex_h * 0.44):int(tex_h * 0.54), int(tex_w * 0.16):int(tex_w * 0.34)] = (245, 225, 165)

    # Back half (u in [0.5, 1.0)): subtle gray text lines + vertical barcode
    for row_b in (0.24, 0.30, 0.36, 0.42):
        r0 = int(tex_h * row_b)
        tex[r0:r0 + 8, int(tex_w * 0.58):int(tex_w * 0.90)] = (75, 82, 92)
    for k in range(14):
        c0 = int(tex_w * 0.62) + k * 6
        if k % 2 == 0:
            tex[int(tex_h * 0.52):int(tex_h * 0.72), c0:c0 + 3] = (25, 25, 30)

    pil_tex = Image.fromarray(tex)
    mat = trimesh.visual.material.SimpleMaterial(image=pil_tex)
    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.asarray(uvs, dtype=np.float32),
        image=pil_tex,
        material=mat,
    )
    # Rescale exactly to [0.0453, 0.1339, 0.0473]
    target_ext = np.array([0.0453, 0.1339, 0.0473], dtype=np.float64)
    cur_ext = np.maximum(np.asarray(mesh.extents, dtype=np.float64), 1e-6)
    mesh.vertices = mesh.vertices * (target_ext / cur_ext)[None, :]
    return mesh


def make_slender_tube_proxy_sequence(
    n_frames: int = 200,
    H: int = 480,
    W: int = 640,
    seed: int = 42,
    *,
    glctx: Any = None,
) -> dict[str, Any]:
    """Generate a deterministic 200-frame slender-tube D435 proxy benchmark sequence.

    Simulates a 0.045m x 0.134m x 0.047m textured squeeze tube with specular cap,
    D435 depth noise (~2mm) + edge dropout, and partial hand occlusion at the tube base.
    """
    rng = np.random.default_rng(seed)
    gt_mesh = _create_textured_slender_tube_mesh()
    K = np.array(
        [[610.0, 0.0, W / 2.0], [0.0, 610.0, H / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    gt_ob_in_cam: list[np.ndarray] = []
    gt_cam_in_obs: list[np.ndarray] = []
    for i in range(int(n_frames)):
        az = 2.0 * np.pi * (float(i) / float(max(1, n_frames)))
        el = 0.32 * np.sin(2.0 * az) + 0.10 * np.cos(3.0 * az)
        roll = 0.12 * np.sin(az)
        R_obj = Rotation.from_euler("yxz", [az, el, roll]).as_matrix()
        ob_in_cam = np.eye(4, dtype=np.float64)
        ob_in_cam[:3, :3] = R_obj
        ob_in_cam[:3, 3] = [
            0.015 * np.sin(az),
            -0.010 * np.cos(az),
            0.39 + 0.03 * np.sin(2.0 * az),
        ]
        gt_ob_in_cam.append(ob_in_cam)
        gt_cam_in_obs.append(np.linalg.inv(ob_in_cam))

    ob_arr = np.stack(gt_ob_in_cam, axis=0)
    cam_arr = np.stack(gt_cam_in_obs, axis=0)

    # Render clean RGB + depth using GPU nvdiffrast if available, else CPU fallback
    clean_rgbs: Optional[np.ndarray] = None
    clean_depths: Optional[np.ndarray] = None
    try:
        import torch

        if torch.cuda.is_available():
            _ensure_fp_path()
            from FoundationPose.Utils import dr, make_mesh_tensors, nvdiffrast_render

            ctx = glctx if glctx is not None else dr.RasterizeCudaContext()
            mesh_tensors = make_mesh_tensors(gt_mesh)
            rgb_chunks: list[np.ndarray] = []
            depth_chunks: list[np.ndarray] = []
            with torch.no_grad():
                for s in range(0, len(ob_arr), 25):
                    e = min(len(ob_arr), s + 25)
                    ob_t = torch.as_tensor(ob_arr[s:e].astype(np.float32), device="cuda")
                    c_t, d_t, _ = nvdiffrast_render(
                        K=K.astype(np.float32),
                        H=H,
                        W=W,
                        ob_in_cams=ob_t,
                        glctx=ctx,
                        mesh_tensors=mesh_tensors,
                        use_light=True,
                        w_ambient=0.80,
                        w_diffuse=0.35,
                    )
                    rgb_chunks.append((c_t.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8))
                    depth_chunks.append(d_t.cpu().numpy().astype(np.float32))
            clean_rgbs = np.concatenate(rgb_chunks, axis=0)
            clean_depths = np.concatenate(depth_chunks, axis=0)
    except Exception as exc:
        logger.debug("Proxy GPU render fallback to CPU: %s", exc)

    if clean_rgbs is None or clean_depths is None:
        # Pure-CPU fallback (lightweight rasterization)
        from tests.e2e_model_free.conftest import rasterize_mesh_cpu

        r_list, d_list = [], []
        for i in range(len(ob_arr)):
            r_i, d_i, _ = rasterize_mesh_cpu(gt_mesh, ob_arr[i], K, H, W, bg_rgb=(0, 0, 0))
            r_list.append(r_i)
            d_list.append(d_i)
        clean_rgbs = np.stack(r_list, axis=0)
        clean_depths = np.stack(d_list, axis=0)

    # Composite realistic indoor background, specular highlight, D435 noise, and hand occlusion
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg_rgb = np.stack(
        [
            np.clip(155.0 + 25.0 * np.sin(xx / 95.0) + 12.0 * np.cos(yy / 70.0), 90, 215),
            np.clip(150.0 + 20.0 * np.cos(xx / 110.0) + 15.0 * np.sin(yy / 85.0), 85, 210),
            np.clip(145.0 + 22.0 * np.sin((xx + yy) / 130.0), 80, 205),
        ],
        axis=-1,
    ).astype(np.uint8)

    rgbs_out = np.empty((len(ob_arr), H, W, 3), dtype=np.uint8)
    depths_out = np.zeros((len(ob_arr), H, W), dtype=np.float32)
    masks_out = np.zeros((len(ob_arr), H, W), dtype=np.uint8)
    occ_masks_gt = np.zeros((len(ob_arr), H, W), dtype=np.uint8)

    for i in range(len(ob_arr)):
        fg = clean_depths[i] > 0.05
        rgb_i = bg_rgb.copy()
        rgb_i[fg] = clean_rgbs[i][fg]

        # Specular highlight near upper/middle tube surface
        ys_fg, xs_fg = np.where(fg)
        if len(xs_fg) > 0:
            x_min, x_max = int(xs_fg.min()), int(xs_fg.max())
            y_min, y_max = int(ys_fg.min()), int(ys_fg.max())
            cx_sp = int(round(0.5 * (x_min + x_max) + 0.12 * (x_max - x_min) * np.cos(0.1 * i)))
            cy_sp = int(round(y_min + 0.15 * (y_max - y_min)))
            spec = np.exp(-(((xx - cx_sp) ** 2) / 60.0 + ((yy - cy_sp) ** 2) / 180.0))
            spec_mask = fg & (spec > 0.15)
            if np.any(spec_mask):
                boost = (45.0 * spec[spec_mask])[..., None]
                rgb_i[spec_mask] = np.clip(rgb_i[spec_mask].astype(np.float32) + boost, 0, 255).astype(np.uint8)

        # D435 depth noise + edge flying/dropout
        d_i = np.where(fg, clean_depths[i], 0.0).astype(np.float32)
        d_i[~fg] = 0.88 + 0.04 * np.sin(xx[~fg] / 120.0)
        noise = rng.normal(0.0, 0.0018, size=(H, W)).astype(np.float32)
        d_i = np.where(d_i > 0.0, np.maximum(0.05, d_i + noise), 0.0).astype(np.float32)

        edge = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        drop = edge & (rng.random((H, W)) < 0.25)
        d_i[drop] = 0.0

        # Simulated hand/finger grip occlusion at bottom-side on ~55% of frames
        m_i = fg.copy()
        if len(xs_fg) > 0 and (i % 5 in (0, 1, 2)):
            hx = int(round(0.5 * (x_min + x_max) + 0.15 * (x_max - x_min)))
            hy = int(round(y_max - 0.08 * (y_max - y_min)))
            hand = (((xx - hx) / 26.0) ** 2 + ((yy - hy) / 14.0) ** 2) <= 1.0
            occ_i = hand & (fg | cv2.dilate(fg.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
            if np.any(occ_i):
                rgb_i[occ_i] = np.array([208, 162, 138], dtype=np.uint8)
                z_fg_med = float(np.median(clean_depths[i][fg]))
                d_i[occ_i] = z_fg_med - 0.035
                # Slight mask bleed over finger tip (as happens in live Cutie masks)
                m_i = m_i | (occ_i & (yy < hy + 4))
                occ_masks_gt[i] = occ_i.astype(np.uint8) * 255

        rgbs_out[i] = rgb_i
        depths_out[i] = d_i
        masks_out[i] = m_i.astype(np.uint8) * 255

    return {
        "name": "slender_tube_d435_proxy",
        "n_frames": int(len(ob_arr)),
        "K": K,
        "rgbs": rgbs_out,
        "depths_m": depths_out,
        "masks": masks_out,
        "occ_masks_gt": occ_masks_gt,
        "gt_ob_in_cam": ob_arr,
        "gt_cam_in_obs": cam_arr,
        "gt_mesh": gt_mesh,
    }


_ACTIVE_SHARED_PREDICTORS: tuple[Any, Any] = (None, None)


def _offload_pose_predictors(scorer: Any, refiner: Any) -> None:
    """在 3D 重建前卸载常驻 FoundationPose 预测器并清空运行时缓存，释放 24 GB 显存。"""
    for pred in (scorer, refiner):
        if pred is None:
            continue
        clear_fn = getattr(pred, "clear_runtime_caches", None)
        if callable(clear_fn):
            try:
                clear_fn()
            except Exception:
                pass
        model = getattr(pred, "model", None)
        if model is not None and callable(getattr(model, "to", None)):
            try:
                model.to("cpu")
            except Exception:
                pass
    try:
        from src.model_free.pose_estimator import clear_loftr_cache

        clear_loftr_cache()
    except Exception:
        pass
    _cleanup_cuda()


def _restore_pose_predictors(scorer: Any, refiner: Any, device: str = "cuda") -> None:
    """在进入下游位姿评测前将 FoundationPose 预测器恢复至目标设备。"""
    try:
        import torch

        target_dev = device if (not str(device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
    except Exception:
        target_dev = "cpu"
    for pred in (scorer, refiner):
        if pred is None:
            continue
        model = getattr(pred, "model", None)
        if model is not None and callable(getattr(model, "to", None)):
            try:
                model.to(target_dev).eval()
            except Exception:
                pass


def _shutdown_sam3d_worker_safe() -> None:
    """安全关闭常驻 SAM 3D 守护进程以释放其占用的独立 GPU 显存（遍历双导入别名）。"""
    called = False
    for mod_name in ("src.model_free.sam3d_reconstructor", "model_free.sam3d_reconstructor"):
        mod = sys.modules.get(mod_name)
        fn = getattr(mod, "shutdown_sam3d_worker", None) if mod is not None else None
        if callable(fn):
            try:
                fn()
                called = True
            except Exception:
                pass
    if not called:
        try:
            from src.model_free.sam3d_reconstructor import shutdown_sam3d_worker

            shutdown_sam3d_worker()
        except Exception:
            pass


def _run_reconstruct(
    rgbs: Sequence[np.ndarray] | np.ndarray,
    depths: Sequence[np.ndarray] | np.ndarray,
    masks: Sequence[np.ndarray] | np.ndarray,
    K: np.ndarray,
    *,
    recon_method: str,
    num_keyframes: int,
    n_step: int,
    mesh_resolution: float,
    save_dir: Optional[Path] = None,
    max_onboarding_frames: Optional[int] = None,
    bundlesdf_pose_method: str = "icp_sift",
    scorer: Any = None,
    refiner: Any = None,
):
    from src.model_free.reconstructor import reconstruct_object_mesh
    from src.model_free.types import OnboardingConfig

    s_pred = scorer if scorer is not None else _ACTIVE_SHARED_PREDICTORS[0]
    r_pred = refiner if refiner is not None else _ACTIVE_SHARED_PREDICTORS[1]
    _offload_pose_predictors(s_pred, r_pred)

    n_in = len(rgbs)
    is_single = (n_in == 1)
    effective_recon_method = "auto" if is_single else recon_method
    if not is_single and effective_recon_method == "bundlesdf":
        effective_pose_method = str(bundlesdf_pose_method)
        effective_refine_poses = effective_pose_method != "icp_sift"
    else:
        effective_pose_method = "auto"
        effective_refine_poses = True

    default_max_onb = OnboardingConfig.max_onboarding_frames
    resolved_max_onb = max(
        2,
        int(max_onboarding_frames if max_onboarding_frames is not None else default_max_onb),
    )

    cfg = OnboardingConfig(
        max_onboarding_frames=resolved_max_onb,
        sample_stride=1,
        num_keyframes=max(2, int(num_keyframes)),
        min_rot_deg=3.0 if is_single else 4.0,
        min_trans_m=0.01 if is_single else 0.015,
        min_mask_pixels=300,
        n_step=int(n_step),
        mesh_resolution=float(mesh_resolution),
        save_dir=str(save_dir) if save_dir is not None else None,
        enable_hand_occlusion_filter=True,
        recon_method=effective_recon_method,
        pose_method=effective_pose_method,
        tex_res=1024,
        max_faces=40000,
        refine_poses_render=effective_refine_poses,
    )
    t0 = time.perf_counter()
    try:
        with _relaxed_determinism_for_recon():
            res = reconstruct_object_mesh(rgbs, depths, masks, K, cam_in_obs=None, cfg=cfg)
        elapsed_s = float(time.perf_counter() - t0)
        return res, elapsed_s
    finally:
        if is_single or effective_recon_method in ("sam3d", "sam3d_hybrid", "auto"):
            _shutdown_sam3d_worker_safe()
        _cleanup_cuda()
        _restore_pose_predictors(s_pred, r_pred)


def _precompute_cutie_masks(
    rgbs: Sequence[np.ndarray],
    mask0: np.ndarray,
) -> tuple[list[np.ndarray], list[list[int]]]:
    from src.model_free.segmentor import propagate_masks_cutie
    from src.utils.pose_utils import mask_to_bbox

    masks_255 = propagate_masks_cutie(rgbs, (np.asarray(mask0) > 0).astype(np.uint8) * 255)
    masks_bin = [(m > 0) for m in masks_255]
    bboxes = [mask_to_bbox(m) for m in masks_bin]
    _cleanup_cuda()
    return masks_bin, bboxes


def _evaluate_object_track(
    name: str,
    mesh: trimesh.Trimesh,
    rgbs: Sequence[np.ndarray],
    depths_m: Sequence[np.ndarray],
    Ks: Sequence[np.ndarray],
    masks_bin: Sequence[np.ndarray],
    bboxes_2d: Sequence[Sequence[int]],
    *,
    scorer: Any,
    refiner: Any,
    glctx: Any,
    debug_dir: Path,
    T_cad_in_ob: Optional[np.ndarray] = None,
    gt_poses_cad_in_cam: Optional[Sequence[Optional[np.ndarray]]] = None,
    sym_tfs_cad: Optional[np.ndarray] = None,
    cont_axes_cad: Optional[np.ndarray] = None,
    eval_pts_cad: Optional[np.ndarray] = None,
    diameter_m: Optional[float] = None,
    symmetric: bool = False,
    est_refine_iter: int = 5,
    track_refine_iter: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """Run ObjectTrack (FoundationPose register + track) and compute 6-DoF / render metrics."""
    _ensure_fp_path()
    from src.multi_tracker import ObjectTrack
    from src.utils.bop_utils import add_error, adds_error, pose_errors
    from src.utils.pose_utils import configure_determinism, is_plausible_pose

    configure_determinism(seed)
    debug_dir.mkdir(parents=True, exist_ok=True)

    if T_cad_in_ob is not None:
        sym_ob, cont_ob = transform_symmetries_to_ob(sym_tfs_cad, cont_axes_cad, T_cad_in_ob)
    else:
        sym_ob = sym_tfs_cad if (sym_tfs_cad is not None and len(sym_tfs_cad) > 1) else None
        cont_ob = cont_axes_cad if cont_axes_cad is not None else np.zeros((0, 3), dtype=np.float64)

    track = ObjectTrack(
        name=name,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        glctx=glctx,
        kf_scale=0.05,
        debug_dir=str(debug_dir),
        symmetry_tfs=sym_ob,
        continuous_axes=cont_ob if len(cont_ob) > 0 else None,
    )

    n_frames = len(rgbs)
    poses_ob_in_cam: list[Optional[np.ndarray]] = [None] * n_frames
    t0 = time.perf_counter()
    registered = False

    for i in range(n_frames):
        rgb = np.asarray(rgbs[i], dtype=np.uint8)
        depth = np.asarray(depths_m[i], dtype=np.float32)
        K_i = np.asarray(Ks[i], dtype=np.float64).reshape(3, 3)
        mask_i = np.asarray(masks_bin[i]) > 0
        bbox_i = list(bboxes_2d[i])

        pose = None
        if not registered:
            if np.any(mask_i):
                try:
                    pose = track.register(rgb, depth, K_i, mask_i, est_refine_iter)
                    registered = True
                except RuntimeError as exc:
                    logger.warning("%s frame %d register failed: %s", name, i, exc)
                    pose = None
        else:
            pose = track.track(
                rgb,
                depth,
                K_i,
                bbox_i,
                track_refine_iter,
                f"{i:06d}",
                obj_mask=mask_i,
                est_refine_iter=est_refine_iter,
            )

        if pose is not None and is_plausible_pose(pose):
            poses_ob_in_cam[i] = np.asarray(pose, dtype=np.float64).reshape(4, 4)

    track_elapsed_s = float(time.perf_counter() - t0)
    n_valid = sum(1 for p in poses_ob_in_cam if p is not None)
    valid_rate = float(n_valid / max(1, n_frames))

    out: dict[str, Any] = {
        "n_eval_frames": int(n_frames),
        "n_valid_frames": int(n_valid),
        "valid_rate": valid_rate,
        "track_elapsed_s": track_elapsed_s,
    }

    if gt_poses_cad_in_cam is not None and T_cad_in_ob is not None and eval_pts_cad is not None:
        t_errs_mm: list[float] = []
        r_errs_deg: list[float] = []
        add_mm_list: list[float] = []
        adds_mm_list: list[float] = []
        n_gt = 0
        for i in range(n_frames):
            T_gt = gt_poses_cad_in_cam[i]
            if T_gt is None:
                continue
            n_gt += 1
            T_ob = poses_ob_in_cam[i]
            if T_ob is None:
                continue
            T_pred_cad = T_ob @ T_cad_in_ob
            te, re = pose_errors(T_pred_cad, T_gt, sym_tfs_cad)
            t_errs_mm.append(float(te * 1000.0))
            r_errs_deg.append(float(np.rad2deg(re)))
            add_mm_list.append(float(add_error(T_pred_cad, T_gt, eval_pts_cad) * 1000.0))
            adds_mm_list.append(float(adds_error(T_pred_cad, T_gt, eval_pts_cad) * 1000.0))

        primary_errs = adds_mm_list if symmetric else add_mm_list
        acc_01d = None
        if diameter_m is not None and n_gt > 0:
            thr_mm = 0.1 * float(diameter_m) * 1000.0
            acc_01d = float(sum(1 for v in primary_errs if v < thr_mm) / float(n_gt))

        out.update(
            {
                "n_gt_frames": int(n_gt),
                "t_err_mm_mean": float(np.mean(t_errs_mm)) if t_errs_mm else None,
                "t_err_mm_median": float(np.median(t_errs_mm)) if t_errs_mm else None,
                "rot_err_deg_mean": float(np.mean(r_errs_deg)) if r_errs_deg else None,
                "rot_err_deg_median": float(np.median(r_errs_deg)) if r_errs_deg else None,
                "add_mm": float(np.mean(add_mm_list)) if add_mm_list else None,
                "adds_mm": float(np.mean(adds_mm_list)) if adds_mm_list else None,
                "add_s_mean_mm": float(np.mean(primary_errs)) if primary_errs else None,
                "acc_adds_0.1d": acc_01d,
            }
        )
    else:
        # Opaque-box render consistency for RealSense sequences without per-frame GT poses
        valid_idxs = [i for i, p in enumerate(poses_ob_in_cam) if p is not None]
        if valid_idxs:
            sub = valid_idxs[:: max(1, len(valid_idxs) // 25)]
            rc = compute_render_consistency_metrics(
                mesh,
                np.stack([rgbs[i] for i in sub], axis=0),
                np.stack([depths_m[i] for i in sub], axis=0),
                np.stack([masks_bin[i] for i in sub], axis=0),
                Ks[sub[0]],
                np.stack([np.linalg.inv(poses_ob_in_cam[i]) for i in sub], axis=0),
                glctx=glctx,
            )
            out["track_reproj_mask_iou"] = rc["reproj_mask_iou"]
            out["track_render_depth_l1_mm"] = rc["render_depth_l1_mm"]
        else:
            out["track_reproj_mask_iou"] = 0.0
            out["track_render_depth_l1_mm"] = None

    del track
    _cleanup_cuda()
    return out


def _resolve_ycbv_object_scene(ycbv_root: Path, split: str, obj_id: int) -> str:
    if obj_id in DEFAULT_YCBV_OBJECT_SCENE_MAP:
        cand = ycbv_root / split / DEFAULT_YCBV_OBJECT_SCENE_MAP[obj_id]
        if cand.is_dir():
            return DEFAULT_YCBV_OBJECT_SCENE_MAP[obj_id]
    split_dir = ycbv_root / split
    for scene_dir in sorted(split_dir.iterdir()):
        gt_path = scene_dir / "scene_gt.json"
        if not gt_path.is_file():
            continue
        with open(gt_path, "r", encoding="utf-8") as f:
            gt = json.load(f)
        if any(int(g["obj_id"]) == obj_id for rows in gt.values() for g in rows):
            return scene_dir.name
    raise FileNotFoundError(f"Could not locate YCB-V obj_id={obj_id} under {split_dir}")


def _load_ycbv_splits(
    ycbv_root: Path,
    split: str,
    scene_name: str,
    obj_id: int,
    *,
    n_onb_frames: int = 60,
    n_eval_frames: int = 100,
    min_mask_pixels: int = 400,
) -> dict[str, Any]:
    from src.utils.bop_utils import BopScene
    from src.utils.pose_utils import read_depth_m

    scene = BopScene(str(ycbv_root / split / scene_name), load_gt=True)
    total = len(scene.frame_ids)
    half = total // 2
    first_half = scene.frame_ids[:half]
    second_half = scene.frame_ids[half:]

    def _collect_candidates(fids: Sequence[int], min_px: int) -> list[tuple[int, Any, np.ndarray]]:
        out: list[tuple[int, Any, np.ndarray]] = []
        last_t: Optional[np.ndarray] = None
        for fid in fids:
            inst = scene.find_instance(fid, obj_id, 0, ref_t=last_t)
            if inst is None:
                continue
            last_t = inst.t.copy()
            mpath = scene.mask_visib_path(fid, inst.inst_idx)
            if not os.path.isfile(mpath):
                continue
            m = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
            if m is None or int((m > 0).sum()) < min_px:
                continue
            out.append((fid, inst, (m > 0).astype(np.uint8) * 255))
        return out

    onb_cands = _collect_candidates(first_half, min_mask_pixels)
    if len(onb_cands) < 2:
        raise RuntimeError(f"YCB-V {scene_name} obj={obj_id}: insufficient first-50% frames ({len(onb_cands)})")
    onb_pick = np.unique(np.round(np.linspace(0, len(onb_cands) - 1, min(len(onb_cands), n_onb_frames))).astype(int))
    onb_sel = [onb_cands[i] for i in onb_pick]

    eval_cands = _collect_candidates(second_half, max(100, min_mask_pixels // 2))
    if len(eval_cands) < 2:
        raise RuntimeError(f"YCB-V {scene_name} obj={obj_id}: insufficient second-50% frames ({len(eval_cands)})")
    eval_pick = np.unique(np.round(np.linspace(0, len(eval_cands) - 1, min(len(eval_cands), n_eval_frames))).astype(int))
    eval_sel = [eval_cands[i] for i in eval_pick]

    def _load_frames(sel: list[tuple[int, Any, np.ndarray]]):
        rgbs, depths_m, masks, Ks, gt_poses, fids_out = [], [], [], [], [], []
        for fid, inst, m255 in sel:
            bgr = cv2.imread(scene.rgb_path(fid), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(scene.rgb_path(fid))
            rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            depths_m.append(read_depth_m(scene.depth_path(fid), scene.depth_scale_m(fid)))
            masks.append(m255)
            Ks.append(scene.cam_K(fid))
            gt_poses.append(inst.pose())
            fids_out.append(int(fid))
        return (
            np.stack(rgbs, axis=0),
            np.stack(depths_m, axis=0),
            np.stack(masks, axis=0),
            Ks,
            gt_poses,
            fids_out,
        )

    onb_rgbs, onb_depths, onb_masks, onb_Ks, onb_gt, onb_fids = _load_frames(onb_sel)
    ev_rgbs, ev_depths, ev_masks, ev_Ks, ev_gt, ev_fids = _load_frames(eval_sel)

    return {
        "scene": scene_name,
        "obj_id": int(obj_id),
        "onb_rgbs": onb_rgbs,
        "onb_depths": onb_depths,
        "onb_masks": onb_masks,
        "onb_K": onb_Ks[0],
        "onb_gt_poses": onb_gt,
        "onb_frame_ids": onb_fids,
        "eval_rgbs": ev_rgbs,
        "eval_depths": ev_depths,
        "eval_masks": ev_masks,
        "eval_Ks": ev_Ks,
        "eval_gt_poses": ev_gt,
        "eval_frame_ids": ev_fids,
    }


def run_ycbv_benchmark(
    methods: Sequence[str],
    *,
    ycbv_objects: Sequence[int],
    include_single_view: bool,
    skip_pose_eval: bool,
    output_dir: Path,
    ycbv_onb_frames: int,
    ycbv_eval_frames: int,
    num_keyframes: int,
    n_step: int,
    mesh_resolution: float,
    seed: int,
    bundlesdf_pose_method: str = "icp_sift",
    scorer: Any = None,
    refiner: Any = None,
    glctx: Any = None,
) -> dict[str, Any]:
    from src.utils.bop_utils import (
        continuous_axes_from_info,
        is_symmetric,
        load_bop_mesh,
        load_models_info,
        sample_model_points,
        symmetry_tfs_from_info,
    )

    ycbv_root = REPO_ROOT / "datasets" / "ycbv"
    models_fine_dir = ycbv_root / "models_fine"
    models_dir = ycbv_root / "models"
    if not (ycbv_root / "test_all").is_dir() or not models_fine_dir.is_dir():
        raise FileNotFoundError(f"Missing datasets/ycbv/test_all or models_fine under {ycbv_root}")

    models_info = load_models_info(str(models_dir))
    eval_methods = list(methods) + (["single_view"] if include_single_view else [])
    results_by_obj: dict[str, Any] = {}

    for oid in ycbv_objects:
        oid_int = int(oid)
        scene_name = _resolve_ycbv_object_scene(ycbv_root, "test_all", oid_int)
        splits = _load_ycbv_splits(
            ycbv_root,
            "test_all",
            scene_name,
            oid_int,
            n_onb_frames=ycbv_onb_frames,
            n_eval_frames=ycbv_eval_frames,
        )
        # Verify strict zero-leakage between onboarding and eval frame IDs
        assert not (set(splits["onb_frame_ids"]) & set(splits["eval_frame_ids"])), (
            f"Data leakage detected for obj {oid_int}"
        )

        mesh_gt_fine = load_bop_mesh(str(models_fine_dir), oid_int, max_tex_size=None)
        info = models_info.get(str(oid_int), {})
        sym_tfs_cad = symmetry_tfs_from_info(info)
        cont_axes_cad = continuous_axes_from_info(info)
        sym_flag = is_symmetric(info)
        diam_m = float(info["diameter"]) * 1e-3 if "diameter" in info else float(np.linalg.norm(mesh_gt_fine.extents))
        eval_pts_cad = sample_model_points(mesh_gt_fine, n=2000, seed=seed)

        # Precompute deterministic 2D Cutie masks on held-out pose-eval frames once per object
        eval_masks_bin: Optional[list[np.ndarray]] = None
        eval_bboxes: Optional[list[list[int]]] = None
        if not skip_pose_eval:
            eval_masks_bin, eval_bboxes = _precompute_cutie_masks(
                splits["eval_rgbs"], splits["eval_masks"][0]
            )

        # Pick best-visibility frame in onboarding split for single-view N=1
        mask_areas = [int((m > 0).sum()) for m in splits["onb_masks"]]
        sv_anchor_idx = int(np.argmax(mask_areas))

        obj_key = f"obj_{oid_int:06d}"
        obj_out: dict[str, Any] = {
            "obj_id": oid_int,
            "scene": scene_name,
            "diameter_m": diam_m,
            "symmetric": sym_flag,
            "n_onb_frames": int(len(splits["onb_rgbs"])),
            "n_eval_frames": int(len(splits["eval_rgbs"])),
            "single_view_anchor_frame_id": int(splits["onb_frame_ids"][sv_anchor_idx]),
            "methods": {},
        }

        for m_name in eval_methods:
            logger.info("[YCB-V] scene=%s %s method=%s ...", scene_name, obj_key, m_name)
            save_mesh_dir = output_dir / "meshes" / "ycbv" / f"{scene_name}_{obj_key}" / m_name
            try:
                if m_name == "single_view":
                    recon_res, elapsed_s = _run_reconstruct(
                        splits["onb_rgbs"][sv_anchor_idx : sv_anchor_idx + 1],
                        splits["onb_depths"][sv_anchor_idx : sv_anchor_idx + 1],
                        splits["onb_masks"][sv_anchor_idx : sv_anchor_idx + 1],
                        splits["onb_K"],
                        recon_method="auto",
                        num_keyframes=2,
                        n_step=n_step,
                        mesh_resolution=mesh_resolution,
                        save_dir=save_mesh_dir,
                        scorer=scorer,
                        refiner=refiner,
                    )
                    anchor_gt_pose = splits["onb_gt_poses"][sv_anchor_idx]
                    T_init = recon_res.cam_in_obs[0] @ anchor_gt_pose
                    used_rgbs = splits["onb_rgbs"][sv_anchor_idx : sv_anchor_idx + 1]
                    used_depths = splits["onb_depths"][sv_anchor_idx : sv_anchor_idx + 1]
                    used_masks = splits["onb_masks"][sv_anchor_idx : sv_anchor_idx + 1]
                else:
                    recon_res, elapsed_s = _run_reconstruct(
                        splits["onb_rgbs"],
                        splits["onb_depths"],
                        splits["onb_masks"],
                        splits["onb_K"],
                        recon_method=m_name,
                        num_keyframes=num_keyframes,
                        n_step=n_step,
                        mesh_resolution=mesh_resolution,
                        save_dir=save_mesh_dir,
                        max_onboarding_frames=len(splits["onb_rgbs"]),
                        bundlesdf_pose_method=bundlesdf_pose_method,
                        scorer=scorer,
                        refiner=refiner,
                    )
                    anchor_onb_idx = int(recon_res.keyframe_indices[0])
                    anchor_gt_pose = splits["onb_gt_poses"][anchor_onb_idx]
                    T_init = recon_res.cam_in_obs[0] @ anchor_gt_pose
                    kf_idxs = recon_res.keyframe_indices
                    used_rgbs = splits["onb_rgbs"][kf_idxs]
                    used_depths = splits["onb_depths"][kf_idxs]
                    used_masks = splits["onb_masks"][kf_idxs]

                T_cad_in_ob, align_info = rigid_icp_align_fixed_scale(
                    mesh_gt_fine, recon_res.mesh, T_init=T_init, seed=seed
                )
                mesh_gt_aligned = mesh_gt_fine.copy()
                mesh_gt_aligned.apply_transform(T_cad_in_ob)

                geom_metrics = compute_mesh_metrics(recon_res.mesh, mesh_gt_aligned, seed=seed)
                ren_metrics = compute_render_consistency_metrics(
                    recon_res.mesh,
                    used_rgbs,
                    used_depths,
                    used_masks,
                    splits["onb_K"],
                    recon_res.cam_in_obs,
                    glctx=glctx,
                )

                pose_eval_res: Optional[dict[str, Any]] = None
                if not skip_pose_eval and eval_masks_bin is not None and eval_bboxes is not None:
                    pose_eval_res = _evaluate_object_track(
                        name=f"ycbv_{scene_name}_{obj_key}_{m_name}",
                        mesh=recon_res.mesh,
                        rgbs=splits["eval_rgbs"],
                        depths_m=splits["eval_depths"],
                        Ks=splits["eval_Ks"],
                        masks_bin=eval_masks_bin,
                        bboxes_2d=eval_bboxes,
                        scorer=scorer,
                        refiner=refiner,
                        glctx=glctx,
                        debug_dir=output_dir / "pose_debug" / f"{scene_name}_{obj_key}_{m_name}",
                        T_cad_in_ob=T_cad_in_ob,
                        gt_poses_cad_in_cam=splits["eval_gt_poses"],
                        sym_tfs_cad=sym_tfs_cad,
                        cont_axes_cad=cont_axes_cad,
                        eval_pts_cad=eval_pts_cad,
                        diameter_m=diam_m,
                        symmetric=sym_flag,
                        seed=seed,
                    )

                obj_out["methods"][m_name] = {
                    "status": "ok",
                    "recon_method_actual": recon_res.metrics.get("recon_method", m_name),
                    "sam3d_used": recon_res.metrics.get("sam3d_used"),
                    "sam3d_used_rgbd_pointmap": recon_res.metrics.get("sam3d_used_rgbd_pointmap"),
                    "sam3d_pose_init_used": recon_res.metrics.get("sam3d_pose_init_used"),
                    "pose_method": recon_res.metrics.get("pose_method", "auto"),
                    "n_keyframes": int(len(recon_res.keyframe_indices)),
                    "keyframe_indices": [int(i) for i in recon_res.keyframe_indices],
                    "elapsed_s": elapsed_s,
                    "pose_elapsed_s": float(recon_res.metrics.get("pose_elapsed_s", 0.0)),
                    "recon_elapsed_s": float(recon_res.metrics.get("recon_elapsed_s", 0.0)),
                    "bake_elapsed_s": float(recon_res.metrics.get("bake_elapsed_s", 0.0)),
                    **geom_metrics,
                    **ren_metrics,
                    "align_info": align_info,
                    "T_cad_in_ob": T_cad_in_ob.tolist(),
                    "pose_eval": pose_eval_res,
                }
            except Exception as exc:
                logger.exception("[YCB-V] %s %s failed: %s", obj_key, m_name, exc)
                obj_out["methods"][m_name] = {"status": "error", "error": str(exc)}

        results_by_obj[obj_key] = obj_out

    return {
        "split": "test_all (first 50% onboarding -> held-out second 50% pose-eval)",
        "objects": results_by_obj,
        "summary_by_method": _aggregate_method_metrics(results_by_obj),
    }


def _load_realsense_sequence(seq_dir: Path, max_frames: int = 200) -> dict[str, Any]:
    from src.utils.pose_utils import read_depth_m, read_mask

    rgb_files = sorted((seq_dir / "rgb").glob("*.png"))
    if not rgb_files:
        raise FileNotFoundError(f"No RGB frames under {seq_dir / 'rgb'}")
    K = np.loadtxt(str(seq_dir / "cam_K.txt"), dtype=np.float64).reshape(3, 3)
    depth_scale = float(np.loadtxt(str(seq_dir / "depth_scale.txt")))

    n_total = len(rgb_files)
    pick = np.unique(np.round(np.linspace(0, n_total - 1, min(n_total, int(max_frames)))).astype(int))
    rgbs, depths_m = [], []
    for idx in pick:
        fn = rgb_files[idx].name
        bgr = cv2.imread(str(seq_dir / "rgb" / fn), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(seq_dir / "rgb" / fn)
        rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        depths_m.append(read_depth_m(str(seq_dir / "depth" / fn), depth_scale))

    mask0_path = seq_dir / "masks" / rgb_files[int(pick[0])].name
    if not mask0_path.is_file():
        mask0_path = seq_dir / "masks" / rgb_files[0].name
    if mask0_path.is_file():
        mask0 = (read_mask(str(mask0_path)) > 0).astype(np.uint8) * 255
    else:
        raise FileNotFoundError(f"Missing frame-0 mask in {seq_dir / 'masks'}")

    rgbs_arr = np.stack(rgbs, axis=0)
    depths_arr = np.stack(depths_m, axis=0)

    from src.model_free.segmentor import propagate_masks_cutie

    masks_list = propagate_masks_cutie(rgbs_arr, mask0)
    masks_arr = np.stack([(m > 0).astype(np.uint8) * 255 for m in masks_list], axis=0)
    _cleanup_cuda()

    return {
        "name": seq_dir.name,
        "seq_dir": str(seq_dir),
        "n_total_frames": int(n_total),
        "n_frames": int(len(rgbs_arr)),
        "K": K,
        "rgbs": rgbs_arr,
        "depths_m": depths_arr,
        "masks": masks_arr,
    }


def run_realsense_benchmark(
    methods: Sequence[str],
    *,
    realsense_seqs: Sequence[str],
    include_single_view: bool,
    skip_pose_eval: bool,
    output_dir: Path,
    realsense_frames: int,
    num_keyframes: int,
    n_step: int,
    mesh_resolution: float,
    seed: int,
    bundlesdf_pose_method: str = "icp_sift",
    scorer: Any = None,
    refiner: Any = None,
    glctx: Any = None,
) -> dict[str, Any]:
    from src.utils.pose_utils import load_offline_symmetry, mask_to_bbox

    results_by_seq: dict[str, Any] = {}
    for seq_rel in realsense_seqs:
        seq_dir = Path(seq_rel) if os.path.isabs(seq_rel) else (REPO_ROOT / seq_rel)
        if not seq_dir.is_dir():
            logger.warning("Skipping missing RealSense sequence: %s", seq_dir)
            continue

        seq_data = _load_realsense_sequence(seq_dir, max_frames=realsense_frames)
        cad_path = seq_dir / "mesh" / "mesh.obj"
        mesh_cad = _load_mesh(cad_path) if cad_path.is_file() else None
        sym_tfs_cad, cont_axes_cad = load_offline_symmetry(str(seq_dir))

        eval_methods = list(methods) + (["single_view"] if include_single_view else [])
        masks_bin = [(m > 0) for m in seq_data["masks"]]
        bboxes = [mask_to_bbox(m) for m in masks_bin]

        # Track on up to 100 strided frames across the sequence
        track_step = max(1, len(seq_data["rgbs"]) // 100)
        tr_idxs = list(range(0, len(seq_data["rgbs"]), track_step))[:100]

        seq_out: dict[str, Any] = {
            "seq_dir": str(seq_dir),
            "n_total_frames": seq_data["n_total_frames"],
            "n_used_frames": seq_data["n_frames"],
            "cad_gt_path": str(cad_path) if mesh_cad is not None else None,
            "methods": {},
        }

        for m_name in eval_methods:
            logger.info("[RealSense] %s method=%s ...", seq_data["name"], m_name)
            save_mesh_dir = output_dir / "meshes" / "realsense" / seq_data["name"] / m_name
            try:
                if m_name == "single_view":
                    recon_res, elapsed_s = _run_reconstruct(
                        seq_data["rgbs"][:1],
                        seq_data["depths_m"][:1],
                        seq_data["masks"][:1],
                        seq_data["K"],
                        recon_method="auto",
                        num_keyframes=2,
                        n_step=n_step,
                        mesh_resolution=mesh_resolution,
                        save_dir=save_mesh_dir,
                        scorer=scorer,
                        refiner=refiner,
                    )
                    used_rgbs = seq_data["rgbs"][:1]
                    used_depths = seq_data["depths_m"][:1]
                    used_masks = seq_data["masks"][:1]
                else:
                    recon_res, elapsed_s = _run_reconstruct(
                        seq_data["rgbs"],
                        seq_data["depths_m"],
                        seq_data["masks"],
                        seq_data["K"],
                        recon_method=m_name,
                        num_keyframes=num_keyframes,
                        n_step=n_step,
                        mesh_resolution=mesh_resolution,
                        save_dir=save_mesh_dir,
                        max_onboarding_frames=60,
                        bundlesdf_pose_method=bundlesdf_pose_method,
                        scorer=scorer,
                        refiner=refiner,
                    )
                    kf_idxs = recon_res.keyframe_indices
                    used_rgbs = seq_data["rgbs"][kf_idxs]
                    used_depths = seq_data["depths_m"][kf_idxs]
                    used_masks = seq_data["masks"][kf_idxs]

                geom_metrics: dict[str, Any] = {}
                T_cad_in_ob: Optional[np.ndarray] = None
                align_info: Optional[dict[str, Any]] = None
                if mesh_cad is not None:
                    T_cad_in_ob, align_info = rigid_icp_align_fixed_scale(
                        mesh_cad, recon_res.mesh, T_init=None, seed=seed
                    )
                    mesh_cad_aligned = mesh_cad.copy()
                    mesh_cad_aligned.apply_transform(T_cad_in_ob)
                    geom_metrics = compute_mesh_metrics(recon_res.mesh, mesh_cad_aligned, seed=seed)
                else:
                    geom_metrics = audit_mesh_health(recon_res.mesh)

                ren_metrics = compute_render_consistency_metrics(
                    recon_res.mesh,
                    used_rgbs,
                    used_depths,
                    used_masks,
                    seq_data["K"],
                    recon_res.cam_in_obs,
                    glctx=glctx,
                )

                pose_eval_res: Optional[dict[str, Any]] = None
                if not skip_pose_eval:
                    pose_eval_res = _evaluate_object_track(
                        name=f"rs_{seq_data['name']}_{m_name}",
                        mesh=recon_res.mesh,
                        rgbs=[seq_data["rgbs"][i] for i in tr_idxs],
                        depths_m=[seq_data["depths_m"][i] for i in tr_idxs],
                        Ks=[seq_data["K"]] * len(tr_idxs),
                        masks_bin=[masks_bin[i] for i in tr_idxs],
                        bboxes_2d=[bboxes[i] for i in tr_idxs],
                        scorer=scorer,
                        refiner=refiner,
                        glctx=glctx,
                        debug_dir=output_dir / "pose_debug" / f"rs_{seq_data['name']}_{m_name}",
                        T_cad_in_ob=T_cad_in_ob,
                        sym_tfs_cad=sym_tfs_cad,
                        cont_axes_cad=cont_axes_cad,
                        seed=seed,
                    )

                seq_out["methods"][m_name] = {
                    "status": "ok",
                    "recon_method_actual": recon_res.metrics.get("recon_method", m_name),
                    "sam3d_used": recon_res.metrics.get("sam3d_used"),
                    "sam3d_used_rgbd_pointmap": recon_res.metrics.get("sam3d_used_rgbd_pointmap"),
                    "sam3d_pose_init_used": recon_res.metrics.get("sam3d_pose_init_used"),
                    "pose_method": recon_res.metrics.get("pose_method", "auto"),
                    "n_keyframes": int(len(recon_res.keyframe_indices)),
                    "keyframe_indices": [int(i) for i in recon_res.keyframe_indices],
                    "elapsed_s": elapsed_s,
                    "pose_elapsed_s": float(recon_res.metrics.get("pose_elapsed_s", 0.0)),
                    "recon_elapsed_s": float(recon_res.metrics.get("recon_elapsed_s", 0.0)),
                    "bake_elapsed_s": float(recon_res.metrics.get("bake_elapsed_s", 0.0)),
                    **geom_metrics,
                    **ren_metrics,
                    "align_info": align_info,
                    "pose_eval": pose_eval_res,
                }
            except Exception as exc:
                logger.exception("[RealSense] %s %s failed: %s", seq_data["name"], m_name, exc)
                seq_out["methods"][m_name] = {"status": "error", "error": str(exc)}

        results_by_seq[seq_data["name"]] = seq_out

    return {
        "sequences": results_by_seq,
        "summary_by_method": _aggregate_method_metrics(results_by_seq),
    }


def _verify_cnos_prepare_and_segment(
    mesh: trimesh.Trimesh,
    sample_rgb: np.ndarray,
    K: np.ndarray,
    cache_dir: Path,
    obj_name: str = "hand_cream_recon_eval",
) -> dict[str, Any]:
    """Verify CNOSService.prepare_object_from_mesh (isolated cache_dir) and segment()."""
    from src.online.cnos_service import CNOSService

    cache_dir.mkdir(parents=True, exist_ok=True)
    svc = CNOSService(cache_dir=str(cache_dir))
    t0 = time.perf_counter()
    ref_feats = svc.prepare_object_from_mesh(obj_name, mesh, K=K, force_rerender=True)
    prep_s = float(time.perf_counter() - t0)
    n_templates = len(list((cache_dir / obj_name).glob("*.png")))

    seg_res_info: dict[str, Any] = {}
    try:
        seg = svc.segment(sample_rgb, obj_name, conf_threshold=0.25)
        seg_res_info = {
            "segment_ok": True,
            "best_score": float(seg.best_score),
            "num_proposals": int(seg.num_proposals),
            "num_matched": int(seg.num_matched),
            "bbox_xywh": list(seg.bbox_xywh),
            "elapsed_ms": float(seg.elapsed_ms),
        }
    except Exception as exc:
        seg_res_info = {"segment_ok": False, "error": str(exc)}

    del svc
    _cleanup_cuda()
    return {
        "prepare_ok": True,
        "n_templates": int(n_templates),
        "ref_feats_shape": list(ref_feats.shape),
        "prepare_elapsed_s": prep_s,
        "cache_dir": str(cache_dir),
        **seg_res_info,
    }


def run_hand_cream_case_study(
    methods: Sequence[str],
    *,
    hand_cream_seq: Optional[str],
    include_single_view: bool,
    skip_pose_eval: bool,
    output_dir: Path,
    realsense_frames: int,
    num_keyframes: int,
    n_step: int,
    mesh_resolution: float,
    seed: int,
    bundlesdf_pose_method: str = "icp_sift",
    scorer: Any = None,
    refiner: Any = None,
    glctx: Any = None,
) -> dict[str, Any]:
    from src.utils.bop_utils import sample_model_points
    from src.utils.pose_utils import mask_to_bbox

    # 1. Structural audit of existing untouched assets/objects/hand_cream/mesh/mesh.obj
    existing_audit: dict[str, Any] = {}
    existing_mesh: Optional[trimesh.Trimesh] = None
    if HAND_CREAM_ASSET_MESH.is_file():
        existing_mesh = _load_mesh(HAND_CREAM_ASSET_MESH)
        existing_audit = audit_mesh_health(existing_mesh)
        existing_audit["path"] = str(HAND_CREAM_ASSET_MESH)
        existing_audit["asset_protected_untouched"] = True
    else:
        existing_audit = {"missing": True, "path": str(HAND_CREAM_ASSET_MESH)}

    one_click_cmd = (
        'ONBOARDING_SEQ="/path/to/onboarding_seq" PYOPENGL_PLATFORM=egl python '
        'src/eval_model_free_recon.py --hand_cream_seq "$ONBOARDING_SEQ" '
        "--methods bundlesdf,tsdf_nvdiffrast,2dgs --output_dir results/recon_benchmark"
    )

    real_seq_dir: Optional[Path] = None
    if hand_cream_seq:
        cand = Path(hand_cream_seq) if os.path.isabs(hand_cream_seq) else (REPO_ROOT / hand_cream_seq)
        if cand.is_dir():
            real_seq_dir = cand
        else:
            logger.warning("--hand_cream_seq %s not found; falling back to 200-frame slender-tube D435 proxy", cand)

    is_proxy = real_seq_dir is None
    if not is_proxy:
        seq_data = _load_realsense_sequence(real_seq_dir, max_frames=realsense_frames)
        gt_mesh = None
        gt_ob_in_cam = None
        occ_masks_gt = None
        source_label = f"real_hand_cream_capture ({real_seq_dir})"
    else:
        seq_data = make_slender_tube_proxy_sequence(n_frames=realsense_frames, seed=seed, glctx=glctx)
        gt_mesh = seq_data["gt_mesh"]
        gt_ob_in_cam = seq_data["gt_ob_in_cam"]
        occ_masks_gt = seq_data["occ_masks_gt"]
        source_label = "slender_tube_d435_proxy (200-frame 0.045x0.134x0.047m squeeze tube w/ D435 noise + hand occlusion)"

    eval_methods = list(methods) + (["single_view"] if include_single_view else [])
    masks_bin = [(m > 0) for m in seq_data["masks"]]
    bboxes = [mask_to_bbox(m) for m in masks_bin]
    track_step = max(1, len(seq_data["rgbs"]) // 50)
    tr_idxs = list(range(0, len(seq_data["rgbs"]), track_step))[:50]

    # 2. Evaluate existing 200-frame BundleSDF asset artifact on the sequence
    existing_eval: dict[str, Any] = {**existing_audit}
    if existing_mesh is not None and gt_mesh is not None and gt_ob_in_cam is not None:
        T_hc_in_gt, _ = rigid_icp_align_fixed_scale(existing_mesh, gt_mesh, T_init=None, seed=seed)
        hc_in_gt_mesh = existing_mesh.copy()
        hc_in_gt_mesh.apply_transform(T_hc_in_gt)
        existing_eval.update(compute_mesh_metrics(hc_in_gt_mesh, gt_mesh, seed=seed))
        ren_sub = list(range(0, len(seq_data["rgbs"]), max(1, len(seq_data["rgbs"]) // 40)))
        existing_eval.update(
            compute_render_consistency_metrics(
                hc_in_gt_mesh,
                seq_data["rgbs"][ren_sub],
                seq_data["depths_m"][ren_sub],
                seq_data["masks"][ren_sub],
                seq_data["K"],
                seq_data["gt_cam_in_obs"][ren_sub],
                occ_masks=occ_masks_gt[ren_sub] if occ_masks_gt is not None else None,
                glctx=glctx,
            )
        )
        if not skip_pose_eval:
            eval_pts_gt = sample_model_points(gt_mesh, n=2000, seed=seed)
            diam_gt = float(np.linalg.norm(gt_mesh.extents))
            existing_eval["pose_eval"] = _evaluate_object_track(
                name="hand_cream_existing_bundlesdf_asset",
                mesh=existing_mesh,
                rgbs=[seq_data["rgbs"][i] for i in tr_idxs],
                depths_m=[seq_data["depths_m"][i] for i in tr_idxs],
                Ks=[seq_data["K"]] * len(tr_idxs),
                masks_bin=[masks_bin[i] for i in tr_idxs],
                bboxes_2d=[bboxes[i] for i in tr_idxs],
                scorer=scorer,
                refiner=refiner,
                glctx=glctx,
                debug_dir=output_dir / "hand_cream" / "pose_debug_existing",
                T_cad_in_ob=np.linalg.inv(T_hc_in_gt),
                gt_poses_cad_in_cam=[gt_ob_in_cam[i] for i in tr_idxs],
                eval_pts_cad=eval_pts_gt,
                diameter_m=diam_gt,
                seed=seed,
            )

    # 3. Run reconstruction methods on the 200-frame sequence
    method_results: dict[str, Any] = {}
    cnos_verification: Optional[dict[str, Any]] = None
    eval_pts_gt = sample_model_points(gt_mesh, n=2000, seed=seed) if gt_mesh is not None else None
    diam_gt = float(np.linalg.norm(gt_mesh.extents)) if gt_mesh is not None else None

    for m_name in eval_methods:
        logger.info("[hand_cream] source=%s method=%s ...", "proxy" if is_proxy else "real", m_name)
        save_mesh_dir = output_dir / "hand_cream" / f"model_{m_name}"
        try:
            if m_name == "single_view":
                recon_res, elapsed_s = _run_reconstruct(
                    seq_data["rgbs"][:1],
                    seq_data["depths_m"][:1],
                    seq_data["masks"][:1],
                    seq_data["K"],
                    recon_method="auto",
                    num_keyframes=2,
                    n_step=n_step,
                    mesh_resolution=mesh_resolution,
                    save_dir=save_mesh_dir,
                    scorer=scorer,
                    refiner=refiner,
                )
                used_idxs = [0]
            else:
                recon_res, elapsed_s = _run_reconstruct(
                    seq_data["rgbs"],
                    seq_data["depths_m"],
                    seq_data["masks"],
                    seq_data["K"],
                    recon_method=m_name,
                    num_keyframes=num_keyframes,
                    n_step=n_step,
                    mesh_resolution=mesh_resolution,
                    save_dir=save_mesh_dir,
                    max_onboarding_frames=60,
                    bundlesdf_pose_method=bundlesdf_pose_method,
                    scorer=scorer,
                    refiner=refiner,
                )
                used_idxs = list(recon_res.keyframe_indices)

            T_cad_in_ob: Optional[np.ndarray] = None
            align_info: Optional[dict[str, Any]] = None
            if gt_mesh is not None and gt_ob_in_cam is not None:
                anchor_idx = used_idxs[0]
                T_init = recon_res.cam_in_obs[0] @ gt_ob_in_cam[anchor_idx]
                T_cad_in_ob, align_info = rigid_icp_align_fixed_scale(
                    gt_mesh, recon_res.mesh, T_init=T_init, seed=seed
                )
                gt_aligned = gt_mesh.copy()
                gt_aligned.apply_transform(T_cad_in_ob)
                geom_metrics = compute_mesh_metrics(recon_res.mesh, gt_aligned, seed=seed)
            else:
                geom_metrics = audit_mesh_health(recon_res.mesh)

            ren_metrics = compute_render_consistency_metrics(
                recon_res.mesh,
                seq_data["rgbs"][used_idxs],
                seq_data["depths_m"][used_idxs],
                seq_data["masks"][used_idxs],
                seq_data["K"],
                recon_res.cam_in_obs,
                occ_masks=occ_masks_gt[used_idxs] if occ_masks_gt is not None else None,
                glctx=glctx,
            )

            pose_eval_res: Optional[dict[str, Any]] = None
            if not skip_pose_eval:
                pose_eval_res = _evaluate_object_track(
                    name=f"hand_cream_{m_name}",
                    mesh=recon_res.mesh,
                    rgbs=[seq_data["rgbs"][i] for i in tr_idxs],
                    depths_m=[seq_data["depths_m"][i] for i in tr_idxs],
                    Ks=[seq_data["K"]] * len(tr_idxs),
                    masks_bin=[masks_bin[i] for i in tr_idxs],
                    bboxes_2d=[bboxes[i] for i in tr_idxs],
                    scorer=scorer,
                    refiner=refiner,
                    glctx=glctx,
                    debug_dir=output_dir / "hand_cream" / f"pose_debug_{m_name}",
                    T_cad_in_ob=T_cad_in_ob,
                    gt_poses_cad_in_cam=([gt_ob_in_cam[i] for i in tr_idxs] if gt_ob_in_cam is not None else None),
                    eval_pts_cad=eval_pts_gt,
                    diameter_m=diam_gt,
                    seed=seed,
                )

            if m_name == "2dgs" or (
                m_name in ("tsdf_nvdiffrast", "sam3d", "sam3d_hybrid")
                and "2dgs" not in eval_methods
                and cnos_verification is None
            ):
                _offload_pose_predictors(scorer, refiner)
                try:
                    cnos_verification = _verify_cnos_prepare_and_segment(
                        recon_res.mesh,
                        seq_data["rgbs"][0],
                        seq_data["K"],
                        cache_dir=output_dir / "hand_cream" / "cnos_cache",
                        obj_name=f"hand_cream_{m_name}_eval",
                    )
                finally:
                    _restore_pose_predictors(scorer, refiner)

            method_results[m_name] = {
                "status": "ok",
                "recon_method_actual": recon_res.metrics.get("recon_method", m_name),
                "sam3d_used": recon_res.metrics.get("sam3d_used"),
                "sam3d_used_rgbd_pointmap": recon_res.metrics.get("sam3d_used_rgbd_pointmap"),
                "sam3d_pose_init_used": recon_res.metrics.get("sam3d_pose_init_used"),
                "pose_method": recon_res.metrics.get("pose_method", "auto"),
                "n_frames_input": int(seq_data["n_frames"]),
                "n_keyframes": int(len(recon_res.keyframe_indices)),
                "keyframe_indices": [int(i) for i in recon_res.keyframe_indices],
                "elapsed_s": elapsed_s,
                "pose_elapsed_s": float(recon_res.metrics.get("pose_elapsed_s", 0.0)),
                "recon_elapsed_s": float(recon_res.metrics.get("recon_elapsed_s", 0.0)),
                "bake_elapsed_s": float(recon_res.metrics.get("bake_elapsed_s", 0.0)),
                **geom_metrics,
                **ren_metrics,
                "align_info": align_info,
                "mesh_path": str(recon_res.mesh_path) if recon_res.mesh_path else str(save_mesh_dir / "model.obj"),
                "pose_eval": pose_eval_res,
            }
        except Exception as exc:
            logger.exception("[hand_cream] %s failed: %s", m_name, exc)
            method_results[m_name] = {"status": "error", "error": str(exc)}

    return {
        "is_proxy": is_proxy,
        "source_label": source_label,
        "n_frames": int(seq_data["n_frames"]),
        "one_click_real_capture_command": one_click_cmd,
        "existing_asset_audit": existing_eval,
        "methods": method_results,
        "cnos_verification": cnos_verification,
    }


def _aggregate_method_metrics(items: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute mean summary across objects/sequences for each method."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for entry in items.values():
        for m_name, m_res in entry.get("methods", {}).items():
            if m_res.get("status") == "ok":
                buckets.setdefault(m_name, []).append(m_res)

    scalar_keys = (
        "elapsed_s",
        "pose_elapsed_s",
        "recon_elapsed_s",
        "bake_elapsed_s",
        "oneway_mean_mm",
        "oneway_median_mm",
        "oneway_fscore_5mm",
        "oneway_fscore_10mm",
        "cd_l1_mm",
        "fscore_5mm",
        "fscore_10mm",
        "n_components",
        "extent_error_pct",
        "reproj_mask_iou",
        "render_depth_l1_mm",
        "render_rgb_l1",
    )
    pose_keys = (
        "valid_rate",
        "t_err_mm_mean",
        "rot_err_deg_mean",
        "add_mm",
        "adds_mm",
        "add_s_mean_mm",
        "acc_adds_0.1d",
        "track_reproj_mask_iou",
        "track_render_depth_l1_mm",
    )

    out: dict[str, dict[str, Any]] = {}
    for m_name, rows in buckets.items():
        agg: dict[str, Any] = {"n_succeeded": len(rows)}
        for k in scalar_keys:
            vals = [float(r[k]) for r in rows if r.get(k) is not None and np.isfinite(r[k])]
            agg[k] = float(np.mean(vals)) if vals else None
        rb_vals = [
            float(r.get("recon_elapsed_s", 0.0) or 0.0) + float(r.get("bake_elapsed_s", 0.0) or 0.0)
            for r in rows
            if r.get("recon_elapsed_s") is not None
        ]
        agg["recon_bake_s"] = float(np.mean(rb_vals)) if rb_vals else None
        wt_vals = [1.0 if r.get("is_watertight") else 0.0 for r in rows if r.get("is_watertight") is not None]
        agg["watertight_rate"] = float(np.mean(wt_vals)) if wt_vals else None

        pose_rows = [r["pose_eval"] for r in rows if isinstance(r.get("pose_eval"), dict)]
        if pose_rows:
            pose_agg: dict[str, Any] = {}
            for k in pose_keys:
                vals = [float(pr[k]) for pr in pose_rows if pr.get(k) is not None and np.isfinite(pr[k])]
                if vals:
                    pose_agg[k] = float(np.mean(vals))
            agg["pose_eval"] = pose_agg
        out[m_name] = agg
    return out


def _fmt(val: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "n/a"
    return f"{val:{fmt}}{suffix}"


def format_markdown_report(report_data: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = report_data.get("metadata", {})
    lines.append("# Model-Free 3D Reconstruction Benchmark Report")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: {meta.get('timestamp_utc', 'n/a')}")
    lines.append(f"- **GPU**: {meta.get('gpu_name', 'CPU')}")
    lines.append(f"- **Methods**: `{', '.join(meta.get('methods', []))}` (include_single_view={meta.get('include_single_view')})")
    lines.append(
        f"- **Config**: `num_keyframes={meta.get('num_keyframes')}`, `n_step={meta.get('n_step')}`, "
        f"`mesh_resolution={meta.get('mesh_resolution')}m`, "
        f"`max_onboarding_frames={meta.get('max_onboarding_frames', 60)}`, "
        f"`bundlesdf_pose_method={meta.get('bundlesdf_pose_method', 'icp_sift')}`"
    )
    lines.append("")

    # 1. YCB-V Summary
    ycbv = report_data.get("ycbv")
    if ycbv:
        lines.append("## 1. YCB-V Quantitative Benchmark (`test_all` Zero-Leakage Split vs `models_fine`)")
        lines.append("")
        lines.append("Split: 60 strided frames from first 50% (unposed onboarding) -> 100 disjoint strided frames from second 50% (FoundationPose `ObjectTrack` pose evaluation).")
        lines.append("")
        lines.append("| Method | Total (s) | Recon+Bake (s) | 1-Way Recon->GT (mm) | CD-L1 (mm) | F@5mm | F@10mm | Comps | Reproj IoU | Pose Valid | t_err (mm) | rot_err (deg) | ADD(-S) (mm) | Acc@0.1d |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m_name, agg in ycbv.get("summary_by_method", {}).items():
            pe = agg.get("pose_eval") or {}
            lines.append(
                f"| `{m_name}` | {_fmt(agg.get('elapsed_s'), '.1f')} | {_fmt(agg.get('recon_bake_s'), '.1f')} | "
                f"{_fmt(agg.get('oneway_mean_mm'), '.2f')} | {_fmt(agg.get('cd_l1_mm'), '.2f')} | "
                f"{_fmt(agg.get('fscore_5mm'), '.3f')} | {_fmt(agg.get('fscore_10mm'), '.3f')} | "
                f"{_fmt(agg.get('n_components'), '.1f')} | {_fmt(agg.get('reproj_mask_iou'), '.3f')} | "
                f"{_fmt(pe.get('valid_rate'), '.3f')} | {_fmt(pe.get('t_err_mm_mean'), '.2f')} | "
                f"{_fmt(pe.get('rot_err_deg_mean'), '.2f')} | {_fmt(pe.get('add_s_mean_mm'), '.2f')} | "
                f"{_fmt(pe.get('acc_adds_0.1d'), '.3f')} |"
            )
        lines.append("")
        lines.append("### YCB-V Per-Object Breakdown")
        lines.append("")
        lines.append("| Object (Scene) | Method | Runtime (s) | 1-Way (mm) | CD-L1 (mm) | F@10mm | Comps | Watertight | Reproj IoU | t_err (mm) | rot_err (deg) | ADD(-S) (mm) | Acc@0.1d |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for obj_key, obj_data in ycbv.get("objects", {}).items():
            sc = obj_data.get("scene", "")
            for m_name, mr in obj_data.get("methods", {}).items():
                if mr.get("status") != "ok":
                    lines.append(f"| `{obj_key}` ({sc}) | `{m_name}` | ERROR: {mr.get('error', '')[:60]} | - | - | - | - | - | - | - | - | - | - |")
                    continue
                pe = mr.get("pose_eval") or {}
                lines.append(
                    f"| `{obj_key}` ({sc}) | `{m_name}` | {_fmt(mr.get('elapsed_s'), '.1f')} | "
                    f"{_fmt(mr.get('oneway_mean_mm'), '.2f')} | {_fmt(mr.get('cd_l1_mm'), '.2f')} | "
                    f"{_fmt(mr.get('fscore_10mm'), '.3f')} | {mr.get('n_components', 'n/a')} | "
                    f"{mr.get('is_watertight', 'n/a')} | {_fmt(mr.get('reproj_mask_iou'), '.3f')} | "
                    f"{_fmt(pe.get('t_err_mm_mean'), '.2f')} | {_fmt(pe.get('rot_err_deg_mean'), '.2f')} | "
                    f"{_fmt(pe.get('add_s_mean_mm'), '.2f')} | {_fmt(pe.get('acc_adds_0.1d'), '.3f')} |"
                )
        lines.append("")

    # 2. 360-deg RealSense Benchmark
    rs = report_data.get("realsense")
    if rs:
        lines.append("## 2. 360° In-Hand RealSense D435 Benchmark (200 Frames vs CAD GT)")
        lines.append("")
        lines.append("| Method | Total (s) | Recon+Bake (s) | CD-L1 (mm) | F@5mm | F@10mm | Extent Err (%) | Comps | Reproj IoU | Render Depth L1 (mm) | Track Valid | Track Mask IoU |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m_name, agg in rs.get("summary_by_method", {}).items():
            pe = agg.get("pose_eval") or {}
            lines.append(
                f"| `{m_name}` | {_fmt(agg.get('elapsed_s'), '.1f')} | {_fmt(agg.get('recon_bake_s'), '.1f')} | "
                f"{_fmt(agg.get('cd_l1_mm'), '.2f')} | {_fmt(agg.get('fscore_5mm'), '.3f')} | "
                f"{_fmt(agg.get('fscore_10mm'), '.3f')} | {_fmt(agg.get('extent_error_pct'), '.1f')} | "
                f"{_fmt(agg.get('n_components'), '.1f')} | {_fmt(agg.get('reproj_mask_iou'), '.3f')} | "
                f"{_fmt(agg.get('render_depth_l1_mm'), '.2f')} | {_fmt(pe.get('valid_rate'), '.3f')} | "
                f"{_fmt(pe.get('track_reproj_mask_iou'), '.3f')} |"
            )
        lines.append("")
        lines.append("### RealSense Per-Sequence Breakdown")
        lines.append("")
        lines.append("| Sequence | Method | Runtime (s) | CD-L1 (mm) | F@5mm | F@10mm | Comps | Watertight | Reproj IoU | Depth L1 (mm) | Track Valid |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for seq_name, seq_data in rs.get("sequences", {}).items():
            for m_name, mr in seq_data.get("methods", {}).items():
                if mr.get("status") != "ok":
                    lines.append(f"| `{seq_name}` | `{m_name}` | ERROR | - | - | - | - | - | - | - | - |")
                    continue
                pe = mr.get("pose_eval") or {}
                lines.append(
                    f"| `{seq_name}` | `{m_name}` | {_fmt(mr.get('elapsed_s'), '.1f')} | "
                    f"{_fmt(mr.get('cd_l1_mm'), '.2f')} | {_fmt(mr.get('fscore_5mm'), '.3f')} | "
                    f"{_fmt(mr.get('fscore_10mm'), '.3f')} | {mr.get('n_components', 'n/a')} | "
                    f"{mr.get('is_watertight', 'n/a')} | {_fmt(mr.get('reproj_mask_iou'), '.3f')} | "
                    f"{_fmt(mr.get('render_depth_l1_mm'), '.2f')} | {_fmt(pe.get('valid_rate'), '.3f')} |"
                )
        lines.append("")

    # 3. hand_cream Case Study
    hc = report_data.get("hand_cream")
    if hc:
        lines.append("## 3. `hand_cream` Failure Case Study")
        lines.append("")
        lines.append(f"- **Evaluation Source**: `{hc.get('source_label')}` (`n_frames={hc.get('n_frames')}`, `is_proxy={hc.get('is_proxy')}`)")
        ea = hc.get("existing_asset_audit", {})
        lines.append(
            f"- **Existing Untouched Asset (`assets/objects/hand_cream/mesh/mesh.obj`)**: "
            f"`n_verts={ea.get('n_verts')}`, `n_faces={ea.get('n_faces')}`, "
            f"`raw_uv_components={ea.get('raw_uv_components')}` (`geom_n_components={ea.get('n_components')}`), "
            f"`raw_is_watertight={ea.get('raw_is_watertight')}` (`geom_is_watertight={ea.get('is_watertight')}`), "
            f"`extents={[round(v, 4) for v in ea.get('extents', [])]}`"
        )
        lines.append(f"- **One-Click Real Capture Re-Run Command**: `{hc.get('one_click_real_capture_command')}`")
        lines.append("")
        lines.append("| Variant | Frames | Total (s) | Recon+Bake (s) | Geom Comps (Raw UV) | Watertight | CD-L1 (mm) | F@10mm | Reproj IoU | Depth L1 (mm) | RGB L1 | Track Valid | ADD(-S) (mm) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        ea_pe = ea.get("pose_eval") or {}
        lines.append(
            f"| `existing_bundlesdf_asset` | 200 | - | - | {ea.get('n_components', 'n/a')} ({ea.get('raw_uv_components', 'n/a')}) | {ea.get('is_watertight', ea.get('raw_is_watertight', 'n/a'))} | "
            f"{_fmt(ea.get('cd_l1_mm'), '.2f')} | {_fmt(ea.get('fscore_10mm'), '.3f')} | "
            f"{_fmt(ea.get('reproj_mask_iou'), '.3f')} | {_fmt(ea.get('render_depth_l1_mm'), '.2f')} | "
            f"{_fmt(ea.get('render_rgb_l1'), '.3f')} | {_fmt(ea_pe.get('valid_rate'), '.3f')} | {_fmt(ea_pe.get('add_s_mean_mm'), '.2f')} |"
        )
        for m_name, mr in hc.get("methods", {}).items():
            if mr.get("status") != "ok":
                lines.append(f"| `{m_name}` | {hc.get('n_frames')} | ERROR | - | - | - | - | - | - | - | - | - | - |")
                continue
            pe = mr.get("pose_eval") or {}
            rb_s = float(mr.get("recon_elapsed_s", 0.0) or 0.0) + float(mr.get("bake_elapsed_s", 0.0) or 0.0)
            lines.append(
                f"| `{m_name}` | {mr.get('n_frames_input', hc.get('n_frames'))} | {_fmt(mr.get('elapsed_s'), '.1f')} | {_fmt(rb_s, '.1f')} | "
                f"{mr.get('n_components', 'n/a')} ({mr.get('raw_uv_components', 'n/a')}) | {mr.get('is_watertight', 'n/a')} | "
                f"{_fmt(mr.get('cd_l1_mm'), '.2f')} | {_fmt(mr.get('fscore_10mm'), '.3f')} | "
                f"{_fmt(mr.get('reproj_mask_iou'), '.3f')} | {_fmt(mr.get('render_depth_l1_mm'), '.2f')} | "
                f"{_fmt(mr.get('render_rgb_l1'), '.3f')} | {_fmt(pe.get('valid_rate'), '.3f')} | {_fmt(pe.get('add_s_mean_mm'), '.2f')} |"
            )
        lines.append("")
        cnos = hc.get("cnos_verification")
        if cnos:
            lines.append(
                f"- **CNOS Verification (`CNOSService.prepare_object_from_mesh`)**: "
                f"`prepare_ok={cnos.get('prepare_ok')}`, `n_templates={cnos.get('n_templates')}`, "
                f"`ref_feats_shape={cnos.get('ref_feats_shape')}`, "
                f"`segment_ok={cnos.get('segment_ok')}`, `best_score={_fmt(cnos.get('best_score'), '.3f')}`"
            )
            lines.append("")

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated A/B benchmark for Model-Free 3D Reconstruction (BundleSDF vs TSDF vs 2DGS vs Single-View)"
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="bundlesdf,tsdf_nvdiffrast,2dgs",
        help="Comma-separated multi-view reconstruction methods to compare",
    )
    parser.add_argument(
        "--include_single_view",
        dest="include_single_view",
        action="store_true",
        default=True,
        help="Also benchmark N=1 single-view path on YCB-V & RealSense (default: True)",
    )
    parser.add_argument(
        "--no_single_view",
        dest="include_single_view",
        action="store_false",
        help="Skip N=1 single-view benchmark",
    )
    parser.add_argument(
        "--ycbv_objects",
        type=str,
        default=",".join(str(x) for x in DEFAULT_YCBV_OBJECTS),
        help="Comma-separated YCB-V object IDs (default: 1,2,4,5,10,12,14,15)",
    )
    parser.add_argument(
        "--realsense_seqs",
        type=str,
        default=",".join(DEFAULT_REALSENSE_SEQS),
        help="Comma-separated 360-deg RealSense sequences",
    )
    parser.add_argument(
        "--hand_cream_seq",
        type=str,
        default=None,
        help="Optional path to raw hand_cream RGB-D onboarding sequence; uses 200-frame slender-tube D435 proxy if omitted",
    )
    parser.add_argument("--skip_ycbv", action="store_true", help="Skip YCB-V quantitative benchmark")
    parser.add_argument("--skip_realsense", action="store_true", help="Skip 360-deg RealSense benchmark")
    parser.add_argument("--skip_hand_cream", action="store_true", help="Skip hand_cream case study")
    parser.add_argument("--skip_pose_eval", action="store_true", help="Skip downstream ObjectTrack 6-DoF evaluation")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/recon_benchmark",
        help="Directory to write benchmark_results.json, benchmark_report.md, and reconstructed meshes",
    )
    parser.add_argument(
        "--bundlesdf_pose_method",
        type=str,
        default="icp_sift",
        choices=["icp_sift", "auto", "loftr_icp", "vggt"],
        help="Pose estimator mode for bundlesdf baseline (default: icp_sift with refine_poses_render=False)",
    )
    parser.add_argument("--ycbv_onb_frames", type=int, default=60)
    parser.add_argument("--ycbv_eval_frames", type=int, default=100)
    parser.add_argument("--realsense_frames", type=int, default=200)
    parser.add_argument("--num_keyframes", type=int, default=36)
    parser.add_argument("--n_step", type=int, default=800)
    parser.add_argument("--mesh_resolution", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def _parse_methods(raw: str) -> list[str]:
    methods = [m.strip() for m in raw.split(",") if m.strip()]
    if not methods:
        raise ValueError("--methods must specify at least one method")
    for m in methods:
        if m not in VALID_MULTI_VIEW_METHODS:
            raise ValueError(f"Unsupported method {m!r}; expected one of {VALID_MULTI_VIEW_METHODS}")
    return methods


def _init_shared_pose_predictors(skip_pose_eval: bool):
    global _ACTIVE_SHARED_PREDICTORS
    if skip_pose_eval:
        _ACTIVE_SHARED_PREDICTORS = (None, None)
        return None, None, None
    _ensure_fp_path()
    from FoundationPose.estimater import PoseRefinePredictor, ScorePredictor, dr

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    _ACTIVE_SHARED_PREDICTORS = (scorer, refiner)
    return scorer, refiner, glctx


def _assert_output_dir_not_protected(out_dir: Path) -> None:
    """Bidirectionally reject output_dir equal to, inside, or an ancestor of protected hand_cream paths."""
    resolved_out = out_dir.resolve()
    for protected in PROTECTED_HAND_CREAM_DIRS:
        resolved_prot = protected.resolve()
        if resolved_out.is_relative_to(resolved_prot) or resolved_prot.is_relative_to(resolved_out):
            raise RuntimeError(
                f"Refusing to write benchmark outputs into or overlapping protected path {protected}: {out_dir}"
            )


def main(argv: Optional[Sequence[str]] = None) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    methods = _parse_methods(args.methods)
    ycbv_objects = [int(x.strip()) for x in args.ycbv_objects.split(",") if x.strip()]
    realsense_seqs = [s.strip() for s in args.realsense_seqs.split(",") if s.strip()]

    out_dir = Path(args.output_dir) if os.path.isabs(args.output_dir) else (REPO_ROOT / args.output_dir)
    _assert_output_dir_not_protected(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = "CPU"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    scorer, refiner, glctx = _init_shared_pose_predictors(args.skip_pose_eval)

    report_data: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_name": gpu_name,
            "methods": methods,
            "include_single_view": bool(args.include_single_view),
            "ycbv_objects": ycbv_objects,
            "realsense_seqs": realsense_seqs,
            "hand_cream_seq": args.hand_cream_seq,
            "ycbv_onb_frames": int(args.ycbv_onb_frames),
            "ycbv_eval_frames": int(args.ycbv_eval_frames),
            "realsense_frames": int(args.realsense_frames),
            "max_onboarding_frames": 60,
            "bundlesdf_pose_method": str(args.bundlesdf_pose_method),
            "num_keyframes": int(args.num_keyframes),
            "n_step": int(args.n_step),
            "mesh_resolution": float(args.mesh_resolution),
            "seed": int(args.seed),
            "skip_pose_eval": bool(args.skip_pose_eval),
        },
        "ycbv": None,
        "realsense": None,
        "hand_cream": None,
    }

    try:
        if not args.skip_ycbv:
            report_data["ycbv"] = run_ycbv_benchmark(
                methods,
                ycbv_objects=ycbv_objects,
                include_single_view=bool(args.include_single_view),
                skip_pose_eval=bool(args.skip_pose_eval),
                output_dir=out_dir,
                ycbv_onb_frames=args.ycbv_onb_frames,
                ycbv_eval_frames=args.ycbv_eval_frames,
                num_keyframes=args.num_keyframes,
                n_step=args.n_step,
                mesh_resolution=args.mesh_resolution,
                seed=args.seed,
                bundlesdf_pose_method=str(args.bundlesdf_pose_method),
                scorer=scorer,
                refiner=refiner,
                glctx=glctx,
            )

        if not args.skip_realsense:
            report_data["realsense"] = run_realsense_benchmark(
                methods,
                realsense_seqs=realsense_seqs,
                include_single_view=bool(args.include_single_view),
                skip_pose_eval=bool(args.skip_pose_eval),
                output_dir=out_dir,
                realsense_frames=args.realsense_frames,
                num_keyframes=args.num_keyframes,
                n_step=args.n_step,
                mesh_resolution=args.mesh_resolution,
                seed=args.seed,
                bundlesdf_pose_method=str(args.bundlesdf_pose_method),
                scorer=scorer,
                refiner=refiner,
                glctx=glctx,
            )

        if not args.skip_hand_cream:
            report_data["hand_cream"] = run_hand_cream_case_study(
                methods,
                hand_cream_seq=args.hand_cream_seq,
                include_single_view=bool(args.include_single_view),
                skip_pose_eval=bool(args.skip_pose_eval),
                output_dir=out_dir,
                realsense_frames=args.realsense_frames,
                num_keyframes=args.num_keyframes,
                n_step=args.n_step,
                mesh_resolution=args.mesh_resolution,
                seed=args.seed,
                bundlesdf_pose_method=str(args.bundlesdf_pose_method),
                scorer=scorer,
                refiner=refiner,
                glctx=glctx,
            )
            print(
                "\n[hand_cream] One-click real-capture benchmark command:\n  "
                + report_data["hand_cream"]["one_click_real_capture_command"],
                flush=True,
            )
    finally:
        _shutdown_sam3d_worker_safe()
        _ACTIVE_SHARED_PREDICTORS = (None, None)

    json_path = out_dir / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(report_data), f, indent=2, ensure_ascii=False)

    md_path = out_dir / "benchmark_report.md"
    md_text = format_markdown_report(report_data)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    logger.info("Benchmark complete: wrote %s and %s", json_path, md_path)
    return report_data


if __name__ == "__main__":
    main()
