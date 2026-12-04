"""2D Gaussian Splatting (gsplat 2DGS) surface reconstruction + TSDF extraction + UV baking."""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
import trimesh

from .texture_baker import bake_uv_texture
from .tsdf_reconstructor import (
    build_carving_tsdf_volume,
    clean_foreground_depth,
    compute_reproj_mask_iou,
    make_carving_depth_map,
    postprocess_mesh,
)
from .types import OnboardingConfig, ReconstructionCancelledError

try:
    from config import (
        DEFAULT_MF_MAX_FACES,
        DEFAULT_MF_TEX_RES,
        adaptive_sdf_trunc,
        adaptive_tex_res,
        adaptive_voxel_resolution,
    )
except ImportError:
    from src.config import (
        DEFAULT_MF_MAX_FACES,
        DEFAULT_MF_TEX_RES,
        adaptive_sdf_trunc,
        adaptive_tex_res,
        adaptive_voxel_resolution,
    )

logger = logging.getLogger(__name__)

_DEPTH_MIN_M = 0.03
_DEPTH_MAX_M = 5.0
_SSIM_KERNEL_CACHE: dict[tuple[str, Any], tuple[Any, Any]] = {}


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ReconstructionCancelledError("2DGS reconstruction cancelled")


def _configure_cuda_arch_env() -> None:
    """Ensure JIT extension loading matches the local GPU arch instead of rebuilding all archs."""
    try:
        import torch

        if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        if "CUDA_HOME" not in os.environ and os.path.isdir("/usr/local/cuda-12.8"):
            os.environ["CUDA_HOME"] = "/usr/local/cuda-12.8"
    except Exception:
        pass


def is_2dgs_available() -> bool:
    """Return True iff CUDA and gsplat.rendering.rasterization_2dgs are available."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        _configure_cuda_arch_env()
        import gsplat.rendering as gr

        return hasattr(gr, "rasterization_2dgs")
    except Exception:
        return False


def _normals_to_wxyz_quats(normals: np.ndarray) -> np.ndarray:
    """Compute unit quaternions (wxyz) rotating +Z [0,0,1] onto each unit normal."""
    n = np.asarray(normals, dtype=np.float64)
    norms = np.linalg.norm(n, axis=-1, keepdims=True).clip(min=1e-8)
    n = n / norms

    quats = np.zeros((len(n), 4), dtype=np.float32)
    antiparallel = n[:, 2] <= -0.9999
    regular = ~antiparallel

    if np.any(regular):
        nr = n[regular]
        q = np.stack([1.0 + nr[:, 2], -nr[:, 1], nr[:, 0], np.zeros(len(nr))], axis=-1)
        q_norm = np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-8)
        quats[regular] = (q / q_norm).astype(np.float32)

    if np.any(antiparallel):
        quats[antiparallel] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    return quats


def _estimate_depth_map_normals_cam(
    d_roi: np.ndarray,
    u_roi: np.ndarray,
    v_roi: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized depth-map cross-product normal estimation in camera frame (oriented towards camera)."""
    valid = d_roi > 0.0
    z = np.where(valid, d_roi, np.float32(0.0))
    x = (u_roi - np.float32(cx)) * z / np.float32(fx)
    y = (v_roi - np.float32(cy)) * z / np.float32(fy)
    P = np.stack([x, y, z], axis=-1)  # (rh, rw, 3) float32

    rh, rw = d_roi.shape
    P_pad = np.pad(P, ((2, 2), (2, 2), (0, 0)), mode="constant")
    V_pad = np.pad(valid, ((2, 2), (2, 2)), mode="constant")
    Z_pad = P_pad[..., 2]

    # Horizontal tangent (+u -> +X_cam): step-2 central -> step-1 central -> forward -> backward
    tx = np.zeros_like(P)
    has_tx = np.zeros((rh, rw), dtype=bool)

    ok_u2 = valid & V_pad[2:-2, 4:] & V_pad[2:-2, :-4] & (np.abs(Z_pad[2:-2, 4:] - Z_pad[2:-2, :-4]) < 0.03)
    if np.any(ok_u2):
        tx[ok_u2] = P_pad[2:-2, 4:][ok_u2] - P_pad[2:-2, :-4][ok_u2]
        has_tx |= ok_u2

    rem = valid & (~has_tx)
    if np.any(rem):
        ok_u1 = rem & V_pad[2:-2, 3:-1] & V_pad[2:-2, 1:-3] & (np.abs(Z_pad[2:-2, 3:-1] - Z_pad[2:-2, 1:-3]) < 0.02)
        if np.any(ok_u1):
            tx[ok_u1] = P_pad[2:-2, 3:-1][ok_u1] - P_pad[2:-2, 1:-3][ok_u1]
            has_tx |= ok_u1
        rem = valid & (~has_tx)
        if np.any(rem):
            ok_uf = rem & V_pad[2:-2, 3:-1] & (np.abs(Z_pad[2:-2, 3:-1] - z) < 0.02)
            if np.any(ok_uf):
                tx[ok_uf] = P_pad[2:-2, 3:-1][ok_uf] - P[ok_uf]
                has_tx |= ok_uf
            rem = valid & (~has_tx)
            if np.any(rem):
                ok_ub = rem & V_pad[2:-2, 1:-3] & (np.abs(z - Z_pad[2:-2, 1:-3]) < 0.02)
                if np.any(ok_ub):
                    tx[ok_ub] = P[ok_ub] - P_pad[2:-2, 1:-3][ok_ub]
                    has_tx |= ok_ub

    # Vertical tangent (+v -> +Y_cam): step-2 central -> step-1 central -> forward -> backward
    ty = np.zeros_like(P)
    has_ty = np.zeros((rh, rw), dtype=bool)

    ok_v2 = valid & V_pad[4:, 2:-2] & V_pad[:-4, 2:-2] & (np.abs(Z_pad[4:, 2:-2] - Z_pad[:-4, 2:-2]) < 0.03)
    if np.any(ok_v2):
        ty[ok_v2] = P_pad[4:, 2:-2][ok_v2] - P_pad[:-4, 2:-2][ok_v2]
        has_ty |= ok_v2

    rem = valid & (~has_ty)
    if np.any(rem):
        ok_v1 = rem & V_pad[3:-1, 2:-2] & V_pad[1:-3, 2:-2] & (np.abs(Z_pad[3:-1, 2:-2] - Z_pad[1:-3, 2:-2]) < 0.02)
        if np.any(ok_v1):
            ty[ok_v1] = P_pad[3:-1, 2:-2][ok_v1] - P_pad[1:-3, 2:-2][ok_v1]
            has_ty |= ok_v1
        rem = valid & (~has_ty)
        if np.any(rem):
            ok_vf = rem & V_pad[3:-1, 2:-2] & (np.abs(Z_pad[3:-1, 2:-2] - z) < 0.02)
            if np.any(ok_vf):
                ty[ok_vf] = P_pad[3:-1, 2:-2][ok_vf] - P[ok_vf]
                has_ty |= ok_vf
            rem = valid & (~has_ty)
            if np.any(rem):
                ok_vb = rem & V_pad[1:-3, 2:-2] & (np.abs(z - Z_pad[1:-3, 2:-2]) < 0.02)
                if np.any(ok_vb):
                    ty[ok_vb] = P[ok_vb] - P_pad[1:-3, 2:-2][ok_vb]
                    has_ty |= ok_vb

    pts_cam = P[valid].astype(np.float64)
    tx_v = tx[valid].astype(np.float64)
    ty_v = ty[valid].astype(np.float64)

    # In OpenCV camera (+X right, +Y down, +Z forward): (+Y) x (+X) = -Z (towards camera)
    n_cam = np.cross(ty_v, tx_v)
    n_len = np.linalg.norm(n_cam, axis=-1, keepdims=True)
    bad = (n_len[:, 0] < 1e-8) | (~(has_tx[valid] & has_ty[valid]))
    if np.any(bad):
        p_norm = np.linalg.norm(pts_cam[bad], axis=-1, keepdims=True).clip(min=1e-6)
        n_cam[bad] = -pts_cam[bad] / p_norm
        n_len = np.linalg.norm(n_cam, axis=-1, keepdims=True).clip(min=1e-8)
    else:
        n_len = n_len.clip(min=1e-8)
    n_cam = n_cam / n_len

    # Strictly orient normals towards the camera origin [0, 0, 0]
    flip = np.sum(n_cam * (-pts_cam), axis=-1) < 0.0
    if np.any(flip):
        n_cam[flip] = -n_cam[flip]

    return pts_cam, n_cam, valid


def _build_initial_surfel_cloud(
    rgbs: np.ndarray,
    depths: np.ndarray,
    masks: np.ndarray,
    K: np.ndarray,
    cam_in_obs: np.ndarray,
    occ_masks: Optional[np.ndarray],
    voxel_size: float,
    max_gaussians: int = 35000,
    min_gaussians: int = 1500,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build voxel-downsampled RGB-D point cloud with oriented normals in object frame."""
    import open3d as o3d

    M, H, W = rgbs.shape[:3]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u_vec = np.arange(W, dtype=np.float32)
    v_vec = np.arange(H, dtype=np.float32)

    pts_all: list[np.ndarray] = []
    nrm_all: list[np.ndarray] = []
    rgb_all: list[np.ndarray] = []
    clean_masks_list: list[np.ndarray] = []
    clean_depths_list: list[np.ndarray] = []

    for i in range(M):
        _check_cancel(cancel_event)
        occ_i = occ_masks[i] if occ_masks is not None else None
        d_clean, m_clean = clean_foreground_depth(
            depths[i],
            masks[i],
            occ_mask=occ_i,
            depth_min=_DEPTH_MIN_M,
            depth_max=_DEPTH_MAX_M,
            erode_boundary=True,
        )
        clean_masks_list.append(m_clean)
        clean_depths_list.append(d_clean)

        valid_full = d_clean > 0.0
        ys = np.flatnonzero(valid_full.any(axis=1))
        if len(ys) == 0:
            continue
        xs = np.flatnonzero(valid_full.any(axis=0))
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs[0]), int(xs[-1]) + 1
        d_roi = d_clean[y0:y1, x0:x1]
        if int((d_roi > 0.0).sum()) < 20:
            continue

        u_roi = u_vec[None, x0:x1]
        v_roi = v_vec[y0:y1, None]
        pts_cam, nrm_cam, valid_roi = _estimate_depth_map_normals_cam(
            d_roi, u_roi, v_roi, fx, fy, cx, cy
        )
        cols = rgbs[i, y0:y1, x0:x1][valid_roi].astype(np.float64) / 255.0

        T = cam_in_obs[i]
        R = T[:3, :3]
        t = T[:3, 3]
        pts_ob = pts_cam @ R.T + t[None, :]
        nrm_ob = nrm_cam @ R.T

        pts_all.append(pts_ob)
        nrm_all.append(nrm_ob)
        rgb_all.append(cols)

    clean_masks_arr = np.stack(clean_masks_list, axis=0)
    clean_depths_arr = np.stack(clean_depths_list, axis=0)
    if not pts_all:
        raise RuntimeError("2DGS initialization found no valid foreground depth points in [0.03, 5.0] m")

    pts_cat = np.concatenate(pts_all, axis=0)
    nrm_cat = np.concatenate(nrm_all, axis=0)
    rgb_cat = np.concatenate(rgb_all, axis=0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_cat)
    pcd.normals = o3d.utility.Vector3dVector(nrm_cat)
    pcd.colors = o3d.utility.Vector3dVector(rgb_cat)

    cur_voxel = float(voxel_size)
    pcd_ds = pcd.voxel_down_sample(cur_voxel)
    while len(pcd_ds.points) > max_gaussians:
        cur_voxel *= 1.25
        pcd_ds = pcd.voxel_down_sample(cur_voxel)

    pts_out = np.asarray(pcd_ds.points, dtype=np.float32)
    nrm_out = np.asarray(pcd_ds.normals, dtype=np.float32)
    rgb_out = np.asarray(pcd_ds.colors, dtype=np.float32)

    if len(pts_out) == 0:
        raise RuntimeError("2DGS downsampled initialization cloud is empty")

    # Re-normalize normals after voxel averaging
    n_len = np.linalg.norm(nrm_out, axis=-1, keepdims=True).clip(min=1e-8)
    nrm_out = nrm_out / n_len

    # Ensure adequate surfel coverage on small/sparse objects
    if len(pts_out) < min_gaussians:
        rng = np.random.default_rng(42)
        reps = int(np.ceil(float(min_gaussians) / float(len(pts_out))))
        pts_rep = np.tile(pts_out, (reps, 1))[:min_gaussians]
        nrm_rep = np.tile(nrm_out, (reps, 1))[:min_gaussians]
        rgb_rep = np.tile(rgb_out, (reps, 1))[:min_gaussians]
        jitter = rng.normal(0.0, cur_voxel * 0.35, size=pts_rep.shape).astype(np.float32)
        jitter[: len(pts_out)] = 0.0
        pts_out = pts_rep + jitter
        nrm_out = nrm_rep
        rgb_out = rgb_rep

    return pts_out, nrm_out, rgb_out, clean_masks_arr, clean_depths_arr


def _axis_angle_to_se3(d_rot: Any, d_trans: Any) -> Any:
    """Convert axis-angle (M, 3) and translation (M, 3) deltas to SE(3) (M, 4, 4).

    Uses a smooth singularity-free Taylor Rodrigues expansion around theta == 0 so
    dR/d(d_rot)|_{0} = skew(e_i) is exact and autograd backward never encounters
    0 * inf NaNs from sqrt'(0).
    """
    import torch

    wx, wy, wz = d_rot[:, 0], d_rot[:, 1], d_rot[:, 2]
    zero = torch.zeros_like(wx)
    W = torch.stack(
        [
            torch.stack([zero, -wz, wy], dim=-1),
            torch.stack([wz, zero, -wx], dim=-1),
            torch.stack([-wy, wx, zero], dim=-1),
        ],
        dim=-2,
    )  # (M, 3, 3)

    theta2 = torch.sum(d_rot * d_rot, dim=-1, keepdim=True)  # (M, 1)
    small = theta2 < 1e-8
    safe_theta2 = torch.where(small, torch.ones_like(theta2), theta2)
    safe_theta = torch.sqrt(safe_theta2)

    a = torch.where(
        small,
        1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0,
        torch.sin(safe_theta) / safe_theta,
    ).unsqueeze(-1)
    b = torch.where(
        small,
        0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0,
        (1.0 - torch.cos(safe_theta)) / safe_theta2,
    ).unsqueeze(-1)

    eye3 = torch.eye(3, device=d_rot.device, dtype=d_rot.dtype).unsqueeze(0)
    R = eye3 + a * W + b * (W @ W)

    T = torch.eye(4, device=d_rot.device, dtype=d_rot.dtype).unsqueeze(0).repeat(len(d_rot), 1, 1)
    T[:, :3, :3] = R
    T[:, :3, 3] = d_trans
    return T


def _get_ssim_separable_kernels(device: Any, dtype: Any) -> tuple[Any, Any]:
    """Return cached separable (1x11) and (11x1) 1D Gaussian kernels for 3-channel SSIM."""
    key = (str(device), dtype)
    cached = _SSIM_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    import torch

    win_size = 11
    pad = win_size // 2
    sigma = 1.5
    coords = torch.arange(win_size, device=device, dtype=dtype) - pad
    g1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g1d = g1d / g1d.sum()
    k_h = g1d.view(1, 1, 1, win_size).expand(3, 1, 1, win_size).contiguous()
    k_v = g1d.view(1, 1, win_size, 1).expand(3, 1, win_size, 1).contiguous()
    _SSIM_KERNEL_CACHE[key] = (k_h, k_v)
    return k_h, k_v


def _masked_ssim(pred: Any, target: Any, valid_mask: Any) -> Any:
    """Compute SSIM over a masked RGB image (H, W, 3) and bool/float mask (H, W) using cached separable kernels."""
    import torch
    import torch.nn.functional as F

    # Convert (H, W, 3) -> (1, 3, H, W)
    x = pred.permute(2, 0, 1).unsqueeze(0)
    y = target.permute(2, 0, 1).unsqueeze(0)
    m = valid_mask.unsqueeze(0).unsqueeze(0)

    pad = 5
    k_h, k_v = _get_ssim_separable_kernels(x.device, x.dtype)

    # Batch all 5 blur inputs into one (5, 3, H, W) separable conv pair (2 kernel launches total)
    stacked = torch.cat([x, y, x * x, y * y, x * y], dim=0)
    blurred = F.conv2d(
        F.conv2d(stacked, k_h, padding=(0, pad), groups=3),
        k_v,
        padding=(pad, 0),
        groups=3,
    )
    mu_x, mu_y, ex2, ey2, exy = blurred.unbind(dim=0)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = ex2 - mu_x2
    sigma_y2 = ey2 - mu_y2
    sigma_xy = exy - mu_xy

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2) + 1e-8
    )
    m_sum = m.sum().clamp(min=1.0) * 3.0
    return (ssim_map * m[0]).sum() / m_sum


def reconstruct_mesh_2dgs(
    rgbs: np.ndarray,
    depths: np.ndarray,
    masks: np.ndarray,
    K: np.ndarray,
    cam_in_obs: np.ndarray,
    cfg: OnboardingConfig,
    *,
    occ_masks: Optional[np.ndarray] = None,
    poses_provided: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Reconstruct a metric textured mesh via gsplat 2DGS + TSDF extraction + UV baking."""
    _check_cancel(cancel_event)

    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(f"2DGS reconstruction requires PyTorch: {exc}") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("2DGS reconstruction requires a CUDA GPU, but CUDA is unavailable")

    _configure_cuda_arch_env()
    try:
        import gsplat.rendering as gr
    except ImportError as exc:
        raise RuntimeError(
            "2DGS reconstruction requested, but 'gsplat' is not installed in the active environment. "
            "Run scripts/setup_recon_deps.sh to install gsplat."
        ) from exc

    if not hasattr(gr, "rasterization_2dgs"):
        raise RuntimeError("Installed gsplat does not expose gsplat.rendering.rasterization_2dgs")

    import open3d as o3d

    t_recon_start = time.perf_counter()

    rgbs_arr = np.asarray(rgbs, dtype=np.uint8)
    depths_arr = np.asarray(depths, dtype=np.float32)
    masks_arr = np.asarray(masks) > 0
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    poses_arr = np.asarray(cam_in_obs, dtype=np.float64)

    M, H, W = rgbs_arr.shape[:3]
    if M < 2:
        raise ValueError(f"2DGS reconstruction requires >= 2 views, got {M}")

    voxel_init = max(0.002, float(cfg.mesh_resolution) * 0.8)
    pts_init, nrm_init, rgb_init, clean_masks_arr, clean_depths_arr = _build_initial_surfel_cloud(
        rgbs_arr,
        depths_arr,
        masks_arr,
        K_arr,
        poses_arr,
        occ_masks=occ_masks,
        voxel_size=voxel_init,
        cancel_event=cancel_event,
    )

    device = torch.device("cuda")
    quats_init = _normals_to_wxyz_quats(nrm_init)

    means = torch.nn.Parameter(torch.as_tensor(pts_init, device=device, dtype=torch.float32))
    quats = torch.nn.Parameter(torch.as_tensor(quats_init, device=device, dtype=torch.float32))

    init_scale_xy = np.log(max(voxel_init * 1.4, 1e-4))
    raw_scales = torch.nn.Parameter(
        torch.full((len(pts_init), 2), float(init_scale_xy), device=device, dtype=torch.float32)
    )
    # logit(0.75) ≈ 1.0986
    raw_opacities = torch.nn.Parameter(
        torch.full((len(pts_init),), 1.1, device=device, dtype=torch.float32)
    )
    rgb_clamped = np.clip(rgb_init, 0.01, 0.99)
    raw_colors = torch.nn.Parameter(
        torch.as_tensor(np.log(rgb_clamped / (1.0 - rgb_clamped)), device=device, dtype=torch.float32)
    )

    # OpenCV extrinsics: viewmats = inv(cam_in_obs)
    viewmats_base = torch.as_tensor(
        np.linalg.inv(poses_arr).astype(np.float32), device=device
    )
    Ks_t = torch.as_tensor(K_arr.astype(np.float32), device=device).unsqueeze(0)

    # Build dilated foreground ROI (~15 px border) so RGB/SSIM/Alpha losses aren't diluted 20-50x by background
    roi_rad = max(9, min(21, int(round(0.03 * min(H, W)))))
    k_roi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * roi_rad + 1, 2 * roi_rad + 1))
    roi_masks_arr = np.stack(
        [cv2.dilate(masks_arr[i].astype(np.uint8), k_roi, iterations=1) > 0 for i in range(M)],
        axis=0,
    )

    rgbs_t = torch.as_tensor(rgbs_arr, device=device).float().mul_(1.0 / 255.0)
    raw_depths_t = torch.as_tensor(depths_arr, device=device)
    clean_depths_t = torch.as_tensor(clean_depths_arr, device=device)
    masks_t = torch.as_tensor(clean_masks_arr, device=device)
    masks_raw_t = torch.as_tensor(masks_arr, device=device)
    roi_t = torch.as_tensor(roi_masks_arr, device=device)
    occ_t = (
        torch.as_tensor(occ_masks > 0, device=device)
        if occ_masks is not None
        else torch.zeros((M, H, W), dtype=torch.bool, device=device)
    )

    # Pre-allocate per-view loop constants outside the optimization loop
    scales_z = torch.full((len(pts_init), 1), 1e-4, device=device, dtype=torch.float32)
    masks_f_all = masks_t.float()
    not_masks_all = ~masks_t
    rgb_targets_all = rgbs_t * masks_f_all.unsqueeze(-1)
    raw_d_valid_all = (
        torch.isfinite(raw_depths_t)
        & (raw_depths_t >= _DEPTH_MIN_M)
        & (raw_depths_t <= _DEPTH_MAX_M)
    )
    clean_d_valid_all = (
        torch.isfinite(clean_depths_t)
        & (clean_depths_t >= _DEPTH_MIN_M)
        & (clean_depths_t <= _DEPTH_MAX_M)
    )
    bg_dvalid_all = raw_d_valid_all & not_masks_all
    m_and_dvalid_all = masks_t & clean_d_valid_all

    refine_poses = (not bool(poses_provided)) and bool(getattr(cfg, "refine_poses_render", True))
    d_rot = torch.nn.Parameter(torch.zeros((M, 3), device=device, dtype=torch.float32))
    d_trans = torch.nn.Parameter(torch.zeros((M, 3), device=device, dtype=torch.float32))

    # Scale learning rate and surfel size ceiling strictly to metric object extent
    obj_diag = float(np.linalg.norm(pts_init.max(axis=0) - pts_init.min(axis=0)))
    obj_diag = max(obj_diag, 0.05)
    max_log_scale = float(math.log(min(0.025, max(0.012, 0.12 * obj_diag))))

    param_groups = [
        {"params": [means], "lr": 1.6e-3 * obj_diag},
        {"params": [quats], "lr": 1.0e-2},
        {"params": [raw_scales], "lr": 5.0e-3},
        {"params": [raw_opacities], "lr": 4.0e-2},
        {"params": [raw_colors], "lr": 2.5e-2},
    ]
    if refine_poses:
        param_groups.append({"params": [d_rot, d_trans], "lr": 1.5e-4})

    optimizer = torch.optim.Adam(param_groups)
    total_steps = max(40, int(cfg.n_step))
    pose_stop_step = int(0.7 * total_steps)
    bg_zeros = torch.zeros((1, 3), device=device, dtype=torch.float32)

    rng = np.random.default_rng(0)
    order = rng.permutation(M)
    ptr = 0

    # Epoch-level loss-convergence early stopping (post pose-freeze, zero per-step GPU sync)
    epoch_len = max(16, M)
    min_early_stop_step = max(int(0.72 * total_steps), pose_stop_step + epoch_len)
    enable_early_stop = total_steps >= 200
    epoch_loss_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
    epoch_cnt = 0
    prev_epoch_loss: Optional[float] = None
    stale_epochs = 0
    steps_run = 0

    for step in range(total_steps):
        _check_cancel(cancel_event)
        if ptr >= M:
            order = rng.permutation(M)
            ptr = 0
        idx = int(order[ptr])
        ptr += 1

        optimizer.zero_grad(set_to_none=True)

        if refine_poses and idx != 0:
            if step < pose_stop_step:
                dr_i = d_rot[idx : idx + 1].clamp(-0.05, 0.05)
                dt_i = d_trans[idx : idx + 1].clamp(-0.012, 0.012)
            else:
                # Freeze learned poses via detach() so Gaussians finish converging at refined poses
                dr_i = d_rot[idx : idx + 1].detach().clamp(-0.05, 0.05)
                dt_i = d_trans[idx : idx + 1].detach().clamp(-0.012, 0.012)
            delta_T = _axis_angle_to_se3(dr_i, dt_i)
            vm = delta_T @ viewmats_base[idx : idx + 1]
        else:
            vm = viewmats_base[idx : idx + 1]

        scales_xy = torch.exp(raw_scales.clamp(min=-9.2, max=max_log_scale))
        scales = torch.cat([scales_xy, scales_z], dim=-1)
        opacities = torch.sigmoid(raw_opacities)
        colors = torch.sigmoid(raw_colors)
        quats_n = F.normalize(quats, dim=-1)

        # Note: gsplat 1.5.3 rasterization_2dgs has an upstream bug with packed=True + render_mode="RGB+ED"
        # when sh_degree=None (colors are not packed to nnz), so packed=False is required here.
        (
            render_colors,
            render_alphas,
            render_normals,
            render_normals_from_depth,
            render_distort,
            _render_median,
            _meta,
        ) = gr.rasterization_2dgs(
            means=means,
            quats=quats_n,
            scales=scales,
            opacities=opacities,
            colors=colors.unsqueeze(0),
            viewmats=vm,
            Ks=Ks_t,
            width=W,
            height=H,
            near_plane=0.005,
            far_plane=10.0,
            packed=False,
            backgrounds=bg_zeros,
            render_mode="RGB+ED",
            distloss=True,
            depth_mode="expected",
        )

        rgb_ren = render_colors[0, ..., :3]
        depth_ren = render_colors[0, ..., 3]
        alpha_ren = render_alphas[0, ..., 0]
        normal_ren = render_normals[0]
        normal_depth = (
            render_normals_from_depth[0]
            if render_normals_from_depth.ndim == 4
            else render_normals_from_depth
        )
        distort_map = render_distort[0, ..., 0]

        m_clean = masks_t[idx]
        m_clean_f = masks_f_all[idx]
        occ_hand = occ_t[idx]
        d_raw = raw_depths_t[idx]
        d_gt = clean_depths_t[idx]

        # Rigid foreground occluder + hand occlusion guard
        rigid_occ = bg_dvalid_all[idx] & (d_raw < (depth_ren.detach() - 0.015))
        w_eval = ~(occ_hand | rigid_occ)
        w_roi_f = (w_eval & roi_t[idx]).float()
        w_outer_f = (w_eval & (~roi_t[idx])).float()
        w_fg = (w_eval & m_clean).float()
        w_depth = (w_eval & m_and_dvalid_all[idx]).float()

        rgb_target = rgb_targets_all[idx]
        w_roi_sum = w_roi_f.sum().clamp(min=1.0)
        w_outer_sum = w_outer_f.sum().clamp(min=1.0)
        w_fg_sum = w_fg.sum().clamp(min=1.0)
        w_depth_sum = w_depth.sum().clamp(min=1.0)

        loss_l1_rgb = (torch.abs(rgb_ren - rgb_target) * w_roi_f.unsqueeze(-1)).sum() / (
            3.0 * w_roi_sum
        )
        loss_ssim = 1.0 - _masked_ssim(rgb_ren, rgb_target, w_roi_f)
        loss_alpha = (
            (torch.abs(alpha_ren - m_clean_f) * w_roi_f).sum() / w_roi_sum
            + 0.25 * (alpha_ren * w_outer_f).sum() / w_outer_sum
        )

        d_gt_safe = torch.where(w_depth > 0.5, d_gt, depth_ren.detach())
        loss_depth = (torch.abs(depth_ren - d_gt_safe) * w_depth).sum() / w_depth_sum

        # 仅在有效不透明且法向非退化区域计算法向一致性，避免空洞零法向触发 F.normalize 1e12 梯度爆炸
        w_n = (
            w_fg
            * (alpha_ren.detach() > 0.5).float()
            * (normal_ren.detach().norm(dim=-1) > 1e-4).float()
            * (normal_depth.detach().norm(dim=-1) > 1e-4).float()
        )
        w_n_sum = w_n.sum().clamp(min=1.0)
        n_cos = torch.sum(
            F.normalize(normal_ren, dim=-1, eps=1e-6) * F.normalize(normal_depth, dim=-1, eps=1e-6),
            dim=-1,
        )
        loss_normal = ((1.0 - n_cos).clamp(0.0, 2.0) * w_n).sum() / w_n_sum
        loss_distort = (distort_map * w_fg).sum() / w_fg_sum

        loss = (
            1.0 * loss_l1_rgb
            + 0.2 * loss_ssim
            + 1.0 * loss_alpha
            + 2.0 * loss_depth
            + 0.05 * loss_normal
            + 0.01 * loss_distort
        )

        if refine_poses and step < pose_stop_step and idx != 0:
            loss = loss + 1e-2 * (
                torch.sum(d_rot[idx] ** 2) + torch.sum(d_trans[idx] ** 2)
            )

        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [means, quats, raw_scales, raw_opacities, raw_colors], max_norm=10.0
            )
            optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)
        steps_run = step + 1

        if enable_early_stop and step >= pose_stop_step:
            epoch_loss_acc = epoch_loss_acc + loss.detach()
            epoch_cnt += 1
            if epoch_cnt >= epoch_len:
                cur_epoch_loss = float((epoch_loss_acc / float(epoch_cnt)).item())
                epoch_loss_acc.zero_()
                epoch_cnt = 0
                if step >= min_early_stop_step and prev_epoch_loss is not None and np.isfinite(cur_epoch_loss):
                    rel_improv = (prev_epoch_loss - cur_epoch_loss) / max(abs(prev_epoch_loss), 1e-6)
                    if rel_improv < 1.5e-3:
                        stale_epochs += 1
                        if stale_epochs >= 2:
                            break
                    else:
                        stale_epochs = 0
                prev_epoch_loss = cur_epoch_loss

    _check_cancel(cancel_event)

    # Render denoised expected depth + RGB from trained 2DGS in batched views & fuse TSDF
    with torch.no_grad():
        if refine_poses:
            d_rot_c = d_rot.clamp(-0.05, 0.05)
            d_trans_c = d_trans.clamp(-0.012, 0.012)
            d_rot_c[0] = 0.0
            d_trans_c[0] = 0.0
            viewmats_final = _axis_angle_to_se3(d_rot_c, d_trans_c) @ viewmats_base
        else:
            viewmats_final = viewmats_base

        scales_xy = torch.exp(raw_scales.clamp(min=-9.2, max=max_log_scale))
        scales_final = torch.cat([scales_xy, scales_z], dim=-1)
        opacities_final = torch.sigmoid(raw_opacities)
        colors_final = torch.sigmoid(raw_colors)
        quats_final = F.normalize(quats, dim=-1)

        # Estimate refined object extent from opaque Gaussians
        opaque_sel = opacities_final > 0.25
        pts_final_np = (
            means[opaque_sel].detach().cpu().numpy()
            if int(opaque_sel.sum().item()) >= 50
            else means.detach().cpu().numpy()
        )
        if len(pts_final_np) >= 50:
            est_ext = np.percentile(pts_final_np, 99.0, axis=0) - np.percentile(pts_final_np, 1.0, axis=0)
        else:
            est_ext = pts_final_np.max(axis=0) - pts_final_np.min(axis=0)
        est_diam = float(np.linalg.norm(np.maximum(est_ext, 0.02)))

        voxel_length = adaptive_voxel_resolution(est_diam, requested_res=float(cfg.mesh_resolution))
        sdf_trunc = max(adaptive_sdf_trunc(voxel_length, diameter_m=est_diam), 3.5 * voxel_length)
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        intrinsics = o3d.camera.PinholeCameraIntrinsic(
            W, H, float(K_arr[0, 0]), float(K_arr[1, 1]), float(K_arr[0, 2]), float(K_arr[1, 2])
        )

        viewmats_np = viewmats_final.detach().cpu().numpy().astype(np.float64)
        cam_in_obs_refined = np.linalg.inv(viewmats_np)

        integrated = 0
        render_batch = min(8, M)
        zeros_depth = torch.zeros((render_batch, H, W), device=device, dtype=torch.float32)
        for start in range(0, M, render_batch):
            _check_cancel(cancel_event)
            end = min(M, start + render_batch)
            B = end - start
            render_c, render_a, _, _, _, _, _ = gr.rasterization_2dgs(
                means=means,
                quats=quats_final,
                scales=scales_final,
                opacities=opacities_final,
                colors=colors_final.unsqueeze(0).expand(B, -1, -1).contiguous(),
                viewmats=viewmats_final[start:end],
                Ks=Ks_t.expand(B, -1, -1).contiguous(),
                width=W,
                height=H,
                near_plane=0.005,
                far_plane=10.0,
                packed=False,
                backgrounds=bg_zeros.expand(B, -1).contiguous(),
                render_mode="RGB+ED",
                distloss=False,
                depth_mode="expected",
            )
            rgb_u8_b = (render_c[..., :3].clamp(0.0, 1.0).mul_(255.0)).to(torch.uint8)
            # Keep TSDF depth mode strictly consistent with training supervision (expected depth)
            depth_b = render_c[..., 3]
            alpha_b = render_a[..., 0]
            valid_b = (
                (alpha_b > 0.5)
                & masks_raw_t[start:end]
                & (~occ_t[start:end])
                & torch.isfinite(depth_b)
                & (depth_b >= _DEPTH_MIN_M)
                & (depth_b <= _DEPTH_MAX_M)
            )
            depth_tsdf_b = torch.where(valid_b, depth_b, zeros_depth[:B])
            valid_cnts = valid_b.sum(dim=(1, 2)).cpu().tolist()
            rgb_np_b = rgb_u8_b.cpu().numpy()
            depth_np_b = depth_tsdf_b.cpu().numpy()

            for j in range(B):
                if valid_cnts[j] < 20:
                    continue
                v_idx = start + j
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    o3d.geometry.Image(np.ascontiguousarray(rgb_np_b[j])),
                    o3d.geometry.Image(np.ascontiguousarray(depth_np_b[j])),
                    depth_scale=1.0,
                    depth_trunc=_DEPTH_MAX_M,
                    convert_rgb_to_intensity=False,
                )
                volume.integrate(rgbd, intrinsics, viewmats_np[v_idx])
                integrated += 1

    if integrated == 0:
        raise RuntimeError("2DGS TSDF extraction produced zero valid rendered frames")

    _check_cancel(cancel_event)
    o3d_mesh = volume.extract_triangle_mesh()
    verts = np.asarray(o3d_mesh.vertices, dtype=np.float64)
    faces = np.asarray(o3d_mesh.triangles, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise RuntimeError("2DGS TSDF extraction produced an empty mesh")

    max_faces = int(getattr(cfg, "max_faces", DEFAULT_MF_MAX_FACES))
    mesh_clean, health = postprocess_mesh(
        verts,
        faces,
        max_faces=max_faces,
        taubin_iters=2,
        ensure_watertight=True,
        cancel_event=cancel_event,
    )
    recon_elapsed = float(time.perf_counter() - t_recon_start)

    _check_cancel(cancel_event)
    t_bake_start = time.perf_counter()
    req_tex_res = int(getattr(cfg, "tex_res", DEFAULT_MF_TEX_RES))
    tex_res = adaptive_tex_res(est_diam, req_tex_res) if req_tex_res >= DEFAULT_MF_TEX_RES else req_tex_res
    mesh_textured = bake_uv_texture(
        mesh_clean,
        rgbs_arr,
        depths_arr,
        clean_masks_arr,
        K_arr,
        cam_in_obs_refined,
        occ_masks=occ_masks,
        tex_res=tex_res,
        opt_steps=0,
        cancel_event=cancel_event,
    )
    bake_elapsed = float(time.perf_counter() - t_bake_start)

    reproj_iou = compute_reproj_mask_iou(
        mesh_textured, masks_arr, K_arr, cam_in_obs_refined, occ_masks=occ_masks
    )

    metrics: dict[str, Any] = {
        "recon_method": "2dgs",
        "n_gaussians": int(len(means)),
        "n_steps": int(steps_run),
        "n_components": int(health["n_components"]),
        "is_watertight": bool(health["is_watertight"]),
        "reproj_mask_iou": float(reproj_iou),
        "recon_elapsed_s": recon_elapsed,
        "bake_elapsed_s": bake_elapsed,
        "cam_in_obs_refined": cam_in_obs_refined,
    }
    return mesh_textured, metrics
