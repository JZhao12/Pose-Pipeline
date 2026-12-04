"""Hybrid Model-Free 3D reconstruction: SAM 3D watertight geometry + multi-view real 360° RGB baking."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
import trimesh

from .pose_estimator import (
    _DEPTH_MAX_M,
    _DEPTH_MIN_M,
    _orthogonalize_se3,
)
from .sam3d_reconstructor import is_sam3d_available, reconstruct_single_view
from .texture_baker import (
    _GLCAM_IN_CVCAM,
    _get_glctx,
    _projection_matrix_from_intrinsics_ydown,
    bake_uv_texture,
)
from .tsdf_reconstructor import clean_foreground_depth, compute_reproj_mask_iou
from .types import OnboardingConfig, ReconstructionCancelledError

try:
    from config import DEFAULT_MF_TEX_RES, adaptive_tex_res
except ImportError:
    from src.config import DEFAULT_MF_TEX_RES, adaptive_tex_res

logger = logging.getLogger(__name__)


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ReconstructionCancelledError("Hybrid reconstruction cancelled")


def refine_poses_against_mesh(
    mesh: trimesh.Trimesh,
    depths_kf: np.ndarray,
    masks_kf: np.ndarray,
    K_arr: np.ndarray,
    poses_init: np.ndarray,
    *,
    occ_masks_kf: Optional[np.ndarray] = None,
    anchor_pos: int = 0,
    n_steps: int = 45,
    refine: bool = True,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refine multi-view cam_in_obs against a fixed watertight mesh and score per-view consistency.

    Returns:
        (poses_out, inlier_mask, per_view_iou, per_view_derr_m)
    """
    _check_cancel(cancel_event)
    poses_out = np.asarray(poses_init, dtype=np.float64).copy()
    M, H, W = masks_kf.shape[:3]
    per_view_iou = np.ones(M, dtype=np.float64)
    per_view_derr = np.zeros(M, dtype=np.float64)
    inlier_mask = np.ones(M, dtype=bool)
    if M < 1 or mesh is None or len(mesh.vertices) == 0:
        return poses_out, inlier_mask, per_view_iou, per_view_derr

    diam = float(np.linalg.norm(mesh.extents)) if len(mesh.vertices) > 0 else 0.15
    anchor_pos = int(np.clip(anchor_pos, 0, M - 1))

    try:
        import nvdiffrast.torch as dr
        import torch
        from .gs_reconstructor import _axis_angle_to_se3

        if not torch.cuda.is_available():
            return poses_out, inlier_mask, per_view_iou, per_view_derr
    except Exception:
        return poses_out, inlier_mask, per_view_iou, per_view_derr

    device = torch.device("cuda")
    glctx = _get_glctx(device)

    scale = 0.5 if max(H, W) >= 320 else 1.0
    Hs = max(32, int(round(H * scale))) if scale < 1.0 else H
    Ws = max(32, int(round(W * scale))) if scale < 1.0 else W
    # nvdiffrast requires dimensions divisible by 8
    Hs = max(32, (Hs // 8) * 8)
    Ws = max(32, (Ws // 8) * 8)
    sx, sy = float(Ws) / float(W), float(Hs) / float(H)
    K_s = np.asarray(K_arr, dtype=np.float32).reshape(3, 3).copy()
    K_s[0, 0] *= sx
    K_s[0, 2] *= sx
    K_s[1, 1] *= sy
    K_s[1, 2] *= sy

    # Clean depths and downsample targets once
    masks_s = np.zeros((M, Hs, Ws), dtype=np.float32)
    occ_s = np.zeros((M, Hs, Ws), dtype=np.float32)
    depths_s = np.zeros((M, Hs, Ws), dtype=np.float32)
    for i in range(M):
        m_b = masks_kf[i] > 0
        occ_b = (occ_masks_kf[i] > 0) if occ_masks_kf is not None else None
        d_clean, _ = clean_foreground_depth(depths_kf[i], m_b, occ_mask=occ_b)
        masks_s[i] = cv2.resize(m_b.astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_LINEAR)
        depths_s[i] = cv2.resize(d_clean.astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_NEAREST)
        if occ_b is not None:
            occ_s[i] = cv2.resize(occ_b.astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_NEAREST)

    verts_t = torch.as_tensor(np.asarray(mesh.vertices, dtype=np.float32), device=device).contiguous()
    faces_t = torch.as_tensor(np.asarray(mesh.faces, dtype=np.int32), device=device).contiguous()
    ones_v = torch.ones((verts_t.shape[0], 1), dtype=torch.float32, device=device)
    verts_h = torch.cat([verts_t, ones_v], dim=-1)  # (V, 4)

    proj_np = _projection_matrix_from_intrinsics_ydown(K_s, Hs, Ws, znear=0.01, zfar=10.0)
    proj_t = torch.as_tensor(proj_np, dtype=torch.float32, device=device)
    gl_in_cv = torch.as_tensor(_GLCAM_IN_CVCAM, dtype=torch.float32, device=device)

    ob_in_cams_init = np.stack([np.linalg.inv(_orthogonalize_se3(poses_out[i])) for i in range(M)], axis=0).astype(np.float32)
    ob_init_t = torch.as_tensor(ob_in_cams_init, dtype=torch.float32, device=device)

    m_gt_t = torch.as_tensor(masks_s, dtype=torch.float32, device=device)
    unocc_t = (torch.as_tensor(occ_s, dtype=torch.float32, device=device) < 0.5).float()
    d_gt_t = torch.as_tensor(depths_s, dtype=torch.float32, device=device)
    d_valid_t = torch.isfinite(d_gt_t) & (d_gt_t >= _DEPTH_MIN_M) & (d_gt_t <= _DEPTH_MAX_M) & (m_gt_t > 0.5) & (unocc_t > 0.5)

    def _render_batch(ob_mats: torch.Tensor):
        # ob_mats: (M, 4, 4) CV cam
        v_cam = torch.einsum("mij,vj->mvi", ob_mats[:, :3, :], verts_h)  # (M, V, 3)
        z_cam = v_cam[..., 2:3].contiguous()
        v_cam_h = torch.cat([v_cam, torch.ones_like(z_cam)], dim=-1)
        v_gl = torch.einsum("ij,mvj->mvi", gl_in_cv, v_cam_h)
        v_clip = torch.einsum("ij,mvj->mvi", proj_t, v_gl).contiguous()
        rast, _ = dr.rasterize(glctx, v_clip, faces_t, resolution=[Hs, Ws])
        sil_hard = (rast[..., 3:4] > 0).float()
        sil_soft = dr.antialias(sil_hard, rast, v_clip, faces_t)[..., 0]
        ren_z, _ = dr.interpolate(z_cam, rast, faces_t)
        # nvdiffrast outputs row-0 at bottom (OpenGL NDC y-up); flip H axis to image y-down
        return (
            torch.flip(sil_soft, dims=[1]),
            torch.flip(ren_z[..., 0], dims=[1]),
            torch.flip(rast[..., 3] > 0, dims=[1]),
        )

    def _apply_pose_delta(dr_v: torch.Tensor, dt_v: torch.Tensor) -> torch.Tensor:
        # Decoupled in-place object-centered rotation + camera-frame translation
        delta_se3 = _axis_angle_to_se3(dr_v, torch.zeros_like(dt_v))
        ob_cur = ob_init_t.clone()
        ob_cur[:, :3, :3] = torch.bmm(ob_init_t[:, :3, :3], delta_se3[:, :3, :3])
        ob_cur[:, :3, 3] = ob_init_t[:, :3, 3] + dt_v
        return ob_cur

    def _per_view_loss(sil_soft: torch.Tensor, ren_z: torch.Tensor, ren_fg: torch.Tensor) -> torch.Tensor:
        fg_eff = m_gt_t * unocc_t
        ren_eff = sil_soft * unocc_t
        inter = (fg_eff * ren_eff).sum(dim=(1, 2))
        denom = fg_eff.sum(dim=(1, 2)) + ren_eff.sum(dim=(1, 2)) + 1e-5
        loss_dice_v = 1.0 - (2.0 * inter / denom)

        fg_union = ((fg_eff > 0.5) | ren_fg).float() * unocc_t
        loss_sil_l1_v = (torch.abs(ren_eff - fg_eff) * fg_union).sum(dim=(1, 2)) / fg_union.sum(
            dim=(1, 2)
        ).clamp(min=1.0)

        d_ok = d_valid_t & ren_fg
        diff_d = torch.abs(ren_z - d_gt_t)
        huber_d = torch.where(diff_d < 0.015, 0.5 * (diff_d ** 2) / 0.015, diff_d - 0.0075)
        d_ok_f = d_ok.float()
        d_cnt = d_ok_f.sum(dim=(1, 2))
        loss_depth_v = torch.where(
            d_cnt > 0.5,
            (huber_d * d_ok_f).sum(dim=(1, 2)) / d_cnt.clamp(min=1.0) / max(diam, 0.05),
            torch.zeros_like(loss_dice_v),
        )
        return 1.0 * loss_dice_v + 0.5 * loss_sil_l1_v + 1.8 * loss_depth_v

    if refine and M >= 2 and int(n_steps) > 0:
        d_rot = torch.zeros((M, 3), dtype=torch.float32, device=device, requires_grad=True)
        d_trans = torch.zeros((M, 3), dtype=torch.float32, device=device, requires_grad=True)
        # Anchor view stays fixed to preserve exact SAM 3D Sim(3) alignment
        free_mask = torch.ones((M, 1), dtype=torch.float32, device=device)
        free_mask[anchor_pos, 0] = 0.0
        opt = torch.optim.Adam([d_rot, d_trans], lr=0.015)
        max_dt = max(0.05, 0.45 * diam)
        best_loss_v = torch.full((M,), float("inf"), dtype=torch.float32, device=device)
        best_ob = ob_init_t.detach().clone()

        for step in range(int(n_steps)):
            if step % 10 == 0:
                _check_cancel(cancel_event)
            opt.zero_grad(set_to_none=True)
            dr_eff = torch.clamp(d_rot * free_mask, -0.45, 0.45)
            dt_eff = torch.clamp(d_trans * free_mask, -max_dt, max_dt)
            ob_cur = _apply_pose_delta(dr_eff, dt_eff)
            sil_soft, ren_z, ren_fg = _render_batch(ob_cur)

            loss_v = _per_view_loss(sil_soft, ren_z, ren_fg)
            with torch.no_grad():
                improved = torch.isfinite(loss_v) & (loss_v < best_loss_v)
                if bool(torch.any(improved)):
                    best_loss_v = torch.where(improved, loss_v.detach(), best_loss_v)
                    best_ob = torch.where(improved[:, None, None], ob_cur.detach(), best_ob)

            loss = (loss_v * free_mask[:, 0]).sum()
            if step < int(n_steps) - 1:
                loss.backward()
                opt.step()

        # Evaluate final post-step state using the exact same per-view composite loss
        with torch.no_grad():
            dr_eff = torch.clamp(d_rot * free_mask, -0.45, 0.45)
            dt_eff = torch.clamp(d_trans * free_mask, -max_dt, max_dt)
            ob_final = _apply_pose_delta(dr_eff, dt_eff)
            sil_f, ren_zf, ren_fgf = _render_batch(ob_final)
            loss_f = _per_view_loss(sil_f, ren_zf, ren_fgf)
            improved = torch.isfinite(loss_f) & (loss_f < best_loss_v)
            if bool(torch.any(improved)):
                best_ob = torch.where(improved[:, None, None], ob_final.detach(), best_ob)
        ob_eval_t = best_ob
    else:
        ob_eval_t = ob_init_t

    # Final per-view verification on refined poses
    with torch.no_grad():
        _, ren_z_ev, ren_fg_ev = _render_batch(ob_eval_t)
        m_gt_b = (m_gt_t > 0.5) & (unocc_t > 0.5)
        ren_b = ren_fg_ev & (unocc_t > 0.5)
        ob_eval_np = ob_eval_t.cpu().numpy().astype(np.float64)
        for i in range(M):
            inter_i = float((m_gt_b[i] & ren_b[i]).sum().item())
            union_i = float((m_gt_b[i] | ren_b[i]).sum().item())
            per_view_iou[i] = inter_i / max(union_i, 1.0)
            ok_i = d_valid_t[i] & ren_fg_ev[i]
            if int(ok_i.sum().item()) >= 12:
                per_view_derr[i] = float(torch.median(torch.abs(ren_z_ev[i][ok_i] - d_gt_t[i][ok_i])).item())
            else:
                per_view_derr[i] = 0.0
            poses_out[i] = _orthogonalize_se3(np.linalg.inv(ob_eval_np[i]))

    max_derr = max(0.030, 0.22 * diam)
    for i in range(M):
        if i == anchor_pos:
            inlier_mask[i] = True
        else:
            inlier_mask[i] = bool(per_view_iou[i] >= 0.50 and per_view_derr[i] <= max_derr)

    return poses_out, inlier_mask, per_view_iou, per_view_derr


def refine_mesh_geometry_multiview(
    mesh: trimesh.Trimesh,
    depths_kf: np.ndarray,
    masks_kf: np.ndarray,
    K_arr: np.ndarray,
    poses_kf: np.ndarray,
    *,
    occ_masks_kf: Optional[np.ndarray] = None,
    n_scale_steps: int = 18,
    n_deform_steps: int = 24,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Lightweight multi-view GPU differentiable geometry refinement on fixed watertight topology.

    Stage A optimizes global anisotropic 3-axis scale + small centroid shift (fixing single-view
    aspect-ratio / back-thickness errors); Stage B optimizes small Laplacian-regularized vertex
    displacements strictly clamped to <= 4.5% of object diameter. Uses welded topology so UV seams
    never crack, then maps smooth displacements back onto the UV-split mesh. Only commits when
    silhouette + depth consistency improves monotonically.
    """
    _check_cancel(cancel_event)
    info: dict[str, Any] = {"geom_refined": False, "geom_refine_s": 0.0}
    M, H, W = masks_kf.shape[:3]
    if M < 4 or mesh is None or len(mesh.vertices) < 8 or len(mesh.faces) < 4:
        return mesh, info

    t0 = time.perf_counter()
    try:
        import nvdiffrast.torch as dr
        import torch

        if not torch.cuda.is_available():
            return mesh, info
    except Exception:
        return mesh, info

    v_uv = np.asarray(mesh.vertices, dtype=np.float64)
    f_uv = np.asarray(mesh.faces, dtype=np.int64)
    if not np.all(np.isfinite(v_uv)):
        return mesh, info
    diam = max(float(np.linalg.norm(mesh.extents)), 0.03)
    centroid_init = 0.5 * (v_uv.min(axis=0) + v_uv.max(axis=0))

    # Measure 3D view angular coverage from camera centers in object frame:
    # on narrow single-hemisphere captures (e.g. YCB-V <150° span), unseen back thickness is
    # unconstrained by silhouettes, so restrict Stage A to tight isotropic scale and small Stage B clamp.
    cam_vecs = np.asarray(poses_kf, dtype=np.float64)[:, :3, 3] - centroid_init[None, :]
    cam_norms = np.linalg.norm(cam_vecs, axis=1, keepdims=True)
    valid_cv = (cam_norms[:, 0] > 1e-4) & np.all(np.isfinite(cam_vecs), axis=1)
    max_view_angle_deg = 0.0
    if int(valid_cv.sum()) >= 2:
        u_dirs = cam_vecs[valid_cv] / cam_norms[valid_cv]
        cos_mat = np.clip(u_dirs @ u_dirs.T, -1.0, 1.0)
        max_view_angle_deg = float(np.rad2deg(np.arccos(float(cos_mat.min()))))
    full_360_coverage = max_view_angle_deg >= 145.0

    # Build welded vertex mapping so UV seams deform identically without cracking
    quant = np.round((v_uv - centroid_init[None, :]) * 1e5).astype(np.int64)
    _, uniq_idx, inv_map = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    v_w0 = v_uv[uniq_idx].astype(np.float32)  # (Vw, 3)
    f_w = inv_map[f_uv].astype(np.int32)  # (F, 3)
    Vw = len(v_w0)
    if Vw < 8 or Vw > 40000:
        return mesh, info

    # Build unique undirected edge list for fast GPU Laplacian & edge-length preservation
    e01 = f_w[:, [0, 1]]
    e12 = f_w[:, [1, 2]]
    e20 = f_w[:, [2, 0]]
    edges_raw = np.concatenate([e01, e12, e20], axis=0)
    edges_sorted = np.sort(edges_raw, axis=1)
    edges_uniq = np.unique(edges_sorted, axis=0)
    valid_e = edges_uniq[:, 0] != edges_uniq[:, 1]
    edges_uniq = edges_uniq[valid_e]
    if len(edges_uniq) < 4:
        return mesh, info

    # Subsample up to 20 well-distributed views for fast (<1.8s) GPU optimization
    if M > 20:
        sub_idxs = np.linspace(0, M - 1, 20).round().astype(int)
        sub_idxs = np.unique(sub_idxs)
    else:
        sub_idxs = np.arange(M, dtype=int)
    Ms = len(sub_idxs)

    device = torch.device("cuda")
    glctx = _get_glctx(device)

    scale = 0.5 if max(H, W) >= 320 else 1.0
    Hs = max(32, (int(round(H * scale)) // 8) * 8) if scale < 1.0 else max(32, (H // 8) * 8)
    Ws = max(32, (int(round(W * scale)) // 8) * 8) if scale < 1.0 else max(32, (W // 8) * 8)
    sx, sy = float(Ws) / float(W), float(Hs) / float(H)
    K_s = np.asarray(K_arr, dtype=np.float32).reshape(3, 3).copy()
    K_s[0, 0] *= sx
    K_s[0, 2] *= sx
    K_s[1, 1] *= sy
    K_s[1, 2] *= sy

    masks_s = np.zeros((Ms, Hs, Ws), dtype=np.float32)
    occ_s = np.zeros((Ms, Hs, Ws), dtype=np.float32)
    depths_s = np.zeros((Ms, Hs, Ws), dtype=np.float32)
    ob_in_cams_np = np.zeros((Ms, 4, 4), dtype=np.float32)
    for k, i in enumerate(sub_idxs):
        m_b = masks_kf[i] > 0
        occ_b = (occ_masks_kf[i] > 0) if occ_masks_kf is not None else None
        d_clean, _ = clean_foreground_depth(depths_kf[i], m_b, occ_mask=occ_b)
        masks_s[k] = cv2.resize(m_b.astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_LINEAR)
        depths_s[k] = cv2.resize(d_clean.astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_NEAREST)
        if occ_b is not None:
            occ_s[k] = cv2.resize(occ_b.astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_NEAREST)
        ob_in_cams_np[k] = np.linalg.inv(_orthogonalize_se3(poses_kf[i])).astype(np.float32)

    v_w0_t = torch.as_tensor(v_w0, dtype=torch.float32, device=device)
    c0_t = torch.as_tensor(centroid_init.astype(np.float32), dtype=torch.float32, device=device)
    v_rel0 = v_w0_t - c0_t.unsqueeze(0)
    faces_t = torch.as_tensor(f_w, dtype=torch.int32, device=device).contiguous()
    ob_t = torch.as_tensor(ob_in_cams_np, dtype=torch.float32, device=device)
    proj_np = _projection_matrix_from_intrinsics_ydown(K_s, Hs, Ws, znear=0.01, zfar=10.0)
    proj_gl_t = torch.as_tensor(proj_np @ _GLCAM_IN_CVCAM, dtype=torch.float32, device=device)

    m_gt_t = torch.as_tensor(masks_s, dtype=torch.float32, device=device)
    unocc_t = (torch.as_tensor(occ_s, dtype=torch.float32, device=device) < 0.5).float()
    d_gt_t = torch.as_tensor(depths_s, dtype=torch.float32, device=device)
    d_valid_t = (
        torch.isfinite(d_gt_t)
        & (d_gt_t >= _DEPTH_MIN_M)
        & (d_gt_t <= _DEPTH_MAX_M)
        & (m_gt_t > 0.5)
        & (unocc_t > 0.5)
    )
    fg_eff = m_gt_t * unocc_t
    fg_eff_sum = fg_eff.sum(dim=(1, 2))
    m_gt_b = (m_gt_t > 0.5) & (unocc_t > 0.5)

    # Precompute undirected edge indices and vertex degrees for fast vectorized Laplacian smoothing
    ei_t = torch.as_tensor(edges_uniq[:, 0], dtype=torch.long, device=device)
    ej_t = torch.as_tensor(edges_uniq[:, 1], dtype=torch.long, device=device)
    deg_t = torch.zeros((Vw,), dtype=torch.float32, device=device)
    ones_e = torch.ones((len(edges_uniq),), dtype=torch.float32, device=device)
    deg_t.index_add_(0, ei_t, ones_e)
    deg_t.index_add_(0, ej_t, ones_e)
    deg_safe = deg_t.clamp(min=1.0).unsqueeze(-1)
    ones_v = torch.ones((Vw, 1), dtype=torch.float32, device=device)

    def _laplacian(pts: torch.Tensor) -> torch.Tensor:
        nbr_sum = torch.zeros_like(pts)
        nbr_sum.index_add_(0, ei_t, pts[ej_t])
        nbr_sum.index_add_(0, ej_t, pts[ei_t])
        return pts - nbr_sum / deg_safe

    def _render_and_eval(verts_w: torch.Tensor):
        v_h = torch.cat([verts_w, ones_v], dim=-1)
        v_cam = torch.einsum("mij,vj->mvi", ob_t[:, :3, :], v_h)
        z_cam = v_cam[..., 2:3].contiguous()
        v_cam_h = torch.cat([v_cam, torch.ones_like(z_cam)], dim=-1)
        v_clip = torch.einsum("ij,mvj->mvi", proj_gl_t, v_cam_h).contiguous()
        rast, _ = dr.rasterize(glctx, v_clip, faces_t, resolution=[Hs, Ws])
        sil_hard = (rast[..., 3:4] > 0).float()
        sil_soft = torch.flip(dr.antialias(sil_hard, rast, v_clip, faces_t)[..., 0], dims=[1])
        ren_z_raw, _ = dr.interpolate(z_cam, rast, faces_t)
        ren_z = torch.flip(ren_z_raw[..., 0], dims=[1])
        ren_fg = torch.flip(rast[..., 3] > 0, dims=[1])

        ren_eff = sil_soft * unocc_t
        inter = (fg_eff * ren_eff).sum(dim=(1, 2))
        denom = fg_eff_sum + ren_eff.sum(dim=(1, 2)) + 1e-5
        loss_dice = (1.0 - 2.0 * inter / denom).mean()

        fg_union = ((fg_eff > 0.5) | ren_fg).float() * unocc_t
        loss_sil_l1 = (torch.abs(ren_eff - fg_eff) * fg_union).sum() / fg_union.sum().clamp(min=1.0)

        d_ok = d_valid_t & ren_fg
        n_d_ok = int(d_ok.sum().item())
        if n_d_ok >= 16:
            diff_d = torch.abs(ren_z[d_ok] - d_gt_t[d_ok])
            huber_d = torch.where(diff_d < 0.012, 0.5 * (diff_d ** 2) / 0.012, diff_d - 0.006)
            loss_depth = huber_d.mean() / max(diam, 0.05)
            d_med_m = float(torch.median(diff_d).item())
        else:
            loss_depth = torch.tensor(1.0, device=device)
            d_med_m = float("inf")

        with torch.no_grad():
            ren_b = ren_fg & (unocc_t > 0.5)
            inter_h = (m_gt_b & ren_b).float().sum(dim=(1, 2))
            union_h = (m_gt_b | ren_b).float().sum(dim=(1, 2)).clamp(min=1.0)
            mean_iou = float((inter_h / union_h).mean().item())

        data_loss = 1.0 * loss_dice + 0.5 * loss_sil_l1 + 2.4 * loss_depth
        return data_loss, mean_iou, d_med_m, n_d_ok

    def _face_normals_t(verts_w: torch.Tensor) -> torch.Tensor:
        v0 = verts_w[faces_t[:, 0].long()]
        v1 = verts_w[faces_t[:, 1].long()]
        v2 = verts_w[faces_t[:, 2].long()]
        fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
        return fn / fn.norm(dim=-1, keepdim=True).clamp(min=1e-9)

    with torch.no_grad():
        init_data_loss_t, init_iou, init_derr, init_n_dok = _render_and_eval(v_w0_t)
        init_data_loss = float(init_data_loss_t.item())
        init_fnorms = _face_normals_t(v_w0_t)

    derr_tol_m = 0.0005  # strictly guard against depth degradation (<= 0.5mm tolerance)
    min_dok_req = int(0.70 * init_n_dok)

    def _is_valid_improvement(dl_v: float, cur_iou: float, cur_derr: float, cur_dok: int, cur_best_dl: float, verts_cand: Optional[torch.Tensor] = None) -> bool:
        if not (np.isfinite(dl_v) and np.isfinite(cur_derr)):
            return False
        if dl_v >= cur_best_dl or cur_iou < init_iou - 0.01 or cur_dok < min_dok_req:
            return False
        if np.isfinite(init_derr) and cur_derr > init_derr + derr_tol_m:
            return False
        if verts_cand is not None:
            with torch.no_grad():
                fn_c = _face_normals_t(verts_cand)
                flip_ratio = float(((fn_c * init_fnorms).sum(dim=-1) < 0.0).float().mean().item())
                if flip_ratio > 0.02:
                    return False
        return True

    best_data_loss = init_data_loss
    best_iou = init_iou
    best_derr = init_derr
    best_verts_w = v_w0_t.detach().clone()

    # Stage A: Global 3-axis scale (full 360° coverage) or tight isotropic scale (narrow-arc views) + small centroid shift
    if int(n_scale_steps) > 0:
        if full_360_coverage:
            log_scale = torch.zeros((3,), dtype=torch.float32, device=device, requires_grad=True)
            s_clamp = 0.20
        else:
            log_scale = torch.zeros((1,), dtype=torch.float32, device=device, requires_grad=True)
            s_clamp = 0.05
        d_center = torch.zeros((3,), dtype=torch.float32, device=device, requires_grad=True)
        opt_a = torch.optim.Adam([{"params": [log_scale], "lr": 0.018}, {"params": [d_center], "lr": 0.004 * diam}])
        max_dc = (0.05 if full_360_coverage else 0.02) * diam
        for step in range(int(n_scale_steps)):
            if step % 6 == 0:
                _check_cancel(cancel_event)
            opt_a.zero_grad(set_to_none=True)
            s_cur = torch.exp(torch.clamp(log_scale, -s_clamp, s_clamp))
            dc_cur = torch.clamp(d_center, -max_dc, max_dc)
            v_cur = c0_t.unsqueeze(0) + dc_cur.unsqueeze(0) + v_rel0 * s_cur.unsqueeze(0)
            data_loss, cur_iou, cur_derr, cur_dok = _render_and_eval(v_cur)
            reg_a = 0.08 * (log_scale ** 2).mean()
            loss_a = data_loss + reg_a
            dl_v = float(data_loss.item())
            if _is_valid_improvement(dl_v, cur_iou, cur_derr, cur_dok, best_data_loss):
                best_data_loss = dl_v
                best_iou = cur_iou
                best_derr = cur_derr
                best_verts_w = v_cur.detach().clone()
            if step < int(n_scale_steps) - 1:
                loss_a.backward()
                opt_a.step()

    v_stage_a = best_verts_w.detach().clone()
    edge_len_ref = torch.norm(v_stage_a[ei_t] - v_stage_a[ej_t], dim=-1).detach().clamp(min=1e-5)

    # Stage B: Smooth Laplacian-regularized vertex offsets (tightly clamped on narrow-arc views to protect unseen backs)
    if int(n_deform_steps) > 0:
        dv = torch.zeros((Vw, 3), dtype=torch.float32, device=device, requires_grad=True)
        opt_b = torch.optim.Adam([dv], lr=0.004 * diam)
        max_dv = (0.035 if full_360_coverage else 0.015) * diam
        for step in range(int(n_deform_steps)):
            if step % 8 == 0:
                _check_cancel(cancel_event)
            opt_b.zero_grad(set_to_none=True)
            dv_eff = torch.clamp(dv, -max_dv, max_dv)
            v_cur = v_stage_a + dv_eff
            data_loss, cur_iou, cur_derr, cur_dok = _render_and_eval(v_cur)
            lap_dv = _laplacian(dv_eff)
            loss_lap = (lap_dv ** 2).sum(dim=-1).mean() / (diam * diam)
            edge_cur = torch.norm(v_cur[ei_t] - v_cur[ej_t], dim=-1)
            loss_edge = (((edge_cur - edge_len_ref) / edge_len_ref) ** 2).mean()
            loss_prior = (dv_eff ** 2).sum(dim=-1).mean() / (diam * diam)
            loss_b = data_loss + 80.0 * loss_lap + 0.6 * loss_edge + 1.5 * loss_prior
            dl_v = float(data_loss.item())
            if _is_valid_improvement(dl_v, cur_iou, cur_derr, cur_dok, best_data_loss, verts_cand=v_cur):
                best_data_loss = dl_v
                best_iou = cur_iou
                best_derr = cur_derr
                best_verts_w = v_cur.detach().clone()
            if step < int(n_deform_steps) - 1:
                loss_b.backward()
                opt_b.step()

    elapsed = float(time.perf_counter() - t0)
    improved = (
        best_data_loss < init_data_loss - 0.005
        and best_iou >= init_iou - 0.01
        and (not np.isfinite(init_derr) or best_derr <= init_derr + derr_tol_m)
    )
    info.update(
        {
            "geom_refined": bool(improved),
            "geom_refine_s": elapsed,
            "geom_iou_init": float(init_iou),
            "geom_iou_final": float(best_iou),
            "geom_derr_init_mm": float(init_derr * 1000.0),
            "geom_derr_final_mm": float(best_derr * 1000.0),
        }
    )
    if not improved:
        return mesh, info

    best_w_np = best_verts_w.cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(best_w_np)):
        info["geom_refined"] = False
        return mesh, info

    # Map welded vertex displacement back to UV-split mesh cleanly (preserves exact UV seams & atlas)
    delta_w = best_w_np - v_w0.astype(np.float64)
    new_v_uv = (v_uv + delta_w[inv_map]).astype(np.float32)
    mesh_out = mesh.copy()
    mesh_out.vertices = new_v_uv
    logger.info(
        "sam3d_hybrid geom refine: IoU %.3f->%.3f, derr %.1f->%.1fmm (%.2fs)",
        init_iou,
        best_iou,
        init_derr * 1000.0,
        best_derr * 1000.0,
        elapsed,
    )
    return mesh_out, info


def reconstruct_sam3d_hybrid(
    rgbs_kf: np.ndarray,
    depths_kf: np.ndarray,
    masks_kf: np.ndarray,
    K_arr: np.ndarray,
    poses_kf: np.ndarray,
    cfg: OnboardingConfig,
    *,
    occ_masks_kf: Optional[np.ndarray] = None,
    anchor_pos: int = 0,
    poses_provided: bool = False,
    sam3d_mesh_override: Optional[trimesh.Trimesh] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Hybrid reconstruction: SAM 3D watertight metric mesh + refined multi-view real 360° RGB baking."""
    _check_cancel(cancel_event)
    if sam3d_mesh_override is None and not is_sam3d_available():
        raise RuntimeError(
            "recon_method='sam3d_hybrid' requires sam-3d-objects to be installed and configured."
        )

    M = len(rgbs_kf)
    anchor_pos = int(np.clip(anchor_pos, 0, M - 1))
    t_start = time.perf_counter()

    # Step 1: Reconstruct watertight metric geometry prior from the cleanest anchor view via SAM 3D
    s3d_cfg = OnboardingConfig(
        max_onboarding_frames=1,
        num_keyframes=1,
        n_step=int(cfg.n_step),
        mesh_resolution=float(cfg.mesh_resolution),
        enable_hand_occlusion_filter=bool(cfg.enable_hand_occlusion_filter),
        recon_method="sam3d",
        tex_res=int(cfg.tex_res),
        max_faces=int(cfg.max_faces),
    )
    occ_anchor = occ_masks_kf[anchor_pos] if occ_masks_kf is not None else None
    mesh_sam3d, cam_single, s3d_metrics = reconstruct_single_view(
        rgbs_kf[anchor_pos],
        depths_kf[anchor_pos],
        masks_kf[anchor_pos] > 0,
        K_arr,
        s3d_cfg,
        occ_mask=occ_anchor,
        sam3d_mesh_override=sam3d_mesh_override,
        cancel_event=cancel_event,
    )
    _check_cancel(cancel_event)

    # Step 2: Transform multi-view poses into SAM 3D's watertight object frame
    T_cam_anchor = _orthogonalize_se3(cam_single[0])
    T_kf_anchor = _orthogonalize_se3(poses_kf[anchor_pos])
    T_mv_to_sam3d = T_cam_anchor @ np.linalg.inv(T_kf_anchor)
    poses_aligned = np.stack(
        [_orthogonalize_se3(T_mv_to_sam3d @ _orthogonalize_se3(poses_kf[i])) for i in range(M)],
        axis=0,
    )

    # Step 3: Refine estimated multi-view poses against fixed watertight geometry & filter drifted views
    t_ref0 = time.perf_counter()
    do_refine = (not poses_provided) and bool(getattr(cfg, "refine_poses_render", True)) and M >= 2
    poses_refined, inlier_mask, view_ious, view_derrs = refine_poses_against_mesh(
        mesh_sam3d,
        depths_kf,
        masks_kf,
        K_arr,
        poses_aligned,
        occ_masks_kf=occ_masks_kf,
        anchor_pos=anchor_pos,
        n_steps=45,
        refine=do_refine,
        cancel_event=cancel_event,
    )
    refine_elapsed = float(time.perf_counter() - t_ref0)
    _check_cancel(cancel_event)

    # Step 3.5: Lightweight multi-view differentiable geometry refinement (fixes single-view back-thickness/aspect prior)
    inlier_idxs = np.flatnonzero(inlier_mask)
    if len(inlier_idxs) == 0:
        inlier_idxs = np.array([anchor_pos], dtype=np.int64)
    occ_inliers = occ_masks_kf[inlier_idxs] if occ_masks_kf is not None else None
    mesh_geom = mesh_sam3d
    geom_info: dict[str, Any] = {"geom_refined": False, "geom_refine_s": 0.0}
    if len(inlier_idxs) >= 4 and bool(getattr(cfg, "refine_poses_render", True)):
        mesh_geom, geom_info = refine_mesh_geometry_multiview(
            mesh_sam3d,
            depths_kf[inlier_idxs],
            masks_kf[inlier_idxs],
            K_arr,
            poses_refined[inlier_idxs],
            occ_masks_kf=occ_inliers,
            cancel_event=cancel_event,
        )
    _check_cancel(cancel_event)

    # Step 4: Bake multi-view real 360° RGB onto SAM 3D's existing UV layout, seamlessly preserving SAM 3D prior for blind spots
    t_bake0 = time.perf_counter()
    diam_m = float(np.linalg.norm(mesh_geom.extents))
    tex_res = adaptive_tex_res(diam_m, default_res=int(getattr(cfg, "tex_res", DEFAULT_MF_TEX_RES)))
    mesh_hybrid = bake_uv_texture(
        mesh_geom,
        rgbs_kf[inlier_idxs],
        depths_kf[inlier_idxs],
        masks_kf[inlier_idxs],
        K_arr,
        poses_refined[inlier_idxs],
        occ_masks=occ_inliers,
        tex_res=tex_res,
        depth_tol=0.015,
        min_cos_theta=0.25,
        reuse_existing_uv=True,
        blend_with_prior=True,
        cancel_event=cancel_event,
    )
    bake_elapsed = float(time.perf_counter() - t_bake0)

    # If external cam_in_obs was provided (e.g. GT pose eval), map mesh & poses back to external coordinate frame
    if poses_provided:
        T_back = T_kf_anchor @ np.linalg.inv(T_cam_anchor)
        mesh_hybrid = mesh_hybrid.copy()
        mesh_hybrid.apply_transform(T_back)
        poses_final = np.stack(
            [_orthogonalize_se3(T_back @ poses_refined[i]) for i in range(M)],
            axis=0,
        )
    else:
        poses_final = poses_refined

    reproj_iou = compute_reproj_mask_iou(
        mesh_hybrid, masks_kf[inlier_idxs] > 0, K_arr, poses_final[inlier_idxs], occ_masks=occ_inliers
    )
    logger.info(
        "sam3d_hybrid: anchor=%d/%d, baked=%d/%d views (mean_iou=%.3f, mean_derr=%.1fmm, reproj_iou=%.3f, refine=%.2fs, bake=%.2fs)",
        int(anchor_pos),
        int(M),
        int(len(inlier_idxs)),
        int(M),
        float(np.mean(view_ious[inlier_idxs])),
        float(np.mean(view_derrs[inlier_idxs])) * 1000.0,
        float(reproj_iou),
        refine_elapsed,
        bake_elapsed,
    )
    metrics: dict[str, Any] = {
        **s3d_metrics,
        **geom_info,
        "recon_method": "sam3d_hybrid",
        "hybrid_anchor_pos": int(anchor_pos),
        "hybrid_n_views_total": int(M),
        "hybrid_n_views_baked": int(len(inlier_idxs)),
        "hybrid_mean_view_iou": float(np.mean(view_ious[inlier_idxs])),
        "hybrid_mean_view_derr_m": float(np.mean(view_derrs[inlier_idxs])),
        "hybrid_pose_refine_s": refine_elapsed,
        "reproj_mask_iou": float(reproj_iou),
        "recon_elapsed_s": float(time.perf_counter() - t_start - bake_elapsed),
        "bake_elapsed_s": bake_elapsed,
        "cam_in_obs_refined": poses_final,
    }
    return mesh_hybrid, metrics
