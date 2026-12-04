"""GPU UV texture baking for reconstructed meshes using xatlas + nvdiffrast."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image
import trimesh

from .types import ReconstructionCancelledError

logger = logging.getLogger(__name__)

_DEPTH_MIN_M = 0.03
_DEPTH_MAX_M = 5.0

_GLCTX_TLS = threading.local()


def _get_glctx(device: Any = None) -> Any:
    """Return a thread-local cached nvdiffrast RasterizeCudaContext for the requested CUDA device.

    RasterizeCudaContext holds mutable internal CUDA scratch buffers, so isolating caches
    per thread prevents cross-thread workspace races while preserving context reuse on each thread.
    """
    import nvdiffrast.torch as dr
    import torch

    dev = torch.device("cuda") if device is None else torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cache = getattr(_GLCTX_TLS, "cache", None)
    if cache is None:
        cache = {}
        _GLCTX_TLS.cache = cache
    ctx = cache.get(idx)
    if ctx is None:
        ctx = dr.RasterizeCudaContext(device=dev)
        cache[idx] = ctx
    return ctx

_GLCAM_IN_CVCAM = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ReconstructionCancelledError("Texture baking cancelled")


def _projection_matrix_from_intrinsics_ydown(
    K: np.ndarray, height: int, width: int, znear: float, zfar: float
) -> np.ndarray:
    """Match FoundationPose/Utils.py projection_matrix_from_intrinsics(..., window_coords='y_down')."""
    w = float(width)
    h = float(height)
    nc = float(znear)
    fc = float(zfar)
    depth = fc - nc
    q = -(fc + nc) / depth
    qn = -2.0 * (fc * nc) / depth
    return np.array(
        [
            [2.0 * K[0, 0] / w, -2.0 * K[0, 1] / w, (-2.0 * K[0, 2] + w) / w, 0.0],
            [0.0, 2.0 * K[1, 1] / h, (2.0 * K[1, 2] - h) / h, 0.0],
            [0.0, 0.0, q, qn],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )


def _parametrize_mesh_xatlas(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Unwrap mesh UVs via xatlas and re-index split seam vertices."""
    import xatlas

    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    vmapping, indices, uvs = xatlas.parametrize(verts, faces)
    vmapping = np.asarray(vmapping, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    uvs = np.clip(np.asarray(uvs, dtype=np.float32), 0.0, 1.0)

    verts_uv = verts[vmapping]
    mesh_uv = trimesh.Trimesh(vertices=verts_uv, faces=indices, process=False)
    return mesh_uv, uvs


def _inpaint_and_pad_atlas(
    tex_rgb: np.ndarray, valid_mask: np.ndarray, pad_iters: int = 10
) -> np.ndarray:
    """Dilate observed texels into UV seams and fill any remaining unobserved background."""
    H, W = tex_rgb.shape[:2]
    obs = np.asarray(valid_mask, dtype=bool)

    if not np.any(obs):
        return np.full((H, W, 3), 0.5, dtype=np.float32)

    n_iters = max(1, int(pad_iters))

    # Fast GPU path for large atlases (>= 256x256): 12x 3x3 seam dilation + median fill in <10 ms
    if H * W >= 65536:
        try:
            import torch
            import torch.nn.functional as F

            if torch.cuda.is_available():
                device = torch.device("cuda")
                with torch.no_grad():
                    col_t = (
                        torch.as_tensor(np.asarray(tex_rgb, dtype=np.float32), device=device)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .contiguous()
                    )  # (1, 3, H, W)
                    obs_t = (
                        torch.as_tensor(obs, device=device, dtype=torch.float32)
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .contiguous()
                    )  # (1, 1, H, W)
                    obs_init_b = obs_t[0, 0] > 0.5
                    col_t = col_t * obs_t

                    for _ in range(n_iters):
                        w_nbr = F.avg_pool2d(
                            F.pad(obs_t, (1, 1, 1, 1), mode="replicate"),
                            kernel_size=3,
                            stride=1,
                        )
                        c_nbr = F.avg_pool2d(
                            F.pad(col_t, (1, 1, 1, 1), mode="replicate"),
                            kernel_size=3,
                            stride=1,
                        )
                        fill = (obs_t < 0.5) & (w_nbr > 1e-6)
                        col_t = torch.where(fill, c_nbr / w_nbr.clamp(min=1e-6), col_t)
                        obs_t = torch.where(fill, torch.ones_like(obs_t), obs_t)

                    still_empty = obs_t[0, 0] < 0.5
                    if bool(torch.any(still_empty)):
                        obs_cols = col_t[0].permute(1, 2, 0)[obs_init_b]
                        if obs_cols.shape[0] > 65536:
                            stride = max(1, obs_cols.shape[0] // 65536)
                            obs_cols = obs_cols[::stride]
                        med_c = torch.median(obs_cols, dim=0).values.view(1, 3, 1, 1)
                        col_t = torch.where(obs_t < 0.5, med_c, col_t)

                    return (
                        col_t[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
                    )
        except Exception:
            pass

    # Deterministic CPU fallback: frontier-only 3x3 dilation + fast median background fill
    color = tex_rgb.astype(np.float32, copy=True)
    color[~obs] = 0.0
    obs_u8 = obs.astype(np.uint8)
    k3_u8 = np.ones((3, 3), dtype=np.uint8)
    c_pad = np.pad(color, ((1, 1), (1, 1), (0, 0)), mode="edge")
    o_pad = np.pad(obs_u8, ((1, 1), (1, 1)), mode="edge")
    for _ in range(n_iters):
        dil = cv2.dilate(obs_u8, k3_u8)
        fill = (dil > 0) & (obs_u8 == 0)
        fy, fx = np.nonzero(fill)
        if len(fy) == 0:
            break
        py, px = fy + 1, fx + 1
        w_sum = np.zeros(len(fy), dtype=np.float32)
        c_sum = np.zeros((len(fy), 3), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                w_sum += o_pad[py + dy, px + dx]
                c_sum += c_pad[py + dy, px + dx]
        new_c = c_sum / np.maximum(w_sum[:, None], 1e-5)
        color[fy, fx] = new_c
        obs_u8[fy, fx] = 1
        c_pad[py, px] = new_c
        o_pad[py, px] = 1
        if (fy == 0).any() or (fy == H - 1).any() or (fx == 0).any() or (fx == W - 1).any():
            c_pad[0, 1:-1] = color[0]
            c_pad[-1, 1:-1] = color[-1]
            c_pad[1:-1, 0] = color[:, 0]
            c_pad[1:-1, -1] = color[:, -1]
            o_pad[0, 1:-1] = obs_u8[0]
            o_pad[-1, 1:-1] = obs_u8[-1]
            o_pad[1:-1, 0] = obs_u8[:, 0]
            o_pad[1:-1, -1] = obs_u8[:, -1]

    still_empty = obs_u8 == 0
    if np.any(still_empty):
        obs_colors = color[obs]
        if len(obs_colors) > 65536:
            stride = max(1, len(obs_colors) // 65536)
            median_color = np.median(obs_colors[::stride], axis=0).astype(np.float32)
        else:
            median_color = np.median(obs_colors, axis=0).astype(np.float32)
        color[still_empty] = median_color

    return np.clip(color, 0.0, 1.0).astype(np.float32)


def _compute_boundary_weights(masks_bool: np.ndarray) -> np.ndarray:
    """Downweight mask boundary rim pixels to prevent background color bleed."""
    M, H, W = masks_bool.shape
    weights = np.zeros((M, H, W), dtype=np.float32)
    for i in range(M):
        m_b = masks_bool[i]
        ys = np.flatnonzero(m_b.any(axis=1))
        if len(ys) == 0:
            continue
        xs = np.flatnonzero(m_b.any(axis=0))
        # Pad ROI by 1px on interior sides so distanceTransform is bit-identical to full-frame.
        y0 = max(0, int(ys[0]) - 1)
        y1 = min(H, int(ys[-1]) + 2)
        x0 = max(0, int(xs[0]) - 1)
        x1 = min(W, int(xs[-1]) + 2)
        m_roi = m_b[y0:y1, x0:x1].astype(np.uint8)
        dt = cv2.distanceTransform(m_roi, cv2.DIST_L2, 5)
        weights[i, y0:y1, x0:x1] = np.clip(dt / 8.0, 0.05, 1.0).astype(np.float32) * m_roi
    return weights


def _compute_welded_vertex_normals(mesh: trimesh.Trimesh, mesh_uv: trimesh.Trimesh) -> np.ndarray:
    """Compute smooth vertex normals on the welded mesh before xatlas UV seam splitting."""
    fallback = np.asarray(mesh_uv.vertex_normals, dtype=np.float32)
    if len(mesh.vertices) == 0 or len(mesh_uv.vertices) == 0:
        return fallback
    try:
        from scipy.spatial import cKDTree

        mesh_w = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices, dtype=np.float64),
            faces=np.asarray(mesh.faces, dtype=np.int64),
            process=True,
        )
        if len(mesh_w.vertices) == 0 or len(mesh_w.faces) == 0:
            return fallback
        w_verts = np.asarray(mesh_w.vertices, dtype=np.float64)
        w_norms = np.asarray(mesh_w.vertex_normals, dtype=np.float32)
        tree = cKDTree(w_verts)
        _, idx = tree.query(np.asarray(mesh_uv.vertices, dtype=np.float64), k=1)
        mapped = w_norms[idx]
        lens = np.linalg.norm(mapped, axis=-1, keepdims=True)
        valid = lens[:, 0] > 1e-6
        out = fallback.copy()
        out[valid] = mapped[valid] / lens[valid]
        return out.astype(np.float32, copy=False)
    except Exception:
        return fallback


def _bake_uv_texture_gpu(
    mesh_uv: trimesh.Trimesh,
    uvs: np.ndarray,
    rgbs: np.ndarray,
    depths: np.ndarray,
    masks_bool: np.ndarray,
    K: np.ndarray,
    cam_in_obs: np.ndarray,
    occ_masks: Optional[np.ndarray],
    tex_res: int,
    opt_steps: int,
    lr: float,
    depth_tol: float,
    min_cos_theta: float,
    znear: float,
    zfar: float,
    cancel_event: Optional[threading.Event],
    vnormals_np: Optional[np.ndarray] = None,
    prior_tex_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """UV-space reverse-pull multi-view projection baking (zero checkerboard / zero Adam noise)."""
    del opt_steps, lr  # Retained in signature for backward compatibility; reverse-pull needs no noisy Adam pass
    import nvdiffrast.torch as dr
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda")
    glctx = _get_glctx(device)

    M, H, W = rgbs.shape[:3]
    pos = torch.as_tensor(np.asarray(mesh_uv.vertices, dtype=np.float32), device=device).contiguous()
    pos_idx = torch.as_tensor(np.asarray(mesh_uv.faces, dtype=np.int32), device=device).contiguous()
    vn_src = vnormals_np if vnormals_np is not None else np.asarray(mesh_uv.vertex_normals, dtype=np.float32)
    vnormals = F.normalize(torch.as_tensor(vn_src, device=device, dtype=torch.float32), dim=-1).contiguous()

    # Match FoundationPose/Utils.py:114 (make_mesh_tensors flips uv[:, 1] = 1 - uv[:, 1])
    uv_gl_np = np.stack([uvs[:, 0], 1.0 - uvs[:, 1]], axis=-1).astype(np.float32)
    uv_gl = torch.as_tensor(uv_gl_np, device=device).contiguous()

    # Rasterize UV triangles ONCE in UV space: ndc_x = 2*u - 1, ndc_y = 2*v_gl - 1
    # (row 0 in nvdiffrast corresponds to ndc_y = -1 -> v_gl = 0 -> top of PIL texture image)
    uv_clip = torch.cat(
        [
            uv_gl * 2.0 - 1.0,
            torch.zeros((uv_gl.shape[0], 1), device=device, dtype=torch.float32),
            torch.ones((uv_gl.shape[0], 1), device=device, dtype=torch.float32),
        ],
        dim=-1,
    ).unsqueeze(0).contiguous()

    with torch.no_grad():
        rast_uv, _ = dr.rasterize(glctx, uv_clip, pos_idx, resolution=[tex_res, tex_res])
        uv_hit = rast_uv[0, ..., -1] > 0  # (tex_res, tex_res)
        n_tex = int(uv_hit.sum().item())
        if n_tex == 0:
            return np.full((tex_res, tex_res, 3), 0.5, dtype=np.float32)

        xyz_ob_uv, _ = dr.interpolate(pos.unsqueeze(0).contiguous(), rast_uv, pos_idx)
        n_ob_uv, _ = dr.interpolate(vnormals.unsqueeze(0).contiguous(), rast_uv, pos_idx)
        pts_ob = xyz_ob_uv[0][uv_hit].contiguous()  # (N_tex, 3)
        nrm_ob = F.normalize(n_ob_uv[0][uv_hit], dim=-1).contiguous()  # (N_tex, 3)

    ob_in_cams_np = np.linalg.inv(np.asarray(cam_in_obs, dtype=np.float64)).astype(np.float32)
    ob_in_cams = torch.as_tensor(ob_in_cams_np, device=device)
    glcam_in_cvcam = torch.as_tensor(_GLCAM_IN_CVCAM, device=device)
    proj = torch.as_tensor(
        _projection_matrix_from_intrinsics_ydown(K, H, W, znear=znear, zfar=zfar),
        device=device,
    )

    fx_k = float(K[0, 0])
    fy_k = float(K[1, 1])
    cx_k = float(K[0, 2])
    cy_k = float(K[1, 2])
    inv_wm1 = 2.0 / float(max(W - 1, 1))
    inv_hm1 = 2.0 / float(max(H - 1, 1))
    inv_w = 2.0 / float(max(W, 1))
    inv_h = 2.0 / float(max(H, 1))

    rgbs_nchw = (
        torch.as_tensor(rgbs, device=device)
        .permute(0, 3, 1, 2)
        .float()
        .mul_(1.0 / 255.0)
        .contiguous()
    )  # (M, 3, H, W)
    depths_nchw = torch.as_tensor(depths.astype(np.float32), device=device).unsqueeze(1).contiguous()
    masks_f_nchw = torch.as_tensor(masks_bool.astype(np.float32), device=device).unsqueeze(1).contiguous()
    occ_bool_np = (occ_masks > 0) if occ_masks is not None else np.zeros((M, H, W), dtype=bool)
    occ_f_nchw = torch.as_tensor(occ_bool_np.astype(np.float32), device=device).unsqueeze(1).contiguous()
    dt_nchw = torch.as_tensor(_compute_boundary_weights(masks_bool), device=device).unsqueeze(1).contiguous()

    # Per-view foreground depth coverage: require valid depth when >=30% of fg has depth
    view_req_depth = np.zeros((M,), dtype=bool)
    for i in range(M):
        fg_i = masks_bool[i] & (~occ_bool_np[i])
        n_fg = int(fg_i.sum())
        if n_fg > 0:
            d_i = depths[i]
            n_dv = int((fg_i & np.isfinite(d_i) & (d_i >= _DEPTH_MIN_M) & (d_i <= _DEPTH_MAX_M)).sum())
            view_req_depth[i] = (float(n_dv) / float(n_fg)) >= 0.30
    view_req_depth_t = torch.as_tensor(view_req_depth, device=device, dtype=torch.bool)

    pos_homo = torch.cat([pos, torch.ones((pos.shape[0], 1), device=device, dtype=torch.float32)], dim=-1)

    # Pack active texels into a 2D grid (H_tex, W_tex) well within CUDA grid_sample bounds
    w_tex = 1024 if n_tex >= 1024 else max(1, n_tex)
    h_tex = (n_tex + w_tex - 1) // w_tex
    n_pad = h_tex * w_tex - n_tex
    if n_pad > 0:
        pts_ob_pad = torch.cat([pts_ob, torch.zeros((n_pad, 3), device=device, dtype=torch.float32)], dim=0)
        nrm_ob_pad = torch.cat([nrm_ob, torch.zeros((n_pad, 3), device=device, dtype=torch.float32)], dim=0)
    else:
        pts_ob_pad = pts_ob
        nrm_ob_pad = nrm_ob

    # Dynamic chunk sizing prevents GPU OOM when tex_res >= 2048
    chunk_size = max(1, min(8, M, int(4_000_000 // max(int(n_tex), 1))))

    def _run_reverse_pull(cur_depth_tol: float, strict_depth: bool) -> tuple[torch.Tensor, torch.Tensor]:
        tex_acc = torch.zeros((n_tex, 3), device=device, dtype=torch.float32)
        w_acc = torch.zeros((n_tex,), device=device, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, M, chunk_size):
                _check_cancel(cancel_event)
                end = min(M, start + chunk_size)
                B = end - start
                ob_c = ob_in_cams[start:end]  # (B, 4, 4)
                mtx = proj[None] @ (glcam_in_cvcam[None] @ ob_c)

                # 1) Render camera-space Z-buffer for exact self-occlusion check
                pts_cam_v = (
                    torch.einsum("bij,nj->bni", ob_c[:, :3, :3], pos) + ob_c[:, None, :3, 3]
                ).contiguous()
                pos_clip = torch.einsum("bij,nj->bni", mtx, pos_homo).contiguous()
                rast_cam, _ = dr.rasterize(glctx, pos_clip, pos_idx, resolution=[H, W])
                z_interp, _ = dr.interpolate(pts_cam_v[..., 2:3].contiguous(), rast_cam, pos_idx)
                hit_cam = rast_cam[..., -1] > 0
                z_buf = torch.where(hit_cam, z_interp[..., 0], torch.full_like(z_interp[..., 0], 1e6))
                z_buf = torch.flip(z_buf, dims=[1]).unsqueeze(1).contiguous()  # (B, 1, H, W)

                # 2) Project every active UV texel into chunk views
                pts_c = torch.einsum("bij,nj->bni", ob_c[:, :3, :3], pts_ob_pad) + ob_c[:, None, :3, 3]
                nrm_c = torch.einsum("bij,nj->bni", ob_c[:, :3, :3], nrm_ob_pad)

                z = pts_c[..., 2]
                in_front = (z >= _DEPTH_MIN_M) & (z <= _DEPTH_MAX_M)
                z_safe = torch.where(in_front, z, torch.ones_like(z))

                ray_dir = F.normalize(pts_c, dim=-1)
                cos_theta = torch.sum((-ray_dir) * nrm_c, dim=-1)

                u = fx_k * (pts_c[..., 0] / z_safe) + cx_k
                v = fy_k * (pts_c[..., 1] / z_safe) + cy_k
                in_bounds = (u >= 0.5) & (u <= float(W) - 1.5) & (v >= 0.5) & (v <= float(H) - 1.5)

                # Grid for OpenCV pixel-center images (align_corners=True)
                gx_cv = (u * inv_wm1 - 1.0).view(B, h_tex, w_tex)
                gy_cv = (v * inv_hm1 - 1.0).view(B, h_tex, w_tex)
                grid_cv = torch.stack([gx_cv, gy_cv], dim=-1)

                # Grid for nvdiffrast Z-buffer (pixel centers at col+0.5 -> align_corners=False)
                gx_rast = (u * inv_w - 1.0).view(B, h_tex, w_tex)
                gy_rast = (v * inv_h - 1.0).view(B, h_tex, w_tex)
                grid_rast = torch.stack([gx_rast, gy_rast], dim=-1)

                z_buf_s = F.grid_sample(
                    z_buf, grid_rast, mode="nearest", padding_mode="border", align_corners=False
                ).view(B, -1)
                d_s = F.grid_sample(
                    depths_nchw[start:end], grid_cv, mode="nearest", padding_mode="zeros", align_corners=True
                ).view(B, -1)
                m_s = F.grid_sample(
                    masks_f_nchw[start:end], grid_cv, mode="bilinear", padding_mode="zeros", align_corners=True
                ).view(B, -1)
                occ_s = F.grid_sample(
                    occ_f_nchw[start:end], grid_cv, mode="bilinear", padding_mode="zeros", align_corners=True
                ).view(B, -1)
                dt_s = F.grid_sample(
                    dt_nchw[start:end], grid_cv, mode="bilinear", padding_mode="zeros", align_corners=True
                ).view(B, -1)
                rgb_s = (
                    F.grid_sample(
                        rgbs_nchw[start:end], grid_cv, mode="bilinear", padding_mode="border", align_corners=True
                    )
                    .permute(0, 2, 3, 1)
                    .reshape(B, -1, 3)
                )

                vis_tol = torch.clamp(0.008 * z_safe, min=0.004, max=0.015)
                vis_ok = z <= (z_buf_s + vis_tol)

                d_valid = torch.isfinite(d_s) & (d_s >= _DEPTH_MIN_M) & (d_s <= _DEPTH_MAX_M)
                rigid_occ = d_valid & (d_s < (z - float(cur_depth_tol)))
                d_match = torch.abs(z - d_s) <= float(cur_depth_tol)
                if strict_depth:
                    req_b = view_req_depth_t[start:end].unsqueeze(1)
                    depth_ok = torch.where(req_b, d_valid & d_match, (~d_valid) | d_match)
                else:
                    depth_ok = (~d_valid) | d_match

                valid = (
                    in_front
                    & in_bounds
                    & vis_ok
                    & (m_s > 0.85)
                    & (occ_s <= 0.05)
                    & (~rigid_occ)
                    & depth_ok
                    & (cos_theta > float(min_cos_theta))
                )
                depth_conf = torch.where(d_valid, torch.ones_like(z), torch.full_like(z, 0.5))
                w_b = (cos_theta.clamp(min=0.0) ** 3) * dt_s * depth_conf * valid.float()

                if n_pad > 0:
                    w_b = w_b[:, :n_tex]
                    rgb_s = rgb_s[:, :n_tex, :]

                tex_acc.add_((rgb_s * w_b.unsqueeze(-1)).sum(dim=0))
                w_acc.add_(w_b.sum(dim=0))
        return tex_acc, w_acc

    tex_acc_hit, w_acc_hit = _run_reverse_pull(float(depth_tol), strict_depth=True)

    # Safety fallback if strict depth check rejected >95% of active texels (e.g., noisy/offset depth)
    obs_hit = w_acc_hit > 1e-6
    if int(obs_hit.sum().item()) < max(16, int(0.05 * n_tex)):
        tex_acc_hit, w_acc_hit = _run_reverse_pull(max(float(depth_tol), 0.06), strict_depth=False)
        obs_hit = w_acc_hit > 1e-6

    with torch.no_grad():
        tex_grid = torch.zeros((tex_res, tex_res, 3), device=device, dtype=torch.float32)
        w_grid = torch.zeros((tex_res, tex_res), device=device, dtype=torch.float32)
        obs_grid = torch.zeros((tex_res, tex_res), device=device, dtype=torch.bool)
        if bool(torch.any(obs_hit)):
            hit_colors = torch.zeros((n_tex, 3), device=device, dtype=torch.float32)
            hit_colors[obs_hit] = tex_acc_hit[obs_hit] / w_acc_hit[obs_hit].unsqueeze(-1)
            tex_grid[uv_hit] = hit_colors
            w_grid[uv_hit] = w_acc_hit
            obs_grid[uv_hit] = obs_hit
        tex_init = tex_grid.cpu().numpy().astype(np.float32)
        w_init = w_grid.cpu().numpy().astype(np.float32)
        obs_mask = obs_grid.cpu().numpy()

    if prior_tex_rgb is not None:
        prior = np.asarray(prior_tex_rgb, dtype=np.float32)
        if prior.shape[:2] != (tex_res, tex_res):
            prior = cv2.resize(prior, (tex_res, tex_res), interpolation=cv2.INTER_LINEAR)
        prior = np.clip(prior[..., :3], 0.0, 1.0)
        if not np.any(obs_mask):
            return prior
        alpha = np.where(obs_mask, np.clip(w_init / 0.12, 0.0, 1.0), 0.0).astype(np.float32)
        blended = alpha[..., None] * tex_init + (1.0 - alpha[..., None]) * prior
        uv_active = uv_hit.cpu().numpy()
        return _inpaint_and_pad_atlas(blended, uv_active | obs_mask, pad_iters=4)

    return _inpaint_and_pad_atlas(tex_init, obs_mask, pad_iters=12)


def _bake_uv_texture_cpu(
    mesh_uv: trimesh.Trimesh,
    uvs: np.ndarray,
    rgbs: np.ndarray,
    depths: np.ndarray,
    masks_bool: np.ndarray,
    K: np.ndarray,
    cam_in_obs: np.ndarray,
    occ_masks: Optional[np.ndarray],
    tex_res: int,
    depth_tol: float,
    min_cos_theta: float,
    cancel_event: Optional[threading.Event],
    vnormals_np: Optional[np.ndarray] = None,
    prior_tex_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Deterministic CPU vertex-projection UV baking fallback when CUDA/nvdiffrast is unavailable."""
    M, H, W = rgbs.shape[:3]
    verts = np.asarray(mesh_uv.vertices, dtype=np.float64)
    vnormals = (
        np.asarray(vnormals_np, dtype=np.float64)
        if vnormals_np is not None
        else np.asarray(mesh_uv.vertex_normals, dtype=np.float64)
    )
    dt_weights = _compute_boundary_weights(masks_bool)

    tex_accum = np.zeros((tex_res * tex_res, 3), dtype=np.float64)
    w_accum = np.zeros((tex_res * tex_res,), dtype=np.float64)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    for i in range(M):
        _check_cancel(cancel_event)
        ob_in_cam = np.linalg.inv(cam_in_obs[i])
        R = ob_in_cam[:3, :3]
        t = ob_in_cam[:3, 3]
        pts_cam = verts @ R.T + t[None, :]
        z = pts_cam[:, 2]
        in_front = (z >= _DEPTH_MIN_M) & (z <= _DEPTH_MAX_M)
        if not np.any(in_front):
            continue

        vn_cam = vnormals @ R.T
        norms = np.linalg.norm(pts_cam, axis=-1, keepdims=True).clip(min=1e-8)
        cos_theta = np.sum((-pts_cam / norms) * vn_cam, axis=-1)

        u = np.round(fx * pts_cam[:, 0] / np.where(in_front, z, 1.0) + cx).astype(np.int64)
        v = np.round(fy * pts_cam[:, 1] / np.where(in_front, z, 1.0) + cy).astype(np.int64)
        in_img = in_front & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (cos_theta > min_cos_theta)
        if not np.any(in_img):
            continue

        idx_v = np.nonzero(in_img)[0]
        ui = u[idx_v]
        vi = v[idx_v]
        zi = z[idx_v]

        ok = masks_bool[i, vi, ui]
        if occ_masks is not None:
            ok = ok & (occ_masks[i, vi, ui] == 0)

        d_gt = depths[i, vi, ui]
        d_valid = np.isfinite(d_gt) & (d_gt >= _DEPTH_MIN_M) & (d_gt <= _DEPTH_MAX_M)
        rigid_occ = d_valid & (d_gt < (zi - depth_tol))
        depth_ok = (~d_valid) | (np.abs(zi - d_gt) <= depth_tol)
        ok = ok & (~rigid_occ) & depth_ok
        if not np.any(ok):
            continue

        idx_v = idx_v[ok]
        ui = ui[ok]
        vi = vi[ok]
        w_v = (cos_theta[idx_v] ** 2) * dt_weights[i, vi, ui]
        rgb_v = rgbs[i, vi, ui].astype(np.float64) / 255.0

        px = np.clip(np.round(uvs[idx_v, 0] * (tex_res - 1)).astype(np.int64), 0, tex_res - 1)
        py = np.clip(np.round((1.0 - uvs[idx_v, 1]) * (tex_res - 1)).astype(np.int64), 0, tex_res - 1)
        flat = py * tex_res + px
        np.add.at(tex_accum, flat, rgb_v * w_v[:, None])
        np.add.at(w_accum, flat, w_v)

    w_img = w_accum.reshape(tex_res, tex_res)
    obs = w_img > 1e-8
    tex_img = np.zeros((tex_res, tex_res, 3), dtype=np.float32)
    if np.any(obs):
        tex_img[obs] = (tex_accum.reshape(tex_res, tex_res, 3)[obs] / w_img[obs, None]).astype(
            np.float32
        )
    if prior_tex_rgb is not None:
        prior = np.asarray(prior_tex_rgb, dtype=np.float32)
        if prior.shape[:2] != (tex_res, tex_res):
            prior = cv2.resize(prior, (tex_res, tex_res), interpolation=cv2.INTER_LINEAR)
        prior = np.clip(prior[..., :3], 0.0, 1.0)
        if not np.any(obs):
            return prior
        alpha = np.where(obs, np.clip(w_img / 0.12, 0.25, 1.0), 0.0).astype(np.float32)
        return np.clip(alpha[..., None] * tex_img + (1.0 - alpha[..., None]) * prior, 0.0, 1.0).astype(np.float32)
    return _inpaint_and_pad_atlas(tex_img, obs, pad_iters=16)


def bake_uv_texture(
    mesh: trimesh.Trimesh,
    rgbs: np.ndarray,
    depths: np.ndarray,
    masks: np.ndarray,
    K: np.ndarray,
    cam_in_obs: np.ndarray,
    *,
    occ_masks: Optional[np.ndarray] = None,
    tex_res: int = 512,
    opt_steps: int = 0,
    lr: float = 0.05,
    depth_tol: float = 0.015,
    min_cos_theta: float = 0.25,
    znear: float = 0.005,
    zfar: float = 10.0,
    cancel_event: Optional[threading.Event] = None,
    use_gpu: bool = True,
    reuse_existing_uv: bool = False,
    prior_tex_rgb: Optional[np.ndarray] = None,
    blend_with_prior: bool = False,
) -> trimesh.Trimesh:
    """Parametrize mesh via xatlas (or reuse existing UV) and bake a UV texture from multi-view RGB-D keyframes."""
    _check_cancel(cancel_event)
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Cannot bake texture onto an empty mesh")

    rgbs_arr = np.asarray(rgbs, dtype=np.uint8)
    depths_arr = np.asarray(depths, dtype=np.float32)
    masks_bool = np.asarray(masks) > 0
    K_arr = np.asarray(K, dtype=np.float32).reshape(3, 3)
    poses_arr = np.asarray(cam_in_obs, dtype=np.float64)
    occ_arr = (np.asarray(occ_masks) > 0) if occ_masks is not None else None
    tex_res = int(tex_res)

    resolved_prior = prior_tex_rgb
    vis = getattr(mesh, "visual", None)
    has_valid_uv = (
        bool(reuse_existing_uv)
        and vis is not None
        and getattr(vis, "uv", None) is not None
        and len(np.asarray(vis.uv)) == len(mesh.vertices)
    )
    if has_valid_uv:
        mesh_uv = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices, dtype=np.float32).copy(),
            faces=np.asarray(mesh.faces, dtype=np.int64).copy(),
            process=False,
        )
        uvs = np.clip(np.nan_to_num(np.asarray(vis.uv, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if blend_with_prior and resolved_prior is None:
            img_pil = getattr(vis, "image", None)
            mat = getattr(vis, "material", None)
            if img_pil is None and mat is not None:
                img_pil = getattr(mat, "image", None)
                if img_pil is None:
                    img_pil = getattr(mat, "baseColorTexture", None)
            if img_pil is not None:
                resolved_prior = np.asarray(img_pil.convert("RGB"), dtype=np.float32) / 255.0
    else:
        mesh_uv, uvs = _parametrize_mesh_xatlas(mesh)
    vnormals_smooth = _compute_welded_vertex_normals(mesh, mesh_uv)
    _check_cancel(cancel_event)

    tex_float: Optional[np.ndarray] = None
    if use_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                import nvdiffrast.torch  # noqa: F401

                tex_float = _bake_uv_texture_gpu(
                    mesh_uv=mesh_uv,
                    uvs=uvs,
                    rgbs=rgbs_arr,
                    depths=depths_arr,
                    masks_bool=masks_bool,
                    K=K_arr,
                    cam_in_obs=poses_arr,
                    occ_masks=occ_arr,
                    tex_res=tex_res,
                    opt_steps=opt_steps,
                    lr=lr,
                    depth_tol=depth_tol,
                    min_cos_theta=min_cos_theta,
                    znear=znear,
                    zfar=zfar,
                    cancel_event=cancel_event,
                    vnormals_np=vnormals_smooth,
                    prior_tex_rgb=resolved_prior,
                )
        except ReconstructionCancelledError:
            raise
        except Exception as exc:
            logger.warning("GPU nvdiffrast UV baking unavailable (%s); falling back to CPU baking", exc)

    if tex_float is None:
        tex_float = _bake_uv_texture_cpu(
            mesh_uv=mesh_uv,
            uvs=uvs,
            rgbs=rgbs_arr,
            depths=depths_arr,
            masks_bool=masks_bool,
            K=K_arr,
            cam_in_obs=poses_arr,
            occ_masks=occ_arr,
            tex_res=tex_res,
            depth_tol=depth_tol,
            min_cos_theta=min_cos_theta,
            cancel_event=cancel_event,
            vnormals_np=vnormals_smooth,
            prior_tex_rgb=resolved_prior,
        )

    tex_u8 = np.clip(np.round(tex_float * 255.0), 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(tex_u8)
    material = trimesh.visual.material.SimpleMaterial(image=pil_img)
    mesh_uv.visual = trimesh.visual.texture.TextureVisuals(
        uv=uvs.astype(np.float32),
        image=pil_img,
        material=material,
    )
    return mesh_uv


def save_textured_mesh(mesh: trimesh.Trimesh, save_dir: str | Path) -> Path:
    """Export mesh to save_dir/model.obj (+ material.mtl + material_0.png)."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_path = out_dir / "model.obj"
    mesh.export(str(obj_path))
    return obj_path
