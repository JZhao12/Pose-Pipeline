"""Fast zero-new-dependency RGB-D TSDF surface reconstruction + GPU UV baking."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
import trimesh

from .texture_baker import bake_uv_texture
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


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ReconstructionCancelledError("TSDF reconstruction cancelled")


def clean_foreground_depth(
    depth: np.ndarray,
    mask: np.ndarray,
    *,
    occ_mask: Optional[np.ndarray] = None,
    depth_min: float = _DEPTH_MIN_M,
    depth_max: float = _DEPTH_MAX_M,
    erode_boundary: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cleaned foreground depth (zeros outside valid fg) and cleaned boolean mask."""
    d = np.asarray(depth, dtype=np.float32)
    m_raw = np.asarray(mask) > 0
    if occ_mask is not None:
        m_raw = m_raw & (~(np.asarray(occ_mask) > 0))

    n_raw = int(m_raw.sum())
    if n_raw == 0:
        return np.zeros_like(d, dtype=np.float32), m_raw

    m_clean = m_raw.copy()
    if erode_boundary and n_raw >= 600:
        k3 = np.ones((3, 3), dtype=np.uint8)
        m_eroded = cv2.erode(m_raw.astype(np.uint8), k3, iterations=1) > 0
        if int(m_eroded.sum()) >= max(40, int(0.45 * n_raw)):
            m_clean = m_eroded

    valid = m_clean & np.isfinite(d) & (d >= float(depth_min)) & (d <= float(depth_max))
    if int(valid.sum()) >= 25:
        z_vals = d[valid].astype(np.float64)
        p10, p25, p90 = np.percentile(z_vals, [10.0, 25.0, 90.0])
        if p90 - p10 > 0.25:
            fg_cluster = z_vals[np.abs(z_vals - p25) <= 0.15]
            if len(fg_cluster) >= 25:
                z_vals = fg_cluster
        z_med = float(np.median(z_vals))
        mad = float(np.median(np.abs(z_vals - z_med)))
        band = float(np.clip(max(0.06, 4.0 * mad), 0.06, 0.25))
        keep = valid & (np.abs(d - z_med) <= band)
        if int(keep.sum()) >= max(20, int(0.35 * int(valid.sum()))):
            valid = keep

    d_out = np.where(valid, d, np.float32(0.0)).astype(np.float32)
    return d_out, m_clean


def build_carving_tsdf_volume(
    pts_all_ob: np.ndarray,
    voxel_length: float,
    sdf_trunc: float,
    o3d_mod: Any,
) -> tuple[Any, float]:
    """Build a tight UniformTSDFVolume around object points that supports genuine free-space carving."""
    pts = np.asarray(pts_all_ob, dtype=np.float64)
    if len(pts) >= 50:
        bb_min = np.percentile(pts, 1.0, axis=0)
        bb_max = np.percentile(pts, 99.0, axis=0)
    else:
        bb_min = pts.min(axis=0)
        bb_max = pts.max(axis=0)
    ext = np.maximum(bb_max - bb_min, 0.02)
    center = 0.5 * (bb_min + bb_max)
    est_diam = float(np.linalg.norm(ext))
    margin = max(4.0 * float(sdf_trunc), 0.20 * float(ext.max()), 0.02)
    length = float(ext.max()) + 2.0 * margin
    resolution = int(np.clip(np.ceil(length / max(float(voxel_length), 1e-4)), 48, 160))
    origin = (center - 0.5 * length).astype(np.float64)
    volume = o3d_mod.pipelines.integration.UniformTSDFVolume(
        length=float(length),
        resolution=int(resolution),
        sdf_trunc=float(sdf_trunc),
        color_type=o3d_mod.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=origin,
    )
    return volume, est_diam


def make_carving_depth_map(
    d_clean: np.ndarray,
    raw_depth: np.ndarray,
    mask_raw: np.ndarray,
    occ_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fill unoccluded background pixels with far depth so UniformTSDFVolume carves free space."""
    fg_pos = d_clean > 0.0
    if int(fg_pos.sum()) < 20:
        return d_clean
    z_fg_min = float(np.percentile(d_clean[fg_pos], 2.0))
    m_raw_b = np.asarray(mask_raw) > 0
    # Leave a 2px safety halo around the raw mask so silhouette edge noise does not over-carve
    m_dil = cv2.dilate(m_raw_b.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
    d_raw = np.asarray(raw_depth, dtype=np.float32)
    d_raw_valid = np.isfinite(d_raw) & (d_raw >= _DEPTH_MIN_M) & (d_raw <= _DEPTH_MAX_M)
    closer_occ = d_raw_valid & (d_raw < (z_fg_min - 0.015))
    occ_b = (np.asarray(occ_mask) > 0) if occ_mask is not None else np.zeros_like(m_raw_b, dtype=bool)
    bg_carve = (~m_dil) & (~occ_b) & (~closer_occ)
    d_out = d_clean.astype(np.float32, copy=True)
    d_out[bg_carve] = np.float32(_DEPTH_MAX_M - 0.1)
    return d_out


def _cap_boundary_loops(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Close open manifold boundary loops via centroid fan-triangulation preserving exact extents."""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(faces) == 0 or len(verts) == 0:
        return mesh
    all_dir = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    all_sorted = np.sort(all_dir, axis=1)
    _, inv, counts = np.unique(all_sorted, axis=0, return_inverse=True, return_counts=True)
    bnd_dir = all_dir[counts[inv] == 1]
    if len(bnd_dir) < 3:
        return mesh

    adj: dict[int, list[int]] = {}
    for u, v in bnd_dir:
        adj.setdefault(int(u), []).append(int(v))

    visited: set[tuple[int, int]] = set()
    new_verts = list(verts)
    new_faces = list(faces)
    added = False
    for start_u, vs in adj.items():
        for start_v in vs:
            edge = (start_u, start_v)
            if edge in visited:
                continue
            loop = [start_u]
            visited.add(edge)
            cur = start_v
            steps = 0
            max_steps = len(bnd_dir) + 1
            while cur != start_u and steps < max_steps:
                loop.append(cur)
                nxts = [w for w in adj.get(cur, []) if (cur, w) not in visited]
                if not nxts:
                    break
                w = nxts[0]
                visited.add((cur, w))
                cur = w
                steps += 1
            if cur == start_u and len(loop) >= 3:
                c_pt = verts[np.asarray(loop, dtype=np.int64)].mean(axis=0)
                c_idx = len(new_verts)
                new_verts.append(c_pt)
                for i in range(len(loop)):
                    u_i = loop[i]
                    v_i = loop[(i + 1) % len(loop)]
                    new_faces.append([v_i, u_i, c_idx])
                added = True

    if not added:
        return mesh
    out = trimesh.Trimesh(
        vertices=np.asarray(new_verts, dtype=np.float64),
        faces=np.asarray(new_faces, dtype=np.int64),
        process=True,
    )
    try:
        trimesh.repair.fill_holes(out)
    except Exception:
        pass
    try:
        trimesh.repair.fix_normals(out, multibody=True)
    except Exception:
        pass
    return out


def _ensure_watertight_mesh(
    mesh_out: trimesh.Trimesh,
    max_faces: int,
    cancel_event: Optional[threading.Event] = None,
) -> trimesh.Trimesh:
    """Close open TSDF holes into a watertight surface (boundary-loop cap -> Screened Poisson fallback)."""
    if mesh_out.is_watertight:
        return mesh_out
    orig_ext = np.asarray(mesh_out.extents, dtype=np.float64)
    orig_diag = float(np.linalg.norm(orig_ext))
    if orig_diag < 1e-4 or len(mesh_out.faces) < 20:
        return mesh_out

    # Fast, exact extent-preserving closure for clean open boundary loops (e.g., unobserved table bottom)
    try:
        capped = _cap_boundary_loops(mesh_out)
        if capped.is_watertight and len(capped.faces) >= len(mesh_out.faces):
            return capped
        # Clean non-manifold edges via Open3D then retry boundary-loop cap (handles pinched TSDF holes)
        import open3d as o3d

        o3d_c = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh_out.vertices, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(mesh_out.faces, dtype=np.int32)),
        )
        o3d_c.remove_degenerate_triangles()
        o3d_c.remove_duplicated_triangles()
        o3d_c.remove_duplicated_vertices()
        o3d_c.remove_non_manifold_edges()
        if len(o3d_c.triangles) >= 20:
            cleaned_tm = trimesh.Trimesh(
                vertices=np.asarray(o3d_c.vertices, dtype=np.float64),
                faces=np.asarray(o3d_c.triangles, dtype=np.int64),
                process=True,
            )
            comps_c = cleaned_tm.split(only_watertight=False)
            if comps_c:
                cleaned_tm = max(comps_c, key=lambda c: len(c.faces))
            capped2 = _cap_boundary_loops(cleaned_tm)
            if capped2.is_watertight and len(capped2.faces) >= int(0.8 * len(mesh_out.faces)):
                return capped2
    except Exception as exc:
        logger.debug("Boundary-loop watertight cap skipped: %s", exc)

    try:
        import open3d as o3d

        _check_cancel(cancel_event)
        n_samp = int(np.clip(len(mesh_out.faces) * 3, 12000, 40000))
        pts_s, f_idx = trimesh.sample.sample_surface(mesh_out, n_samp)
        nrm_s = np.asarray(mesh_out.face_normals[f_idx], dtype=np.float64)
        pts_v = np.asarray(mesh_out.vertices, dtype=np.float64)
        nrm_v = np.asarray(mesh_out.vertex_normals, dtype=np.float64)
        pts_all = np.concatenate([pts_s, pts_v], axis=0)
        nrm_all = np.concatenate([nrm_s, nrm_v], axis=0)
        n_len = np.linalg.norm(nrm_all, axis=-1, keepdims=True)
        valid_n = n_len[:, 0] > 1e-6
        if int(valid_n.sum()) < 50:
            return mesh_out
        pts_all = pts_all[valid_n]
        nrm_all = nrm_all[valid_n] / n_len[valid_n]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_all)
        pcd.normals = o3d.utility.Vector3dVector(nrm_all)

        for depth in (7, 6):
            _check_cancel(cancel_event)
            # scale=1.6 avoids clipping the closed Poisson isosurface against the octree wall
            o3d_p, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=int(depth), scale=1.6, linear_fit=False
            )
            if len(o3d_p.triangles) == 0:
                continue
            o3d_p.remove_degenerate_triangles()
            o3d_p.remove_duplicated_triangles()
            o3d_p.remove_duplicated_vertices()
            o3d_p.remove_non_manifold_edges()
            if max_faces > 0 and len(o3d_p.triangles) > max_faces:
                o3d_p = o3d_p.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
                o3d_p.remove_degenerate_triangles()
                o3d_p.remove_non_manifold_edges()
            if len(o3d_p.triangles) < 20:
                continue

            cand = trimesh.Trimesh(
                vertices=np.asarray(o3d_p.vertices, dtype=np.float64),
                faces=np.asarray(o3d_p.triangles, dtype=np.int64),
                process=True,
            )
            comps = cand.split(only_watertight=False)
            if comps:
                cand = max(comps, key=lambda c: len(c.faces))
            if not cand.is_watertight:
                cand = _cap_boundary_loops(cand)
            try:
                trimesh.repair.fill_holes(cand)
            except Exception:
                pass
            try:
                trimesh.repair.fix_normals(cand, multibody=True)
            except Exception:
                pass

            if not cand.is_watertight:
                continue
            cand_ext = np.asarray(cand.extents, dtype=np.float64)
            cand_diag = float(np.linalg.norm(cand_ext))
            if not (0.75 * orig_diag <= cand_diag <= 1.30 * orig_diag):
                continue
            axis_ok = True
            for ax in range(3):
                if orig_ext[ax] >= 0.01:
                    ratio = cand_ext[ax] / orig_ext[ax]
                    if ratio < 0.75 or ratio > 1.30:
                        axis_ok = False
                        break
            if axis_ok:
                return cand
    except ReconstructionCancelledError:
        raise
    except Exception as exc:
        logger.debug("Watertight Screened Poisson closure skipped: %s", exc)
    return mesh_out


def postprocess_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_faces: int = DEFAULT_MF_MAX_FACES,
    taubin_iters: int = 2,
    min_comp_face_ratio: float = 0.05,
    max_comp_dist_ratio: float = 0.35,
    ensure_watertight: bool = True,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Remove floaters, apply light Taubin smoothing, repair holes/normals, and decimate."""
    import open3d as o3d

    _check_cancel(cancel_event)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        raise RuntimeError("Mesh post-processing received an empty mesh")

    mesh_tm = trimesh.Trimesh(vertices=verts, faces=tris, process=True)
    if len(mesh_tm.vertices) == 0 or len(mesh_tm.faces) == 0:
        raise RuntimeError("Mesh became empty after initial cleanup")

    def _filter_floaters(tm: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
        n_faces = len(tm.faces)
        if n_faces == 0:
            return tm, 0
        cc = trimesh.graph.connected_components(tm.face_adjacency, nodes=np.arange(n_faces))
        if len(cc) <= 1:
            return tm, len(cc)
        comps = tm.split(only_watertight=False)
        if len(comps) <= 1:
            return tm, len(comps)
        comps_sorted = sorted(comps, key=lambda c: len(c.faces), reverse=True)
        main = comps_sorted[0]
        main_faces = max(1, len(main.faces))
        main_diag = max(float(np.linalg.norm(main.extents)), 1e-4)
        main_center = main.bounding_box.centroid

        kept = [main]
        for comp in comps_sorted[1:]:
            if len(comp.faces) < int(np.ceil(min_comp_face_ratio * main_faces)):
                continue
            dist = float(np.linalg.norm(comp.bounding_box.centroid - main_center))
            if dist <= max_comp_dist_ratio * main_diag + 0.5 * float(np.linalg.norm(comp.extents)):
                kept.append(comp)
        if len(kept) > 1:
            return trimesh.util.concatenate(kept), len(kept)
        return kept[0], 1

    # Remove disconnected small/distant floaters before smoothing (at most 1st split)
    mesh_tm, _ = _filter_floaters(mesh_tm)
    _check_cancel(cancel_event)

    # Light Taubin smoothing + optional quadric decimation via Open3D
    o3d_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh_tm.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh_tm.faces, dtype=np.int32)),
    )
    o3d_mesh.remove_degenerate_triangles()
    o3d_mesh.remove_duplicated_triangles()
    o3d_mesh.remove_duplicated_vertices()
    o3d_mesh.remove_non_manifold_edges()

    if int(taubin_iters) > 0 and len(o3d_mesh.triangles) > 0:
        o3d_mesh = o3d_mesh.filter_smooth_taubin(number_of_iterations=int(taubin_iters))

    max_faces_int = int(max_faces)
    if max_faces_int > 0 and len(o3d_mesh.triangles) > max_faces_int:
        o3d_mesh = o3d_mesh.simplify_quadric_decimation(target_number_of_triangles=max_faces_int)
        o3d_mesh.remove_degenerate_triangles()
        o3d_mesh.remove_non_manifold_edges()

    _check_cancel(cancel_event)

    verts_out = np.asarray(o3d_mesh.vertices, dtype=np.float64)
    faces_out = np.asarray(o3d_mesh.triangles, dtype=np.int64)
    if len(verts_out) == 0 or len(faces_out) == 0:
        raise RuntimeError("Mesh became empty after Open3D cleanup/decimation")

    # Remove any small fragments left by decimation/non-manifold cleanup (at most 2nd split)
    mesh_out, n_components = _filter_floaters(
        trimesh.Trimesh(vertices=verts_out, faces=faces_out, process=True)
    )
    if len(mesh_out.faces) == 0:
        raise RuntimeError("Mesh became empty after trimesh cleanup")

    try:
        trimesh.repair.fill_holes(mesh_out)
    except Exception as exc:
        logger.debug("trimesh.repair.fill_holes skipped: %s", exc)
    try:
        trimesh.repair.fix_normals(mesh_out, multibody=True)
    except Exception as exc:
        logger.debug("trimesh.repair.fix_normals skipped: %s", exc)

    if ensure_watertight and not mesh_out.is_watertight:
        mesh_out = _ensure_watertight_mesh(
            mesh_out, max_faces=max_faces_int, cancel_event=cancel_event
        )
        n_components = len(
            trimesh.graph.connected_components(
                mesh_out.face_adjacency, nodes=np.arange(len(mesh_out.faces))
            )
        )
    elif n_components > 1:
        # fill_holes can only merge components; cheaply recount via face_adjacency without split()
        n_components = len(
            trimesh.graph.connected_components(
                mesh_out.face_adjacency, nodes=np.arange(len(mesh_out.faces))
            )
        )
    is_watertight = bool(mesh_out.is_watertight)
    return mesh_out, {
        "n_components": int(n_components),
        "is_watertight": is_watertight,
    }


def compute_reproj_mask_iou(
    mesh: trimesh.Trimesh,
    masks: np.ndarray,
    K: np.ndarray,
    cam_in_obs: np.ndarray,
    *,
    occ_masks: Optional[np.ndarray] = None,
    znear: float = 0.005,
    zfar: float = 10.0,
) -> float:
    """Compute mean silhouette IoU of mesh projected onto keyframes (excluding occ_masks)."""
    masks_bool = np.asarray(masks) > 0
    M, H, W = masks_bool.shape
    if M == 0 or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return 0.0

    occ_bool = (np.asarray(occ_masks) > 0) if occ_masks is not None else np.zeros_like(masks_bool)

    try:
        import os
        import nvdiffrast.torch as dr
        import torch

        if (
            torch.cuda.is_available()
            and os.environ.get("PP_FORCE_CPU_REPROJ") != "1"
            and (torch.cuda.is_initialized() or os.environ.get("PP_GPU_TESTS") == "1")
        ):
            from .texture_baker import _GLCAM_IN_CVCAM, _get_glctx, _projection_matrix_from_intrinsics_ydown

            device = torch.device("cuda")
            glctx = _get_glctx(device)
            pos = torch.as_tensor(np.asarray(mesh.vertices, dtype=np.float32), device=device).contiguous()
            pos_idx = torch.as_tensor(np.asarray(mesh.faces, dtype=np.int32), device=device).contiguous()
            pos_homo = torch.cat([pos, torch.ones((pos.shape[0], 1), device=device)], dim=-1)

            ob_in_cams = torch.as_tensor(
                np.linalg.inv(np.asarray(cam_in_obs, dtype=np.float64)).astype(np.float32),
                device=device,
            )
            glcam = torch.as_tensor(_GLCAM_IN_CVCAM, device=device)
            proj = torch.as_tensor(
                _projection_matrix_from_intrinsics_ydown(
                    np.asarray(K, dtype=np.float32), H, W, znear=znear, zfar=zfar
                ),
                device=device,
            )

            ious: list[float] = []
            chunk = min(16, M)
            with torch.no_grad():
                for start in range(0, M, chunk):
                    end = min(M, start + chunk)
                    mtx = proj[None] @ (glcam[None] @ ob_in_cams[start:end])
                    pos_clip = torch.einsum("bij,nj->bni", mtx, pos_homo).contiguous()
                    rast_out, _ = dr.rasterize(glctx, pos_clip, pos_idx, resolution=[H, W])
                    sil = torch.flip(rast_out[..., -1] > 0, dims=[1]).cpu().numpy()
                    for j in range(end - start):
                        idx = start + j
                        eval_reg = ~occ_bool[idx]
                        gt = masks_bool[idx] & eval_reg
                        pr = sil[j] & eval_reg
                        union = int(np.logical_or(gt, pr).sum())
                        if union > 0:
                            ious.append(float(np.logical_and(gt, pr).sum()) / float(union))
            return float(np.mean(ious)) if ious else 0.0
    except Exception as exc:
        logger.debug("GPU silhouette IoU fallback to CPU: %s", exc)

    # Accurate CPU fallback via C++ OpenCV triangle rasterization (avoids sparse-vertex holes)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    ious_cpu: list[float] = []
    for i in range(M):
        ob_in_cam = np.linalg.inv(cam_in_obs[i])
        pts_cam = verts @ ob_in_cam[:3, :3].T + ob_in_cam[:3, 3][None, :]
        z = pts_cam[:, 2]
        valid = (z >= _DEPTH_MIN_M) & (z <= _DEPTH_MAX_M)
        if not np.any(valid):
            ious_cpu.append(0.0)
            continue
        sil_u8 = np.zeros((H, W), dtype=np.uint8)
        if len(faces) > 0:
            z_safe = np.where(valid, z, 1.0)
            u_all = np.round(fx * pts_cam[:, 0] / z_safe + cx).astype(np.int32)
            v_all = np.round(fy * pts_cam[:, 1] / z_safe + cy).astype(np.int32)
            valid_f = valid[faces[:, 0]] & valid[faces[:, 1]] & valid[faces[:, 2]]
            if np.any(valid_f):
                f_ok = faces[valid_f]
                tri_u = u_all[f_ok]
                tri_v = v_all[f_ok]
                in_view = (
                    (tri_u.max(axis=1) >= 0)
                    & (tri_u.min(axis=1) < W)
                    & (tri_v.max(axis=1) >= 0)
                    & (tri_v.min(axis=1) < H)
                )
                if np.any(in_view):
                    tris_2d = np.stack([tri_u[in_view], tri_v[in_view]], axis=-1)
                    for tri in tris_2d:
                        cv2.fillConvexPoly(sil_u8, tri, 1)
            sil = sil_u8 > 0
        else:
            u = np.round(fx * pts_cam[valid, 0] / z[valid] + cx).astype(np.int64)
            v = np.round(fy * pts_cam[valid, 1] / z[valid] + cy).astype(np.int64)
            in_b = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            sil_u8[v[in_b], u[in_b]] = 1
            sil = cv2.dilate(sil_u8, np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
        eval_reg = ~occ_bool[i]
        gt = masks_bool[i] & eval_reg
        pr = sil & eval_reg
        union = int(np.logical_or(gt, pr).sum())
        if union > 0:
            ious_cpu.append(float(np.logical_and(gt, pr).sum()) / float(union))
    return float(np.mean(ious_cpu)) if ious_cpu else 0.0


def reconstruct_mesh_tsdf(
    rgbs: np.ndarray,
    depths: np.ndarray,
    masks: np.ndarray,
    K: np.ndarray,
    cam_in_obs: np.ndarray,
    cfg: OnboardingConfig,
    *,
    occ_masks: Optional[np.ndarray] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Reconstruct a textured metric mesh using Open3D ScalableTSDFVolume + UV baking."""
    import open3d as o3d

    _check_cancel(cancel_event)
    t_recon_start = time.perf_counter()

    rgbs_arr = np.asarray(rgbs, dtype=np.uint8)
    depths_arr = np.asarray(depths, dtype=np.float32)
    masks_arr = np.asarray(masks) > 0
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    poses_arr = np.asarray(cam_in_obs, dtype=np.float64)

    M, H, W = rgbs_arr.shape[:3]
    if M < 2:
        raise ValueError(f"TSDF reconstruction requires >= 2 views, got {M}")

    intrinsics = o3d.camera.PinholeCameraIntrinsic(
        W, H, float(K_arr[0, 0]), float(K_arr[1, 1]), float(K_arr[0, 2]), float(K_arr[1, 2])
    )
    fx_k, fy_k = float(K_arr[0, 0]), float(K_arr[1, 1])
    cx_k, cy_k = float(K_arr[0, 2]), float(K_arr[1, 2])

    # Pass 1: clean foreground depth across views and estimate metric object extent
    clean_depths_list: list[np.ndarray] = []
    clean_masks_list: list[np.ndarray] = []
    pts_ob_samples: list[np.ndarray] = []
    for i in range(M):
        _check_cancel(cancel_event)
        occ_i = occ_masks[i] if occ_masks is not None else None
        d_clean, m_clean = clean_foreground_depth(
            depths_arr[i],
            masks_arr[i],
            occ_mask=occ_i,
            depth_min=_DEPTH_MIN_M,
            depth_max=_DEPTH_MAX_M,
            erode_boundary=True,
        )
        clean_depths_list.append(d_clean)
        clean_masks_list.append(m_clean)
        ys, xs = np.nonzero(d_clean > 0.0)
        if len(ys) >= 20:
            stride = max(1, len(ys) // 600)
            ys_s = ys[::stride]
            xs_s = xs[::stride]
            zs_s = d_clean[ys_s, xs_s].astype(np.float64)
            pts_c = np.stack(
                [(xs_s - cx_k) * zs_s / fx_k, (ys_s - cy_k) * zs_s / fy_k, zs_s],
                axis=-1,
            )
            T_i = poses_arr[i]
            pts_ob_samples.append(pts_c @ T_i[:3, :3].T + T_i[:3, 3][None, :])

    if not pts_ob_samples:
        raise RuntimeError("TSDF reconstruction found no valid foreground depth frames to integrate")

    pts_all_ob = np.concatenate(pts_ob_samples, axis=0)
    if len(pts_all_ob) >= 50:
        est_ext = np.percentile(pts_all_ob, 99.0, axis=0) - np.percentile(pts_all_ob, 1.0, axis=0)
    else:
        est_ext = pts_all_ob.max(axis=0) - pts_all_ob.min(axis=0)
    est_diam = float(np.linalg.norm(np.maximum(est_ext, 0.02)))

    voxel_length = adaptive_voxel_resolution(est_diam, requested_res=float(cfg.mesh_resolution))
    sdf_trunc = max(adaptive_sdf_trunc(voxel_length, diameter_m=est_diam), 3.5 * voxel_length)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    integrated_frames = 0
    for i in range(M):
        _check_cancel(cancel_event)
        d_clean = clean_depths_list[i]
        if int((d_clean > 0).sum()) < 20:
            continue

        color_o3d = o3d.geometry.Image(np.ascontiguousarray(rgbs_arr[i]))
        depth_o3d = o3d.geometry.Image(np.ascontiguousarray(d_clean))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_scale=1.0,
            depth_trunc=_DEPTH_MAX_M,
            convert_rgb_to_intensity=False,
        )
        extrinsic = np.linalg.inv(poses_arr[i])
        volume.integrate(rgbd, intrinsics, extrinsic)
        integrated_frames += 1

    if integrated_frames == 0:
        raise RuntimeError("TSDF reconstruction found no valid foreground depth frames to integrate")

    _check_cancel(cancel_event)
    o3d_mesh = volume.extract_triangle_mesh()
    verts = np.asarray(o3d_mesh.vertices, dtype=np.float64)
    faces = np.asarray(o3d_mesh.triangles, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise RuntimeError("TSDF volume extraction produced an empty mesh")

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
    clean_masks_arr = np.stack(clean_masks_list, axis=0)
    req_tex_res = int(getattr(cfg, "tex_res", DEFAULT_MF_TEX_RES))
    tex_res = adaptive_tex_res(est_diam, req_tex_res) if req_tex_res >= DEFAULT_MF_TEX_RES else req_tex_res
    mesh_textured = bake_uv_texture(
        mesh_clean,
        rgbs_arr,
        depths_arr,
        clean_masks_arr,
        K_arr,
        poses_arr,
        occ_masks=occ_masks,
        tex_res=tex_res,
        opt_steps=0,
        cancel_event=cancel_event,
    )
    bake_elapsed = float(time.perf_counter() - t_bake_start)

    reproj_iou = compute_reproj_mask_iou(
        mesh_textured, masks_arr, K_arr, poses_arr, occ_masks=occ_masks
    )

    metrics: dict[str, Any] = {
        "recon_method": "tsdf_nvdiffrast",
        "tsdf_integrated_frames": int(integrated_frames),
        "n_components": int(health["n_components"]),
        "is_watertight": bool(health["is_watertight"]),
        "reproj_mask_iou": float(reproj_iou),
        "recon_elapsed_s": recon_elapsed,
        "bake_elapsed_s": bake_elapsed,
    }
    return mesh_textured, metrics
