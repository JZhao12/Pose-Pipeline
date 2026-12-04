"""Adversarial & boundary regression tests for model-free 3D reconstruction (Gate 2 Challenger)."""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
FP_DIR = ROOT / "FoundationPose"

for _p in (str(ROOT), str(SRC_DIR), str(FP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.model_free.reconstructor import reconstruct_object_mesh
from src.model_free.sam3d_reconstructor import reconstruct_single_view
from src.model_free.tsdf_reconstructor import compute_reproj_mask_iou
from src.model_free.types import OnboardingConfig, ReconstructionCancelledError


def _make_quadrant_box_mesh(extents=(0.12, 0.14, 0.08)) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=extents)
    mesh = box.subdivide().subdivide().subdivide().subdivide()
    verts = mesh.vertices
    vcols = np.zeros((len(verts), 4), dtype=np.uint8)
    vcols[:, 3] = 255
    for i, (x, y, z) in enumerate(verts):
        if y < 0 and x < 0:
            col = [240, 20, 20]    # Top-Left: Red
        elif y < 0 and x >= 0:
            col = [20, 220, 20]    # Top-Right: Green
        elif y >= 0 and x < 0:
            col = [20, 20, 240]    # Bot-Left: Blue
        else:
            col = [240, 230, 20]   # Bot-Right: Yellow
        if z > 0:
            col = [int(c * 0.65) for c in col]
        vcols[i, :3] = col
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=vcols)
    return mesh


def _make_chiral_l_mesh() -> trimesh.Trimesh:
    b1 = trimesh.creation.box(extents=(0.06, 0.14, 0.05))
    b2 = trimesh.creation.box(extents=(0.08, 0.04, 0.05))
    b2.apply_translation([0.05, -0.05, 0.0])
    b3 = trimesh.creation.box(extents=(0.04, 0.04, 0.07))
    b3.apply_translation([-0.02, 0.04, 0.03])
    m = trimesh.util.concatenate([b1, b2, b3])
    m.vertices -= 0.5 * (m.bounds[0] + m.bounds[1])
    return m


def _make_orbit_poses(n_views: int = 12, radius: float = 0.45, elev_deg: float = 15.0) -> np.ndarray:
    poses = []
    center = np.zeros(3, dtype=np.float64)
    for i in range(n_views):
        az = 2.0 * np.pi * i / n_views
        el = np.radians(elev_deg * np.sin(2.0 * az))
        cam_pos = np.array(
            [
                radius * np.cos(el) * np.sin(az),
                -radius * np.sin(el),
                -radius * np.cos(el) * np.cos(az),
            ],
            dtype=np.float64,
        )
        forward = center - cam_pos
        forward /= np.linalg.norm(forward)
        world_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(world_down, forward)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        down /= np.linalg.norm(down)
        R = np.stack([right, down, forward], axis=1)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = cam_pos
        poses.append(T)
    return np.stack(poses, axis=0)


def _render_views_fp(mesh: trimesh.Trimesh, cam_in_obs: np.ndarray, K: np.ndarray, H: int = 240, W: int = 320):
    import nvdiffrast.torch as dr
    import torch
    import Utils as fp_utils

    device = torch.device("cuda")
    glctx = dr.RasterizeCudaContext(device=device)
    ob_in_cams = torch.as_tensor(np.linalg.inv(cam_in_obs).astype(np.float32), device=device)
    mesh_tensors = fp_utils.make_mesh_tensors(mesh, device=device)
    colors, depths, _ = fp_utils.nvdiffrast_render(
        K=K.astype(np.float32),
        H=H,
        W=W,
        ob_in_cams=ob_in_cams,
        glctx=glctx,
        mesh_tensors=mesh_tensors,
        use_light=False,
    )
    rgbs_u8 = (colors.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    depths_f = depths.cpu().numpy().astype(np.float32)
    masks = (depths_f > 0.005).astype(bool)
    return rgbs_u8, depths_f, masks


# -----------------------------------------------------------------------------
# CPU Error-Contract & Config Validation Regressions
# -----------------------------------------------------------------------------


def test_online_config_allows_single_view_onboarding_frames_1():
    """Single-view CLI (--allow-single-view --onboarding-frames 1) must pass OnlineConfig.validate()."""
    from online.backend import OnlineConfig

    OnlineConfig(
        mode="model-free",
        allow_single_view=True,
        onboarding_max_frames=1,
    ).validate()

    OnlineConfig(
        mode="model-free",
        recon_method="sam3d",
        onboarding_max_frames=1,
    ).validate()

    with pytest.raises(ValueError):
        OnlineConfig(
            mode="model-free",
            allow_single_view=False,
            recon_method="auto",
            onboarding_max_frames=1,
        ).validate()


def test_explicit_sam3d_without_weights_raises_runtime_error(monkeypatch):
    """Explicit recon_method='sam3d' must fail loudly with RuntimeError when weights are missing."""
    from src.model_free import sam3d_reconstructor

    monkeypatch.setattr(sam3d_reconstructor, "is_sam3d_available", lambda: False)
    monkeypatch.setattr(
        sam3d_reconstructor, "_resolve_sam3d_paths", lambda: (None, None, None)
    )
    rgb0 = np.zeros((120, 160, 3), dtype=np.uint8)
    dep0 = np.full((120, 160), 0.5, dtype=np.float32)
    msk0 = np.zeros((120, 160), dtype=bool)
    msk0[30:90, 40:120] = True
    K0 = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])

    with pytest.raises(RuntimeError):
        reconstruct_object_mesh(
            [rgb0],
            [dep0],
            [msk0],
            K0,
            cfg=OnboardingConfig(recon_method="sam3d", enable_hand_occlusion_filter=False),
        )


def test_auto_single_view_sparse_depth_raises_value_error(monkeypatch):
    """recon_method='auto' with N=1 and < 25 valid depth pixels (no SAM 3D) must raise ValueError."""
    from src.model_free import sam3d_reconstructor

    monkeypatch.setattr(sam3d_reconstructor, "is_sam3d_available", lambda: False)
    rgb0 = np.zeros((120, 160, 3), dtype=np.uint8)
    dep0 = np.zeros((120, 160), dtype=np.float32)
    dep0[50:54, 60:65] = 0.5  # 20 valid pixels (< 25)
    msk0 = np.zeros((120, 160), dtype=bool)
    msk0[30:90, 40:120] = True
    K0 = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match="25"):
        reconstruct_object_mesh(
            [rgb0],
            [dep0],
            [msk0],
            K0,
            cfg=OnboardingConfig(recon_method="auto", enable_hand_occlusion_filter=False),
        )


# -----------------------------------------------------------------------------
# GPU Differential & Boundary Regressions (PP_GPU_TESTS=1)
# -----------------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
@pytest.mark.parametrize("method", ["2dgs", "tsdf_nvdiffrast"])
def test_uv_texture_orientation_matches_foundationpose_render_gpu(tmp_path: Path, method: str):
    """Exported model.obj rendered via FoundationPose must not flip UV V or swap RGB channels."""
    H, W = 240, 320
    K = np.array([[250.0, 0.0, 160.0], [0.0, 250.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    gt_mesh = _make_quadrant_box_mesh(extents=(0.12, 0.14, 0.08))
    poses = _make_orbit_poses(n_views=12, radius=0.45, elev_deg=15.0)
    rgbs, depths, masks = _render_views_fp(gt_mesh, poses, K, H=H, W=W)

    save_dir = tmp_path / f"uv_{method}"
    cfg = OnboardingConfig(
        recon_method=method,
        n_step=250,
        mesh_resolution=0.003,
        tex_res=256,
        save_dir=str(save_dir),
        enable_hand_occlusion_filter=False,
    )
    res = reconstruct_object_mesh(rgbs, depths, masks, K, cam_in_obs=poses, cfg=cfg)
    loaded = trimesh.load(str(save_dir / "model.obj"), force="mesh")
    assert isinstance(loaded.visual, trimesh.visual.texture.TextureVisuals)

    ren_rgbs, _, ren_masks = _render_views_fp(loaded, res.cam_in_obs, K, H=H, W=W)
    k0 = res.keyframe_indices.index(0)
    rm0 = ren_masks[k0]
    ys, xs = np.where(masks[0])
    cy_m, cx_m = np.mean(ys), np.mean(xs)
    yy, xx = np.ogrid[:H, :W]

    tl = ren_rgbs[k0][rm0 & (yy < cy_m - 6) & (xx < cx_m - 6)].mean(axis=0)
    tr = ren_rgbs[k0][rm0 & (yy < cy_m - 6) & (xx > cx_m + 6)].mean(axis=0)
    bl = ren_rgbs[k0][rm0 & (yy > cy_m + 6) & (xx < cx_m - 6)].mean(axis=0)
    br = ren_rgbs[k0][rm0 & (yy > cy_m + 6) & (xx > cx_m + 6)].mean(axis=0)

    assert tl[0] > 170 and tl[1] < 80 and tl[2] < 80, f"TL not red: {tl}"
    assert tr[1] > 160 and tr[0] < 80 and tr[2] < 80, f"TR not green: {tr}"
    assert bl[2] > 170 and bl[0] < 80 and bl[1] < 80, f"BL not blue: {bl}"
    assert br[0] > 170 and br[1] > 160 and br[2] < 80, f"BR not yellow: {br}"


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
def test_single_view_sim3_5x_chiral_alignment_gpu():
    """Sim(3) alignment of a 5x scaled + rotated chiral mesh must recover scale & proper SO(3)."""
    from scipy.spatial.transform import Rotation

    H, W = 240, 320
    K = np.array([[250.0, 0.0, 160.0], [0.0, 250.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    gt_chiral = _make_chiral_l_mesh()
    T_cam_gt = np.eye(4, dtype=np.float64)
    T_cam_gt[:3, 3] = [0.0, 0.0, -0.50]
    rgbs, deps, msks = _render_views_fp(gt_chiral, T_cam_gt[None], K, H=H, W=W)

    canon = gt_chiral.copy()
    T_rand = np.eye(4, dtype=np.float64)
    T_rand[:3, :3] = Rotation.from_euler("xyz", [37.0, -52.0, 23.0], degrees=True).as_matrix() * 5.0
    T_rand[:3, 3] = [1.2, -0.7, 2.3]
    canon.apply_transform(T_rand)

    cfg = OnboardingConfig(recon_method="sam3d", tex_res=256, enable_hand_occlusion_filter=False)
    mesh_rec, cam_rec, metrics = reconstruct_single_view(
        rgbs[0], deps[0], msks[0], K, cfg, sam3d_mesh_override=canon
    )
    assert abs(metrics["sim3_scale"] - 0.2) / 0.2 < 0.15
    assert np.linalg.det(cam_rec[0, :3, :3]) > 0.0
    ext_err = np.max(np.abs(np.sort(mesh_rec.extents) - np.sort(gt_chiral.extents)) / np.sort(gt_chiral.extents))
    assert ext_err < 0.15


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
def test_2dgs_rigid_occluder_guard_prevents_hole_carving_gpu():
    """Closer unmasked rigid occluders must not carve holes into target geometry in 2dgs."""
    H, W = 240, 320
    K = np.array([[250.0, 0.0, 160.0], [0.0, 250.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    gt_mesh = _make_quadrant_box_mesh(extents=(0.12, 0.14, 0.08))
    poses = _make_orbit_poses(n_views=12, radius=0.45, elev_deg=15.0)
    rgbs, depths, masks = _render_views_fp(gt_mesh, poses, K, H=H, W=W)

    rgbs_occ, depths_occ, masks_occ = rgbs.copy(), depths.copy(), masks.copy()
    for i in range(0, 12, 2):
        ys, xs = np.where(masks[i])
        u0, u1 = int(np.percentile(xs, 30)), int(np.percentile(xs, 75))
        v0, v1 = int(np.percentile(ys, 20)), int(np.percentile(ys, 80))
        z_obj_min = float(depths[i][masks[i]].min())
        masks_occ[i, v0:v1, u0:u1] = False
        depths_occ[i, v0:v1, u0:u1] = max(0.05, z_obj_min - 0.06)
        rgbs_occ[i, v0:v1, u0:u1] = [180, 160, 150]

    cfg = OnboardingConfig(
        recon_method="2dgs",
        n_step=300,
        mesh_resolution=0.003,
        tex_res=256,
        enable_hand_occlusion_filter=False,
    )
    res_occ = reconstruct_object_mesh(rgbs_occ, depths_occ, masks_occ, K, cam_in_obs=poses, cfg=cfg)
    assert res_occ.metrics["n_components"] == 1
    iou_vs_gt = compute_reproj_mask_iou(res_occ.mesh, masks, K, res_occ.cam_in_obs)
    assert iou_vs_gt > 0.90


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
def test_2dgs_mid_training_cancel_leaves_no_model_obj_gpu(tmp_path: Path):
    """Mid-training cancel_event on 2dgs must raise ReconstructionCancelledError with no leftover model.obj."""
    H, W = 240, 320
    K = np.array([[250.0, 0.0, 160.0], [0.0, 250.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    gt_mesh = _make_quadrant_box_mesh(extents=(0.12, 0.14, 0.08))
    poses = _make_orbit_poses(n_views=8, radius=0.45, elev_deg=15.0)
    rgbs, depths, masks = _render_views_fp(gt_mesh, poses, K, H=H, W=W)

    save_dir = tmp_path / "cancel_2dgs"
    cancel_evt = threading.Event()
    timer = threading.Timer(0.8, cancel_evt.set)
    t0 = time.perf_counter()
    timer.start()
    try:
        with pytest.raises(ReconstructionCancelledError):
            reconstruct_object_mesh(
                rgbs,
                depths,
                masks,
                K,
                cam_in_obs=poses,
                cfg=OnboardingConfig(
                    recon_method="2dgs",
                    n_step=2000,
                    tex_res=256,
                    save_dir=str(save_dir),
                    enable_hand_occlusion_filter=False,
                ),
                cancel_event=cancel_evt,
            )
    finally:
        timer.cancel()

    assert time.perf_counter() - t0 < 10.0
    assert not (save_dir / "model.obj").exists()
