"""Focused unit, contract, and real-GPU integration tests for Meta SAM 3D Objects."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_two_tone_box_mesh(extents=(0.06, 0.14, 0.04)) -> trimesh.Trimesh:
    """Create a watertight subdivided box with distinct front (+Z red) and back (-Z blue) vertex colors."""
    mesh = trimesh.creation.box(extents=extents)
    mesh = mesh.subdivide().subdivide()
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    cols = np.zeros((len(verts), 4), dtype=np.uint8)
    cols[:, 3] = 255
    # Distinct front/back/side colors in uint8 RGBA
    front = verts[:, 2] >= 0.0
    cols[front, :3] = [220, 40, 40]
    cols[~front, :3] = [30, 80, 220]
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=cols)
    return mesh


def test_sam3d_worker_env_isolation(monkeypatch, tmp_path):
    from src.model_free.sam3d_reconstructor import _build_sam3d_worker_env

    fake_pipeline_prefix = str(tmp_path / "envs" / "pipeline")
    fake_sam3d_prefix = str(tmp_path / "envs" / "sam3d")
    fake_sam3d_py = str(tmp_path / "envs" / "sam3d" / "bin" / "python")
    monkeypatch.setenv("PYTHONPATH", "/some/leaked/pipeline/path")
    monkeypatch.setenv("CONDA_PREFIX", fake_pipeline_prefix)
    env = _build_sam3d_worker_env(fake_sam3d_py)
    assert env["CONDA_PREFIX"] == fake_sam3d_prefix
    assert env["CUDA_HOME"] == fake_sam3d_prefix
    assert env["LIDRA_SKIP_INIT"] == "true"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert "PYTHONPATH" not in env
    assert env["PATH"].startswith(f"{fake_sam3d_prefix}/bin:")


def test_sam3d_pointmap_coordinate_conversion():
    from src.model_free.sam3d_reconstructor import _build_sam3d_pointmap

    H, W = 48, 64
    K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth = np.full((H, W), 0.5, dtype=np.float32)
    depth[0, 0] = 0.0  # invalid pixel
    mask = np.zeros((H, W), dtype=bool)
    mask[14:34, 22:42] = True

    pm = _build_sam3d_pointmap(depth, mask, K)
    assert pm is not None
    assert pm.shape == (H, W, 3) and pm.dtype == np.float32
    assert np.all(np.isnan(pm[0, 0]))
    # Check (u=42, v=34) -> OpenCV (+0.05, +0.05, 0.5) -> PyTorch3D (-0.05, -0.05, +0.5)
    np.testing.assert_allclose(pm[34, 42], [-0.05, -0.05, 0.5], atol=1e-5)

    # Sparse depth (<25 valid fg pixels) -> None (triggers MoGe fallback)
    depth_sparse = np.zeros_like(depth)
    depth_sparse[20:23, 30:33] = 0.5
    assert _build_sam3d_pointmap(depth_sparse, mask, K) is None


def test_sam3d_pose_to_cv_sim3_exact_roundtrip():
    from src.model_free.sam3d_reconstructor import (
        _R_Z2Y,
        _S_P3D_TO_CV,
        _quat_wxyz_to_matrix,
        _sam3d_pose_to_cv_sim3,
    )

    rng = np.random.default_rng(7)
    verts_glb = rng.uniform(-0.4, 0.4, size=(200, 3)) + np.array([0.05, -0.02, 0.03])
    c_mesh = verts_glb.mean(axis=0)
    verts_centered = verts_glb - c_mesh[None, :]

    # Random unit quaternion in wxyz order
    q_xyzw = Rotation.from_euler("xyz", [28.0, -64.0, 115.0], degrees=True).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    t_p3d = np.array([0.04, -0.08, 0.52], dtype=np.float64)
    s_pred = np.array([0.16, 0.16, 0.16], dtype=np.float64)

    sim3 = _sam3d_pose_to_cv_sim3(
        c_mesh, {"rotation": q_wxyz, "translation": t_p3d, "scale": s_pred}
    )
    assert sim3 is not None
    s_out, R_cv, t_cv = sim3
    assert abs(s_out - 0.16) < 1e-12
    assert abs(float(np.linalg.det(R_cv)) - 1.0) < 1e-10
    np.testing.assert_allclose(R_cv @ R_cv.T, np.eye(3), atol=1e-10)

    # Exact reference chain: GLB (Y-up) -> Z-up -> PyTorch3D cam -> OpenCV cam
    R_l2c = _quat_wxyz_to_matrix(q_wxyz)
    v_ref = (((verts_glb @ _R_Z2Y.T) * s_pred[None, :]) @ R_l2c + t_p3d[None, :]) @ _S_P3D_TO_CV
    v_got = (verts_centered * s_out) @ R_cv.T + t_cv[None, :]
    np.testing.assert_allclose(v_got, v_ref, atol=1e-10)


def test_sam3d_subprocess_cooperative_cancel(tmp_path: Path, monkeypatch):
    from src.model_free import sam3d_reconstructor
    from src.model_free.types import ReconstructionCancelledError

    fake_ckpt = tmp_path / "pipeline.yaml"
    fake_ckpt.write_text("dummy: true\n", encoding="utf-8")
    monkeypatch.setattr(
        sam3d_reconstructor,
        "_resolve_sam3d_paths",
        lambda: (tmp_path, fake_ckpt, sys.executable),
    )
    monkeypatch.setattr(
        sam3d_reconstructor,
        "_SAM3D_WORKER_SCRIPT",
        "import time; time.sleep(30)",
    )

    cancel_evt = threading.Event()

    def _trigger_cancel():
        time.sleep(0.35)
        cancel_evt.set()

    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    mask = np.ones((64, 64), dtype=bool)
    t = threading.Thread(target=_trigger_cancel, daemon=True)
    t0 = time.perf_counter()
    t.start()
    with pytest.raises(ReconstructionCancelledError):
        sam3d_reconstructor._run_sam3d_inference(rgb, mask, cancel_event=cancel_evt)
    elapsed = time.perf_counter() - t0
    t.join(timeout=2.0)
    assert elapsed < 4.0, f"Cancel took too long ({elapsed:.2f}s)"


def test_sam3d_align_and_360_color_uv_preservation(tmp_path: Path):
    from src.model_free.sam3d_reconstructor import (
        _R_Z2Y,
        _S_P3D_TO_CV,
        align_canonical_mesh_sim3,
        reconstruct_single_view,
    )
    from src.model_free.texture_baker import save_textured_mesh
    from src.model_free.types import OnboardingConfig

    # Build a synthetic camera view of a known box at z=0.50 m
    H, W = 96, 128
    K = np.array([[140.0, 0.0, 64.0], [0.0, 140.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    gt_extents = (0.08, 0.14, 0.05)
    gt_mesh = _make_two_tone_box_mesh(extents=gt_extents)

    # Render simple pinhole front face depth & mask for the axis-aligned box at z=0.50m
    z_center = 0.50
    z_front = z_center - gt_extents[2] * 0.5
    u0 = int(np.floor(K[0, 0] * (-gt_extents[0] * 0.5) / z_front + K[0, 2]))
    u1 = int(np.ceil(K[0, 0] * (gt_extents[0] * 0.5) / z_front + K[0, 2]))
    v0 = int(np.floor(K[1, 1] * (-gt_extents[1] * 0.5) / z_front + K[1, 2]))
    v1 = int(np.ceil(K[1, 1] * (gt_extents[1] * 0.5) / z_front + K[1, 2]))
    mask = np.zeros((H, W), dtype=bool)
    mask[v0:v1, u0:u1] = True
    depth = np.zeros((H, W), dtype=np.float32)
    depth[mask] = z_front
    rgb = np.full((H, W, 3), 240, dtype=np.uint8)
    rgb[mask] = [220, 40, 40]  # Red front

    # Canonical mesh scaled by 1/0.20 = 5x, placed in SAM 3D GLB Y-up convention
    s_true = 0.20
    canon = gt_mesh.copy()
    canon.vertices = (np.asarray(gt_mesh.vertices) / s_true) @ _S_P3D_TO_CV @ _R_Z2Y
    # Corresponding SAM 3D pose in PyTorch3D cam space: identity rotation, t=[0, 0, z_center], s=s_true
    sam3d_pose = {
        "rotation": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "translation": np.array([0.0, 0.0, z_center], dtype=np.float64),
        "scale": np.array([s_true, s_true, s_true], dtype=np.float64),
    }

    mesh_ob, cam_in_ob, align_info = align_canonical_mesh_sim3(
        canon, depth, mask, K, sam3d_pose=sam3d_pose, refine_steps=0
    )
    assert align_info["sam3d_pose_init_used"] is True
    assert abs(align_info["sim3_scale"] - s_true) / s_true < 0.08
    assert np.linalg.det(cam_in_ob[:3, :3]) > 0.0

    # End-to-end reconstruct_single_view preserving 360° vertex color prior into SimpleMaterial UV atlas
    cfg = OnboardingConfig(recon_method="sam3d", tex_res=128, max_faces=4000)
    mesh_tex, poses, metrics = reconstruct_single_view(
        rgb, depth, mask, K, cfg=cfg, sam3d_mesh_override=canon
    )
    assert metrics["recon_method"] == "sam3d"
    assert metrics["sam3d_used"] is True
    assert metrics["sam3d_360_color_prior_used"] is True
    assert poses.shape == (1, 4, 4)
    assert isinstance(mesh_tex.visual, trimesh.visual.texture.TextureVisuals)
    assert hasattr(mesh_tex.visual.material, "image") and mesh_tex.visual.material.image is not None

    # Verify texture contains both red (front) and blue (unseen back preserved from 360° prior!)
    tex_arr = np.asarray(mesh_tex.visual.material.image.convert("RGB"))
    has_red = bool(np.any((tex_arr[..., 0] > 170) & (tex_arr[..., 2] < 90)))
    has_blue = bool(np.any((tex_arr[..., 2] > 160) & (tex_arr[..., 0] < 90)))
    assert has_red and has_blue, "360° color prior must preserve both front red and unseen back blue"

    out_dir = tmp_path / "sam3d_export"
    obj_path = save_textured_mesh(mesh_tex, out_dir)
    assert obj_path.is_file()
    assert (out_dir / "material.mtl").is_file()
    assert (out_dir / "material_0.png").is_file()


def test_multi_frame_sam3d_selects_clean_sharp_unclipped_frame():
    from src.model_free.reconstructor import _select_best_single_view_frame
    from src.model_free.types import OnboardingConfig

    H, W = 96, 128
    rng = np.random.default_rng(123)
    sharp_tex = rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)
    blur_tex = np.full((H, W, 3), 120, dtype=np.uint8)

    # Frame 0: large mask but clipped at top border
    m0 = np.zeros((H, W), dtype=bool)
    m0[0:55, 30:95] = True
    # Frame 1: interior mask, slightly larger area, but completely blurry & half missing depth
    m1 = np.zeros((H, W), dtype=bool)
    m1[20:70, 35:90] = True
    d1 = np.full((H, W), 0.5, dtype=np.float32)
    d1[:, :62] = 0.0
    # Frame 2: clean interior mask, sharp texture, 100% valid depth
    m2 = np.zeros((H, W), dtype=bool)
    m2[22:68, 38:88] = True
    d_full = np.full((H, W), 0.5, dtype=np.float32)

    cfg = OnboardingConfig(
        recon_method="sam3d",
        min_mask_pixels=200,
        enable_hand_occlusion_filter=False,
    )
    best = _select_best_single_view_frame(
        [sharp_tex, blur_tex, sharp_tex],
        [d_full, d1, d_full],
        [m0, m1, m2],
        cfg,
    )
    assert best == 2


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
def test_real_meta_sam3d_end_to_end_gpu(tmp_path: Path):
    """Run real Meta sam-3d-objects end-to-end on real RGB-D data and verify FoundationPose loading."""
    import cv2
    from src.model_free.reconstructor import reconstruct_object_mesh
    from src.model_free.sam3d_reconstructor import is_sam3d_available
    from src.model_free.types import OnboardingConfig

    assert is_sam3d_available(), "Meta sam-3d-objects env + weights must be installed"

    seq_dir = REPO_ROOT / "offline" / "teabox_D435"
    if not (seq_dir / "rgb" / "000000.png").is_file():
        pytest.skip("offline/teabox_D435 not available")

    rgb0 = cv2.cvtColor(cv2.imread(str(seq_dir / "rgb" / "000000.png")), cv2.COLOR_BGR2RGB)
    ds = float((seq_dir / "depth_scale.txt").read_text(encoding="utf-8").strip())
    dep0 = cv2.imread(str(seq_dir / "depth" / "000000.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * ds
    msk0 = (cv2.imread(str(seq_dir / "masks" / "000000.png"), cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8) * 255
    K = np.loadtxt(str(seq_dir / "cam_K.txt"))

    save_dir = tmp_path / "sam3d_teabox"
    cfg = OnboardingConfig(recon_method="sam3d", save_dir=str(save_dir), tex_res=512, max_faces=20000)
    res = reconstruct_object_mesh([rgb0], [dep0], [msk0], K, cfg=cfg)

    assert res.metrics["recon_method"] == "sam3d"
    assert res.metrics["sam3d_used"] is True
    assert res.metrics["sam3d_used_rgbd_pointmap"] is True
    assert res.metrics["sam3d_pose_init_used"] is True
    assert res.metrics["sam3d_360_color_prior_used"] is True
    assert res.metrics["n_components"] == 1
    assert res.metrics["is_watertight"] is True
    assert res.metrics["reproj_mask_iou"] > 0.75
    assert (save_dir / "model.obj").is_file()
    assert (save_dir / "material.mtl").is_file()
    assert (save_dir / "material_0.png").is_file()
    # Metric extents sanity (teabox is roughly 0.06 x 0.08 x 0.15 m)
    ext = np.sort(np.asarray(res.mesh.extents))
    assert 0.03 < ext[0] < 0.15 and 0.08 < ext[2] < 0.25

    fp_dir = str(REPO_ROOT / "FoundationPose")
    if fp_dir not in sys.path:
        sys.path.append(fp_dir)
    import Utils

    reloaded = trimesh.load(str(save_dir / "model.obj"), force="mesh")
    mt = Utils.make_mesh_tensors(reloaded, device="cuda")
    assert "tex" in mt and tuple(mt["tex"].shape) == (1, 512, 512, 3)


def test_depth_extrusion_hull_offcenter_object_not_clipped():
    """Verify off-center objects strictly right/below principal point are not clipped by z_max_box."""
    from src.model_free.sam3d_reconstructor import reconstruct_depth_extrusion_hull
    from src.model_free.types import OnboardingConfig

    H, W = 96, 128
    K = np.array([[140.0, 0.0, 64.0], [0.0, 140.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Place object strictly right of cx=64 and below cy=48 at z=0.45 m
    u0, u1 = 92, 118
    v0, v1 = 64, 88
    z_front = 0.45
    mask = np.zeros((H, W), dtype=bool)
    mask[v0:v1, u0:u1] = True
    depth = np.zeros((H, W), dtype=np.float32)
    depth[mask] = z_front
    rgb = np.full((H, W, 3), 200, dtype=np.uint8)
    rgb[mask] = [50, 180, 90]

    cfg = OnboardingConfig(recon_method="auto", tex_res=128, max_faces=4000)
    mesh, poses, metrics = reconstruct_depth_extrusion_hull(rgb, depth, mask, K, cfg)
    assert metrics["reproj_mask_iou"] > 0.72, (
        f"Off-center depth extrusion hull was clipped (reproj_mask_iou={metrics['reproj_mask_iou']:.3f})"
    )
    expected_w = (u1 - u0) * z_front / K[0, 0]
    expected_h = (v1 - v0) * z_front / K[1, 1]
    assert mesh.extents[0] >= 0.75 * expected_w
    assert mesh.extents[1] >= 0.75 * expected_h


def test_sam3d_persistent_worker_partial_line_cancel_and_error_timer(tmp_path: Path, monkeypatch):
    """Verify persistent worker handles partial non-newline cancel, error idle-timer, and Popen cleanup."""
    from src.model_free import sam3d_reconstructor
    from src.model_free.types import ReconstructionCancelledError

    fake_ckpt = tmp_path / "pipeline.yaml"
    fake_ckpt.write_text("dummy: true\n", encoding="utf-8")

    # 1. Partial line without newline must still honor cancel_event promptly (os.read, no readline hang)
    partial_script = (
        "import json, sys, time\n"
        "sys.stdout.write(json.dumps({'ready': True}) + '\\n'); sys.stdout.flush()\n"
        "for _ in sys.stdin:\n"
        "    sys.stdout.write('{\"ok\": '); sys.stdout.flush()\n"
        "    time.sleep(30)\n"
    )
    monkeypatch.setattr(sam3d_reconstructor, "_SAM3D_DAEMON_SCRIPT", partial_script)
    worker = sam3d_reconstructor._Sam3DPersistentWorker()
    cancel_evt = threading.Event()
    t_c = threading.Thread(target=lambda: (time.sleep(0.35), cancel_evt.set()), daemon=True)
    t0 = time.perf_counter()
    t_c.start()
    with pytest.raises(ReconstructionCancelledError):
        worker.infer(
            tmp_path,
            fake_ckpt,
            sys.executable,
            {"seed": 1},
            need_depth_model=False,
            timeout_s=10.0,
            cancel_event=cancel_evt,
        )
    elapsed = time.perf_counter() - t0
    t_c.join(timeout=2.0)
    assert elapsed < 3.0, f"Partial-line cancel hung ({elapsed:.2f}s)"
    assert worker._proc is None and worker._stderr_path is None

    # 2. ok=False error response must still schedule idle shutdown timer (no immortal daemon)
    err_script = (
        "import json, sys\n"
        "sys.stdout.write(json.dumps({'ready': True}) + '\\n'); sys.stdout.flush()\n"
        "for _ in sys.stdin:\n"
        "    sys.stdout.write(json.dumps({'ok': False, 'error': 'boom'}) + '\\n'); sys.stdout.flush()\n"
    )
    monkeypatch.setattr(sam3d_reconstructor, "_SAM3D_DAEMON_SCRIPT", err_script)
    monkeypatch.setenv("SAM3D_WORKER_IDLE_TIMEOUT_S", "0.4")
    worker2 = sam3d_reconstructor._Sam3DPersistentWorker()
    try:
        with pytest.raises(RuntimeError, match="boom"):
            worker2.infer(
                tmp_path,
                fake_ckpt,
                sys.executable,
                {"seed": 1},
                need_depth_model=False,
                timeout_s=5.0,
                cancel_event=None,
            )
        assert worker2._idle_timer is not None
        time.sleep(0.8)
        assert worker2._proc is None and worker2._stderr_path is None
    finally:
        worker2.shutdown()

    # 3. Failed Popen must clean up temp stderr file without leaking
    worker3 = sam3d_reconstructor._Sam3DPersistentWorker()
    with pytest.raises(OSError):
        worker3.infer(
            tmp_path,
            fake_ckpt,
            str(tmp_path / "nonexistent_python_bin"),
            {"seed": 1},
            need_depth_model=False,
            timeout_s=5.0,
            cancel_event=None,
        )
    assert worker3._stderr_fh is None and worker3._stderr_path is None

