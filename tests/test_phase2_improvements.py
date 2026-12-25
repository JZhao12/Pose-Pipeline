"""Phase 2 架构升级与极限优化专项回归测试（P2-1 ~ P2-4）。"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
FP_DIR = ROOT / "FoundationPose"
for _p in (str(ROOT), str(SRC_DIR), str(FP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# P2-1: 推理引擎配置、编译缓存、SAM 2.1 变体解析与 LOD 代理网格
# ---------------------------------------------------------------------------

def test_p2_compile_cache_and_toggle(monkeypatch):
    from src.config import ensure_writable_compile_cache, is_torch_compile_enabled

    ensure_writable_compile_cache()
    assert os.environ.get("TORCHINDUCTOR_CACHE_DIR")

    monkeypatch.delenv("PP_TORCH_COMPILE", raising=False)
    assert is_torch_compile_enabled(deterministic=False) is True
    assert is_torch_compile_enabled(deterministic=True) is False

    monkeypatch.setenv("PP_TORCH_COMPILE", "0")
    assert is_torch_compile_enabled(deterministic=False) is False

    monkeypatch.setenv("PP_TORCH_COMPILE", "1")
    assert is_torch_compile_enabled(deterministic=False) is True
    assert is_torch_compile_enabled(deterministic=True) is False


def test_p2_resolve_sam2_variant(tmp_path, monkeypatch):
    from src.config import resolve_sam2_variant

    (tmp_path / "sam2.1_hiera_large.pt").write_bytes(b"l")
    (tmp_path / "sam2.1_hiera_base_plus.pt").write_bytes(b"bp")

    cfg_l, ckpt_l = resolve_sam2_variant("large", checkpoints_dir=str(tmp_path))
    assert cfg_l.endswith("sam2.1_hiera_l.yaml")
    assert ckpt_l.endswith("sam2.1_hiera_large.pt")

    cfg_bp, ckpt_bp = resolve_sam2_variant("b+", checkpoints_dir=str(tmp_path))
    assert cfg_bp.endswith("sam2.1_hiera_b+.yaml")
    assert ckpt_bp.endswith("sam2.1_hiera_base_plus.pt")

    # Missing 'small' checkpoint falls back cleanly to available checkpoint
    cfg_fb, ckpt_fb = resolve_sam2_variant("small", checkpoints_dir=str(tmp_path))
    assert os.path.isfile(ckpt_fb)
    assert cfg_fb.endswith("sam2.1_hiera_l.yaml")

    monkeypatch.setenv("PP_SAM2_VARIANT", "base_plus")
    cfg_env, ckpt_env = resolve_sam2_variant(None, checkpoints_dir=str(tmp_path))
    assert cfg_env.endswith("sam2.1_hiera_b+.yaml")
    assert ckpt_env.endswith("sam2.1_hiera_base_plus.pt")


def test_p2_foundationpose_raster_lod_mesh():
    from FoundationPose.estimater import _build_raster_lod_mesh

    # Low-face mesh passes through unchanged
    box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    assert _build_raster_lod_mesh(box, max_faces=100, target_faces=50) is box

    # High-face mesh with vertex colors is decimated while keeping colors
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=0.08)  # 20,480 faces
    assert len(sphere.faces) > 20000
    vcols = np.full((len(sphere.vertices), 4), [200, 100, 50, 255], dtype=np.uint8)
    sphere.visual.vertex_colors = vcols
    lod = _build_raster_lod_mesh(sphere, max_faces=10000, target_faces=4000)
    assert lod is not sphere
    assert len(lod.faces) <= 4500
    assert lod.visual.vertex_colors is not None
    assert len(lod.visual.vertex_colors) == len(lod.vertices)


# ---------------------------------------------------------------------------
# P2-2: 伪对称轴自动挖掘与 180° 翻转判定
# ---------------------------------------------------------------------------

def test_p2_pseudo_symmetry_discovery_and_jump_detection():
    from src.multi_tracker import ObjectTrack

    # Asymmetric textured rectangular box -> should discover 3 OBB 180° pseudo-symmetry flips
    box = trimesh.creation.box(extents=[0.06, 0.10, 0.08]).subdivide().subdivide()
    tr = ObjectTrack.__new__(ObjectTrack)
    tr.name = "test_box"
    tr.to_origin, extents = trimesh.bounds.oriented_bounds(box)
    tr._mesh_diameter = float(np.linalg.norm(extents))
    flips = tr._compute_pseudo_sym_flips(box, symmetry_tfs=None, continuous_axes=None)
    assert len(flips) == 3

    # Declared symmetric object -> must return empty list (never interfere with true symmetries)
    sym_tfs = np.stack([np.eye(4), np.diag([-1, -1, 1, 1])], axis=0)
    assert tr._compute_pseudo_sym_flips(box, symmetry_tfs=sym_tfs, continuous_axes=None) == []
    assert tr._compute_pseudo_sym_flips(box, symmetry_tfs=None, continuous_axes=np.array([[0.0, 0.0, 1.0]])) == []

    # Flip jump classifier: 180° flip vs small 15° rotation
    tr._pseudo_sym_flips = flips
    base = np.eye(4, dtype=np.float64)
    base[:3, 3] = [0.0, 0.0, 0.7]
    flipped = base @ flips[0]
    assert tr._is_pseudo_sym_flip_jump(base, flipped) is True

    theta = np.deg2rad(15.0)
    small_rot = base.copy()
    small_rot[:3, :3] = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    assert tr._is_pseudo_sym_flip_jump(base, small_rot) is False


# ---------------------------------------------------------------------------
# P2-3: 纹理先验融合烘焙 & sam3d_hybrid 混合重建契约
# ---------------------------------------------------------------------------

def test_p2_texture_baker_reuse_uv_and_prior_blending_cpu():
    from src.model_free.texture_baker import bake_uv_texture

    # Create a simple UV-mapped box with a distinctive red SAM 3D prior texture
    box = trimesh.creation.box(extents=[0.10, 0.10, 0.10])
    uvs = np.zeros((len(box.vertices), 2), dtype=np.float32)
    uvs[:, 0] = np.clip((box.vertices[:, 0] + 0.05) / 0.10, 0.05, 0.95)
    uvs[:, 1] = np.clip((box.vertices[:, 1] + 0.05) / 0.10, 0.05, 0.95)
    prior_img = Image.fromarray(np.full((64, 64, 3), [220, 40, 40], dtype=np.uint8))
    box.visual = trimesh.visual.texture.TextureVisuals(
        uv=uvs,
        image=prior_img,
        material=trimesh.visual.material.SimpleMaterial(image=prior_img),
    )

    # Single view observing only +Z side with blue RGB
    H, W = 64, 64
    K = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.full((1, H, W, 3), [20, 40, 230], dtype=np.uint8)
    depth = np.full((1, H, W), 0.45, dtype=np.float32)
    mask = np.ones((1, H, W), dtype=np.uint8) * 255
    # Camera sits at z=+0.50 looking toward origin (cam_in_ob: +Z_cam -> -Z_ob)
    cam_in_ob = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.50],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)[None]

    baked = bake_uv_texture(
        box, rgb, depth, mask, K, cam_in_ob,
        tex_res=64, use_gpu=False, reuse_existing_uv=True, blend_with_prior=True,
    )
    assert len(baked.vertices) == len(box.vertices)
    tex_img_pil = getattr(baked.visual, "image", None) or getattr(baked.visual.material, "image", None)
    assert tex_img_pil is not None
    tex_arr = np.asarray(tex_img_pil.convert("RGB"))
    # Unobserved background texels should retain the red SAM 3D prior (~220, 40, 40), not gray (128, 128, 128)
    assert float(tex_arr[0, 0, 0]) > 180.0
    assert float(tex_arr[0, 0, 2]) < 80.0


def test_p2_sam3d_hybrid_config_validation():
    from src.model_free.reconstructor import _validate_config
    from src.model_free.types import OnboardingConfig
    from src.online.backend import OnlineConfig

    cfg_mf = OnboardingConfig(recon_method="sam3d_hybrid", num_keyframes=4, max_onboarding_frames=8)
    _validate_config(cfg_mf)

    cfg_on = OnlineConfig(recon_method="sam3d_hybrid")
    cfg_on.validate()


# ---------------------------------------------------------------------------
# P2-4: 在线真·多物体追踪（Backend + CLI + GUI）
# ---------------------------------------------------------------------------

def test_p2_online_multi_object_backend_end_to_end(tmp_path):
    from src.online.backend import OnlineConfig, OnlinePoseBackend, OnlineState, TrackingTelemetry
    from src.online.camera import FrameSource, RGBDFrame
    from src.online.cnos_service import SegmentResult

    # Build two minimal object assets on disk
    objs_dir = tmp_path / "objects"
    for name in ("box_a", "box_b"):
        mdir = objs_dir / name / "mesh"
        mdir.mkdir(parents=True)
        trimesh.creation.box(extents=[0.08, 0.08, 0.08]).export(str(mdir / "mesh.obj"))

    K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    class _DummySource(FrameSource):
        def __init__(self):
            self._idx = 0
            self._opened = False

        def start(self):
            self._opened = True

        def close(self):
            self._opened = False

        @property
        def is_open(self):
            return self._opened

        @property
        def intrinsics(self):
            return K

        @property
        def image_size(self):
            return (64, 64)

        @property
        def source_info(self):
            return "dummy_multi"

        def read(self, timeout_s: float = 1.0):
            time.sleep(0.01)
            self._idx += 1
            return RGBDFrame(
                frame_id=f"{self._idx:06d}",
                index=self._idx,
                color_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
                depth_m=np.full((64, 64), 0.7, dtype=np.float32),
                K=K,
                timestamp=time.monotonic(),
            )

    class _FakeTrack:
        def __init__(self, name):
            self.name = name
            self.kf_state = None
            self.fail_count = 0
            self.kf = SimpleNamespace(measurement_noise_scale=0.05)
            self.est = SimpleNamespace(refiner=None, glctx=None, mesh_tensors=None)

        def register(self, color, depth, K, mask, iteration):
            self.kf_state = ("ok", "ok")
            p = np.eye(4, dtype=np.float64)
            p[:3, 3] = [0.05 if self.name == "box_a" else -0.05, 0.0, 0.7]
            return p

        def track(self, color, depth, K, bbox_2d, iteration, frame_id, obj_mask=None, est_refine_iter=None, dt_s=None):
            p = np.eye(4, dtype=np.float64)
            p[:3, 3] = [0.05 if self.name == "box_a" else -0.05, 0.01, 0.7]
            return p

        def draw(self, K, img, pose, color=(0, 255, 0), label=None):
            return img

    class _FakeCutie:
        def reset(self):
            pass

        def initialize(self, img, init_info):
            return [4, 4, 20, 20]

        def track_mask(self, img):
            lbl = np.zeros((64, 64), dtype=np.uint8)
            lbl[4:24, 4:24] = 1
            lbl[36:56, 36:56] = 2
            return lbl

        def _parse_output(self, m):
            ys, xs = np.nonzero(m > 0)
            if len(xs) == 0:
                return [-1, -1, 0, 0]
            return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]

    class _FakePool:
        def __init__(self):
            self.tracker_2d = _FakeCutie()

        def ensure_loaded(self, status_cb=None):
            pass

        def create_track(self, name, mesh, kf_scale, debug_dir, **kw):
            return _FakeTrack(name)

    class _FakeCNOS:
        def __init__(self):
            self._ref_feats_cache = {}

        def prepare_object(self, obj_name, **kw):
            self._ref_feats_cache[obj_name] = ("sig", None)

        def segment_multi(self, color_rgb, obj_names, **kw):
            m1 = np.zeros((64, 64), dtype=np.uint8); m1[4:24, 4:24] = 1
            m2 = np.zeros((64, 64), dtype=np.uint8); m2[36:56, 36:56] = 1
            res = {
                "box_a": SegmentResult(mask=m1, overlay_rgb=color_rgb.copy(), best_score=0.88, bbox_xywh=[4, 4, 20, 20], num_proposals=10, num_matched=1, elapsed_ms=12.0),
                "box_b": SegmentResult(mask=m2, overlay_rgb=color_rgb.copy(), best_score=0.81, bbox_xywh=[36, 36, 20, 20], num_proposals=10, num_matched=1, elapsed_ms=12.0),
            }
            return res, color_rgb.copy(), 12.0

    cfg = OnlineConfig(objects_dir=str(objs_dir), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(source=_DummySource(), config=cfg, model_pool=_FakePool(), cnos_service=_FakeCNOS())
    tels: list[TrackingTelemetry] = []
    backend._on_telemetry = lambda t: tels.append(t)

    def _wait(cond, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    backend.start()
    try:
        assert _wait(lambda: backend.state == OnlineState.IDLE)
        backend.load_objects(["box_a", "box_b"])
        assert _wait(lambda: backend.state == OnlineState.READY)
        tel_ready = backend.get_telemetry()
        assert tel_ready.active_objects == ["box_a", "box_b"]

        backend.request_segment(auto_track=True)
        assert _wait(lambda: backend.state == OnlineState.TRACKING)
        assert _wait(lambda: any(
            t.state == OnlineState.TRACKING
            and t.per_object_poses.get("box_a") is not None
            and t.per_object_poses.get("box_b") is not None
            for t in tels
        ))
        tel_trk = backend.get_telemetry()
        assert tel_trk.active_objects == ["box_a", "box_b"]
        assert tel_trk.per_object_poses["box_a"] is not None
        assert tel_trk.per_object_poses["box_b"] is not None
    finally:
        backend.stop(wait=True)


def test_p2_cli_parser_extensions():
    from src.run_online import build_arg_parser

    parser = build_arg_parser()
    args = parser.parse_args([
        "--objects", "tissue,hand_cream",
        "--recon-method", "sam3d_hybrid",
        "--sam2-variant", "base_plus",
        "--no-compile",
    ])
    assert args.objects == "tissue,hand_cream"
    assert args.recon_method == "sam3d_hybrid"
    assert args.sam2_variant == "base_plus"
    assert args.no_compile is True


def test_p2_gui_multi_object_and_sam3d_hybrid_widgets(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from src.online.backend import OnlineConfig, OnlinePoseBackend
    from src.online.camera import FrameSource, RGBDFrame
    from src.online.gui import OnlineMainWindow

    objs_dir = tmp_path / "objs"
    for name in ("obj_a", "obj_b"):
        mdir = objs_dir / name / "mesh"
        mdir.mkdir(parents=True)
        trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(str(mdir / "mesh.obj"))

    K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    class _Src(FrameSource):
        def __init__(self):
            self._r = False

        def start(self):
            self._r = True

        def close(self):
            self._r = False

        @property
        def is_open(self):
            return self._r

        @property
        def intrinsics(self):
            return K

        @property
        def image_size(self):
            return (64, 64)

        @property
        def source_info(self):
            return "gui_multi"

        def read(self, timeout_s: float = 1.0):
            time.sleep(0.02)
            return RGBDFrame(
                frame_id="000001", index=0,
                color_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
                depth_m=np.full((64, 64), 0.7, dtype=np.float32),
                K=K, timestamp=time.monotonic(),
            )

    app = QApplication.instance() or QApplication([])
    be = OnlinePoseBackend(
        source=_Src(),
        config=OnlineConfig(objects_dir=str(objs_dir), cache_dir=str(tmp_path / "cache")),
    )
    called_multi = []
    be.load_objects = lambda names, force_rerender=False: called_multi.append(list(names))
    win = OnlineMainWindow(backend=be, initial_objects=["obj_a", "obj_b"])
    try:
        # Recon method combo exposes SAM 3D Hybrid
        assert win.recon_method_combo.findData("sam3d_hybrid") >= 0
        # Multi-object checkbox & checked list populated automatically
        assert win.chk_multi_object.isChecked() is True
        assert win.multi_obj_list.count() == 2
        win.on_initialise()
        assert called_multi == [["obj_a", "obj_b"]]
    finally:
        win.close()
        be.stop(wait=True)
        app.processEvents()


def test_p2_hybrid_refine_y_orientation_and_convergence():
    """Verify refine_poses_against_mesh matches image y-down orientation and recovers perturbed poses."""
    import torch
    if os.environ.get("PP_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("GPU test requires PP_GPU_TESTS=1 and CUDA")
    try:
        import nvdiffrast.torch as dr
    except Exception:
        pytest.skip("nvdiffrast unavailable")

    from src.model_free.hybrid_reconstructor import refine_poses_against_mesh
    from src.model_free.texture_baker import (
        _GLCAM_IN_CVCAM,
        _get_glctx,
        _projection_matrix_from_intrinsics_ydown,
    )

    mesh = trimesh.creation.box(extents=[0.08, 0.06, 0.05])
    H, W = 160, 160
    K = np.array([[220.0, 0.0, 80.0], [0.0, 220.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Off-center vertical placements (+y and -y) so any Y-flip yields IoU == 0.0
    ob_gt_0 = np.eye(4, dtype=np.float64)
    ob_gt_0[:3, 3] = [0.02, -0.09, 0.55]

    ang = np.deg2rad(25.0)
    ob_gt_1 = np.eye(4, dtype=np.float64)
    ob_gt_1[:3, :3] = np.array([
        [np.cos(ang), 0.0, np.sin(ang)],
        [0.0, 1.0, 0.0],
        [-np.sin(ang), 0.0, np.cos(ang)],
    ])
    ob_gt_1[:3, 3] = [-0.03, 0.09, 0.52]

    # Render exact GT masks and depths in image y-down convention
    device = torch.device("cuda")
    glctx = _get_glctx(device)
    verts_t = torch.as_tensor(np.asarray(mesh.vertices, dtype=np.float32), device=device)
    faces_t = torch.as_tensor(np.asarray(mesh.faces, dtype=np.int32), device=device)
    verts_h = torch.cat([verts_t, torch.ones((verts_t.shape[0], 1), device=device)], dim=-1)
    proj_t = torch.as_tensor(_projection_matrix_from_intrinsics_ydown(K.astype(np.float32), H, W, 0.01, 10.0), device=device)
    gl_in_cv = torch.as_tensor(_GLCAM_IN_CVCAM, device=device)
    obs_gt_t = torch.as_tensor(np.stack([ob_gt_0, ob_gt_1], axis=0).astype(np.float32), device=device)
    with torch.no_grad():
        v_cam = torch.einsum("mij,vj->mvi", obs_gt_t[:, :3, :], verts_h)
        v_cam_h = torch.cat([v_cam, torch.ones_like(v_cam[..., :1])], dim=-1)
        v_clip = torch.einsum("ij,mvj->mvi", proj_t, torch.einsum("ij,mvj->mvi", gl_in_cv, v_cam_h)).contiguous()
        rast, _ = dr.rasterize(glctx, v_clip, faces_t, resolution=[H, W])
        z_img, _ = dr.interpolate(v_cam[..., 2:3].contiguous(), rast, faces_t)
        masks_gt = torch.flip(rast[..., 3] > 0, dims=[1]).cpu().numpy().astype(np.uint8) * 255
        depths_gt = torch.flip(torch.where(rast[..., 3] > 0, z_img[..., 0], torch.zeros_like(z_img[..., 0])), dims=[1]).cpu().numpy().astype(np.float32)

    # Perturb view 1 pose (translation + rotation)
    pert = np.eye(4, dtype=np.float64)
    a_err = np.deg2rad(8.0)
    pert[:3, :3] = np.array([[np.cos(a_err), -np.sin(a_err), 0.0], [np.sin(a_err), np.cos(a_err), 0.0], [0.0, 0.0, 1.0]])
    ob_init_1 = ob_gt_1.copy()
    ob_init_1[:3, :3] = ob_gt_1[:3, :3] @ pert[:3, :3]
    ob_init_1[:3, 3] = ob_gt_1[:3, 3] + np.array([0.014, -0.014, 0.008])

    poses_init = np.stack([np.linalg.inv(ob_gt_0), np.linalg.inv(ob_init_1)], axis=0)
    poses_out, inliers, ious, derrs = refine_poses_against_mesh(
        mesh, depths_gt, masks_gt, K, poses_init, anchor_pos=0, n_steps=45, refine=True
    )
    assert np.allclose(poses_out[0], poses_init[0], atol=1e-5)
    assert ious[0] > 0.90, f"Anchor IoU too low (possible Y-flip!): {ious[0]:.3f}"
    assert ious[1] > 0.85, f"Refined view IoU failed to converge: {ious[1]:.3f}"
    assert bool(inliers.all()), f"Expected all views inliers, got {inliers}, ious={ious}, derrs={derrs}"
