"""Phase 3 深度升级专项回归测试（P3-1 ~ P3-4）。"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
FP_DIR = ROOT / "FoundationPose"
for _p in (str(ROOT), str(SRC_DIR), str(FP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _DummyFrameSource:
    """轻量 FrameSource 测试桩，满足 OnlinePoseBackend 完整抽象接口。"""

    def __init__(self) -> None:
        self._open = False
        self._K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    @property
    def source_info(self) -> str:
        return "dummy-source"

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def image_size(self) -> tuple[int, int]:
        return (640, 480)

    @property
    def intrinsics(self) -> np.ndarray:
        return self._K.copy()

    def start(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def read(self, timeout_s: float = 0.05):
        time.sleep(min(0.01, float(timeout_s)))
        return None

    def get_first_frame_mask(self):
        return None


# ---------------------------------------------------------------------------
# P3-1: sam3d_hybrid 2.0 (Open3D 快速空腔剔除、密集网格预简化、多视角可微精修)
# ---------------------------------------------------------------------------

def test_p3_fast_interior_shell_removal_and_predecimation():
    from src.model_free.sam3d_reconstructor import (
        _predecimate_dense_mesh,
        _remove_enclosed_interior_shells,
    )

    outer = trimesh.creation.icosphere(subdivisions=3, radius=0.10)
    outer.visual.vertex_colors = np.full((len(outer.vertices), 4), [220, 60, 40, 255], dtype=np.uint8)
    inner = trimesh.creation.icosphere(subdivisions=2, radius=0.04)
    inner.visual.vertex_colors = np.full((len(inner.vertices), 4), [40, 40, 220, 255], dtype=np.uint8)
    combined = trimesh.util.concatenate([outer, inner])
    assert len(combined.faces) == len(outer.faces) + len(inner.faces)

    t0 = time.perf_counter()
    cleaned = _remove_enclosed_interior_shells(combined)
    dt = time.perf_counter() - t0
    assert len(cleaned.faces) == len(outer.faces)
    assert dt < 5.0
    assert cleaned.visual.vertex_colors is not None
    assert len(cleaned.visual.vertex_colors) == len(cleaned.vertices)

    # Dense pre-decimation preserves colors & bounding-box scale
    dense = trimesh.creation.icosphere(subdivisions=5, radius=0.08)  # 20,480 faces
    dense.visual.vertex_colors = np.full((len(dense.vertices), 4), [80, 180, 120, 255], dtype=np.uint8)
    dec = _predecimate_dense_mesh(dense, max_raw_faces=6000)
    assert len(dec.faces) <= 6500
    assert dec.visual.vertex_colors is not None
    assert len(dec.visual.vertex_colors) == len(dec.vertices)
    assert np.allclose(dec.extents, dense.extents, atol=0.008)


def test_p3_multiview_geometry_refinement_gpu():
    import torch

    if os.environ.get("PP_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("GPU test requires PP_GPU_TESTS=1 and CUDA")

    import nvdiffrast.torch as dr
    from FoundationPose.Utils import make_mesh_tensors, nvdiffrast_render
    from src.model_free.hybrid_reconstructor import refine_mesh_geometry_multiview

    H, W = 128, 128
    K = np.array([[140.0, 0.0, 64.0], [0.0, 140.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    gt_mesh = trimesh.creation.box(extents=[0.10, 0.14, 0.08]).subdivide().subdivide()
    # Perturb scale anisotropically (+18% X, -14% Y, +12% Z)
    init_mesh = gt_mesh.copy()
    init_mesh.vertices = init_mesh.vertices * np.array([1.18, 0.86, 1.12], dtype=np.float64)

    glctx = dr.RasterizeCudaContext()
    gt_tensors = make_mesh_tensors(gt_mesh, device="cuda")

    poses = []
    masks = []
    depths = []
    for az in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
        cam_pos = np.array([0.45 * np.sin(az), 0.10, 0.45 * np.cos(az)], dtype=np.float64)
        z_dir = -cam_pos / np.linalg.norm(cam_pos)
        up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        x_dir = np.cross(up, z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        R_c2o = np.stack([x_dir, y_dir, z_dir], axis=1)
        R_o2c = R_c2o.T
        t_o2c = -R_o2c @ cam_pos
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_o2c
        T[:3, 3] = t_o2c
        # refine_mesh_geometry_multiview expects poses_kf = T_cam_in_ob (inverse of T_ob_in_cam)
        poses.append(np.linalg.inv(T))
        ob_t = torch.as_tensor(T, dtype=torch.float32, device="cuda").reshape(1, 4, 4)
        with torch.inference_mode():
            _, ren_d, _ = nvdiffrast_render(
                K=K, H=H, W=W, ob_in_cams=ob_t,
                glctx=glctx, mesh_tensors=gt_tensors,
                use_light=False, get_color=False,
            )
        d_gt = ren_d[0].detach().cpu().numpy().astype(np.float32)
        if d_gt.ndim == 3:
            d_gt = d_gt[..., 0]
        depths.append(d_gt)
        masks.append((d_gt > 1e-4).astype(np.uint8))

    refined, stats = refine_mesh_geometry_multiview(
        init_mesh,
        depths_kf=np.stack(depths, axis=0),
        masks_kf=np.stack(masks, axis=0),
        K_arr=K,
        poses_kf=np.stack(poses, axis=0),
        n_scale_steps=20,
        n_deform_steps=20,
    )
    assert stats["geom_refined"] is True
    assert stats["geom_iou_final"] > stats["geom_iou_init"] + 0.03
    ext_err_before = float(np.abs(init_mesh.extents - gt_mesh.extents).mean())
    ext_err_after = float(np.abs(refined.extents - gt_mesh.extents).mean())
    assert ext_err_after < ext_err_before


# ---------------------------------------------------------------------------
# P3-2: CNOSv2 深度/排除点提示剪枝、GPU 模板批量渲染与 3D→2D Cutie 抗漂移
# ---------------------------------------------------------------------------

def test_p3_valid_prompt_mask_pruning():
    from src.online.cnos_service import _build_valid_prompt_mask

    H, W = 120, 160
    depth = np.zeros((H, W), dtype=np.float32)
    depth[20:100, 30:130] = 0.85
    excl = np.zeros((H, W), dtype=bool)
    excl[20:60, 30:80] = True

    pm = _build_valid_prompt_mask(H, W, depth_m=depth, exclude_mask=excl)
    assert pm is not None
    assert pm.shape == (H, W)
    assert pm.dtype == bool
    assert not pm[0, 0]
    assert not pm[30, 50]
    assert pm[80, 100]

    # When valid region is tiny (< min_valid_frac), falls back cleanly to None
    tiny_depth = np.zeros((H, W), dtype=np.float32)
    tiny_depth[50:52, 50:52] = 0.8
    assert _build_valid_prompt_mask(H, W, depth_m=tiny_depth) is None


def test_p3_gpu_nvdiffrast_template_renderer():
    import torch

    if os.environ.get("PP_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("GPU test requires PP_GPU_TESTS=1 and CUDA")

    from src.online.cnos_service import _render_templates_nvdiffrast

    box = trimesh.creation.box(extents=[0.10, 0.08, 0.06])
    box.visual.vertex_colors = np.full((len(box.vertices), 4), [200, 90, 40, 255], dtype=np.uint8)
    poses = np.load(str(ROOT / "cnosv2" / "src" / "poses" / "predefined_poses" / "obj_poses_level1.npy")).copy()
    poses[:, :3, 3] *= (0.4 / 1000.0) if np.linalg.norm(poses[0, :3, 3]) > 10.0 else 0.4
    K = np.array([[572.4114, 0.0, 325.2611], [0.0, 573.57043, 242.04899], [0.0, 0.0, 1.0]], dtype=np.float64)
    re_center = np.eye(4, dtype=np.float64)
    t0 = time.perf_counter()
    rgbas = _render_templates_nvdiffrast(
        box, poses, [480, 640], K, 1.0, re_center
    )
    dt = time.perf_counter() - t0
    assert rgbas is not None
    assert len(rgbas) == len(poses)
    assert rgbas[0].shape == (480, 640, 4)
    assert rgbas[0].dtype == np.uint8
    assert all(int((im[..., 3] > 0).sum()) > 500 for im in rgbas)
    assert dt < 5.0


def test_p3_3d_to_2d_cutie_anti_bleed_guard():
    import torch

    if os.environ.get("PP_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("GPU test requires PP_GPU_TESTS=1 and CUDA")

    import nvdiffrast.torch as dr
    from FoundationPose.Utils import make_mesh_tensors
    from src.multi_tracker import ObjectTrack

    H, W = 120, 160
    K = np.array([[180.0, 0.0, 80.0], [0.0, 180.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    box = trimesh.creation.box(extents=[0.12, 0.12, 0.12])
    glctx = dr.RasterizeCudaContext()
    mesh_tensors = make_mesh_tensors(box, device="cuda")

    tr = ObjectTrack.__new__(ObjectTrack)
    tr.name = "test_obj"
    tr.fail_count = 0
    tr._cutie_3d_corr_cooldown = 0
    tr._tf_to_centered_np = None
    tr.est = SimpleNamespace(glctx=glctx, mesh_tensors=mesh_tensors)

    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = 0.60

    # Obs depth matches object front at z=0.54m, with a foreground occluder on left side at z=0.35m
    obs_depth = np.full((H, W), 1.50, dtype=np.float32)
    obs_depth[35:85, 55:105] = 0.542
    obs_depth[35:85, 55:72] = 0.35

    # Case 1: Clean tracking metrics (high IoU) -> returns None
    tr._last_render_metrics = (0.85, 0.90, 0.004)
    clean_mask = np.zeros((H, W), dtype=np.uint8)
    clean_mask[40:80, 60:100] = 1
    assert tr.build_3d_corrected_mask(pose, K, obs_depth, clean_mask) is None

    # Case 2: Bleeded Cutie mask (sil_iou=0.45, sil_cov=0.92, derr=0.004, huge mask area)
    tr._last_render_metrics = (0.45, 0.92, 0.004)
    bleed_mask = np.ones((H, W), dtype=np.uint8)
    corr = tr.build_3d_corrected_mask(pose, K, obs_depth, bleed_mask)
    assert corr is not None
    assert corr.shape == (H, W)
    # Closer occluder region (x=55..71 at z=0.35m < 0.54-0.025) must be excluded!
    assert int(corr[45:75, 58:70].sum()) == 0
    # Unoccluded right half of box must be preserved!
    assert int(corr[45:75, 76:96].sum()) > 200
    # Cooldown decrements and suppresses immediate re-trigger
    assert tr._cutie_3d_corr_cooldown == 30
    assert tr.build_3d_corrected_mask(pose, K, obs_depth, bleed_mask) is None


# ---------------------------------------------------------------------------
# P3-3: 遮挡感知深度掩码、首帧 180° 翻转复核
# ---------------------------------------------------------------------------

def test_p3_occlusion_aware_depth_masking():
    from src.multi_tracker import ObjectTrack

    H, W = 100, 120
    tr = ObjectTrack.__new__(ObjectTrack)
    tr.name = "occ_obj"
    tr._mesh_diameter = 0.12

    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = 0.85
    mask = np.zeros((H, W), dtype=bool)
    mask[35:65, 55:80] = True
    bbox = [55, 35, 25, 30]

    # Unoccluded scene -> returns None (zero-copy fast path)
    clean_depth = np.full((H, W), 1.40, dtype=np.float32)
    clean_depth[35:65, 55:80] = 0.85
    assert tr._build_occluder_masked_depth(clean_depth, mask, bbox, pose, d_med=0.85) is None

    # Occluded scene: closer occluder at 0.55m outside object mask but inside padded crop ROI
    occ_depth = clean_depth.copy()
    occ_depth[35:65, 42:52] = 0.55
    masked = tr._build_occluder_masked_depth(occ_depth, mask, bbox, pose, d_med=0.85)
    assert masked is not None
    assert float(masked[40:60, 44:50].max()) == 0.0
    # Target pixels remain untouched
    assert np.allclose(masked[40:60, 60:75], 0.85)


def test_p3_first_frame_pseudo_sym_flip_early_check():
    import torch

    if os.environ.get("PP_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("GPU test requires PP_GPU_TESTS=1 and CUDA")

    from src.multi_tracker import ObjectTrack

    H, W = 80, 80
    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    flip_180 = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float64)
    pose0 = np.eye(4, dtype=np.float64)
    pose0[2, 3] = 0.70

    def _fake_refine(**kwargs):
        return kwargs["ob_in_cams"].clone(), None

    def _fake_score_flip(**kwargs):
        return torch.tensor([1.0, 2.8], dtype=torch.float32, device="cuda"), None

    tr = ObjectTrack.__new__(ObjectTrack)
    tr.name = "flip_obj"
    tr._mesh_diameter = 0.12
    tr._pseudo_sym_flips = [flip_180]
    tr.est = SimpleNamespace(
        refiner=SimpleNamespace(predict=_fake_refine),
        scorer=SimpleNamespace(predict=_fake_score_flip),
        glctx=object(),
        mesh_tensors={"pos": torch.zeros((4, 3), device="cuda")},
        mesh=None,
        diameter=0.12,
        pose_last=None,
    )
    tr._appearance_similarity_batch = MagicMock(return_value=[0.40, 0.80])
    # Mock _render_consistency on class via monkeypatching helper or direct subclass
    class _TestableTrack(ObjectTrack):
        def _render_consistency(self, *args, **kwargs):
            return (0.88, 0.92, 0.004)

    tr.__class__ = _TestableTrack
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 0.70, dtype=np.float32)
    mask = np.ones((H, W), dtype=np.uint8)

    out_pose = tr._verify_register_pseudo_sym_flip(rgb, depth, K, mask, pose0, d_med=0.70)
    assert out_pose is not None
    assert np.allclose(out_pose, pose0 @ flip_180, atol=1e-5)

    # When original pose already scores higher -> returns None (keep original)
    tr.est.scorer = SimpleNamespace(
        predict=lambda **kwargs: (torch.tensor([2.8, 1.0], dtype=torch.float32, device="cuda"), None)
    )
    tr._appearance_similarity_batch = MagicMock(return_value=[0.85, 0.40])
    assert tr._verify_register_pseudo_sym_flip(rgb, depth, K, mask, pose0, d_med=0.70) is None


# ---------------------------------------------------------------------------
# P3-4: ZeroMQ 位姿发布、手眼标定、360° 视角覆盖率、Save & Add Multi 与 GUI/CLI
# ---------------------------------------------------------------------------

def test_p3_hand_eye_loader_and_zmq_pub_sub_loopback(tmp_path):
    zmq = pytest.importorskip("zmq")
    from src.online.pose_publisher import ZeroMQPosePublisher, load_hand_eye_matrix

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T_bc[:3, 3] = [0.5, -0.2, 0.8]

    p_npy = tmp_path / "he.npy"
    np.save(p_npy, T_bc)
    assert np.allclose(load_hand_eye_matrix(str(p_npy)), T_bc)

    p_json = tmp_path / "he.json"
    p_json.write_text(json.dumps({"T_base_cam": T_bc.tolist()}), encoding="utf-8")
    assert np.allclose(load_hand_eye_matrix(str(p_json)), T_bc)

    p_txt = tmp_path / "he.txt"
    np.savetxt(p_txt, T_bc)
    assert np.allclose(load_hand_eye_matrix(str(p_txt)), T_bc)

    p_bad = tmp_path / "bad.json"
    p_bad.write_text(json.dumps({"T_base_cam": [[1, 2], [3, 4]]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_hand_eye_matrix(str(p_bad))

    # Reject non-orthogonal / zero matrix (cannot silently project zeros to identity)
    p_zero = tmp_path / "zero.npy"
    np.save(p_zero, np.zeros((4, 4), dtype=np.float64))
    with pytest.raises(ValueError):
        load_hand_eye_matrix(str(p_zero))

    # Real ZMQ PUB <-> SUB loopback on ephemeral TCP port
    pub = ZeroMQPosePublisher("tcp://127.0.0.1:0", hand_eye_matrix=T_bc)
    bound_ep = pub._sock.getsockopt_string(zmq.LAST_ENDPOINT)
    sub_ctx = zmq.Context.instance()
    sub = sub_ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"pose")
    sub.setsockopt(zmq.RCVTIMEO, 1500)
    sub.connect(bound_ep)
    try:
        time.sleep(0.08)
        T_co = np.eye(4, dtype=np.float64)
        T_co[:3, 3] = [0.10, -0.05, 0.60]
        for _ in range(5):
            ok = pub.publish(
                frame_id="000042",
                timestamp=1234.5,
                mode="model-based",
                fps=45.0,
                active_objects=["cracker_box", "lost_obj"],
                per_object_poses={"cracker_box": T_co, "lost_obj": None},
                per_object_bboxes={"cracker_box": [10, 20, 50, 60], "lost_obj": [-1, -1, -1, -1]},
                per_object_fail_counts={"cracker_box": 0, "lost_obj": 3},
            )
            assert ok is True
            if sub.poll(100):
                break
        topic, payload_bytes = sub.recv_multipart()
        assert topic == b"pose"
        msg = json.loads(payload_bytes.decode("utf-8"))
        assert msg["frame_id"] == "000042"
        assert msg["has_hand_eye"] is True
        cb = msg["objects"]["cracker_box"]
        lo = msg["objects"]["lost_obj"]
        assert cb["valid"] is True
        assert lo["valid"] is False
        assert np.allclose(cb["position_cam_m"], [0.10, -0.05, 0.60], atol=1e-6)
        expected_base_t = (T_bc @ T_co)[:3, 3]
        assert np.allclose(cb["position_base_m"], expected_base_t, atol=1e-6)
        q = np.asarray(cb["quat_base_xyzw"], dtype=np.float64)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-5
    finally:
        sub.close(linger=0)
        pub.close()


def test_p3_azimuth_coverage_async_vis_and_save_add_multi(tmp_path):
    from src.online.backend import OnlineConfig, OnlinePoseBackend

    # 360° coverage calculation
    assert OnlinePoseBackend._compute_azimuth_coverage(np.zeros((0, 4, 4), dtype=np.float32)) == (0, 0.0)
    poses_full = []
    for az in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
        T = np.eye(4, dtype=np.float32)
        T[:3, 3] = [0.4 * np.sin(az), 0.0, 0.4 * np.cos(az)]
        poses_full.append(T)
    bins_full, pct_full = OnlinePoseBackend._compute_azimuth_coverage(np.stack(poses_full, axis=0), total_bins=12)
    assert bins_full == 12
    assert pct_full == 100.0

    bins_half, pct_half = OnlinePoseBackend._compute_azimuth_coverage(np.stack(poses_full[:6], axis=0), total_bins=12)
    assert bins_half == 6
    assert pct_half == 50.0

    # Pole singularity guard: slight +-5mm jitter around front-facing (0, 0, -0.5) MUST NOT report 100%!
    jitter_poses = []
    for ang in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
        T = np.eye(4, dtype=np.float32)
        T[:3, 3] = [0.005 * np.cos(ang), 0.005 * np.sin(ang), -0.50]
        jitter_poses.append(T)
    bins_jit, pct_jit = OnlinePoseBackend._compute_azimuth_coverage(np.stack(jitter_poses, axis=0), total_bins=12)
    assert bins_jit <= 2 and pct_jit <= 20.0

    # Save & Add Multi exports CAD and returns merged list + start/stop manages _vis_thread cleanly
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objects"), mode="model-free")
    backend = OnlinePoseBackend(source=_DummyFrameSource(), config=cfg, cnos_service=MagicMock(), model_pool=MagicMock())
    backend._reconstructed_mesh = trimesh.creation.box(extents=[0.08, 0.08, 0.08])
    out_path, merged = backend.save_reconstructed_and_add_to_multi(
        "new_box", existing_objects=["existing_a"], overwrite=True
    )
    assert os.path.isfile(out_path)
    assert merged == ["existing_a", "new_box"]

    # Verify async vis thread lifecycle
    backend.start()
    try:
        assert backend._vis_thread is not None and backend._vis_thread.is_alive()
    finally:
        backend.stop(wait=True)
    assert backend._vis_thread is None


def test_p3_cli_flags_and_offscreen_gui_widgets(tmp_path, monkeypatch):
    from src.run_online import build_arg_parser

    he_path = tmp_path / "hand_eye.npy"
    np.save(he_path, np.eye(4, dtype=np.float64))
    args = build_arg_parser().parse_args([
        "--pose-pub", "tcp://127.0.0.1:5599",
        "--hand-eye", str(he_path),
    ])
    assert args.pose_pub == "tcp://127.0.0.1:5599"
    assert args.hand_eye == str(he_path)

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.online.backend import OnlineConfig, OnlinePoseBackend, OnlineState, TrackingTelemetry
    from src.online.gui import OnlineMainWindow

    app = QApplication.instance() or QApplication([])
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objects"), mode="model-free")
    backend = OnlinePoseBackend(source=_DummyFrameSource(), config=cfg, cnos_service=MagicMock(), model_pool=MagicMock())
    win = OnlineMainWindow(backend=backend, initial_mode="model-free")
    try:
        assert hasattr(win, "pb_onb_coverage")
        assert hasattr(win, "btn_save_add_multi")
        tel = TrackingTelemetry(
            state=OnlineState.RECONSTRUCTED,
            mode="model-free",
            has_reconstructed_mesh=True,
            onboarding_count=24,
            onboarding_target=30,
            onboarding_coverage_pct=75.0,
            onboarding_coverage_bins=9,
            onboarding_coverage_total_bins=12,
        )
        win._on_telemetry_ui(tel)
        assert win.pb_onb_coverage.value() == 75
        assert "9/12" in win.pb_onb_coverage.format()
        assert win.btn_save_add_multi.isEnabled() is True
    finally:
        win.close()
        app.processEvents()


def test_p3_reregister_unflip_returns_unflipped_pose():
    """回归单测：reregister 内部触发 180° 表观早检翻正时，返回值必须同步更新为翻正后位姿而非旧翻转位姿。"""
    import torch
    from src.multi_tracker import ObjectTrack
    from src.utils.kalman_filter_6d import KalmanFilter6D

    tr = ObjectTrack.__new__(ObjectTrack)
    tr.name = "box_rereg_test"
    tr._mesh_diameter = 0.13
    tr.fail_count = 0
    tr.kf = KalmanFilter6D(0.05)
    tr.kf_state = None
    tr.pose_last_valid = None
    tr._prev_mask_bbox = None
    tr._to_origin_inv = np.eye(4, dtype=np.float64)
    tr.to_origin = np.eye(4, dtype=np.float64)

    pose_flipped = np.eye(4, dtype=np.float64)
    pose_flipped[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    pose_flipped[:3, 3] = [0.0, 0.0, 0.85]

    pose_unflipped = np.eye(4, dtype=np.float64)
    pose_unflipped[:3, 3] = [0.0, 0.0, 0.85]

    est = SimpleNamespace()
    est.pose_last = torch.from_numpy(pose_flipped.astype(np.float32)).reshape(1, 4, 4)
    est.get_tf_to_centered_mesh = lambda: torch.eye(4, dtype=torch.float32)
    tr.est = est

    tr._pose_to_orig = lambda c: np.asarray(c, dtype=np.float64).copy()
    tr._erode_mask = lambda m: m
    tr._render_consistency = lambda *a, **kw: (0.88, 0.95, 0.005)

    def _fake_register(color, depth, K, mask, iters):
        tr.est.pose_last = torch.from_numpy(pose_flipped.astype(np.float32)).reshape(1, 4, 4)
        return pose_flipped.copy()

    def _fake_verify(color, depth_arr, K, eval_mask, cent_reg, d_med_reg):
        tr.est.pose_last = torch.from_numpy(pose_unflipped.astype(np.float32)).reshape(1, 4, 4)
        return pose_unflipped.copy()

    tr.register = _fake_register
    tr._verify_register_pseudo_sym_flip = _fake_verify

    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    depth = np.full((64, 64), 0.85, dtype=np.float32)
    K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:44, 20:44] = True

    out = tr.reregister(rgb, depth, K, mask, iteration=5)
    assert out is not None
    assert np.allclose(out, pose_unflipped, atol=1e-6), f"Expected unflipped pose, got:\n{out}"

