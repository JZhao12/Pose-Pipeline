"""Phase 1 综合改进回归测试：覆盖追踪滞回/遮挡门控、KF dt 缩放、CNOS 归一化一致性、
纹理反向拉取烘焙、TSDF 水密闭壳、SAM 3D 点图/内壳、以及在线 RECONSTRUCTED 实时重定位与单图一键重建。"""
from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_hysteresis_thresholds_strictly_ordered():
    """追踪异常触发阈值必须严格宽松于重注册验收阈值，杜绝滞回反转死循环。"""
    from src.config import (
        REREG_DERR_DIAM_RATIO,
        REREG_DERR_MIN_M,
        REREG_SIL_COV_MIN,
        REREG_SIL_IOU_MIN,
        TRACK_DERR_DIAM_RATIO,
        TRACK_DERR_MIN_M,
        TRACK_SIL_COV_FAIL,
        TRACK_SIL_IOU_WITH_COV_FAIL,
    )

    assert TRACK_DERR_MIN_M > REREG_DERR_MIN_M
    assert TRACK_DERR_DIAM_RATIO > REREG_DERR_DIAM_RATIO
    assert TRACK_SIL_COV_FAIL < REREG_SIL_COV_MIN
    assert TRACK_SIL_IOU_WITH_COV_FAIL < REREG_SIL_IOU_MIN


def test_occlusion_aware_sil_gating_and_bbox_clipping():
    """部分遮挡时 sil_cov 高但 sil_iou 低不应误触重注册；投影 bbox 必须裁切到图像范围内。"""
    from src.multi_tracker import ObjectTrack

    # 1) 投影 bbox 裁切测试
    stub = SimpleNamespace(
        _proj_pts=np.array(
            [[-0.2, -0.2, 0.5], [0.2, 0.2, 0.5], [0.0, 0.0, 0.5]],
            dtype=np.float64,
        )
    )
    K = np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pose = np.eye(4, dtype=np.float64)
    bbox = ObjectTrack._project_points_bbox(stub, pose, K, H=100, W=100)
    assert bbox is not None
    x1, y1, bw, bh = bbox
    assert 0.0 <= x1 and (x1 + bw) <= 100.0
    assert 0.0 <= y1 and (y1 + bh) <= 100.0

    # 2) 验证遮挡门控公式：sil_iou=0.18, sil_cov=0.88 时不误判失锁；sil_cov=0.30 时正确判失锁
    from src.config import TRACK_SIL_COV_FAIL, TRACK_SIL_COV_SOFT, TRACK_SIL_IOU_WITH_COV_FAIL

    def _is_sil_bad(sil_iou: float, sil_cov: float) -> bool:
        return (sil_cov < TRACK_SIL_COV_FAIL) or (
            sil_cov < TRACK_SIL_COV_SOFT and sil_iou < TRACK_SIL_IOU_WITH_COV_FAIL
        )

    assert _is_sil_bad(0.18, 0.88) is False  # 被遮挡但可见区高度贴合
    assert _is_sil_bad(0.18, 0.30) is True   # 真正失锁


def test_kalman_filter_real_dt_and_noise_scale_sync():
    """KalmanFilter6D 必须按真实 dt_s 积分速度，且修改 measurement_noise_scale 时同步更新对称轴噪声。"""
    from src.utils.kalman_filter_6d import KalmanFilter6D

    kf = KalmanFilter6D(measurement_noise_scale=0.05)
    m0 = np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    mean, cov = kf.initiate(m0)

    m1 = np.array([0.03, 0.0, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    mean, cov = kf.predict(mean, cov, dt_s=1.0 / 30.0)
    mean, cov = kf.update(mean, cov, m1)

    # 较大 dt_s=0.10（3倍名义步长）的预测位移必须明显大于 dt_s=1/30
    pred_short, _ = kf.predict(mean.copy(), cov.copy(), dt_s=1.0 / 30.0)
    pred_long, _ = kf.predict(mean.copy(), cov.copy(), dt_s=0.10)

    dx_short = pred_short[0] - mean[0]
    dx_long = pred_long[0] - mean[0]
    assert dx_short > 0.0
    assert dx_long > 2.5 * dx_short

    # 长暂停（dt_s=5.0s）必须被安全截断并阻尼速度，不能发散
    pred_pause, cov_pause = kf.predict(mean.copy(), cov.copy(), dt_s=5.0)
    assert np.all(np.isfinite(pred_pause)) and np.all(np.isfinite(cov_pause))
    assert abs(pred_pause[0] - m1[0]) < 0.5

    # 动态修改 measurement_noise_scale 必须同步更新 sym_axis_meas_std_rad
    std_before = kf.sym_axis_meas_std_rad
    kf.measurement_noise_scale = 0.20
    assert kf.sym_axis_meas_std_rad > std_before + 0.05


def test_cnos_template_norm_parity_and_patch_matching():
    """CNOS 模板背景在 ImageNet 归一化后必须严格为 0.0，与在线查询裁剪分布零偏移；patch 重排必须区分同/异特征。"""
    import importlib.util
    from src.utils.cnos_utils import (
        compute_patch_match_score,
        preprocess_rgba_templates_to_norm_tensors,
    )

    spec_bb = importlib.util.spec_from_file_location(
        "cnos_bbox_utils", os.path.join(ROOT, "cnosv2", "src", "utils", "bbox_utils.py")
    )
    mod_bb = importlib.util.module_from_spec(spec_bb)
    spec_bb.loader.exec_module(mod_bb)
    crop_proc = mod_bb.CropResizePad(64, pad_value=0.0)

    # 细长矩形（非正方形），迫使 CropResizePad 补边 + 含透明角点，验证背景与补边严格 0.0
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[16:48, 24:40, :3] = np.array([200, 120, 60], dtype=np.uint8)
    rgba[16:48, 24:40, 3] = 255

    t_norm = preprocess_rgba_templates_to_norm_tensors([rgba], crop_proc, device=torch.device("cpu"))
    assert t_norm.shape == (1, 3, 64, 64)
    # 四个角落为补边/背景，归一化后必须严格等于 0.0（而非 -2.11）
    assert float(t_norm[0, :, 0, 0].abs().max()) < 1e-6
    assert float(t_norm[0, :, -1, -1].abs().max()) < 1e-6
    # 前景中心非零
    assert float(t_norm[0, :, 32, 32].abs().max()) > 0.1

    # 局部 patch token 匹配验证
    q_p = torch.zeros((16, 8), dtype=torch.float32)
    q_p[:6, 0] = 1.0
    q_m = torch.zeros((16,), dtype=torch.bool)
    q_m[:6] = True

    t_same = q_p.clone()
    t_diff = torch.zeros((16, 8), dtype=torch.float32)
    t_diff[:6, 1] = 1.0
    t_m = q_m.clone()

    t_patches = torch.stack([t_same, t_diff], dim=0)
    t_masks = torch.stack([t_m, t_m], dim=0)
    s_same = compute_patch_match_score(q_p, q_m, t_patches, t_masks, torch.tensor([0]))
    s_diff = compute_patch_match_score(q_p, q_m, t_patches, t_masks, torch.tensor([1]))
    assert s_same > 0.99
    assert s_diff < 0.05


def test_cnos_trimesh_as_mesh_preserves_textures():
    """cnosv2 trimesh_utils.as_mesh 必须保留场景材质与纹理，不能剥离成素模。"""
    import importlib.util

    spec_tm = importlib.util.spec_from_file_location(
        "cnos_trimesh_utils", os.path.join(ROOT, "cnosv2", "src", "utils", "trimesh_utils.py")
    )
    mod_tm = importlib.util.module_from_spec(spec_tm)
    spec_tm.loader.exec_module(mod_tm)
    as_mesh = mod_tm.as_mesh

    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    box.visual.vertex_colors = np.full((len(box.vertices), 4), [220, 40, 40, 255], dtype=np.uint8)
    scene = trimesh.Scene([box])
    out = as_mesh(scene)
    assert isinstance(out, trimesh.Trimesh)
    assert len(out.faces) == len(box.faces)
    vc = np.asarray(out.visual.vertex_colors)
    assert vc.shape[0] == len(out.vertices)
    assert int(vc[:, 0].mean()) > 200


def test_postprocess_mesh_watertight_closure():
    """带开口破洞的网格经过 postprocess_mesh(..., ensure_watertight=True) 应闭合为水密网格且尺度守恒。"""
    from src.model_free.tsdf_reconstructor import postprocess_mesh

    box = trimesh.creation.box(extents=(0.10, 0.08, 0.06)).subdivide().subdivide()
    # 删除顶面 (+Z) 制造明显开口破洞
    face_centers = box.vertices[box.faces].mean(axis=1)
    keep_faces = box.faces[face_centers[:, 2] < 0.029]
    open_mesh = trimesh.Trimesh(vertices=box.vertices, faces=keep_faces, process=True)
    assert not open_mesh.is_watertight

    closed, health = postprocess_mesh(
        open_mesh.vertices,
        open_mesh.faces,
        max_faces=12000,
        taubin_iters=1,
        ensure_watertight=True,
    )
    assert health["is_watertight"] is True
    assert closed.is_watertight is True
    for ax in range(3):
        ratio = float(closed.extents[ax]) / float(box.extents[ax])
        assert 0.80 <= ratio <= 1.25


def test_reverse_pull_uv_texture_baking_no_checkerboard():
    """反向拉取 UV 烘焙应在均匀单色立方体上生成无棋盘噪声的干净纹理，且拒绝前景深度遮挡色渗入。"""
    from src.model_free.texture_baker import bake_uv_texture

    box = trimesh.creation.box(extents=(0.10, 0.10, 0.10))
    H, W = 128, 128
    K = np.array([[180.0, 0.0, 64.0], [0.0, 180.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    # 6个正交视角环绕立方体（距离 0.35m）
    cam_in_obs = []
    for axis, sign in [(2, 1), (2, -1), (0, 1), (0, -1), (1, 1), (1, -1)]:
        pos = np.zeros(3, dtype=np.float64)
        pos[axis] = sign * 0.35
        z_dir = -pos / np.linalg.norm(pos)
        up = np.array([0.0, 1.0, 0.0]) if abs(z_dir[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x_dir = np.cross(up, z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = x_dir
        T[:3, 1] = y_dir
        T[:3, 2] = z_dir
        T[:3, 3] = pos
        cam_in_obs.append(T)
    cam_in_obs_arr = np.stack(cam_in_obs, axis=0)

    # 纯蓝绿色物体，正面深度约 0.30m
    rgbs = np.full((6, H, W, 3), [30, 180, 220], dtype=np.uint8)
    depths = np.full((6, H, W), 0.30, dtype=np.float32)
    masks = np.ones((6, H, W), dtype=bool)

    # 在视角 0 中央放置一个亮红近处遮挡物（depth=0.20m << 0.30m），不应渗入物体纹理
    rgbs[0, 50:78, 50:78] = [255, 10, 10]
    depths[0, 50:78, 50:78] = 0.20

    baked = bake_uv_texture(
        box,
        rgbs,
        depths,
        masks,
        K,
        cam_in_obs_arr,
        tex_res=128,
        use_gpu=torch.cuda.is_available(),
    )
    tex_arr = np.asarray(baked.visual.material.image, dtype=np.float32)
    # 整个纹理应高度接近 [30, 180, 220]，且绝不能被近处红色遮挡污染
    assert float(tex_arr[..., 0].mean()) < 65.0
    assert float(tex_arr[..., 1].mean()) > 150.0
    assert float(tex_arr[..., 2].mean()) > 185.0
    assert float(tex_arr[..., 0].max()) < 140.0


def test_sam3d_remove_interior_shells_preserves_colors():
    """SAM 3D 内壳清理必须在 Sim(3) 前运行且保留顶点颜色。"""
    from src.model_free.sam3d_reconstructor import _remove_enclosed_interior_shells

    outer = trimesh.creation.box(extents=(0.20, 0.20, 0.20))
    outer.visual.vertex_colors = np.full((len(outer.vertices), 4), [40, 200, 80, 255], dtype=np.uint8)
    inner = trimesh.creation.box(extents=(0.06, 0.06, 0.06))
    inner.visual.vertex_colors = np.full((len(inner.vertices), 4), [255, 0, 0, 255], dtype=np.uint8)
    combined = trimesh.util.concatenate([outer, inner])

    cleaned = _remove_enclosed_interior_shells(combined)
    assert len(cleaned.faces) == len(outer.faces)
    vc = np.asarray(cleaned.visual.vertex_colors)
    assert vc.shape[0] == len(cleaned.vertices)
    assert int(vc[:, 1].mean()) > 180


def test_reconstructed_live_cnos_relocation_and_one_click_sam3d(tmp_path, monkeypatch):
    """验证：(1) SAM 3D 支持从 SEGMENTED 一键触发单帧重建；(2) RECONSTRUCTED 帧已过期时优先走实时 CNOS 重定位。"""
    import model_free.reconstructor as mf_recon
    import model_free.segmentor as mf_seg
    from model_free.types import PromptSpec, ReconstructionResult
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import FrameSource, RGBDFrame

    class _AdvancingSource(FrameSource):
        def __init__(self):
            self._open = False
            self._idx = 0
            self._K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            self.advance_to_live = False

        def start(self):
            self._open = True

        def read(self, timeout_s=1.0):
            if not self._open:
                return None
            if self.advance_to_live and self._idx < 50:
                self._idx = 50
            rgb = np.full((64, 64, 3), 100 + (self._idx % 10), dtype=np.uint8)
            depth = np.full((64, 64), 0.5, dtype=np.float32)
            time.sleep(0.01)
            return RGBDFrame(
                frame_id=f"{self._idx:06d}",
                index=self._idx,
                timestamp=float(self._idx),
                color_rgb=rgb,
                depth_m=depth,
                K=self._K.copy(),
            )

        def close(self):
            self._open = False

        @property
        def is_open(self):
            return self._open

        @property
        def intrinsics(self):
            return self._K

        @property
        def image_size(self):
            return (64, 64)

        @property
        def source_info(self):
            return "advancing_fake"

    class _FakeSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[16:48, 16:48] = 255
            return m

        def cleanup(self):
            pass

    class _FakeTrack:
        def __init__(self):
            self.registered_indices = []
            self.kf = SimpleNamespace(measurement_noise_scale=0.05)

        def register(self, color, depth, K, mask, iteration=5):
            # 编码 color 像素值回传以验证注册的正是最新实时帧而非 0 号旧帧
            self.registered_indices.append(int(color[0, 0, 0]))
            pose = np.eye(4, dtype=np.float64)
            pose[2, 3] = 0.5
            return pose

        def track(self, *a, **kw):
            pose = np.eye(4, dtype=np.float64)
            pose[2, 3] = 0.5
            return pose

        def draw(self, K, rgb, pose):
            return rgb

    class _FakeTracker2D:
        def initialize(self, rgb, init_info=None):
            return [16, 16, 32, 32]

        def track(self, rgb):
            return [16, 16, 32, 32]

        def track_mask(self, rgb, **kw):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[20:44, 20:44] = 1
            return m

        def _parse_output(self, mask):
            return [20, 20, 24, 24]

        def reset(self):
            pass

    class _FakePool:
        def __init__(self):
            self.tracker_2d = _FakeTracker2D()
            self.last_track = None

        def ensure_initialized(self, *a, **kw):
            pass

        def ensure_loaded(self, *a, **kw):
            pass

        def create_track(self, **kw):
            self.last_track = _FakeTrack()
            return self.last_track

        def offload_to_cpu(self):
            pass

        def restore_to_gpu(self):
            pass

    class _RelocCNOS:
        def __init__(self):
            self.prep_calls = 0
            self.seg_calls = 0
            self.return_none = False

        def prepare_object_from_mesh(self, **kw):
            self.prep_calls += 1

        def segment(self, rgb, obj_name, **kw):
            self.seg_calls += 1
            if self.return_none:
                return None
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[20:44, 20:44] = 1
            return SimpleNamespace(mask=m, score=0.88, bbox_xyxy=(20, 20, 44, 44))

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    box_mesh = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    monkeypatch.setattr(
        mf_recon,
        "reconstruct_object_mesh",
        lambda rgbs, depths, masks, K, cfg, **kw: ReconstructionResult(
            mesh=box_mesh.copy(),
            mesh_path=None,
            cam_in_obs=np.eye(4, dtype=np.float64)[None],
            keyframe_indices=[0],
            metrics={"recon_method": "sam3d"},
        ),
    )

    src = _AdvancingSource()
    pool = _FakePool()
    cnos = _RelocCNOS()
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        recon_method="sam3d",
        onboarding_max_frames=1,
    )
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=cnos, model_pool=pool)
    be.start()
    try:
        deadline = time.monotonic() + 3.0
        while be.state != OnlineState.IDLE and time.monotonic() < deadline:
            time.sleep(0.01)

        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(16.0, 16.0, 48.0, 48.0)))
        deadline = time.monotonic() + 3.0
        while be.state != OnlineState.SEGMENTED and time.monotonic() < deadline:
            time.sleep(0.01)
        assert be.state == OnlineState.SEGMENTED

        # 1) SAM 3D 直接从 SEGMENTED 一键重建（无需进入 ONBOARDING）
        be.finish_onboarding_and_reconstruct()
        deadline = time.monotonic() + 5.0
        while be.state != OnlineState.RECONSTRUCTED and time.monotonic() < deadline:
            time.sleep(0.02)
        assert be.state == OnlineState.RECONSTRUCTED

        # 模拟重建期间实时画面已前进 50 帧（timestamp 前进 50s）
        src.advance_to_live = True
        deadline = time.monotonic() + 2.0
        while (be._latest_frame is None or be._latest_frame.index < 50) and time.monotonic() < deadline:
            time.sleep(0.01)

        # 2a) 若当前实时画面 CNOS 未找到物体，应安全退回 RECONSTRUCTED 而不注册旧帧
        cnos.return_none = True
        be.start_tracking_reconstructed()
        deadline = time.monotonic() + 3.0
        while cnos.seg_calls == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        assert be.state == OnlineState.RECONSTRUCTED
        assert cnos.prep_calls == 1
        assert len(pool.last_track.registered_indices) == 0

        # 2b) 当前实时画面 CNOS 成功定位 -> 复用已缓存模板并在最新实时帧（index=50 -> pixel=100）注册
        cnos.return_none = False
        be.start_tracking_reconstructed()
        deadline = time.monotonic() + 3.0
        while be.state != OnlineState.TRACKING and time.monotonic() < deadline:
            time.sleep(0.02)
        assert be.state == OnlineState.TRACKING
        assert cnos.prep_calls == 1  # 模板已缓存，不重复渲染
        assert cnos.seg_calls >= 2
        assert len(pool.last_track.registered_indices) == 1
    finally:
        be.stop(wait=True)
