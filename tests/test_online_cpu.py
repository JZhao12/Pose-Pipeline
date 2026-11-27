"""在线模块 CPU 单元测试与 PySide6 离屏 GUI 测试。

无需 GPU 与真实 RealSense 硬件即可全量运行，覆盖：
- 独立物体资产目录发现与网格指纹 (`online.assets`)
- 离线回放源、米制深度转换、暂停/单步/重置、RealSense 参数校验 (`online.camera`)
- CNOS 内存叠加渲染、缓存元数据校验、命名空间隔离与纯逻辑过滤守卫 (`online.cnos_service`)
- 在线后端多线程状态机、一键分割追踪、回放首帧 mask、暂停防重复 KF 推演、丢帧恢复、动态调参与单例复用 (`online.backend`)
- PySide6 主窗口离屏渲染、按钮状态联动、参数同步、回放控制与 closeEvent 清理 (`online.gui`)
"""
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import trimesh

from online.assets import (
    discover_objects,
    find_mesh_in_dir,
    load_mesh_as_trimesh,
    mesh_fingerprint,
)
from online.backend import (
    OnlineConfig,
    OnlinePoseBackend,
    OnlineState,
    draw_hud,
    pose_to_translation_and_euler_deg,
)
from online.camera import OfflineReplaySource, RealSenseSource, depth_to_colormap_rgb
from online.cnos_service import (
    CNOSService,
    SegmentResult,
    _cnos_import_context,
    _meta_matches,
    render_mask_overlay,
)
from utils.pose_utils import LOST_BBOX

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _make_box_obj(path: str, extents=(0.1, 0.08, 0.06)) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mesh = trimesh.creation.box(extents=extents)
    mesh.export(path)


def _make_synthetic_replay(seq_dir, num_frames: int = 6, with_mask: bool = True, depth_scale: float = 0.001):
    rgb_dir = seq_dir / "rgb"
    depth_dir = seq_dir / "depth"
    rgb_dir.mkdir(parents=True)
    depth_dir.mkdir(parents=True)

    K = np.array([[600.0, 0.0, 80.0], [0.0, 600.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    np.savetxt(str(seq_dir / "cam_K.txt"), K)
    (seq_dir / "depth_scale.txt").write_text(str(depth_scale))

    h, w = 120, 160
    for i in range(num_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        cx = 50 + i * 5
        cv2.rectangle(img, (cx - 15, 45), (cx + 15, 75), (40 + i * 20, 180, 90), -1)
        cv2.imwrite(str(rgb_dir / f"{i:06d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        depth_raw = np.zeros((h, w), dtype=np.uint16)
        depth_raw[40:80, max(0, cx - 20):min(w, cx + 20)] = int(round(0.60 / depth_scale))
        cv2.imwrite(str(depth_dir / f"{i:06d}.png"), depth_raw)

    if with_mask:
        mask_dir = seq_dir / "masks"
        mask_dir.mkdir()
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[45:75, 35:65] = 255
        cv2.imwrite(str(mask_dir / "000000.png"), mask)


def _wait_until(predicate, timeout_s: float = 5.0, interval_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


# =========================
# Fake 依赖（用于 CPU 状态机测试）
# =========================
class _FakeTracker2D:
    def __init__(self):
        self.init_calls = 0
        self.track_calls = 0

    def initialize(self, init_frame, init_info, **kwargs):
        self.init_calls += 1
        return [35, 45, 30, 30]

    def track_mask(self, frame):
        self.track_calls += 1
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        mask[45:75, 35:65] = 1
        return mask

    def _parse_output(self, mask_np):
        return [35, 45, 30, 30] if np.any(mask_np) else list(LOST_BBOX)


class _FakeObjectTrack:
    def __init__(self, name, mesh, kf_scale, fail_on_calls=None):
        self.name = name
        self.mesh = mesh
        self.kf = SimpleNamespace(measurement_noise_scale=float(kf_scale))
        self.fail_on_calls = set(fail_on_calls or [])
        self.register_calls = 0
        self.track_calls = 0
        self.fail_count = 0

    def register(self, color, depth, K, mask, iteration):
        self.register_calls += 1
        pose = np.eye(4, dtype=np.float64)
        pose[:3, 3] = [0.05, -0.02, 0.60]
        return pose

    def track(self, color, depth, K, bbox_2d, iteration, frame_id):
        self.track_calls += 1
        if self.track_calls in self.fail_on_calls:
            self.fail_count += 1
            return None
        self.fail_count = 0
        pose = np.eye(4, dtype=np.float64)
        pose[:3, 3] = [0.05 + 0.005 * self.track_calls, -0.02, 0.60]
        return pose

    def draw(self, K, img, pose, color=(0, 255, 0), label=None):
        out = img.copy()
        cv2.rectangle(out, (35, 45), (65, 75), color, 2)
        return out


class _FakeModelPool:
    def __init__(self, fail_on_calls=None):
        self.ensure_calls = 0
        self.load_calls = 0
        self.is_loaded = False
        self.tracker_2d = _FakeTracker2D()
        self.created_tracks = []
        self._fail_on_calls = fail_on_calls

    def ensure_loaded(self, status_cb=None):
        self.ensure_calls += 1
        if self.is_loaded:
            return
        self.is_loaded = True
        self.load_calls += 1

    def create_track(self, name, mesh, kf_scale, debug_dir):
        self.ensure_loaded()
        tr = _FakeObjectTrack(name, mesh, kf_scale, fail_on_calls=self._fail_on_calls)
        self.created_tracks.append(tr)
        return tr


class _FakeCNOSService:
    def __init__(self, fail_segment: bool = False):
        self.prepare_calls = []
        self.segment_calls = []
        self.fail_segment = fail_segment

    def prepare_object(self, obj_name, mesh_path, K=None, render_cfg=None, force_rerender=False, status_cb=None):
        self.prepare_calls.append((obj_name, mesh_path, force_rerender))
        return np.zeros((42, 16), dtype=np.float32)

    def segment(self, color_rgb, obj_name, conf_threshold=0.5, stability_score_thresh=None, num_max_dets=1):
        self.segment_calls.append((obj_name, conf_threshold, stability_score_thresh))
        if self.fail_segment:
            raise RuntimeError("模拟 CNOS 未检出目标")
        mask = np.zeros(color_rgb.shape[:2], dtype=np.uint8)
        mask[45:75, 35:65] = 1
        return SegmentResult(
            mask=mask,
            overlay_rgb=render_mask_overlay(color_rgb, [mask], [0.88]),
            best_score=0.88,
            bbox_xywh=[35, 45, 30, 30],
            num_proposals=12,
            num_matched=1,
            elapsed_ms=25.0,
        )


# =========================
# 1. assets.py 测试
# =========================
def test_assets_discover_and_fingerprint(tmp_path):
    obj_dir = tmp_path / "objects"
    _make_box_obj(str(obj_dir / "medbox" / "mesh" / "mesh.obj"))
    _make_box_obj(str(obj_dir / "custom_ply" / "part.ply"))
    (obj_dir / ".hidden_obj" / "mesh").mkdir(parents=True)
    _make_box_obj(str(obj_dir / ".hidden_obj" / "mesh" / "mesh.obj"))
    (obj_dir / "empty_dir").mkdir(parents=True)
    (obj_dir / "README.md").write_text("docs")

    found = discover_objects(str(obj_dir))
    assert list(found.keys()) == ["custom_ply", "medbox"]
    assert found["medbox"].mesh_path.endswith(os.path.join("medbox", "mesh", "mesh.obj"))
    assert found["custom_ply"].mesh_path.endswith("part.ply")
    assert find_mesh_in_dir(str(obj_dir / "empty_dir")) is None

    mesh = load_mesh_as_trimesh(found["medbox"].mesh_path)
    assert isinstance(mesh, trimesh.Trimesh) and len(mesh.vertices) > 0

    fp1 = mesh_fingerprint(found["medbox"].mesh_path)
    _make_box_obj(found["medbox"].mesh_path, extents=(0.2, 0.2, 0.2))
    fp2 = mesh_fingerprint(found["medbox"].mesh_path)
    assert fp1["path"] == fp2["path"]
    assert (fp1["size"], fp1["mtime_ns"]) != (fp2["size"], fp2["mtime_ns"])


# =========================
# 2. camera.py 测试
# =========================
def test_realsense_source_param_validation():
    with pytest.raises(ValueError):
        RealSenseSource(width=0, height=480, fps=30)
    with pytest.raises(ValueError):
        RealSenseSource(width=640, height=480, fps=0)
    with pytest.raises(ValueError):
        RealSenseSource(width=640, height=480, fps=30, warmup_frames=-1)


def test_offline_replay_source_metric_depth_and_playback(tmp_path):
    seq_dir = tmp_path / "seq_l515"
    # 使用非 0.001 的 depth_scale (L515 = 0.00025)，验证不会出现 myenv2.0 的单位错乱
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=True, depth_scale=0.00025)

    src = OfflineReplaySource(str(seq_dir), fps=100.0, loop=True, realtime_pace=False, start_paused=True)
    src.start()
    try:
        assert src.is_open
        assert src.total_frames == 4
        assert src.image_size == (120, 160)
        assert src.supports_playback_control

        f0 = src.read()
        assert f0 is not None and f0.index == 0 and f0.is_duplicate is False
        assert f0.color_rgb.shape == (120, 160, 3) and f0.color_rgb.dtype == np.uint8
        assert f0.depth_m.shape == (120, 160) and f0.depth_m.dtype == np.float32
        # 有效区域深度必须是 0.60 米（而非 600 或 0.15）
        valid_depths = f0.depth_m[f0.depth_m > 0]
        assert np.allclose(valid_depths, 0.60, atol=1e-3)

        # 暂停态再读一次：帧号不变且 is_duplicate=True
        f0_dup = src.read()
        assert f0_dup.index == 0 and f0_dup.is_duplicate is True

        # 单步前进 1 帧
        src.step_once()
        f1 = src.read()
        assert f1.index == 1 and f1.is_duplicate is False

        # 重置回第 0 帧后不再标记 duplicate
        src.seek(0)
        f0_again = src.read()
        assert f0_again.index == 0 and f0_again.is_duplicate is False

        # 首帧离线 mask
        m0 = src.get_first_frame_mask()
        assert m0 is not None and m0.shape == (120, 160) and set(np.unique(m0).tolist()) == {0, 1}
    finally:
        src.close()
        assert not src.is_open


def test_depth_to_colormap_rgb_invalid_is_black():
    depth = np.array([[0.0, -1.0, np.nan], [0.5, 1.0, 2.5]], dtype=np.float32)
    vis = depth_to_colormap_rgb(depth, max_depth_m=2.0)
    assert vis.shape == (2, 3, 3) and vis.dtype == np.uint8
    assert np.all(vis[0] == 0)
    assert np.any(vis[1] > 0)


# =========================
# 3. cnos_service.py 测试
# =========================
def test_cnos_helpers_overlay_meta_and_namespace():
    rgb = np.full((80, 100, 3), 120, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[20:50, 30:70] = 1
    out = render_mask_overlay(rgb, [mask], [0.91])
    assert out.shape == (80, 100, 3) and out.dtype == np.uint8
    assert not np.array_equal(out, rgb)

    meta_a = {
        "schema_version": 2,
        "mesh": {"path": "/a.obj", "size": 100, "mtime_ns": 123},
        "radius": 0.4,
        "light_intensity": 1.0,
        "img_size": [480, 640],
        "K": np.eye(3).tolist(),
    }
    assert _meta_matches(meta_a, dict(meta_a))
    meta_b = dict(meta_a, radius=0.6)
    assert not _meta_matches(meta_a, meta_b)

    # 命名空间上下文不会损坏外部路径或已加载模块，且能正确解析 cnosv2/src/utils/inout（防 PEP 420 冲突）
    before_path = list(sys.path)
    with _cnos_import_context():
        from src.utils.inout import get_root_project
        assert callable(get_root_project)
    assert sys.path == before_path


def test_cnos_service_segment_guards_and_filtering():
    """纯 CPU 验证 CNOSService.segment 的 0-proposal、0-detection 与 top-k 先挂属性后过滤逻辑。"""
    class _FakeDetections:
        def __init__(self, data):
            self.keys = list(data.keys())
            for k, v in data.items():
                setattr(self, k, v)

        def __len__(self):
            return len(self.boxes)

        def filter(self, idxs):
            for k in self.keys:
                setattr(self, k, getattr(self, k)[idxs])

        def add_attribute(self, k, v):
            setattr(self, k, v)
            if k not in self.keys:
                self.keys.append(k)

        def to_numpy(self):
            for k in self.keys:
                setattr(self, k, getattr(self, k).cpu().numpy())

    class _FakeSegmentor:
        def __init__(self, n_props):
            self.n_props = n_props
            self.stability_score_thresh = 0.8

        def generate_masks(self, rgb):
            h, w = rgb.shape[:2]
            if self.n_props == 0:
                return {"masks": torch.zeros((0, h, w), dtype=torch.bool), "boxes": torch.zeros((0, 4))}
            masks = torch.zeros((self.n_props, h, w), dtype=torch.bool)
            for i in range(self.n_props):
                masks[i, 10 + i * 5:30 + i * 5, 10:40] = True
            boxes = torch.tensor([[10, 10 + i * 5, 40, 30 + i * 5] for i in range(self.n_props)], dtype=torch.float32)
            return {"masks": masks, "boxes": boxes}

    class _FakeDescriptor:
        def forward(self, rgb, dets):
            # 第 0 个提案与参考特征正交（得分 0），第 1 个提案对齐（得分 1.0），第 2 个得分 0.6
            feats = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]], dtype=torch.float32)
            return feats[: len(dets)]

    def _cosine_metric(q, r):
        return torch.nn.functional.cosine_similarity(q, r, dim=-1)

    svc = CNOSService()
    svc._detections_cls = _FakeDetections
    svc._metric = _cosine_metric
    svc._device = torch.device("cpu")
    ref_feats = torch.tensor([[1.0, 0.0]] * 6, dtype=torch.float32)
    svc._ref_feats_cache["demo"] = ({}, ref_feats)

    rgb = np.zeros((64, 64, 3), dtype=np.uint8)

    # 1. 0 proposals 必须报 RuntimeError
    svc._model = SimpleNamespace(segmentor_model=_FakeSegmentor(0), descriptor_model=_FakeDescriptor())
    with pytest.raises(RuntimeError, match="未生成任何有效候选掩码"):
        svc.segment(rgb, "demo")

    # 2. 多检测过滤：num_max_dets=3, conf_threshold=0.7 -> 只剩 1 个（得分 1.0），不发生长度错位，且动态修改 stability 生效
    svc._model = SimpleNamespace(segmentor_model=_FakeSegmentor(3), descriptor_model=_FakeDescriptor())
    res = svc.segment(rgb, "demo", conf_threshold=0.7, stability_score_thresh=0.65, num_max_dets=3)
    assert abs(svc._model.segmentor_model.stability_score_thresh - 0.65) < 1e-6
    assert res.num_proposals == 3
    assert res.num_matched == 1
    assert abs(res.best_score - 1.0) < 1e-5
    assert res.mask.shape == (64, 64) and res.mask.dtype == np.uint8 and res.mask.sum() > 0

    # 3. 阈值过高 -> 0 detection 报错并给出当前最高分提示
    with pytest.raises(RuntimeError, match="1.000"):
        svc.segment(rgb, "demo", conf_threshold=1.01, num_max_dets=3)


# =========================
# 4. backend.py 全状态机与行为测试
# =========================
def test_online_backend_full_workflow_and_pause_semantics(tmp_path):
    obj_dir = tmp_path / "objects"
    _make_box_obj(str(obj_dir / "medbox" / "mesh" / "mesh.obj"))
    _make_box_obj(str(obj_dir / "teabox" / "mesh" / "mesh.obj"))

    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=6, with_mask=True)

    source = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=True, start_paused=True)
    pool = _FakeModelPool(fail_on_calls={2})  # 第 2 次 track 模拟遮挡失败，第 3 次恢复
    cnos = _FakeCNOSService()

    main_frames = []
    aux_frames = []
    telemetries = []
    errors = []

    cfg = OnlineConfig(
        objects_dir=str(obj_dir),
        cache_dir=str(tmp_path / "cache"),
        auto_resume_replay_on_track=False,  # 精确测试暂停/单步行为
    )
    backend = OnlinePoseBackend(
        source=source,
        config=cfg,
        cnos_service=cnos,
        model_pool=pool,
        on_main_rgb=main_frames.append,
        on_aux_rgb=aux_frames.append,
        on_telemetry=telemetries.append,
        on_error=errors.append,
    )

    try:
        backend.start()
        assert _wait_until(lambda: backend.state == OnlineState.IDLE and len(main_frames) > 0)
        assert backend.list_objects() == ["medbox", "teabox"]

        # 1. 加载物体 medbox
        backend.load_object("medbox")
        assert _wait_until(lambda: backend.state == OnlineState.READY)
        assert pool.load_calls == 1
        assert len(cnos.prepare_calls) == 1

        # 2. 在线分割
        backend.request_segment(auto_track=False)
        assert _wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        assert len(aux_frames) >= 1
        tel_seg = backend.get_telemetry()
        assert tel_seg.has_mask and abs(tel_seg.cnos_score - 0.88) < 1e-6

        # 3. 启动追踪（此时回放暂停在第 0 帧）
        backend.start_pose()
        assert _wait_until(lambda: backend.state == OnlineState.TRACKING)
        tr = pool.created_tracks[0]
        assert tr.register_calls == 1
        assert pool.tracker_2d.init_calls == 1

        # 暂停状态下等待 150ms：绝不能对静止帧重复执行 track()！
        time.sleep(0.15)
        assert tr.track_calls == 0

        # 单步前进 1 帧 -> 精确追踪 1 次（成功）
        backend.step_replay()
        assert _wait_until(lambda: tr.track_calls == 1)
        tel1 = backend.get_telemetry()
        assert tel1.pose is not None and not tel1.is_tracking_lost

        # 单步前进第 2 帧 -> 模拟丢帧返回 None，不崩溃，状态仍为 TRACKING 且 is_tracking_lost=True
        backend.step_replay()
        assert _wait_until(lambda: tr.track_calls == 2)
        tel2 = backend.get_telemetry()
        assert tel2.state == OnlineState.TRACKING and tel2.is_tracking_lost and tel2.fail_count == 1

        # 单步前进第 3 帧 -> 恢复成功
        backend.step_replay()
        assert _wait_until(lambda: tr.track_calls == 3)
        tel3 = backend.get_telemetry()
        assert tel3.pose is not None and not tel3.is_tracking_lost and tel3.fail_count == 0

        # 4. 动态更新参数：立即同步到 KF
        updated = backend.update_config(track_refine_iter=5, kf_scale=0.12)
        assert updated.track_refine_iter == 5
        assert abs(tr.kf.measurement_noise_scale - 0.12) < 1e-9
        with pytest.raises(ValueError):
            backend.update_config(kf_scale=-0.1)

        # 5. 切换辅视图到 depth / cutie 不报错
        backend.set_aux_mode(OnlinePoseBackend.AUX_MODE_DEPTH)
        backend.set_aux_mode(OnlinePoseBackend.AUX_MODE_CUTIE)

        # 6. 停止追踪并切换到 teabox：验证全局单例模型池不重复加载（load_calls 仍为 1）
        backend.stop_pose()
        assert _wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.load_object("teabox")
        assert _wait_until(lambda: backend.state == OnlineState.READY and backend.get_telemetry().object_name == "teabox")
        assert pool.load_calls == 1

        # 7. 回放首帧离线 mask 快捷模式
        backend.use_offline_mask(auto_track=True)
        assert _wait_until(lambda: backend.state == OnlineState.TRACKING)
        assert not errors, f"意外报错：{errors}"
    finally:
        backend.stop(wait=True)
        backend.stop(wait=True)  # 幂等性验证
        assert backend.state == OnlineState.STOPPED


def test_pose_decomposition_and_hud_drawing():
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = [0.1, -0.2, 0.5]
    t_m, euler = pose_to_translation_and_euler_deg(pose)
    assert np.allclose(t_m, (0.1, -0.2, 0.5))
    assert np.allclose(euler, (0.0, 0.0, 0.0), atol=1e-6)

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    vis = draw_hud(
        img,
        state=OnlineState.TRACKING,
        object_name="medbox",
        camera_fps=30.0,
        tracking_fps=18.5,
        latency_ms=42.0,
        pose=pose,
    )
    assert vis.shape == img.shape and vis.dtype == np.uint8 and vis.sum() > 0


# =========================
# 5. PySide6 离屏 GUI 测试（子进程隔离 QT_QPA_PLATFORM=offscreen）
# =========================
def test_pyside6_gui_offscreen_lifecycle_and_controls(tmp_path):
    pytest.importorskip("PySide6")
    obj_dir = tmp_path / "objects"
    _make_box_obj(str(obj_dir / "medbox" / "mesh" / "mesh.obj"))
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=5, with_mask=True)

    script = f"""
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, {os.path.join(ROOT, "src")!r})
sys.path.insert(0, {os.path.join(ROOT, "tests")!r})

from PySide6.QtWidgets import QApplication
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow
from test_online_cpu import _FakeCNOSService, _FakeModelPool

app = QApplication([])
src = OfflineReplaySource({str(seq_dir)!r}, fps=60.0, loop=True, realtime_pace=True, start_paused=True)
cfg = OnlineConfig(objects_dir={str(obj_dir)!r}, cache_dir={str(tmp_path / "cache")!r}, auto_resume_replay_on_track=False)
backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
win = OnlineMainWindow(backend=backend, initial_object="medbox", auto_init=False)
win.show()

def pump(cond, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return bool(cond())

assert win.obj_combo.currentText() == "medbox"
assert win.replay_widget.isVisible()
assert pump(lambda: backend.state == OnlineState.IDLE)

# 1. Initialise
win.on_initialise()
assert pump(lambda: backend.state == OnlineState.READY and win.btn_segment.isEnabled())
assert not win.btn_start_pose.isEnabled()

# 2. 调整 UI 参数并验证同步到 backend.config
win.spn_track_iter.setValue(6)
win.spn_kf_scale.setValue(0.15)
app.processEvents()
assert backend.config.track_refine_iter == 6
assert abs(backend.config.kf_scale - 0.15) < 1e-6

# 3. Segment & Track
win.on_segment_and_track()
assert pump(lambda: backend.state == OnlineState.TRACKING and win.btn_stop_pose.isEnabled())
assert not win.btn_init.isEnabled()

# 4. Step 触发至少一帧渲染到 QLabel 且更新 6D 位姿文本
backend.step_replay()
assert pump(lambda: "X: +" in win.lbl_trans.text() and not win.video_label.pixmap().isNull())

# 5. 切辅视图模式为 depth 并验证刷新
win.aux_mode_combo.setCurrentIndex(2)
assert pump(lambda: not win.aux_label.pixmap().isNull())

# 6. 关闭窗口触发 closeEvent 安全释放后台线程与帧源
win.close()
app.processEvents()
assert backend.state == OnlineState.STOPPED
assert not src.is_open
print("GUI_OFFSCREEN_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0 and "GUI_OFFSCREEN_OK" in proc.stdout, (
        f"rc={proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
