"""M1 后端与相机单元测试（纯 CPU 确定性验证 F1 / F4 / F6 / F7）。"""
import os
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh
from PIL import Image

from model_free import reconstructor as mf_rec
from model_free import segmentor as mf_seg
from model_free.types import PromptSpec, ReconstructionResult
from online import camera as cam_mod
from online.assets import discover_objects, load_mesh_as_trimesh
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import FrameSource, OfflineReplaySource, RGBDFrame, RealSenseSource
from test_online_cpu import (
    _FakeCNOSService,
    _FakeModelPool,
    _make_synthetic_replay,
    _wait_until,
)


class _ScriptedStreamSource(FrameSource):
    """确定性可编程 RGB-D 帧源，用于精确测试噪声静止场景与运动场景。"""

    def __init__(self, width: int = 640, height: int = 480, fps: float = 60.0):
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._K = np.array(
            [[580.0, 0.0, width / 2.0], [0.0, 580.0, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._lock = threading.Lock()
        self._open = False
        self._idx = 0
        self._queue: list[tuple[np.ndarray, np.ndarray]] = []
        self._default_frame: tuple[np.ndarray, np.ndarray] | None = None

    def set_default(self, color_rgb: np.ndarray, depth_m: np.ndarray) -> None:
        with self._lock:
            self._default_frame = (color_rgb.copy(), depth_m.copy())

    def push_frame(self, color_rgb: np.ndarray, depth_m: np.ndarray) -> None:
        with self._lock:
            self._queue.append((color_rgb.copy(), depth_m.copy()))

    def start(self) -> None:
        with self._lock:
            self._open = True
            self._idx = 0

    def read(self, timeout_s: float = 1.0) -> RGBDFrame | None:
        with self._lock:
            if not self._open:
                return None
            if self._queue:
                rgb, depth = self._queue.pop(0)
            elif self._default_frame is not None:
                rgb, depth = self._default_frame
            else:
                return None
            idx = self._idx
            self._idx += 1
            K = self._K.copy()
        time.sleep(1.0 / max(self.fps, 1.0))
        return RGBDFrame(
            color_rgb=rgb.copy(),
            depth_m=depth.copy(),
            K=K,
            frame_id=f"{idx:06d}",
            timestamp=time.monotonic(),
            index=idx,
            is_duplicate=False,
        )

    def close(self) -> None:
        with self._lock:
            self._open = False

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    @property
    def intrinsics(self) -> np.ndarray:
        return self._K.copy()

    @property
    def image_size(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def source_info(self) -> str:
        return f"ScriptedStream ({self.width}x{self.height})"


def _make_scene_frame(
    rng: np.random.Generator,
    *,
    width: int = 640,
    height: int = 480,
    obj_cx: int = 320,
    obj_cy: int = 240,
    obj_depth_m: float = 0.65,
    exposure_bias: float = 0.0,
    rgb_noise_sigma: float = 0.0,
    depth_noise_sigma: float = 0.0,
    dropout_prob: float = 0.0,
    far_bg_jitter: float = 0.0,
    obj_color: tuple[int, int, int] = (40, 180, 90),
    zero_depth: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((height, width, 3), 110, dtype=np.float32)
    # 添加棋盘背景纹理（固定场景结构）
    yy, xx = np.mgrid[0:height, 0:width]
    bg_pat = (((xx // 40) + (yy // 40)) % 2) * 25.0
    rgb += bg_pat[..., None]
    # 物体矩形块
    x0, x1 = max(0, obj_cx - 60), min(width, obj_cx + 60)
    y0, y1 = max(0, obj_cy - 60), min(height, obj_cy + 60)
    rgb[y0:y1, x0:x1] = np.array(obj_color, dtype=np.float32)
    if exposure_bias != 0.0:
        rgb += float(exposure_bias)
    if rgb_noise_sigma > 0.0:
        rgb += rng.normal(0.0, rgb_noise_sigma, size=rgb.shape).astype(np.float32)
    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)

    if zero_depth:
        return rgb_u8, np.zeros((height, width), dtype=np.float32)

    depth = np.full((height, width), 1.85, dtype=np.float32)
    if far_bg_jitter > 0.0:
        depth += rng.normal(0.0, far_bg_jitter, size=depth.shape).astype(np.float32)
    depth[y0:y1, x0:x1] = float(obj_depth_m)
    if depth_noise_sigma > 0.0:
        depth[y0:y1, x0:x1] += rng.normal(
            0.0, depth_noise_sigma, size=(y1 - y0, x1 - x0)
        ).astype(np.float32)
    if dropout_prob > 0.0:
        drop = rng.random(depth.shape) < float(dropout_prob)
        depth[drop] = 0.0
    depth = np.clip(depth, 0.0, 5.0).astype(np.float32)
    return rgb_u8, depth


# =============================================================================
# F1: OfflineReplaySource Mask Caching & Lifecycle / RealSense Close Guards
# =============================================================================


def test_f1_offline_replay_mask_cached_and_lifecycle(tmp_path, monkeypatch):
    seq_dir = tmp_path / "seq_with_mask"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=True)

    read_calls = []
    orig_read_mask = cam_mod.read_mask

    def _spy_read_mask(path: str):
        read_calls.append(path)
        return orig_read_mask(path)

    monkeypatch.setattr(cam_mod, "read_mask", _spy_read_mask)

    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)
    assert src.get_first_frame_mask() is None
    assert len(read_calls) == 0

    src.start()
    try:
        first = src.get_first_frame_mask()
        assert first is not None and first.shape == (120, 160)
        assert len(read_calls) == 1

        # 50 次高频轮询不得重复触发 read_mask
        for _ in range(50):
            again = src.get_first_frame_mask()
            assert again is not None
            assert np.array_equal(again, first)
        assert len(read_calls) == 1

        # 防御性拷贝：修改返回值不得污染内部缓存
        first[:] = 0
        clean = src.get_first_frame_mask()
        assert clean is not None and np.any(clean > 0)
    finally:
        src.close()

    assert src.get_first_frame_mask() is None
    src.start()
    try:
        reloaded = src.get_first_frame_mask()
        assert reloaded is not None and len(read_calls) == 2
    finally:
        src.close()

    # 无 masks/ 目录时，高频调用返回 None 且不重复读盘
    seq_nomask = tmp_path / "seq_no_mask"
    _make_synthetic_replay(seq_nomask, num_frames=3, with_mask=False)
    src_nm = OfflineReplaySource(str(seq_nomask), fps=60.0, realtime_pace=False, start_paused=True)
    src_nm.start()
    try:
        for _ in range(25):
            assert src_nm.get_first_frame_mask() is None
        assert len(read_calls) == 2
    finally:
        src_nm.close()


def test_f1_backend_and_realsense_clean_stop_close(tmp_path):
    seq_dir = tmp_path / "seq"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())

    for _ in range(2):
        be.start()
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        assert be.is_running()
        cam_t = be._camera_thread
        wrk_t = be._worker_thread
        be.stop(wait=True, timeout=3.0)
        be.stop(wait=True, timeout=3.0)  # 幂等
        assert be.state == OnlineState.STOPPED
        assert not be.is_running()
        assert not src.is_open
        assert cam_t is not None and not cam_t.is_alive()
        assert wrk_t is not None and not wrk_t.is_alive()

    be.clear_callbacks()
    assert be._on_telemetry is None and be._on_main_rgb is None

    # RealSenseSource 模拟 close() / read() 并发关闭守卫
    rs_src = RealSenseSource(width=640, height=480, fps=30)
    stop_calls = []

    class _FakePipe:
        def wait_for_frames(self, timeout_ms):
            # 模拟等待期间源被关闭
            rs_src.close()
            return SimpleNamespace()

        def stop(self):
            stop_calls.append(1)

    class _FakeAlign:
        def process(self, frames):
            return SimpleNamespace(
                get_color_frame=lambda: SimpleNamespace(get_data=lambda: np.zeros((4, 4, 3), dtype=np.uint8)),
                get_depth_frame=lambda: SimpleNamespace(get_data=lambda: np.zeros((4, 4), dtype=np.uint16)),
            )

    rs_src._pipeline = _FakePipe()
    rs_src._align = _FakeAlign()
    rs_src._K = np.eye(3, dtype=np.float64)
    rs_src._open = True

    # 读取期间被 close()，不得推进 _frame_idx 且返回 None
    assert rs_src.read(timeout_s=0.1) is None
    assert rs_src._frame_idx == 0
    assert len(stop_calls) == 1
    # 重复 close() 不得再调用 pipeline.stop()
    rs_src.close()
    assert len(stop_calls) == 1


# =============================================================================
# F6: Motion-Gated Onboarding Frame Collection
# =============================================================================


class _ColorBlockFakeTracker2D:
    """面向 480x640 合成场景的轻量追踪桩：按相对背景的彩色/前景偏差追踪物体掩码。"""

    def __init__(self):
        self.init_calls = 0
        self.track_calls = 0
        self._last_mask: np.ndarray | None = None
        self._bg_ref: np.ndarray | None = None

    def reset(self):
        self._last_mask = None

    def initialize(self, init_frame, init_info, **kwargs):
        self.init_calls += 1
        m = (np.asarray(init_info["mask"]) > 0).astype(np.uint8)
        self._last_mask = m.copy()
        self._bg_ref = init_frame.astype(np.float32)
        return self._parse_output(m)

    def track_mask(self, frame):
        self.track_calls += 1
        arr = frame.astype(np.float32)
        # 合成测试物体在 RGB 上饱和度明显高于灰白棋盘背景；仅追踪距离上一帧最近的单连通目标（模拟单物体 Cutie）
        chroma = arr.max(axis=2) - arr.min(axis=2)
        fg = (chroma > 35.0).astype(np.uint8)
        if int(fg.sum()) >= 400:
            num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
            if num_lbl > 2 and self._last_mask is not None and np.any(self._last_mask > 0):
                ys, xs = np.where(self._last_mask > 0)
                prev_c = np.array([float(xs.mean()), float(ys.mean())])
                best_lbl = -1
                best_dist = float("inf")
                for lbl in range(1, num_lbl):
                    if int(stats[lbl, cv2.CC_STAT_AREA]) < 400:
                        continue
                    dist = float(np.linalg.norm(centroids[lbl] - prev_c))
                    if dist < best_dist:
                        best_dist = dist
                        best_lbl = lbl
                if best_lbl > 0:
                    comp = (labels == best_lbl).astype(np.uint8)
                    self._last_mask = comp
                    return comp
            self._last_mask = fg
            return fg
        if self._last_mask is not None and self._last_mask.shape == frame.shape[:2]:
            return self._last_mask.copy()
        return np.zeros(frame.shape[:2], dtype=np.uint8)

    def _parse_output(self, mask_np):
        ys, xs = np.where(np.asarray(mask_np) > 0)
        if len(xs) == 0:
            return [-1, -1, -1, -1]
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]


class _TrackingFakeModelPool(_FakeModelPool):
    def __init__(self):
        super().__init__()
        self.tracker_2d = _ColorBlockFakeTracker2D()


def test_f6_motion_gate_config_validation():
    for bad_kw in (
        {"onboarding_rgb_changed_thresh": -0.01},
        {"onboarding_rgb_mad_thresh": float("nan")},
        {"onboarding_depth_mad_thresh": float("inf")},
        {"onboarding_depth_changed_thresh": -1.0},
        {"onboarding_silhouette_thresh": -0.1},
        {"onboarding_min_interval_s": -0.1},
        {"onboarding_min_interval_s": float("nan")},
    ):
        with pytest.raises(ValueError):
            OnlineConfig(**bad_kw).validate()


def test_f6_motion_gate_rejects_stationary_noisy_scene(tmp_path):
    rng = np.random.default_rng(42)
    src = _ScriptedStreamSource(width=640, height=480, fps=120.0)
    rgb0, d0 = _make_scene_frame(rng)
    src.set_default(rgb0, d0)

    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=10,
        onboarding_sample_stride=1,
    )
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            m0 = np.zeros((480, 640), dtype=np.uint8)
            m0[180:300, 260:380] = 1
            be._captured_mask = m0
            be._state = OnlineState.SEGMENTED

        be.start_onboarding(auto_collect=True)
        assert be.get_telemetry().onboarding_count == 1

        # 推送 25 帧带 D435 噪声（RGB sigma=4 + 曝光漂移 +3 + 深度 sigma=5mm + 1.5% dropout + 远景抖动）的静止帧
        for i in range(25):
            r_n, d_n = _make_scene_frame(
                rng,
                exposure_bias=3.0 * np.sin(i * 0.3),
                rgb_noise_sigma=4.0,
                depth_noise_sigma=0.005,
                dropout_prob=0.015,
                far_bg_jitter=0.08,
            )
            src.push_frame(r_n, d_n)

        assert _wait_until(lambda: src._idx >= 25, timeout_s=4.0)
        time.sleep(0.15)
        tel = be.get_telemetry()
        assert tel.onboarding_count == 1, f"静止噪声帧误触发采集：{tel.onboarding_count}"
        assert tel.onboarding_preview is not None
        assert tel.onboarding_preview["motion_status"] == "stationary"

        # 后续持续静止不得反复刷高 version
        ver_before = tel.onboarding_preview["version"]
        for _ in range(10):
            r_n, d_n = _make_scene_frame(rng, rgb_noise_sigma=4.0, depth_noise_sigma=0.005)
            src.push_frame(r_n, d_n)
        time.sleep(0.2)
        ver_after = be.get_telemetry().onboarding_preview["version"]
        assert ver_after == ver_before
    finally:
        be.stop(wait=True)


def test_f6_motion_gate_captures_rgb_and_depth_motion(tmp_path):
    rng = np.random.default_rng(7)
    src = _ScriptedStreamSource(width=640, height=480, fps=120.0)
    rgb0, d0 = _make_scene_frame(rng, obj_cx=320, obj_cy=240, obj_depth_m=0.70)
    src.set_default(rgb0, d0)

    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=4,
        onboarding_sample_stride=1,
    )
    seen_statuses: list[str] = []
    be = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=_FakeCNOSService(),
        model_pool=_TrackingFakeModelPool(),
        on_telemetry=lambda t: seen_statuses.append(t.onboarding_preview["motion_status"])
        if t.onboarding_preview is not None
        else None,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            m0 = np.zeros((480, 640), dtype=np.uint8)
            m0[180:300, 260:380] = 1
            be._captured_mask = m0
            be._state = OnlineState.SEGMENTED

        be.start_onboarding(auto_collect=True)
        assert be.get_telemetry().onboarding_count == 1

        # 阶段 1：静止 5 帧 -> 保持 1
        for _ in range(5):
            src.push_frame(*_make_scene_frame(rng, obj_cx=320, obj_cy=240, obj_depth_m=0.70, rgb_noise_sigma=2.0))
        time.sleep(0.15)
        assert be.get_telemetry().onboarding_count == 1

        # 阶段 2：物体平移 + 外观变化 -> 捕获第 2 帧
        seen_statuses.clear()
        r_move1, d_move1 = _make_scene_frame(rng, obj_cx=410, obj_cy=240, obj_depth_m=0.70, obj_color=(200, 60, 60))
        src.set_default(r_move1, d_move1)
        src.push_frame(r_move1, d_move1)
        assert _wait_until(lambda: be.get_telemetry().onboarding_count == 2, timeout_s=3.0)
        assert _wait_until(lambda: "captured" in seen_statuses, timeout_s=3.0)

        # 阶段 3：保持在新位置静止 -> 保持 2
        time.sleep(0.15)
        assert be.get_telemetry().onboarding_count == 2

        # 阶段 4：纯深度显著前移（0.70m -> 0.42m）-> 捕获第 3 帧
        r_move2, d_move2 = _make_scene_frame(rng, obj_cx=410, obj_cy=240, obj_depth_m=0.42, obj_color=(200, 60, 60))
        src.set_default(r_move2, d_move2)
        src.push_frame(r_move2, d_move2)
        assert _wait_until(lambda: be.get_telemetry().onboarding_count == 3, timeout_s=3.0)

        # 阶段 5：再次大幅移动 -> 捕获第 4 帧后达到 max_frames=4 上限停止自动采集
        r_move3, d_move3 = _make_scene_frame(rng, obj_cx=200, obj_cy=220, obj_depth_m=0.55, obj_color=(60, 90, 220))
        src.set_default(r_move3, d_move3)
        src.push_frame(r_move3, d_move3)
        assert _wait_until(lambda: be.get_telemetry().onboarding_count == 4, timeout_s=3.0)

        r_move4, d_move4 = _make_scene_frame(rng, obj_cx=120, obj_cy=180, obj_depth_m=0.80, obj_color=(240, 220, 40))
        src.set_default(r_move4, d_move4)
        time.sleep(0.15)
        assert be.get_telemetry().onboarding_count == 4
    finally:
        be.stop(wait=True)


def test_f6_manual_collect_always_captures_when_stationary(tmp_path):
    rng = np.random.default_rng(123)
    src = _ScriptedStreamSource(width=640, height=480, fps=60.0)
    rgb0, d0 = _make_scene_frame(rng)
    src.set_default(rgb0, d0)

    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=10,
        onboarding_sample_stride=1,
    )
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            m0 = np.zeros((480, 640), dtype=np.uint8)
            m0[180:300, 260:380] = 1
            be._captured_mask = m0
            be._state = OnlineState.SEGMENTED

        be.start_onboarding(auto_collect=True)
        for expected in (2, 3, 4):
            cnt = be.collect_onboarding_frame(wait_new=True, timeout_s=1.0)
            assert cnt == expected
            assert be.get_telemetry().onboarding_preview["motion_status"] == "manual"
    finally:
        be.stop(wait=True)

    # 暂停离线回放源：wait_new=False 不应重复追加同一帧
    seq_dir = tmp_path / "replay_paused"
    _make_synthetic_replay(seq_dir, num_frames=6, with_mask=True)
    r_src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)
    be2 = OnlinePoseBackend(
        source=r_src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache2"), mode="model-free"),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    be2.start()
    try:
        assert _wait_until(lambda: be2.state == OnlineState.IDLE and be2._latest_frame is not None)
        be2.use_offline_mask()
        assert _wait_until(lambda: be2.state == OnlineState.SEGMENTED)
        be2.start_onboarding(auto_collect=False)
        for _ in range(3):
            be2.step_replay()
            time.sleep(0.03)
            be2.collect_onboarding_frame(wait_new=True, timeout_s=1.0)
        assert be2.collect_onboarding_frame(wait_new=False) == 4
    finally:
        be2.stop(wait=True)


# =============================================================================
# F4 & F7: Incremental Onboarding Preview & CAD Export
# =============================================================================


def _make_textured_box_mesh() -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=[0.10, 0.08, 0.06])
    uv = np.zeros((len(mesh.vertices), 2), dtype=np.float32)
    uv[:, 0] = (mesh.vertices[:, 0] - mesh.vertices[:, 0].min()) / 0.10
    uv[:, 1] = (mesh.vertices[:, 1] - mesh.vertices[:, 1].min()) / 0.08
    tex_img = Image.fromarray(np.full((32, 32, 3), (60, 170, 220), dtype=np.uint8))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=tex_img)
    return mesh


def test_f4_incremental_onboarding_preview_and_mesh_population(tmp_path, monkeypatch):
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=8, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)

    class _FakeSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[45:75, 35:65] = 255
            return m

        def cleanup(self):
            pass

    def _fake_prop(rgbs, init_mask, **kw):
        return [np.asarray(init_mask).copy() for _ in rgbs]

    def _fake_recon(rgbs, depths, masks, K, cfg=None):
        mesh = _make_textured_box_mesh()
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4, dtype=np.float32), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={"n_verts": len(mesh.vertices)},
        )

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)

    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objects"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        auto_resume_replay_on_track=False,
    )
    be = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(35.0, 45.0, 65.0, 75.0)))
        assert _wait_until(lambda: be.state == OnlineState.SEGMENTED)

        be.start_onboarding(auto_collect=False)
        assert _wait_until(
            lambda: (
                (p := be.get_telemetry().onboarding_preview) is not None
                and p["cam_poses"].shape == (1, 4, 4)
                and len(p["points_xyz"]) > 0
            ),
            timeout_s=5.0,
        )
        p0 = be.get_telemetry().onboarding_preview
        assert p0["version"] >= 1
        assert p0["points_xyz"].dtype == np.float32 and p0["points_xyz"].ndim == 2
        assert p0["colors_rgb"].dtype == np.uint8 and p0["colors_rgb"].shape == p0["points_xyz"].shape
        assert p0["cam_poses"].dtype == np.float32
        assert p0["mesh_vertices"] is None and p0["mesh_faces"] is None
        assert p0["collected_count"] == 1

        prev_ver = p0["version"]
        for expected_cnt in (2, 3, 4):
            be.step_replay()
            time.sleep(0.03)
            assert be.collect_onboarding_frame(wait_new=True, timeout_s=1.0) == expected_cnt
            assert _wait_until(
                lambda: (
                    (p := be.get_telemetry().onboarding_preview) is not None
                    and p["cam_poses"].shape[0] == expected_cnt
                ),
                timeout_s=5.0,
            )
            pk = be.get_telemetry().onboarding_preview
            assert pk["version"] > prev_ver
            assert pk["motion_status"] == "manual"
            assert len(pk["points_xyz"]) <= 4000
            prev_ver = pk["version"]

        be.finish_onboarding_and_reconstruct()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        p_recon = be.get_telemetry().onboarding_preview
        assert p_recon is not None
        assert p_recon["version"] > prev_ver
        assert p_recon["motion_status"] == "reconstructed"
        assert p_recon["mesh_vertices"] is not None and p_recon["mesh_vertices"].dtype == np.float32
        assert p_recon["mesh_faces"] is not None and p_recon["mesh_faces"].dtype == np.int32
        assert p_recon["mesh_vertex_colors"] is not None and p_recon["mesh_vertex_colors"].dtype == np.uint8
        ver_recon = p_recon["version"]

        # 从 RECONSTRUCTED 启动追踪再 stop_pose，必须回到 RECONSTRUCTED 且不擦除重建网格与预览
        be.start_tracking_reconstructed()
        assert _wait_until(lambda: be.state == OnlineState.TRACKING, timeout_s=8.0)
        be.stop_pose()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED)
        assert be.get_telemetry().has_reconstructed_mesh is True
        assert be.get_telemetry().onboarding_preview is not None

        # 重新 segment_prompt 清空预览，且重开 onboarding 版本号必须继续单调递增
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(35.0, 45.0, 65.0, 75.0)))
        assert _wait_until(lambda: be.state == OnlineState.SEGMENTED)
        assert be.get_telemetry().onboarding_preview is None

        be.start_onboarding(auto_collect=False)
        assert _wait_until(lambda: be.get_telemetry().onboarding_preview is not None)
        assert be.get_telemetry().onboarding_preview["version"] > ver_recon

        be.cancel_onboarding()
        assert be.state == OnlineState.SEGMENTED
        assert be.get_telemetry().onboarding_preview is None

        be.set_mode("model-based")
        assert be.get_telemetry().onboarding_preview is None
    finally:
        be.stop(wait=True)


def test_f4_preview_fallback_without_cutie_point_cap_and_zero_depth(tmp_path):
    src = _ScriptedStreamSource(width=640, height=480, fps=120.0)
    rng = np.random.default_rng(9)
    rgb0, d0 = _make_scene_frame(rng, obj_cx=320, obj_cy=240, obj_depth_m=0.65)
    # 构造超大前景块（> 90,000 像素）验证 4000 点上限与降采样
    d0[40:440, 120:520] = 0.65
    src.set_default(rgb0, d0)

    class _NoCutiePool:
        tracker_2d = None

    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(
            objects_dir=str(tmp_path / "objs"),
            cache_dir=str(tmp_path / "cache"),
            mode="model-free",
            onboarding_max_frames=10,
        ),
        cnos_service=_FakeCNOSService(),
        model_pool=_NoCutiePool(),
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            big_mask = np.zeros((480, 640), dtype=np.uint8)
            big_mask[40:440, 120:520] = 1
            be._captured_mask = big_mask
            be._state = OnlineState.SEGMENTED

        be.start_onboarding(auto_collect=False)
        # 采集 2 帧大前景 + 1 帧全零深度
        for i in range(2):
            rgb_i, d_i = _make_scene_frame(rng, obj_cx=320 + i * 10, obj_cy=240, obj_depth_m=0.65 + i * 0.02)
            d_i[40:440, 120:520] = 0.65 + i * 0.02
            src.push_frame(rgb_i, d_i)
            be.collect_onboarding_frame(wait_new=True, timeout_s=1.0)

        rgb_z, d_z = _make_scene_frame(rng, zero_depth=True)
        src.push_frame(rgb_z, d_z)
        assert be.collect_onboarding_frame(wait_new=True, timeout_s=1.0) == 4

        assert _wait_until(
            lambda: (
                (p := be.get_telemetry().onboarding_preview) is not None
                and p["cam_poses"].shape[0] == 4
            ),
            timeout_s=5.0,
        )
        p = be.get_telemetry().onboarding_preview
        assert 0 < len(p["points_xyz"]) <= 4000
        assert p["collected_count"] == 4
    finally:
        be.stop(wait=True)


def test_f7_save_reconstructed_object_validation_overwrite_and_model_based_reload(
    tmp_path, monkeypatch
):
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=6, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)

    current_extents = {"ext": [0.10, 0.08, 0.06]}

    def _fake_prop(rgbs, init_mask, **kw):
        return [np.asarray(init_mask).copy() for _ in rgbs]

    def _fake_recon(rgbs, depths, masks, K, cfg=None):
        mesh = trimesh.creation.box(extents=current_extents["ext"])
        uv = np.zeros((len(mesh.vertices), 2), dtype=np.float32)
        uv[:, 0] = (mesh.vertices[:, 0] - mesh.vertices[:, 0].min()) / max(current_extents["ext"][0], 1e-3)
        uv[:, 1] = (mesh.vertices[:, 1] - mesh.vertices[:, 1].min()) / max(current_extents["ext"][1], 1e-3)
        tex = Image.fromarray(np.full((16, 16, 3), (220, 120, 40), dtype=np.uint8))
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=tex)
        mesh_path = None
        if cfg is not None and getattr(cfg, "save_dir", None):
            os.makedirs(cfg.save_dir, exist_ok=True)
            mesh_path = os.path.join(cfg.save_dir, "model.obj")
            mesh.export(mesh_path)
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=mesh_path,
            cam_in_obs=np.tile(np.eye(4, dtype=np.float32), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={"n_verts": len(mesh.vertices)},
        )

    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)

    objs_dir = tmp_path / "objects"
    cache_dir = tmp_path / "cache"
    cfg = OnlineConfig(
        objects_dir=str(objs_dir),
        cache_dir=str(cache_dir),
        mode="model-free",
        auto_resume_replay_on_track=False,
    )
    be = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        # 重建前调用 save_reconstructed_object 必须抛 ValueError
        with pytest.raises(ValueError):
            be.save_reconstructed_object("demo")

        be.use_offline_mask()
        assert _wait_until(lambda: be.state == OnlineState.SEGMENTED)
        be.start_onboarding(auto_collect=False)
        be.step_replay()
        time.sleep(0.03)
        be.collect_onboarding_frame(wait_new=True, timeout_s=1.0)

        # 非法 object_name 必须在入队前拒绝
        with pytest.raises(ValueError):
            be.finish_onboarding_and_reconstruct(object_name="../evil")

        be.finish_onboarding_and_reconstruct()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        # 默认 cache/_reconstructed/model_free_obj/model.obj 必须保留
        assert (cache_dir / "_reconstructed" / "model_free_obj" / "model.obj").is_file()

        # 非法命名校验
        for bad_name in ("", ".", "..", ".dot", "a/b", "a\\b", "a..b", "a b", "bad$", " lead"):
            with pytest.raises(ValueError):
                be.save_reconstructed_object(bad_name)

        # 导出至 model-based 资产目录（在 RECONSTRUCTED 确认态即可直接保存）
        out_path = be.save_reconstructed_object("cup_v1.0")
        expected_obj = objs_dir / "cup_v1.0" / "mesh" / "mesh.obj"
        assert os.path.abspath(out_path) == os.path.abspath(str(expected_obj))
        assert expected_obj.is_file()
        assert (expected_obj.parent / "mesh.mtl").is_file()
        assert any(p.suffix.lower() == ".png" for p in expected_obj.parent.iterdir())

        discovered = discover_objects(str(objs_dir))
        assert "cup_v1.0" in discovered
        loaded_mesh = load_mesh_as_trimesh(discovered["cup_v1.0"].mesh_path)
        assert isinstance(loaded_mesh, trimesh.Trimesh) and len(loaded_mesh.vertices) > 0
        assert np.allclose(loaded_mesh.extents, [0.10, 0.08, 0.06], atol=1e-4)

        # overwrite=False 报 FileExistsError
        with pytest.raises(FileExistsError):
            be.save_reconstructed_object("cup_v1.0", overwrite=False)

        # 进入 TRACKING 状态同样支持 overwrite=True 保存网格，然后 stop_pose 回到 RECONSTRUCTED 并切 model-based 加载
        be.start_tracking_reconstructed()
        assert _wait_until(lambda: be.state == OnlineState.TRACKING, timeout_s=8.0)
        with be._lock:
            be._reconstructed_mesh = trimesh.creation.box(extents=[0.20, 0.12, 0.08])
        be.save_reconstructed_object("cup_v1.0", overwrite=True)
        loaded_mesh2 = load_mesh_as_trimesh(str(expected_obj))
        assert np.allclose(loaded_mesh2.extents, [0.20, 0.12, 0.08], atol=1e-4)

        # 切换至 model-based 并闭环加载新保存的物体
        be.stop_pose()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED)
        be.set_mode("model-based")
        assert "cup_v1.0" in be.list_objects()
        be.load_object("cup_v1.0")
        assert _wait_until(lambda: be.state == OnlineState.READY, timeout_s=5.0)
        assert be.get_telemetry().object_name == "cup_v1.0"
    finally:
        be.stop(wait=True)


# =============================================================================
# Iteration 2 Regression Tests: F4-A, F4-B, F6-A, F6-B, Reviewer Minor 1
# =============================================================================


def test_f4a_preview_snapshot_arrays_are_isolated_from_caller_mutation(tmp_path, monkeypatch):
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)

    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", lambda rgbs, init_mask, **kw: [np.asarray(init_mask).copy() for _ in rgbs])
    monkeypatch.setattr(
        mf_rec,
        "reconstruct_object_mesh",
        lambda rgbs, depths, masks, K, cfg=None: ReconstructionResult(
            mesh=_make_textured_box_mesh(),
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4, dtype=np.float32), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={},
        ),
    )

    pushed_snaps = []
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        auto_resume_replay_on_track=False,
    )
    be = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
        on_telemetry=lambda t: pushed_snaps.append(t.onboarding_preview) if t.onboarding_preview is not None else None,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        be.use_offline_mask()
        assert _wait_until(lambda: be.state == OnlineState.SEGMENTED)
        be.start_onboarding(auto_collect=False)

        assert _wait_until(
            lambda: (p := be.get_telemetry().onboarding_preview) is not None and len(p["points_xyz"]) > 0,
            timeout_s=5.0,
        )

        # 内部快照数组必须只读
        with be._lock:
            internal = be._onboarding_preview
            assert internal is not None
            for k in ("points_xyz", "colors_rgb", "cam_poses"):
                assert internal[k].flags.writeable is False

        # 调用方修改返回的快照数组不得污染后端或后续 get_telemetry() / 推送回调
        tel1 = be.get_telemetry()
        snap1 = tel1.onboarding_preview
        assert snap1 is not None
        orig_pts = snap1["points_xyz"].copy()
        orig_cols = snap1["colors_rgb"].copy()
        orig_poses = snap1["cam_poses"].copy()

        snap1["points_xyz"][:] = -99999.0
        snap1["colors_rgb"][:] = 0
        snap1["cam_poses"][:] = 123.0

        tel2 = be.get_telemetry()
        snap2 = tel2.onboarding_preview
        assert snap2 is not None
        assert np.array_equal(snap2["points_xyz"], orig_pts)
        assert np.array_equal(snap2["colors_rgb"], orig_cols)
        assert np.array_equal(snap2["cam_poses"], orig_poses)
        assert np.array_equal(be._preview_points, orig_pts)

        # 回调收到的快照同样隔离
        if pushed_snaps:
            cb_snap = pushed_snaps[-1]
            cb_snap["points_xyz"][:] = 77777.0
            assert np.array_equal(be.get_telemetry().onboarding_preview["points_xyz"], orig_pts)

        # 重建后 mesh_* 数组同样受隔离与只读保护
        be.step_replay()
        time.sleep(0.03)
        be.collect_onboarding_frame(wait_new=True, timeout_s=1.0)
        be.finish_onboarding_and_reconstruct()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        with be._lock:
            internal_mesh = be._onboarding_preview
            assert internal_mesh is not None
            for k in ("mesh_vertices", "mesh_faces", "mesh_vertex_colors"):
                assert internal_mesh[k] is not None
                assert internal_mesh[k].flags.writeable is False

        recon_snap1 = be.get_telemetry().onboarding_preview
        orig_mv = recon_snap1["mesh_vertices"].copy()
        orig_mf = recon_snap1["mesh_faces"].copy()
        orig_mvc = recon_snap1["mesh_vertex_colors"].copy()
        recon_snap1["mesh_vertices"][:] = -888.0
        recon_snap1["mesh_faces"][:] = 0
        recon_snap1["mesh_vertex_colors"][:] = 255

        recon_snap2 = be.get_telemetry().onboarding_preview
        assert np.array_equal(recon_snap2["mesh_vertices"], orig_mv)
        assert np.array_equal(recon_snap2["mesh_faces"], orig_mf)
        assert np.array_equal(recon_snap2["mesh_vertex_colors"], orig_mvc)
    finally:
        be.stop(wait=True)


def test_f4b_stop_clears_onboarding_preview_and_preserves_version(tmp_path):
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
    )
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        be.use_offline_mask()
        assert _wait_until(lambda: be.state == OnlineState.SEGMENTED)
        be.start_onboarding(auto_collect=False)
        assert _wait_until(
            lambda: (p := be.get_telemetry().onboarding_preview) is not None and len(p["points_xyz"]) > 0,
            timeout_s=5.0,
        )
        ver_before_stop = be.get_telemetry().onboarding_preview["version"]

        be.stop(wait=True)
        assert be.state == OnlineState.STOPPED
        tel_stopped = be.get_telemetry()
        assert tel_stopped.onboarding_preview is None
        assert tel_stopped.onboarding_count == 0
        assert be._onboarding_preview_version >= ver_before_stop
    finally:
        be.stop(wait=True)


def test_f6a_multiplicative_exposure_gain_does_not_trigger_motion(tmp_path):
    rng = np.random.default_rng(101)
    src = _ScriptedStreamSource(width=640, height=480, fps=120.0)
    rgb0, d0 = _make_scene_frame(rng)
    src.set_default(rgb0, d0)

    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=10,
        onboarding_sample_stride=1,
    )
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            m0 = np.zeros((480, 640), dtype=np.uint8)
            m0[180:300, 260:380] = 1
            be._captured_mask = m0
            be._state = OnlineState.SEGMENTED

        be.start_onboarding(auto_collect=True)
        assert be.get_telemetry().onboarding_count == 1

        # 注入 0.85x, 1.15x, 1.25x, 1.40x 乘法曝光增益 + D435 噪声（无任何实际运动）
        for gain in (0.85, 1.15, 1.25, 1.40):
            for _ in range(5):
                r_n, d_n = _make_scene_frame(
                    rng,
                    rgb_noise_sigma=5.0,
                    depth_noise_sigma=0.006,
                    dropout_prob=0.02,
                    far_bg_jitter=0.08,
                )
                r_gain = np.clip(r_n.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
                src.push_frame(r_gain, d_n)

        assert _wait_until(lambda: src._idx >= 21, timeout_s=4.0)
        time.sleep(0.15)
        tel = be.get_telemetry()
        assert tel.onboarding_count == 1, f"曝光增益变化误触发采帧：{tel.onboarding_count}"
        assert tel.onboarding_preview is not None
        assert tel.onboarding_preview["motion_status"] == "stationary"
    finally:
        be.stop(wait=True)


def test_f6b_small_object_2_5cm_motion_on_static_tabletop_is_captured(tmp_path):
    rng = np.random.default_rng(202)
    src = _ScriptedStreamSource(width=640, height=480, fps=120.0)

    def _make_tabletop_small(obj_size: int, cx: int, cy: int, z_obj: float, color=(40, 180, 90)):
        rgb = np.full((480, 640, 3), 115, dtype=np.float32)
        yy, xx = np.mgrid[0:480, 0:640]
        rgb += ((((xx // 40) + (yy // 40)) % 2) * 20.0)[..., None]
        half = obj_size // 2
        rgb[cy - half : cy + half, cx - half : cx + half] = np.array(color, dtype=np.float32)
        rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
        depth = np.full((480, 640), 0.85, dtype=np.float32)
        depth[cy - half : cy + half, cx - half : cx + half] = float(z_obj)
        return rgb_u8, depth

    # 80x80 (~2.08% 面积) 小物体置于 0.85m 静态桌面
    r0, d0 = _make_tabletop_small(80, 320, 240, 0.65)
    src.set_default(r0, d0)

    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=10,
        onboarding_sample_stride=1,
    )
    seen_statuses: list[str] = []
    be = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=_FakeCNOSService(),
        model_pool=_TrackingFakeModelPool(),
        on_telemetry=lambda t: seen_statuses.append(t.onboarding_preview["motion_status"])
        if t.onboarding_preview is not None
        else None,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            m0 = np.zeros((480, 640), dtype=np.uint8)
            m0[200:280, 280:360] = 1
            be._captured_mask = m0
            be._state = OnlineState.SEGMENTED

        be.start_onboarding(auto_collect=True)
        assert be.get_telemetry().onboarding_count == 1

        # 静止噪声帧不得触发
        for _ in range(5):
            r_s = np.clip(r0.astype(np.float32) + rng.normal(0, 4.0, r0.shape), 0, 255).astype(np.uint8)
            d_s = d0 + rng.normal(0, 0.004, d0.shape).astype(np.float32)
            src.push_frame(r_s, d_s)
        time.sleep(0.15)
        assert be.get_telemetry().onboarding_count == 1

        # 2.5 cm 移动（18 px 横移 + -2.5 cm 深度变化）必须被检出
        seen_statuses.clear()
        r1, d1 = _make_tabletop_small(80, 338, 240, 0.625)
        src.set_default(r1, d1)
        src.push_frame(r1, d1)
        assert _wait_until(lambda: be.get_telemetry().onboarding_count == 2, timeout_s=3.0)
        assert _wait_until(lambda: "captured" in seen_statuses, timeout_s=3.0)

        # 纯 -2.5 cm 深度变化（100x100 ~3.2% 面积）同样必须检出
        r2, d2 = _make_tabletop_small(100, 338, 240, 0.600)
        src.set_default(r2, d2)
        src.push_frame(r2, d2)
        assert _wait_until(lambda: be.get_telemetry().onboarding_count == 3, timeout_s=3.0)
    finally:
        be.stop(wait=True)


def test_save_reconstructed_object_cleans_empty_dir_on_export_failure(tmp_path, monkeypatch):
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)
    objs_dir = tmp_path / "objects"
    cfg = OnlineConfig(objects_dir=str(objs_dir), cache_dir=str(tmp_path / "cache"), mode="model-free")
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())

    box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    with be._lock:
        be._reconstructed_mesh = box

    orig_export = trimesh.Trimesh.export

    def _fail_export(self, *args, **kwargs):
        raise OSError("simulated disk error")

    monkeypatch.setattr(trimesh.Trimesh, "export", _fail_export)
    with pytest.raises(OSError, match="simulated disk error"):
        be.save_reconstructed_object("retry_obj", overwrite=False)

    # 失败后不得残留空目录，后续恢复正常网格并使用 overwrite=False 重试必须成功
    assert not (objs_dir / "retry_obj").exists()

    monkeypatch.setattr(trimesh.Trimesh, "export", orig_export)
    out = be.save_reconstructed_object("retry_obj", overwrite=False)
    assert os.path.isfile(out)


def test_f6a_smooth_low_texture_tabletop_gain_invariance_and_shift(tmp_path):
    """F6-A-Residual：平滑低纹理桌面（>50% 面积）曝光增益变化不得误采帧，18px 物体位移仍能触发采集。"""
    rng = np.random.default_rng(303)
    src = _ScriptedStreamSource(width=640, height=480, fps=120.0)

    def _make_smooth_desk_scene(cx: int, cy: int, textured: bool = False):
        desk = np.full((480, 640, 3), 170.0 if not textured else 180.0, dtype=np.float32)
        desk += rng.normal(0.0, 8.0 if not textured else 2.0, size=(480, 640, 3)).astype(np.float32)
        if not textured:
            # 100x100 (~3.3% 面积) 静态物体
            desk[cy - 50 : cy + 50, cx - 50 : cx + 50] = np.array([35.0, 120.0, 200.0], dtype=np.float32)
        else:
            # 模拟 teabox_D435 高纹理对比块（贴在平滑 180 桌面）
            yy, xx = np.mgrid[0:140, 0:140]
            tex = np.stack(
                [
                    40.0 + 140.0 * ((xx // 14) % 2),
                    60.0 + 110.0 * ((yy // 14) % 2),
                    90.0 + 90.0 * (((xx + yy) // 20) % 2),
                ],
                axis=-1,
            ).astype(np.float32)
            desk[cy - 70 : cy + 70, cx - 70 : cx + 70] = tex
        depth = np.full((480, 640), 0.85, dtype=np.float32)
        half = 70 if textured else 50
        depth[cy - half : cy + half, cx - half : cx + half] = 0.65
        return np.clip(desk, 0.0, 255.0).astype(np.uint8), depth

    # 阶段 A：sigma=8.0 颗粒平滑桌面 + 3.3% 静止物体，跨 0.75x..1.40x 增益
    r0, d0 = _make_smooth_desk_scene(320, 240, textured=False)
    src.set_default(r0, d0)

    seen_statuses: list[str] = []
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=10,
        onboarding_sample_stride=1,
    )
    be = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=_FakeCNOSService(),
        model_pool=_TrackingFakeModelPool(),
        on_telemetry=lambda t: seen_statuses.append(t.onboarding_preview["motion_status"])
        if t.onboarding_preview is not None
        else None,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            m0 = np.zeros((480, 640), dtype=np.uint8)
            m0[190:290, 270:370] = 1
            be._captured_mask = m0
            be._state = OnlineState.SEGMENTED

        be.start_onboarding(auto_collect=True)
        assert be.get_telemetry().onboarding_count == 1

        for gain in (0.75, 0.85, 1.15, 1.25, 1.40):
            for _ in range(3):
                r_n, d_n = _make_smooth_desk_scene(320, 240, textured=False)
                r_g = np.clip(r_n.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
                src.push_frame(r_g, d_n)

        assert _wait_until(lambda: src._idx >= 16, timeout_s=4.0)
        time.sleep(0.15)
        tel = be.get_telemetry()
        assert tel.onboarding_count == 1, f"平滑桌面曝光增益误触发采帧：{tel.onboarding_count}"
        assert tel.onboarding_preview is not None
        assert tel.onboarding_preview["motion_status"] == "stationary"

        # 18px 横移必须触发第 2 帧采集
        seen_statuses.clear()
        r_shift, d_shift = _make_smooth_desk_scene(338, 240, textured=False)
        src.set_default(r_shift, d_shift)
        src.push_frame(r_shift, d_shift)
        assert _wait_until(lambda: be.get_telemetry().onboarding_count == 2, timeout_s=3.0)
        assert _wait_until(lambda: "captured" in seen_statuses, timeout_s=3.0)
    finally:
        be.stop(wait=True)

    # 阶段 B：平滑 180 桌面 + teabox 类高对比块，跨 0.75x..1.40x 增益同样不得误触，18px 位移可检出
    src2 = _ScriptedStreamSource(width=640, height=480, fps=120.0)
    rt0, dt0 = _make_smooth_desk_scene(320, 240, textured=True)
    src2.set_default(rt0, dt0)
    be2 = OnlinePoseBackend(
        source=src2,
        config=OnlineConfig(
            objects_dir=str(tmp_path / "objs2"),
            cache_dir=str(tmp_path / "cache2"),
            mode="model-free",
            onboarding_max_frames=10,
            onboarding_sample_stride=1,
        ),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    be2.start()
    try:
        assert _wait_until(lambda: be2.state == OnlineState.IDLE and be2._latest_frame is not None)
        with be2._lock:
            be2._captured_frame = be2._latest_frame
            be2._captured_frame_seq = be2._latest_frame_seq
            m1 = np.zeros((480, 640), dtype=np.uint8)
            m1[170:310, 250:390] = 1
            be2._captured_mask = m1
            be2._state = OnlineState.SEGMENTED

        be2.start_onboarding(auto_collect=True)
        assert be2.get_telemetry().onboarding_count == 1

        for gain in (0.75, 0.85, 1.15, 1.25, 1.40):
            for _ in range(3):
                r_n, d_n = _make_smooth_desk_scene(320, 240, textured=True)
                r_g = np.clip(r_n.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
                src2.push_frame(r_g, d_n)

        assert _wait_until(lambda: src2._idx >= 16, timeout_s=4.0)
        time.sleep(0.15)
        assert be2.get_telemetry().onboarding_count == 1

        rt_shift, dt_shift = _make_smooth_desk_scene(338, 240, textured=True)
        src2.set_default(rt_shift, dt_shift)
        src2.push_frame(rt_shift, dt_shift)
        assert _wait_until(lambda: be2.get_telemetry().onboarding_count == 2, timeout_s=3.0)
    finally:
        be2.stop(wait=True)


def test_f6a_unsat_dominance_bright_and_dark_desk_gain_invariance(tmp_path):
    """F6-A-Unsat-Dominance：>=7.2% 静止低纹理/窄渐变物体在亮/暗截断桌面曝光变化下不得误触采帧，真实位移仍可检出。"""
    rng = np.random.default_rng(404)

    def _run_case(name: str, bg_val: float, gains: tuple[float, ...], narrow_grad: bool) -> None:
        src = _ScriptedStreamSource(width=640, height=480, fps=120.0)

        def _make_scene(cx: int, cy: int):
            noise_sigma = 2.0 if bg_val > 50.0 else 1.0
            desk = np.full((480, 640, 3), bg_val, dtype=np.float32) + rng.normal(
                0.0, noise_sigma, size=(480, 640, 3)
            ).astype(np.float32)
            if narrow_grad:
                grad = np.linspace(95.0, 120.0, 200, dtype=np.float32)[None, :, None]
                obj = np.broadcast_to(grad, (200, 200, 3)).copy() + rng.normal(
                    0.0, 2.0, size=(200, 200, 3)
                ).astype(np.float32)
            else:
                obj = np.full((200, 200, 3), 100.0, dtype=np.float32)
            desk[cy - 100 : cy + 100, cx - 100 : cx + 100] = obj
            depth = np.full((480, 640), 0.85, dtype=np.float32)
            depth[cy - 100 : cy + 100, cx - 100 : cx + 100] = 0.65
            return np.clip(desk, 0.0, 255.0).astype(np.uint8), depth

        r0, d0 = _make_scene(320, 240)
        src.set_default(r0, d0)
        cfg = OnlineConfig(
            objects_dir=str(tmp_path / f"objs_{name}"),
            cache_dir=str(tmp_path / f"cache_{name}"),
            mode="model-free",
            onboarding_max_frames=10,
            onboarding_sample_stride=1,
        )
        be = OnlinePoseBackend(
            source=src,
            config=cfg,
            cnos_service=_FakeCNOSService(),
            model_pool=_FakeModelPool(),
        )
        be.start()
        try:
            assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
            with be._lock:
                be._captured_frame = be._latest_frame
                be._captured_frame_seq = be._latest_frame_seq
                mask = np.zeros((480, 640), dtype=np.uint8)
                mask[140:340, 220:420] = 1
                be._captured_mask = mask
                be._state = OnlineState.SEGMENTED

            be.start_onboarding(auto_collect=True)
            assert be.get_telemetry().onboarding_count == 1

            expected_idx = 1
            for g in gains:
                for _ in range(3):
                    rn, dn = _make_scene(320, 240)
                    rg = np.clip(rn.astype(np.float32) * g, 0.0, 255.0).astype(np.uint8)
                    src.push_frame(rg, dn)
                    expected_idx += 1

            assert _wait_until(lambda: src._idx >= expected_idx, timeout_s=4.0)
            time.sleep(0.15)
            tel = be.get_telemetry()
            assert tel.onboarding_count == 1, f"{name}: 静止亮/暗桌面增益误触采帧：{tel.onboarding_count}"
            assert tel.onboarding_preview is not None
            assert tel.onboarding_preview["motion_status"] == "stationary"

            r_shift, d_shift = _make_scene(338, 240)
            src.set_default(r_shift, d_shift)
            src.push_frame(r_shift, d_shift)
            assert _wait_until(lambda: be.get_telemetry().onboarding_count == 2, timeout_s=3.0)
        finally:
            be.stop(wait=True)

    _run_case("bright180_matte200", bg_val=180.0, gains=(1.40,), narrow_grad=False)
    _run_case("bright200_narrow200", bg_val=200.0, gains=(1.25, 1.40), narrow_grad=True)
    _run_case("dark8_matte200", bg_val=8.0, gains=(0.50,), narrow_grad=False)


# =============================================================================
# Issue 1 & Issue 2 New Contract Tests: Live Cutie, ROI+Cooldown, RECONSTRUCTED & Rollback/Reset
# =============================================================================


def test_issue1_aux_view_separation_and_live_cutie_in_segmented_onboarding_tracking(tmp_path, monkeypatch):
    """验证 Aux View 彻底解耦：CNOS/SAM2 静态初分割与 Live Cutie 2D Mask 分离，且 Cutie 在 SEGMENTED/ONBOARDING/TRACKING 全程逐帧更新。"""
    rng = np.random.default_rng(777)
    src = _ScriptedStreamSource(width=640, height=480, fps=60.0)
    r0, d0 = _make_scene_frame(rng, obj_cx=280, obj_cy=240, obj_depth_m=0.65, obj_color=(40, 190, 80))
    src.set_default(r0, d0)

    class _FakeSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[180:300, 220:340] = 255
            return m

        def cleanup(self):
            pass

    prop_calls: list[int] = []
    seen_recon_masks: list[list[np.ndarray]] = []

    def _fake_prop(rgbs, init_mask, **kw):
        prop_calls.append(len(rgbs))
        return [np.asarray(init_mask).copy() for _ in rgbs]

    def _fake_recon(rgbs, depths, masks, K, cfg=None, cancel_event=None):
        seen_recon_masks.append([m.copy() for m in masks])
        mesh = _make_textured_box_mesh()
        poses = np.tile(np.eye(4, dtype=np.float32), (len(rgbs), 1, 1))
        poses[:, 2, 3] = -0.65
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=None,
            cam_in_obs=poses,
            keyframe_indices=list(range(len(rgbs))),
            metrics={},
        )

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)

    aux_events: list[np.ndarray | None] = []
    pool = _TrackingFakeModelPool()
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=3,
        onboarding_min_interval_s=0.0,
    )
    be = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=_FakeCNOSService(),
        model_pool=pool,
        on_aux_rgb=aux_events.append,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)

        # 未分割前切换至 AUX_MODE_CUTIE 必须发 None 清空占位（而非残留旧图）
        aux_events.clear()
        be.set_aux_mode(OnlinePoseBackend.AUX_MODE_CUTIE)
        assert aux_events and aux_events[-1] is None

        # 执行 SAM2 分割：进入 SEGMENTED 时即初始化实时 Cutie（切至 CUTIE 看到带绿框的 Cutie 叠加图）
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(220.0, 180.0, 340.0, 300.0)))
        assert _wait_until(lambda: be.state == OnlineState.SEGMENTED, timeout_s=5.0)
        assert be.get_telemetry().cutie_live_active is True
        assert any(ev is not None for ev in aux_events)

        # 切回 CNOS（初分割静态图）与切到 CUTIE 得到的图像必须不同（Cutie 有绿框 + 实时更新）
        aux_events.clear()
        be.set_aux_mode(OnlinePoseBackend.AUX_MODE_CNOS)
        seg_static = aux_events[-1]
        assert seg_static is not None

        aux_events.clear()
        be.set_aux_mode(OnlinePoseBackend.AUX_MODE_CUTIE)
        cutie_init = aux_events[-1]
        assert cutie_init is not None
        assert not np.array_equal(seg_static, cutie_init)

        # SEGMENTED 阶段物体移动：Live Cutie 2D Mask 必须逐帧实时跟着动，而静态初分割图不变
        tracks_before = pool.tracker_2d.track_calls
        aux_events.clear()
        r1, d1 = _make_scene_frame(rng, obj_cx=380, obj_cy=240, obj_depth_m=0.62, obj_color=(40, 190, 80))
        src.set_default(r1, d1)
        src.push_frame(r1, d1)
        assert _wait_until(
            lambda: pool.tracker_2d.track_calls > tracks_before and any(ev is not None for ev in aux_events),
            timeout_s=3.0,
        )
        cutie_moved_seg = [ev for ev in aux_events if ev is not None][-1]
        assert not np.array_equal(cutie_moved_seg, cutie_init)

        # 启动 ONBOARDING（auto_collect=False 暂停采帧）：应以当前最新实时帧+Live Cutie 掩码为第 0 帧，且 Cutie 继续逐帧更新
        be.start_onboarding(auto_collect=False)
        assert be.state == OnlineState.ONBOARDING
        assert be.get_telemetry().onboarding_count == 1
        assert be._onboarding_frames[0].color_rgb.shape == r1.shape
        # 第 0 帧应为移动后的实时帧（物体在 cx=380 而非旧的 cx=280）
        init_ys, init_xs = np.where(be._onboarding_init_mask > 0)
        assert float(init_xs.mean()) > 340.0

        # ONBOARDING 满帧后（auto_collect=False & onboarding_full=True）移动物体，Live Cutie 仍持续刷新！
        r2, d2 = _make_scene_frame(rng, obj_cx=420, obj_cy=230, obj_depth_m=0.58, obj_color=(40, 190, 80))
        src.set_default(r2, d2)
        src.push_frame(r2, d2)
        assert be.collect_onboarding_frame(wait_new=True, timeout_s=1.0) == 2

        r3, d3 = _make_scene_frame(rng, obj_cx=240, obj_cy=250, obj_depth_m=0.60, obj_color=(40, 190, 80))
        src.set_default(r3, d3)
        src.push_frame(r3, d3)
        assert be.collect_onboarding_frame(wait_new=True, timeout_s=1.0) == 3
        assert be.get_telemetry().onboarding_full is True

        tracks_full = pool.tracker_2d.track_calls
        aux_events.clear()
        r4, d4 = _make_scene_frame(rng, obj_cx=460, obj_cy=210, obj_depth_m=0.55, obj_color=(40, 190, 80))
        src.set_default(r4, d4)
        src.push_frame(r4, d4)
        assert _wait_until(
            lambda: pool.tracker_2d.track_calls > tracks_full and any(ev is not None for ev in aux_events),
            timeout_s=3.0,
        )

        # 完成重建：应直接复用逐帧实时 Cutie 掩码（不触发批处理 propagate_masks_cutie），并停在 RECONSTRUCTED
        be.finish_onboarding_and_reconstruct()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)
        assert prop_calls == [], f"完整实时掩码存在时不应回退批处理 propagate_masks_cutie：{prop_calls}"
        assert len(seen_recon_masks) == 1 and len(seen_recon_masks[0]) == 3
        # 3D 预览 cam_poses 应采用 recon.cam_in_obs（z = -0.65）
        prev_recon = be.get_telemetry().onboarding_preview
        assert prev_recon is not None and np.allclose(prev_recon["cam_poses"][:, 2, 3], -0.65, atol=1e-4)

        # reset_to_segment 必须清空双缓存并推送 None 清空 Aux View
        aux_events.clear()
        be.reset_to_segment()
        assert be.state == OnlineState.IDLE
        assert aux_events and aux_events[-1] is None
    finally:
        be.stop(wait=True)


def test_issue2a_roi_motion_gate_ignores_peripheral_hand_and_enforces_cooldown_and_pause_full_unlock(tmp_path):
    """验证 ROI 运动门控屏蔽周边入镜手部、0.4s 冷却间隔、Pause/Resume、满帧提示及调大上限解锁。"""
    rng = np.random.default_rng(888)
    src = _ScriptedStreamSource(width=640, height=480, fps=60.0)
    r0, d0 = _make_scene_frame(rng, obj_cx=320, obj_cy=240, obj_depth_m=0.65, obj_color=(40, 180, 90))
    src.set_default(r0, d0)

    statuses: list[str] = []
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=3,
        onboarding_sample_stride=1,
        onboarding_min_interval_s=0.35,
    )
    be = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=_FakeCNOSService(),
        model_pool=_TrackingFakeModelPool(),
        on_status=statuses.append,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            m0 = np.zeros((480, 640), dtype=np.uint8)
            m0[180:300, 260:380] = 1
            be._captured_mask = m0
            be._state = OnlineState.SEGMENTED

        be.start_onboarding(auto_collect=True)
        assert be.get_telemetry().onboarding_count == 1
        assert be.get_telemetry().onboarding_auto_collect is True

        # 1. 在画面边缘（远离物体 ROI）模拟大幅度手臂/背景晃动：绝不能误触发采帧！
        for step in range(15):
            r_hand = r0.copy()
            d_hand = d0.copy()
            # 左上角/右下角大块剧烈变化（远离中心 [180:300, 260:380]）
            col = (240, 50, 50) if (step % 2 == 0) else (50, 50, 240)
            r_hand[10:120, 10:140] = col
            d_hand[10:120, 10:140] = 0.40 if (step % 2 == 0) else 0.90
            src.push_frame(r_hand, d_hand)
        time.sleep(0.5)
        assert be.get_telemetry().onboarding_count == 1, (
            f"周边手部/背景变化不应触发 ROI 运动门控，实际采帧={be.get_telemetry().onboarding_count}"
        )

        # 2. 暂停自动采集：物体剧烈运动也不得自动采帧
        assert be.set_onboarding_auto_collect(False) is False
        assert be.get_telemetry().onboarding_auto_collect is False
        r_move1, d_move1 = _make_scene_frame(rng, obj_cx=400, obj_cy=240, obj_depth_m=0.60, obj_color=(210, 60, 60))
        src.set_default(r_move1, d_move1)
        src.push_frame(r_move1, d_move1)
        time.sleep(0.45)
        assert be.get_telemetry().onboarding_count == 1

        # 3. 恢复自动采集：捕获第 2 帧，并验证 0.35s 冷却期内连续大幅运动不会立刻连采第 3 帧
        assert be.set_onboarding_auto_collect(True) is True
        assert _wait_until(lambda: be.get_telemetry().onboarding_count == 2, timeout_s=2.0)
        t_cap2 = time.monotonic()

        r_move2, d_move2 = _make_scene_frame(rng, obj_cx=230, obj_cy=220, obj_depth_m=0.52, obj_color=(60, 80, 220))
        src.set_default(r_move2, d_move2)
        src.push_frame(r_move2, d_move2)
        time.sleep(0.15)
        # 冷却期内仍应为 2
        if time.monotonic() - t_cap2 < 0.32:
            assert be.get_telemetry().onboarding_count == 2
        # 冷却期过后自动采满第 3 帧，触发 onboarding_full=True 且停止自动采集并输出状态日志（绝不自动进入 RECONSTRUCTING）
        assert _wait_until(lambda: be.get_telemetry().onboarding_count == 3, timeout_s=2.0)
        tel_full = be.get_telemetry()
        assert be.state == OnlineState.ONBOARDING
        assert tel_full.onboarding_full is True
        assert tel_full.onboarding_auto_collect is False
        assert any("已采满" in s for s in statuses)

        # 满帧时手动 collect_onboarding_frame 与 Resume Auto 必须明确提示而不静默丢弃
        statuses.clear()
        assert be.set_onboarding_auto_collect(True) is False
        assert any("已采满" in s for s in statuses)
        statuses.clear()
        assert be.collect_onboarding_frame(wait_new=False) == 3
        assert any("已采满" in s for s in statuses)

        # 4. 调大 onboarding_max_frames 后立即解除 onboarding_full 死锁，允许继续补采
        be.update_config(onboarding_max_frames=5)
        assert be.get_telemetry().onboarding_full is False
        assert be.set_onboarding_auto_collect(True) is True
        r_move3, d_move3 = _make_scene_frame(rng, obj_cx=340, obj_cy=200, obj_depth_m=0.68, obj_color=(230, 200, 40))
        src.set_default(r_move3, d_move3)
        src.push_frame(r_move3, d_move3)
        assert _wait_until(lambda: be.get_telemetry().onboarding_count == 4, timeout_s=2.5)
    finally:
        be.stop(wait=True)


def test_issue2b_reconstructed_state_cancel_re_reconstruct_add_views_and_reset_from_error(tmp_path, monkeypatch):
    """验证协作式取消重建、RECONSTRUCTED 确认态、Re-Reconstruct、Add More Views 与任意态（含 ERROR/RECONSTRUCTING）Reset。"""
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=10, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)

    try:
        from model_free.types import ReconstructionCancelledError
    except ImportError:
        class ReconstructionCancelledError(RuntimeError):  # type: ignore[no-redef]
            pass

    recon_calls: list[dict] = []
    mode_flag = {"behavior": "block_for_cancel"}
    entered_recon = threading.Event()

    def _controlled_recon(rgbs, depths, masks, K, cfg=None, cancel_event=None):
        recon_calls.append(
            {
                "n_frames": len(rgbs),
                "n_step": getattr(cfg, "n_step", None),
                "num_keyframes": getattr(cfg, "num_keyframes", None),
                "mesh_resolution": getattr(cfg, "mesh_resolution", None),
            }
        )
        entered_recon.set()
        beh = mode_flag["behavior"]
        if beh == "block_for_cancel":
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    raise ReconstructionCancelledError("cancelled by test")
                time.sleep(0.01)
            raise AssertionError("cancel_event was never set")
        if beh == "block_for_cancel_src_pkg":
            from src.model_free.types import ReconstructionCancelledError as SrcReconCancelled

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    raise SrcReconCancelled("cancelled via src.model_free.types")
                time.sleep(0.01)
            raise AssertionError("cancel_event was never set")
        if beh == "raise_error":
            raise RuntimeError("simulated NOM OOM")
        mesh = _make_textured_box_mesh()
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4, dtype=np.float32), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={},
        )

    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", lambda rgbs, init_mask, **kw: [np.asarray(init_mask).copy() for _ in rgbs])
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _controlled_recon)

    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=3,
        nom_steps=400,
        onboarding_num_keyframes=24,
        mesh_resolution=0.004,
        auto_resume_replay_on_track=False,
    )
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        be.use_offline_mask()
        assert _wait_until(lambda: be.state == OnlineState.SEGMENTED)

        be.start_onboarding(auto_collect=False)
        for _ in range(2):
            be.step_replay()
            time.sleep(0.03)
            be.collect_onboarding_frame(wait_new=True, timeout_s=1.0)
        assert be.get_telemetry().onboarding_count == 3
        assert be.get_telemetry().onboarding_full is True

        # 1. 触发重建并在进行中取消：必须保留全部 3 帧并安全回到 ONBOARDING（auto_collect=False）
        entered_recon.clear()
        be.finish_onboarding_and_reconstruct()
        assert entered_recon.wait(timeout=4.0)
        assert be.state == OnlineState.RECONSTRUCTING
        be.cancel_reconstruction()
        assert _wait_until(lambda: be.state == OnlineState.ONBOARDING, timeout_s=5.0)
        tel_after_cancel = be.get_telemetry()
        assert tel_after_cancel.onboarding_count == 3
        assert tel_after_cancel.has_onboarding_frames is True
        assert tel_after_cancel.onboarding_auto_collect is False

        # 1b. 验证混合导入 `src.model_free.types.ReconstructionCancelledError` 同样准确捕获（不误入 ERROR）
        mode_flag["behavior"] = "block_for_cancel_src_pkg"
        entered_recon.clear()
        be.finish_onboarding_and_reconstruct()
        assert entered_recon.wait(timeout=4.0)
        be.cancel_reconstruction()
        assert _wait_until(lambda: be.state == OnlineState.ONBOARDING, timeout_s=5.0)
        assert be.get_telemetry().onboarding_count == 3

        # 2. 正常重建 -> 停在 RECONSTRUCTED（不强跳 TRACKING）
        mode_flag["behavior"] = "ok"
        be.finish_onboarding_and_reconstruct()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)
        tel_rec = be.get_telemetry()
        assert tel_rec.has_reconstructed_mesh is True
        assert tel_rec.has_onboarding_frames is True
        assert recon_calls[-1]["n_frames"] == 3
        assert recon_calls[-1]["n_step"] == 400

        # 3. 调参后 Re-Reconstruct（不丢帧、按新参数重跑）
        be.update_config(nom_steps=900, onboarding_num_keyframes=36, mesh_resolution=0.003)
        be.re_reconstruct()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED and len(recon_calls) == 4, timeout_s=8.0)
        assert recon_calls[-1] == {
            "n_frames": 3,
            "n_step": 900,
            "num_keyframes": 36,
            "mesh_resolution": 0.003,
        }

        # 4. Add More Views（当前 3/3 已满 -> 自动扩容并保留原有 3 帧继续补采至 4 帧）
        be.resume_onboarding_add_views(extra_frames=5, auto_collect=False)
        assert be.state == OnlineState.ONBOARDING
        assert be.config.onboarding_max_frames == 8
        assert be.get_telemetry().onboarding_count == 3
        be.step_replay()
        time.sleep(0.03)
        assert be.collect_onboarding_frame(wait_new=True, timeout_s=1.0) == 4
        be.finish_onboarding_and_reconstruct()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED and len(recon_calls) == 5, timeout_s=8.0)
        assert recon_calls[-1]["n_frames"] == 4

        # 5. 从 RECONSTRUCTED 启动追踪（start_pose 转发）-> stop_pose 回到 RECONSTRUCTED
        be.start_pose()
        assert _wait_until(lambda: be.state == OnlineState.TRACKING, timeout_s=8.0)
        be.stop_pose()
        assert _wait_until(lambda: be.state == OnlineState.RECONSTRUCTED, timeout_s=5.0)

        # 6. 模拟重建报错进入 ERROR：仍可通过 re_reconstruct 或 reset_to_segment 脱困（无死锁）
        mode_flag["behavior"] = "raise_error"
        be.re_reconstruct()
        assert _wait_until(lambda: be.state == OnlineState.ERROR, timeout_s=8.0)
        assert be.get_telemetry().has_onboarding_frames is True

        be.reset_to_segment()
        assert be.state == OnlineState.IDLE
        tel_reset = be.get_telemetry()
        assert tel_reset.has_mask is False
        assert tel_reset.onboarding_count == 0
        assert tel_reset.has_onboarding_frames is False
        assert tel_reset.has_reconstructed_mesh is False
        assert tel_reset.onboarding_preview is None
    finally:
        be.stop(wait=True)


# =============================================================================
# Review #71 Regressions (P0 #1/#2/#3, P1 #4/#6/#7/#11, P2 #16)
# =============================================================================


def test_review71_p0_1_atomic_cmd_state_no_toctou_deadlock(tmp_path):
    """P0 #1: reset_to_segment / set_mode concurrent with _wait_for_frame must never leave backend stuck in SEGMENTING."""
    seq = tmp_path / "seq"
    _make_synthetic_replay(seq, num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), mode="model-free"),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        orig_wait = be._wait_for_frame
        gen_before = be._session_gen

        def _wait_and_reset(timeout_s=2.0):
            f = orig_wait(timeout_s=timeout_s)
            # Simulate concurrent user Reset during _wait_for_frame
            be.reset_to_segment()
            return f

        be._wait_for_frame = _wait_and_reset  # type: ignore[method-assign]
        # 1) _do_segment_prompt must detect stale gen atomically and NOT overwrite state to SEGMENTING
        be._do_segment_prompt(SimpleNamespace(mode="bbox"), expected_mode="model-free", gen=gen_before)
        assert be.state == OnlineState.IDLE

        # 2) _do_segment in model-based mode must also stay in READY, never stuck in SEGMENTING
        be.set_mode("model-based")
        with be._lock:
            be._state = OnlineState.READY
            be._object_name = "toy"
            gen_mb = be._session_gen
        be._do_segment(expected_mode="model-based", gen=gen_mb)
        assert be.state in (OnlineState.IDLE, OnlineState.READY)
        assert be.state != OnlineState.SEGMENTING
    finally:
        be.stop(wait=True)


def test_review71_p0_2_sam2_cleanup_serialized_on_worker_thread(tmp_path, monkeypatch):
    """P0 #2: set_mode() and stop(wait=False) must NOT call seg.cleanup() concurrently from caller thread while worker is active."""
    import model_free.segmentor as mf_seg
    from model_free.types import PromptSpec

    entered_seg = threading.Event()
    release_seg = threading.Event()
    cleanup_threads: list[int] = []
    segment_threads: list[int] = []
    overlap_detected = []

    class _BlockingSeg:
        def __init__(self):
            self._in_segment = False

        def segment(self, rgb, prompt):
            self._in_segment = True
            segment_threads.append(threading.get_ident())
            entered_seg.set()
            release_seg.wait(timeout=5.0)
            self._in_segment = False
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:40, 10:40] = 255
            return m

        def cleanup(self):
            if self._in_segment:
                overlap_detected.append(True)
            cleanup_threads.append(threading.get_ident())

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _BlockingSeg)

    seq = tmp_path / "seq"
    _make_synthetic_replay(seq, num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), mode="model-free"),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        worker_tid = be._worker_thread.ident
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 40.0, 40.0)))
        assert entered_seg.wait(timeout=3.0)

        # Reset brings state to IDLE while worker is still inside seg.segment(); switch mode immediately
        be.reset_to_segment()
        be.set_mode("model-based")
        # Caller thread must NOT have invoked cleanup() while worker is still inside segment()
        assert cleanup_threads == []
        assert overlap_detected == []

        release_seg.set()
        assert _wait_until(lambda: len(cleanup_threads) == 1, timeout_s=4.0)
        assert overlap_detected == []
        assert cleanup_threads == [worker_tid]
        assert segment_threads == [worker_tid]
    finally:
        release_seg.set()
        be.stop(wait=True)


def test_review71_p0_3_and_p1_4_cnos_path_traversal_and_meta_gating(tmp_path):
    """P0 #3 & P1 #4: CNOSService rejects traversal obj_name before rmtree, and failed feature extraction never writes meta.json."""
    import trimesh
    from online.cnos_service import CNOSService

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    victim_dir = tmp_path / "victim"
    victim_dir.mkdir()
    victim_file = victim_dir / "keep.txt"
    victim_file.write_text("safe", encoding="utf-8")

    svc = CNOSService(cache_dir=str(cache_dir))
    box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])

    for bad_name in ("../victim", "/tmp/evil", ".hidden", "a/b", "a\\b", "", "  "):
        with pytest.raises(ValueError):
            svc.prepare_object_from_mesh(bad_name, box)
        with pytest.raises(ValueError):
            svc.render_templates(bad_name, str(tmp_path / "dummy.obj"))

    assert victim_file.exists() and victim_file.read_text(encoding="utf-8") == "safe"

    # P1 #4: when _prepare_feats_from_templates fails, flush_save_fn must NOT write meta.json and must NOT mask primary error
    meta_written = []
    raised_flags = []

    def _fake_render_impl(*a, **kw):
        tdir = str(cache_dir / "good_obj")
        os.makedirs(tdir, exist_ok=True)
        def _flush(*, write_meta=True, raise_on_error=True):
            meta_written.append(write_meta)
            raised_flags.append(raise_on_error)
            if raise_on_error:
                raise OSError("secondary disk error")
        return tdir, {"schema_version": 2}, [np.zeros((8, 8, 4), dtype=np.uint8)], _flush

    svc._model = SimpleNamespace()
    svc._render_templates_impl = _fake_render_impl  # type: ignore[method-assign]
    def _boom(*a, **kw):
        raise RuntimeError("primary_feat_boom")
    svc._prepare_feats_from_templates = _boom  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="primary_feat_boom"):
        svc.prepare_object_from_mesh("good_obj", box)
    assert meta_written == [False]
    assert raised_flags == [False]
    assert not (cache_dir / "good_obj" / "meta.json").exists()


def test_review71_p1_6_aux_checked_drops_stale_frame_after_mode_switch(tmp_path):
    """P1 #6: _emit_aux_rgb_checked drops off-lock rendered Aux frame when aux_mode or aux_mode_gen changed."""
    seq = tmp_path / "seq"
    _make_synthetic_replay(seq, num_frames=3, with_mask=False)
    src = OfflineReplaySource(str(seq), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    emitted: list = []
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache")),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
        on_aux_rgb=emitted.append,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        be.set_aux_mode(OnlinePoseBackend.AUX_MODE_CUTIE)
        with be._lock:
            old_aux_gen = be._aux_mode_gen
            old_cutie_gen = be._live_cutie_gen
        emitted.clear()

        # Switch to CNOS before stale Cutie worker frame attempts to emit
        be.set_aux_mode(OnlinePoseBackend.AUX_MODE_CNOS)
        emitted.clear()

        dummy_vis = np.zeros((16, 16, 3), dtype=np.uint8)
        sent = be._emit_aux_rgb_checked(
            dummy_vis,
            expected_mode=OnlinePoseBackend.AUX_MODE_CUTIE,
            expected_cutie_gen=old_cutie_gen,
            expected_aux_gen=old_aux_gen,
        )
        assert sent is False
        assert emitted == []
    finally:
        be.stop(wait=True)


def test_review71_p1_7_exact_seq_onboarding_mask_no_stale_misalignment(tmp_path):
    """P1 #7: Capturing an onboarding frame ahead of live Cutie stores None (not stale mask) and Cutie fills exact frame first."""
    rng = np.random.default_rng(717)
    src = _ScriptedStreamSource(width=640, height=480, fps=60.0)
    r0, d0 = _make_scene_frame(rng, obj_cx=200, obj_cy=240, obj_depth_m=0.60, obj_color=(40, 190, 80))
    src.set_default(r0, d0)

    pool = _TrackingFakeModelPool()
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(
            objects_dir=str(tmp_path / "objs"),
            cache_dir=str(tmp_path / "cache"),
            mode="model-free",
            onboarding_max_frames=4,
            onboarding_motion_gate=False,
        ),
        cnos_service=_FakeCNOSService(),
        model_pool=pool,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        m0 = np.zeros((480, 640), dtype=np.uint8)
        m0[180:300, 140:260] = 1
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            be._captured_mask = m0
            be._state = OnlineState.SEGMENTED
        assert _wait_until(lambda: be._live_cutie_active is True, timeout_s=3.0)

        be.start_onboarding(auto_collect=False)
        # Artificially lag _live_cutie_frame_seq behind _latest_frame_seq to test exact-seq guard
        r1, d1 = _make_scene_frame(rng, obj_cx=440, obj_cy=240, obj_depth_m=0.60, obj_color=(40, 190, 80))
        with be._frame_cond:
            be._latest_frame = RGBDFrame(r1, d1, src.intrinsics, "000099", time.monotonic(), index=99)
            be._latest_frame_seq += 10
            lagged_seq = be._latest_frame_seq
            assert be._live_cutie_frame_seq != lagged_seq

        assert be.collect_onboarding_frame(wait_new=False) == 2
        # Immediately after capture (or once filled by Cutie), mask[1] must NEVER be the stale cx=200 mask!
        assert _wait_until(
            lambda: len(be._onboarding_masks) >= 2 and be._onboarding_masks[1] is not None,
            timeout_s=3.0,
        )
        ys, xs = np.where(be._onboarding_masks[1] > 0)
        assert float(xs.mean()) > 380.0, f"Expected exact-frame cx~440 mask, got misaligned cx={float(xs.mean()):.1f}"
    finally:
        be.stop(wait=True)


def test_review71_p1_11_atomic_onboarding_data_preserves_old_on_write_failure(tmp_path, monkeypatch):
    """P1 #11: If cv2.imwrite fails during onboarding_data save, existing onboarding_data is preserved intact."""
    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg
    import trimesh

    cache_dir = tmp_path / "cache"
    onb_dir = cache_dir / "_reconstructed" / "model_free_obj" / "onboarding_data"
    onb_dir.mkdir(parents=True)
    sentinel = onb_dir / "sentinel.txt"
    sentinel.write_text("existing_good_data", encoding="utf-8")

    monkeypatch.setattr(
        mf_seg,
        "propagate_masks_cutie",
        lambda rgbs, init_mask, **kw: [init_mask.copy() for _ in rgbs],
    )
    monkeypatch.setattr(
        mf_rec,
        "reconstruct_object_mesh",
        lambda rgbs, depths, masks, K, **kw: SimpleNamespace(
            mesh=trimesh.creation.box(extents=[0.1, 0.1, 0.1]),
            cam_in_obs=np.tile(np.eye(4, dtype=np.float32), (len(rgbs), 1, 1)),
            mesh_path=None,
        ),
    )

    seq = tmp_path / "seq"
    _make_synthetic_replay(seq, num_frames=4, with_mask=False)

    orig_imwrite = cv2.imwrite
    calls = {"n": 0}
    def _failing_imwrite(path, img, *a, **kw):
        calls["n"] += 1
        if calls["n"] >= 2:
            return False
        return orig_imwrite(path, img, *a, **kw)
    monkeypatch.setattr(cv2, "imwrite", _failing_imwrite)

    src = OfflineReplaySource(str(seq), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(
            objects_dir=str(tmp_path / "objs"),
            cache_dir=str(cache_dir),
            mode="model-free",
            save_reconstructed_mesh=True,
            save_onboarding_data=True,
        ),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        f0 = be._latest_frame
        m0 = np.zeros(f0.color_rgb.shape[:2], dtype=np.uint8)
        m0[10:40, 10:40] = 255
        be._do_finish_onboarding([f0, f0], m0, expected_mode="model-free", gen=be._session_gen)
        # Old onboarding_data must remain untouched, and no staging tmp dir left behind
        assert sentinel.exists() and sentinel.read_text(encoding="utf-8") == "existing_good_data"
        leftovers = list((cache_dir / "_reconstructed" / "model_free_obj").glob(".onboarding_data_tmp_*"))
        assert leftovers == []
    finally:
        be.stop(wait=True)


def test_review71_p2_16_realsense_start_concurrent_close_stops_pipeline(monkeypatch):
    """P2 #16: RealSenseSource.close() called during start() warmup must stop the pipeline and keep is_open=False."""
    import sys

    stopped = []

    rs_src = RealSenseSource(width=640, height=480, fps=30, warmup_frames=2, enable_depth_filters=False)

    class _FakePipe:
        def start(self, cfg):
            return SimpleNamespace(
                get_device=lambda: SimpleNamespace(
                    get_info=lambda k: "FakeRS",
                    first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: 0.001),
                ),
                get_stream=lambda s: SimpleNamespace(),
            )

        def wait_for_frames(self, ms):
            rs_src.close()
            return SimpleNamespace()

        def stop(self):
            stopped.append(1)

    fake_rs = SimpleNamespace(
        context=lambda: SimpleNamespace(query_devices=lambda: [object()]),
        pipeline=lambda: _FakePipe(),
        config=lambda: SimpleNamespace(enable_stream=lambda *a: None),
        stream=SimpleNamespace(depth=1, color=2),
        format=SimpleNamespace(z16=1, rgb8=2, bgr8=3),
        camera_info=SimpleNamespace(name=1),
        video_stream_profile=lambda s: SimpleNamespace(
            format=lambda: 2,
            get_intrinsics=lambda: SimpleNamespace(fx=500.0, fy=500.0, ppx=320.0, ppy=240.0, width=640, height=480),
        ),
        align=lambda s: SimpleNamespace(
            process=lambda fs: SimpleNamespace(
                get_color_frame=lambda: SimpleNamespace(),
                get_depth_frame=lambda: SimpleNamespace(),
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs)

    rs_src.start()
    assert rs_src.is_open is False
    assert len(stopped) == 1


def test_recon_completion_status_reports_actual_engine_and_health(tmp_path, monkeypatch):
    """Verify _format_recon_summary & _do_finish_onboarding clearly report actual engine, selected frame, and mesh health."""
    from online.backend import _format_recon_summary

    s_sam3d = _format_recon_summary(
        SimpleNamespace(
            keyframe_indices=[35],
            metrics={"recon_method": "sam3d", "sam3d_used": True, "is_watertight": True, "n_components": 1},
        ),
        "sam3d",
    )
    assert "引擎: sam3d (Meta SAM 3D Objects 1-View, 选帧 #35)" in s_sam3d
    assert "sam3d_used=True" in s_sam3d
    assert "watertight=True" in s_sam3d
    assert "comps=1" in s_sam3d

    s_2dgs = _format_recon_summary(
        SimpleNamespace(
            keyframe_indices=[0, 5, 10, 15],
            metrics={"recon_method": "2dgs", "is_watertight": True, "n_components": 1},
        ),
        "auto",
    )
    assert "引擎: 2dgs (gsplat + UV, 4 关键帧)" in s_2dgs
    assert "watertight=True" in s_2dgs and "comps=1" in s_2dgs

    s_hull = _format_recon_summary(
        SimpleNamespace(
            keyframe_indices=[0],
            metrics={"recon_method": "single_view_depth_hull", "sam3d_used": False, "is_watertight": True, "n_components": 1},
        ),
        "auto",
    )
    assert "single_view_depth_hull" in s_hull and "sam3d_used=False" in s_hull and "选帧 #0" in s_hull

    s_empty = _format_recon_summary(SimpleNamespace(keyframe_indices=[], metrics={}), "tsdf_nvdiffrast")
    assert "引擎: tsdf_nvdiffrast (TSDF + nvdiffrast)" in s_empty

    # End-to-end _do_finish_onboarding emits the formatted engine summary to status log
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    statuses: list[str] = []

    def _fake_sam3d_recon(rgbs, depths, masks, K, cfg=None, cancel_event=None):
        mesh = _make_textured_box_mesh()
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=None,
            cam_in_obs=np.eye(4, dtype=np.float64)[None],
            keyframe_indices=[2],
            metrics={
                "recon_method": "sam3d",
                "sam3d_used": True,
                "is_watertight": True,
                "n_components": 1,
            },
        )

    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", lambda rgbs, init_mask, **kw: [np.asarray(init_mask).copy() for _ in rgbs])
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_sam3d_recon)

    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(
            objects_dir=str(tmp_path / "objs"),
            cache_dir=str(tmp_path / "cache"),
            mode="model-free",
            recon_method="sam3d",
            save_reconstructed_mesh=False,
            save_onboarding_data=False,
        ),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
        on_status=statuses.append,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        f0 = be._latest_frame
        m0 = np.zeros(f0.color_rgb.shape[:2], dtype=np.uint8)
        m0[10:40, 10:40] = 255
        be._do_finish_onboarding([f0, f0, f0], m0, expected_mode="model-free", gen=be._session_gen)
        assert be.state == OnlineState.RECONSTRUCTED
        done_msgs = [s for s in statuses if "3D 网格重建完成" in s]
        assert done_msgs, f"Missing completion status in {statuses}"
        assert "引擎: sam3d (Meta SAM 3D Objects 1-View, 选帧 #2)" in done_msgs[-1]
        assert "sam3d_used=True" in done_msgs[-1]
        assert "watertight=True" in done_msgs[-1]
        assert "comps=1" in done_msgs[-1]
    finally:
        be.stop(wait=True)






