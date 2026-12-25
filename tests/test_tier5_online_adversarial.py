"""Tier-5 对抗性回归测试（覆盖 GAP-1..GAP-6，纯 CPU / 离屏安全，不触碰实机 D435）。"""
from __future__ import annotations

import os
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

for p in (SRC_DIR, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_free import segmentor as mf_seg
from model_free.types import PromptSpec
from online import backend as backend_mod
from online.assets import discover_objects, load_mesh_as_trimesh
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from test_online_cpu import (
    _FakeCNOSService,
    _FakeModelPool,
    _make_box_obj,
    _make_synthetic_replay,
    _wait_until,
)
from test_online_m1_backend import _ScriptedStreamSource, _make_scene_frame


@pytest.fixture(scope="module")
def qt_app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _pump(app, cond, timeout_s: float = 5.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.015)
    return bool(cond())


# =============================================================================
# GAP-1: _camera_loop ABA Onboarding Session Race
# =============================================================================


def test_t5_gap1_camera_loop_aba_onboarding_session_race(tmp_path, monkeypatch):
    rng = np.random.default_rng(101)
    src = _ScriptedStreamSource(width=320, height=240, fps=60.0)
    rgb0, d0 = _make_scene_frame(rng, width=320, height=240, obj_cx=160, obj_cy=120, obj_depth_m=0.65)
    src.set_default(rgb0, d0)

    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=10,
        onboarding_sample_stride=1,
    )
    be = OnlinePoseBackend(
        source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool()
    )

    entered_motion_check = threading.Event()
    release_motion_check = threading.Event()
    hook_armed = {"active": False}
    orig_motion = backend_mod._has_significant_motion

    def _blocking_motion(cur_sig, ref_sig, cfg_snap):
        res = orig_motion(cur_sig, ref_sig, cfg_snap)
        if hook_armed["active"] and res:
            hook_armed["active"] = False
            entered_motion_check.set()
            release_motion_check.wait(timeout=3.0)
            return True
        return res

    monkeypatch.setattr(backend_mod, "_has_significant_motion", _blocking_motion)

    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE and be._latest_frame is not None)
        m0 = np.zeros((240, 320), dtype=np.uint8)
        m0[80:160, 120:200] = 1
        with be._lock:
            be._captured_frame = be._latest_frame
            be._captured_frame_seq = be._latest_frame_seq
            be._captured_mask = m0
            be._state = OnlineState.SEGMENTED

        # Session 1 starts; push several frames so check_seq > captured_frame_seq
        be.start_onboarding(auto_collect=True)
        sess1_id = be._onboarding_session_id
        for _ in range(4):
            src.push_frame(*_make_scene_frame(rng, width=320, height=240, obj_cx=160, obj_cy=120))
        assert _wait_until(lambda: be._latest_frame_seq >= 5, timeout_s=3.0)

        hook_armed["active"] = True
        rgb_s1, d_s1 = _make_scene_frame(
            rng, width=320, height=240, obj_cx=220, obj_cy=120, obj_color=(230, 50, 50)
        )
        src.push_frame(rgb_s1, d_s1)
        assert entered_motion_check.wait(timeout=3.0)

        # While Session 1's _has_significant_motion is running outside _frame_cond,
        # cancel Session 1 and start Session 2 with _captured_frame_seq (1) < check_seq!
        be.cancel_onboarding()
        be.start_onboarding(auto_collect=True)
        sess2_id = be._onboarding_session_id
        assert sess2_id > sess1_id
        assert be.get_telemetry().onboarding_count == 1

        # Release Session 1's stale motion check -> must NOT commit into Session 2!
        release_motion_check.set()
        time.sleep(0.15)
        tel_after = be.get_telemetry()
        assert tel_after.onboarding_count == 1, (
            f"ABA race committed Session 1 frame into Session 2: count={tel_after.onboarding_count}"
        )
    finally:
        release_motion_check.set()
        be.stop(wait=True)


# =============================================================================
# GAP-2: GUI >600ms SAM2 Latency Prompt Retry & Onboarding Queue & Overlay Sync
# =============================================================================


def test_t5_gap2_slow_sam2_multi_point_prompt_and_onboard_queue(tmp_path, qt_app, monkeypatch):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from online.gui import OnlineMainWindow

    seq_dir = tmp_path / "seq"
    _make_synthetic_replay(seq_dir, num_frames=5, with_mask=False)
    seen_points_counts: list[int] = []
    seg_started = threading.Event()

    class _SlowSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            seg_started.set()
            if prompt.points_xy is not None:
                seen_points_counts.append(len(prompt.points_xy))
            time.sleep(0.85)  # > 600 ms
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[30:90, 40:120] = 255
            return m

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _SlowSeg)

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        auto_resume_replay_on_track=False,
    )
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
    win = OnlineMainWindow(backend=be, initial_mode="model-free")
    win.show()
    try:
        assert _pump(
            qt_app,
            lambda: (
                be.state == OnlineState.IDLE
                and win.video_label.pixmap() is not None
                and not win.video_label.pixmap().isNull()
            ),
        )
        assert win.video_label._prompt_enabled is True

        # Click point 1 (triggers 850 ms SEGMENTING)
        wx1, wy1 = win.video_label.image_to_widget_xy(60.0, 60.0)
        p1 = QPointF(wx1, wy1)
        gp1 = QPointF(win.video_label.mapToGlobal(p1.toPoint()))
        qt_app.sendEvent(
            win.video_label,
            QMouseEvent(QMouseEvent.Type.MouseButtonPress, p1, gp1, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier),
        )
        assert _pump(qt_app, lambda: be.state == OnlineState.SEGMENTING and seg_started.is_set(), timeout_s=2.0)

        # Even after processing SEGMENTING telemetry, video_label._prompt_enabled stays consistent with _can_mf_prompt_now()
        assert win._can_mf_prompt_now() is True
        assert win.video_label._prompt_enabled is True

        # Click point 2 while still SEGMENTING -> queued via deadline timer
        wx2, wy2 = win.video_label.image_to_widget_xy(80.0, 60.0)
        p2 = QPointF(wx2, wy2)
        gp2 = QPointF(win.video_label.mapToGlobal(p2.toPoint()))
        qt_app.sendEvent(
            win.video_label,
            QMouseEvent(QMouseEvent.Type.MouseButtonPress, p2, gp2, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier),
        )
        assert win._pending_prompt_timer_active is True

        # Call on_mf_start_onboarding twice rapidly -> only ONE pending timer active, survives >600ms
        win.on_mf_start_onboarding()
        win.on_mf_start_onboarding()
        assert win._pending_onboard_timer_active is True

        # Both segmentation calls (1 pt, then 2 pts) and queued onboarding must succeed!
        assert _pump(
            qt_app,
            lambda: be.state == OnlineState.ONBOARDING and seen_points_counts == [1, 2],
            timeout_s=6.0,
        )
        assert "[ERROR]" not in win.log_text.toPlainText()
        assert win._pending_prompt_timer_active is False
        assert win._pending_onboard_timer_active is False
    finally:
        win.close()
        qt_app.processEvents()


def test_t5_gap2_pending_wait_deadline_expires_cleanly(tmp_path, qt_app, monkeypatch):
    from online.gui import OnlineMainWindow

    seq_dir = tmp_path / "seq"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=False)
    gate = threading.Event()

    class _BlockedSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            gate.wait(timeout=3.0)
            return np.ones(rgb.shape[:2], dtype=np.uint8) * 255

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _BlockedSeg)

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
    win = OnlineMainWindow(backend=be, initial_mode="model-free")
    win._pending_wait_timeout_s = 0.08
    win.show()
    try:
        assert _pump(qt_app, lambda: be.state == OnlineState.IDLE)
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(20.0, 20.0, 80.0, 80.0)))
        assert _pump(qt_app, lambda: be.state == OnlineState.SEGMENTING)

        win.on_mf_start_onboarding()
        assert _pump(qt_app, lambda: "[ERROR]" in win.log_text.toPlainText(), timeout_s=2.0)
        assert win._pending_onboard_timer_active is False
    finally:
        gate.set()
        win.close()
        qt_app.processEvents()


# =============================================================================
# GAP-3: stop() -> start() State Reset & _do_track_step() Post-Stop Suppression
# =============================================================================


def test_t5_gap3_stop_start_resets_stale_session_state(tmp_path):
    obj_dir = tmp_path / "objs"
    _make_box_obj(str(obj_dir / "old_obj" / "mesh" / "mesh.obj"))
    seq_dir = tmp_path / "seq"
    _make_synthetic_replay(seq_dir, num_frames=5, with_mask=True)

    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())

    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        be.load_object("old_obj")
        assert _wait_until(lambda: be.state == OnlineState.READY)
        be.request_segment(auto_track=True)
        assert _wait_until(lambda: be.state == OnlineState.TRACKING)
        be.step_replay()
        assert _wait_until(lambda: be.get_telemetry().pose is not None)

        # Simulate reconstructed mesh present as well
        with be._lock:
            be._reconstructed_mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])

        # stop_pose() must still preserve _reconstructed_mesh & _captured_mask
        be.stop_pose()
        assert _wait_until(lambda: be.state == OnlineState.SEGMENTED)
        assert be.get_telemetry().has_reconstructed_mesh is True
        assert be.get_telemetry().has_mask is True

        # stop() -> start() must reset ALL stale session state cleanly
        be.stop(wait=True)
        assert be.state == OnlineState.STOPPED

        be.start()
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        tel = be.get_telemetry()
        assert tel.has_mask is False
        assert tel.has_reconstructed_mesh is False
        assert tel.object_name == ""
        assert tel.pose is None
        assert tel.cnos_score is None
        assert tel.tracking_fps == 0.0
        assert be._track is None
        assert be._captured_mask is None
        assert be._captured_frame is None
        assert be._reconstructed_mesh is None
    finally:
        be.stop(wait=True)


def test_t5_gap3_do_track_step_no_emission_after_stop(tmp_path):
    obj_dir = tmp_path / "objs"
    _make_box_obj(str(obj_dir / "box" / "mesh" / "mesh.obj"))
    seq_dir = tmp_path / "seq"
    _make_synthetic_replay(seq_dir, num_frames=5, with_mask=True)

    entered_track = threading.Event()
    release_track = threading.Event()

    class _BlockingTrack:
        fail_count = 0

        def register(self, *a, **kw):
            return np.eye(4, dtype=np.float64)

        def track(self, *a, **kw):
            entered_track.set()
            release_track.wait(timeout=3.0)
            pose = np.eye(4, dtype=np.float64)
            pose[0, 3] = 0.99
            return pose

        def draw(self, K, rgb, pose, *a, **kw):
            return rgb

    class _BlockingPool(_FakeModelPool):
        def create_track(self, *a, **kw):
            return _BlockingTrack()

    post_stop_telemetry: list[OnlineState] = []
    post_stop_rgb: list[int] = []
    recording = {"after_stop": False}

    def _on_tel(t):
        if recording["after_stop"]:
            post_stop_telemetry.append(t.state)

    def _on_rgb(_):
        if recording["after_stop"]:
            post_stop_rgb.append(1)

    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    be = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=_FakeCNOSService(),
        model_pool=_BlockingPool(),
        on_telemetry=_on_tel,
        on_main_rgb=_on_rgb,
    )
    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        be.load_object("box")
        assert _wait_until(lambda: be.state == OnlineState.READY)
        be.request_segment(auto_track=True)
        assert _wait_until(lambda: be.state == OnlineState.TRACKING)

        be.step_replay()
        assert entered_track.wait(timeout=3.0)

        wrk = be._worker_thread
        be.stop(wait=True, timeout=0.05)
        recording["after_stop"] = True
        release_track.set()
        if wrk is not None:
            wrk.join(timeout=2.0)

        assert post_stop_telemetry == []
        assert post_stop_rgb == []
        assert be._last_pose is not None
        assert float(be._last_pose[0, 3]) == pytest.approx(0.0)
    finally:
        release_track.set()
        be.stop(wait=True)


# =============================================================================
# GAP-4: OfflineReplaySource Corrupt Frame Advances Without Stall
# =============================================================================


def test_t5_gap4_offline_replay_corrupt_frame_advances_without_stall(tmp_path):
    seq_dir = tmp_path / "corrupt_seq"
    _make_synthetic_replay(seq_dir, num_frames=5, with_mask=False)
    # Corrupt frame 2 depth image
    (seq_dir / "depth" / "000002.png").write_bytes(b"corrupt_png_payload")

    seen_indices: list[int] = []
    errors: list[str] = []

    src = OfflineReplaySource(str(seq_dir), fps=15.0, loop=False, realtime_pace=True, start_paused=False)
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache")),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
        on_telemetry=lambda t: seen_indices.append(t.frame_index) if t.frame_index >= 0 else None,
        on_error=errors.append,
    )
    be.start()
    try:
        assert _wait_until(lambda: src.current_index == 4 and 4 in seen_indices, timeout_s=4.0)
        time.sleep(0.25)
        assert len(errors) == 1, f"Corrupt frame flooded errors instead of advancing: {errors}"
        assert 2 not in seen_indices
        assert 3 in seen_indices and 4 in seen_indices
    finally:
        be.stop(wait=True)

    # Also verify paused step_once advances past a corrupt frame on subsequent step_once
    src2 = OfflineReplaySource(str(seq_dir), fps=60.0, loop=False, realtime_pace=False, start_paused=True)
    src2.start()
    try:
        assert src2.read(timeout_s=0.1).index == 0
        src2.step_once()
        assert src2.read(timeout_s=0.1).index == 1
        src2.step_once()
        with pytest.raises((FileNotFoundError, RuntimeError)):
            src2.read(timeout_s=0.1)
        src2.step_once()
        f3 = src2.read(timeout_s=0.1)
        assert f3 is not None and f3.index == 3
    finally:
        src2.close()


# =============================================================================
# GAP-5: save_reconstructed_object Symlink/File Overwrite & Lock-Free _emit_status
# =============================================================================


def test_t5_gap5_save_reconstructed_object_textured_symlink_file_and_traversal(tmp_path):
    seq_dir = tmp_path / "seq"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=False)
    objs_dir = tmp_path / "objects"
    objs_dir.mkdir(parents=True, exist_ok=True)
    outside_dir = tmp_path / "outside_target"
    outside_dir.mkdir(parents=True, exist_ok=True)
    sentinel = outside_dir / "keep.txt"
    sentinel.write_text("untouched", encoding="utf-8")

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(objs_dir), cache_dir=str(tmp_path / "cache"), mode="model-free")
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())

    mesh = trimesh.creation.box(extents=[0.12, 0.08, 0.06])
    uv = np.zeros((len(mesh.vertices), 2), dtype=np.float32)
    uv[:, 0] = (mesh.vertices[:, 0] - mesh.vertices[:, 0].min()) / 0.12
    uv[:, 1] = (mesh.vertices[:, 1] - mesh.vertices[:, 1].min()) / 0.08
    tex = Image.fromarray(np.full((16, 16, 3), (40, 190, 120), dtype=np.uint8))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=tex)
    with be._lock:
        be._reconstructed_mesh = mesh

    # 1. Textured export writes .obj, .mtl (no tmp leakage), and .png
    out1 = Path(be.save_reconstructed_object("tex_part"))
    assert out1.is_file()
    mtl = out1.parent / "mesh.mtl"
    assert mtl.is_file() and ".mesh_tmp_" not in mtl.read_text(encoding="utf-8")
    assert any(p.suffix.lower() == ".png" for p in out1.parent.iterdir())
    assert "tex_part" in discover_objects(str(objs_dir))
    assert np.allclose(load_mesh_as_trimesh(str(out1)).extents, [0.12, 0.08, 0.06], atol=1e-4)

    # 2. <name>/mesh is a symlink to a directory -> overwrite=True replaces symlink cleanly without touching target
    sym_obj_dir = objs_dir / "sym_mesh_obj"
    sym_obj_dir.mkdir(parents=True)
    (sym_obj_dir / "mesh").symlink_to(outside_dir)
    out2 = Path(be.save_reconstructed_object("sym_mesh_obj", overwrite=True))
    assert out2.is_file() and not (sym_obj_dir / "mesh").is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "untouched"

    # 3. <name>/mesh is a regular file -> overwrite=True replaces file cleanly
    file_mesh_dir = objs_dir / "file_mesh_obj"
    file_mesh_dir.mkdir(parents=True)
    (file_mesh_dir / "mesh").write_text("blocker", encoding="utf-8")
    assert Path(be.save_reconstructed_object("file_mesh_obj", overwrite=True)).is_file()

    # 4. <name> itself is a regular file -> overwrite=True replaces file cleanly
    (objs_dir / "file_obj").write_text("blocker", encoding="utf-8")
    assert Path(be.save_reconstructed_object("file_obj", overwrite=True)).is_file()

    # 5. <name> is a symlink pointing outside objects_dir -> MUST raise ValueError even with overwrite=True!
    (objs_dir / "evil_escape").symlink_to(outside_dir)
    with pytest.raises(ValueError):
        be.save_reconstructed_object("evil_escape", overwrite=True)
    assert sentinel.read_text(encoding="utf-8") == "untouched"


def test_t5_gap5_early_return_emit_status_outside_lock(tmp_path):
    seq_dir = tmp_path / "seq"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)

    status_msgs: list[str] = []
    lock_free_checks: list[bool] = []
    be_ref: dict[str, OnlinePoseBackend] = {}

    def _on_status(msg: str) -> None:
        status_msgs.append(msg)
        be = be_ref.get("be")
        if be is not None:
            # Verify another thread can acquire be._lock immediately (not held by caller)
            acquired_holder = []

            def _probe():
                ok = be._lock.acquire(timeout=0.25)
                acquired_holder.append(ok)
                if ok:
                    be._lock.release()

            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=1.0)
            lock_free_checks.append(bool(acquired_holder and acquired_holder[0]))

    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache")),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
        on_status=_on_status,
    )
    be_ref["be"] = be

    # All four early-return paths while STOPPED (and IDLE without object/mask) must NOT hold _lock
    be.load_object("any_obj")
    be.request_segment()
    be.use_offline_mask()
    be.start_pose()

    be.start()
    try:
        assert _wait_until(lambda: be.state == OnlineState.IDLE)
        be.request_segment()
        be.start_pose()
    finally:
        be.stop(wait=True)

    assert len(lock_free_checks) >= 6
    assert all(lock_free_checks), f"Callback invoked while backend._lock was held: {lock_free_checks}"


# =============================================================================
# GAP-6: 16:9 AspectRatioContainer, preview3d Zero-Warning Extreme Inputs, run_online QApplication
# =============================================================================


def test_t5_gap6_aspect_ratio_16_9_not_clamped_at_min_size(tmp_path, qt_app):
    from online.gui import OnlineMainWindow

    seq_dir = tmp_path / "seq"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
    win = OnlineMainWindow(backend=be, initial_mode="model-free")
    win.show()
    try:
        # 先等待初始 640x480 暂停预览帧完成回调渲染，避免异步到达的 4:3 首帧回调覆盖后续 set_aspect_ratio(1280, 720)
        assert _pump(
            qt_app,
            lambda: (
                be.state == OnlineState.IDLE
                and win.video_label.pixmap() is not None
                and not win.video_label.pixmap().isNull()
            ),
            timeout_s=3.0,
        )
        qt_app.processEvents()
        win.video_frame.setFixedSize(260, 195)
        win.video_frame.set_aspect_ratio(1280, 720)
        win.aux_frame.setFixedSize(180, 135)
        win.aux_frame.set_aspect_ratio(1280, 720)
        qt_app.processEvents()

        assert win.video_label.width() == 260
        assert abs(win.video_label.height() - 146) <= 2, (
            f"16:9 height clamped unexpectedly: {win.video_label.size()}"
        )
        assert win.aux_label.width() == 180
        assert abs(win.aux_label.height() - 101) <= 2, (
            f"16:9 aux height clamped unexpectedly: {win.aux_label.size()}"
        )
    finally:
        win.close()
        qt_app.processEvents()


def test_t5_gap6_preview3d_extreme_and_nan_inputs_zero_runtime_warnings(qt_app):
    from online.preview3d import OnboardingPreview3DWidget

    w = OnboardingPreview3DWidget()
    w.resize(320, 240)
    w.show()
    qt_app.processEvents()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)

            # 1. Float32 faces with NaN/fractional + float64 1e40 vertices
            w.set_preview_snapshot({
                "version": 1,
                "points_xyz": np.array([[1e40, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=np.float64),
                "colors_rgb": np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8),
                "cam_poses": np.array([np.eye(4) * 1e40], dtype=np.float64),
                "mesh_vertices": np.array([[0.0, 0.0, 0.0], [1e40, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=np.float64),
                "mesh_faces": np.array([[0.0, 1.0, np.nan], [0.0, 0.5, 2.0]], dtype=np.float32),
                "collected_count": 2,
                "target_count": 10,
                "motion_status": "stationary",
            })
            qt_app.processEvents()
            assert not w.grab().toImage().isNull()

            # 2. Extreme finite 1e20 float32 vertices + valid faces (previously overflowed np.cross)
            w.set_preview_snapshot({
                "version": 2,
                "points_xyz": np.array([[0.0, 0.0, 0.0], [1e20, 0.0, 0.0]], dtype=np.float32),
                "colors_rgb": np.array([[255, 255, 0], [0, 255, 255]], dtype=np.uint8),
                "cam_poses": np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)),
                "mesh_vertices": np.array([[0.0, 0.0, 0.0], [1e20, 0.0, 0.0], [0.0, 1e20, 0.0]], dtype=np.float32),
                "mesh_faces": np.array([[0, 1, 2]], dtype=np.int32),
                "collected_count": 2,
                "target_count": 10,
                "motion_status": "reconstructed",
            })
            qt_app.processEvents()
            assert not w.grab().toImage().isNull()

            # 3. Normal meter-scale mesh still renders cleanly
            w.set_preview_snapshot({
                "version": 3,
                "mesh_vertices": np.array([[-0.05, -0.05, 0.0], [0.05, -0.05, 0.0], [0.0, 0.05, 0.04]], dtype=np.float32),
                "mesh_faces": np.array([[0, 1, 2]], dtype=np.int32),
                "collected_count": 3,
                "target_count": 10,
                "motion_status": "reconstructed",
            })
            qt_app.processEvents()
            assert not w.grab().toImage().isNull()
            assert w._cached_geo_stats[1] is True

        rt_warns = [x for x in caught if issubclass(x.category, RuntimeWarning)]
        assert not rt_warns, [str(x.message) for x in rt_warns]
    finally:
        w.close()
        qt_app.processEvents()


def test_t5_gap6_run_online_main_reuses_existing_qapplication(tmp_path, qt_app):
    from PySide6.QtCore import QTimer
    import run_online

    seq_dir = tmp_path / "seq"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=False)
    obj_dir = tmp_path / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = tmp_path / "cache"

    seen_idle = {"ok": False}

    def _close_active_win():
        for w in qt_app.topLevelWidgets():
            if w.objectName() == "OnlineMainWindow":
                if w.backend.state == OnlineState.IDLE:
                    seen_idle["ok"] = True
                w.close()
        qt_app.quit()

    QTimer.singleShot(400, _close_active_win)
    rc = run_online.main([
        "--replay", str(seq_dir),
        "--mode", "model-free",
        "--objects_dir", str(obj_dir),
        "--cache_dir", str(cache_dir),
        "--start_paused",
    ])
    assert rc == 0
    assert seen_idle["ok"] is True


# =============================================================================
# GAP-R2-1 & Preview3D float64 zbuf: Paused Corrupt Frame Suppression & 3.4e38
# =============================================================================


def test_t5_gap_r2_1_offline_replay_paused_corrupt_frame_no_error_flood(tmp_path):
    # Case A: start_paused=True with corrupt depth/000000.png -> <= 1 error over 0.55 s, recovers on step_once()
    seq_a = tmp_path / "paused_corrupt_0"
    _make_synthetic_replay(seq_a, num_frames=4, with_mask=False)
    (seq_a / "depth" / "000000.png").write_bytes(b"corrupt_png_payload")

    seen_a: list[int] = []
    errors_a: list[str] = []
    src_a = OfflineReplaySource(str(seq_a), fps=15.0, loop=False, realtime_pace=True, start_paused=True)
    be_a = OnlinePoseBackend(
        source=src_a,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs_a"), cache_dir=str(tmp_path / "cache_a")),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
        on_telemetry=lambda t: seen_a.append(t.frame_index) if t.frame_id else None,
        on_error=errors_a.append,
    )
    be_a.start()
    try:
        assert _wait_until(lambda: len(errors_a) >= 1, timeout_s=2.0)
        time.sleep(0.55)
        assert len(errors_a) <= 1, f"Paused corrupt frame 0 flooded errors: {errors_a}"
        assert 0 not in seen_a
        assert be_a._latest_frame is None

        src_a.step_once()
        assert _wait_until(lambda: 1 in seen_a, timeout_s=3.0)
        assert len(errors_a) <= 1
    finally:
        be_a.stop(wait=True)

    # Also verify direct OfflineReplaySource recovery on set_paused(False) after paused failure at frame 0
    src_a2 = OfflineReplaySource(str(seq_a), fps=60.0, loop=False, realtime_pace=False, start_paused=True)
    src_a2.start()
    try:
        with pytest.raises((FileNotFoundError, RuntimeError)):
            src_a2.read(timeout_s=0.1)
        # Subsequent paused reads stay silent (return None)
        assert src_a2.read(timeout_s=0.05) is None
        assert src_a2.read(timeout_s=0.05) is None
        # Resuming playback recovers cleanly onto frame 1 without re-raising frame 0
        src_a2.set_paused(False)
        f1 = src_a2.read(timeout_s=0.1)
        assert f1 is not None and f1.index == 1
    finally:
        src_a2.close()

    # Case B1: seek(2) while paused to corrupt depth/000002.png -> <= 1 error over 0.55 s, recovers on step_once()
    seq_b = tmp_path / "paused_corrupt_2"
    _make_synthetic_replay(seq_b, num_frames=5, with_mask=False)
    (seq_b / "depth" / "000002.png").write_bytes(b"corrupt_png_payload")

    seen_b1: list[int] = []
    errors_b1: list[str] = []
    src_b1 = OfflineReplaySource(str(seq_b), fps=15.0, loop=False, realtime_pace=True, start_paused=True)
    be_b1 = OnlinePoseBackend(
        source=src_b1,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs_b1"), cache_dir=str(tmp_path / "cache_b1")),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
        on_telemetry=lambda t: seen_b1.append(t.frame_index) if t.frame_id else None,
        on_error=errors_b1.append,
    )
    be_b1.start()
    try:
        assert _wait_until(lambda: 0 in seen_b1, timeout_s=3.0)
        src_b1.seek(2)
        assert _wait_until(lambda: len(errors_b1) >= 1, timeout_s=2.0)
        time.sleep(0.55)
        assert len(errors_b1) <= 1, f"Paused seek(2) corrupt frame flooded errors: {errors_b1}"
        assert 2 not in seen_b1

        src_b1.step_once()
        assert _wait_until(lambda: 3 in seen_b1, timeout_s=3.0)
        assert len(errors_b1) <= 1
    finally:
        be_b1.stop(wait=True)

    # Case B2: seek(2) while paused to corrupt depth/000002.png -> recovers cleanly on set_paused(False)
    seen_b2: list[int] = []
    errors_b2: list[str] = []
    src_b2 = OfflineReplaySource(str(seq_b), fps=15.0, loop=False, realtime_pace=True, start_paused=True)
    be_b2 = OnlinePoseBackend(
        source=src_b2,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs_b2"), cache_dir=str(tmp_path / "cache_b2")),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
        on_telemetry=lambda t: seen_b2.append(t.frame_index) if t.frame_id else None,
        on_error=errors_b2.append,
    )
    be_b2.start()
    try:
        assert _wait_until(lambda: 0 in seen_b2, timeout_s=3.0)
        src_b2.seek(2)
        assert _wait_until(lambda: len(errors_b2) >= 1, timeout_s=2.0)
        time.sleep(0.55)
        assert len(errors_b2) <= 1, f"Paused seek(2) corrupt frame flooded errors: {errors_b2}"

        src_b2.set_paused(False)
        assert _wait_until(lambda: 3 in seen_b2 and 4 in seen_b2, timeout_s=3.0)
        assert len(errors_b2) <= 1
    finally:
        be_b2.stop(wait=True)


def test_t5_gap_r2_2_preview3d_float32_max_and_complex_zero_warnings(qt_app):
    from online.preview3d import OnboardingPreview3DWidget

    w = OnboardingPreview3DWidget()
    w.resize(320, 240)
    w.show()
    qt_app.processEvents()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # 1. Synthetic float32 max (3.4e38) mesh vertices (previously overflowed float32 zbuf cast)
            f32_hi = np.float32(3.4e38)
            w.set_preview_snapshot({
                "version": 10,
                "points_xyz": np.array([[0.0, 0.0, 0.0], [f32_hi, 0.0, 0.0]], dtype=np.float32),
                "colors_rgb": np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8),
                "cam_poses": np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)),
                "mesh_vertices": np.array(
                    [[0.0, 0.0, 0.0], [f32_hi, 0.0, 0.0], [0.0, f32_hi, 0.0]],
                    dtype=np.float32,
                ),
                "mesh_faces": np.array([[0, 1, 2]], dtype=np.int32),
                "collected_count": 2,
                "target_count": 10,
                "motion_status": "reconstructed",
            })
            qt_app.processEvents()
            assert not w.grab().toImage().isNull()

            # 2. Complex64 inputs must also emit zero RuntimeWarning / ComplexWarning
            w.set_preview_snapshot({
                "version": 11,
                "points_xyz": np.array([[0.0 + 1j, 0.0, 0.0], [0.1, 0.2 - 1j, 0.0]], dtype=np.complex64),
                "colors_rgb": np.array([[100 + 2j, 150, 200], [50, 100, 150]], dtype=np.complex64),
                "mesh_vertices": np.array(
                    [[0.0, 0.0, 0.0], [0.1 + 1j, 0.0, 0.0], [0.0, 0.1, 0.0]],
                    dtype=np.complex64,
                ),
                "mesh_faces": np.array([[0, 1, 2]], dtype=np.complex64),
                "collected_count": 2,
                "target_count": 10,
                "motion_status": "reconstructed",
            })
            qt_app.processEvents()
            assert not w.grab().toImage().isNull()

        bad_warns = [
            x for x in caught
            if issubclass(x.category, RuntimeWarning) or "ComplexWarning" in x.category.__name__
        ]
        assert not bad_warns, [f"{x.category.__name__}: {x.message}" for x in bad_warns]
    finally:
        w.close()
        qt_app.processEvents()
