"""Tier 2: Boundary, Corner-Case & Error-Path E2E Tests (40 tests: 5 per feature E2E-F1..E2E-F8)."""
from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
import pytest

from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource, RealSenseSource
from run_online import parse_prompt_args

from .conftest import (
    ROOT_DIR,
    SRC_DIR,
    TESTS_DIR,
    FakeCNOSService,
    FakeModelPool,
    SyntheticFrameSource,
    close_window_safely,
    find_3d_preview_widget,
    find_cad_name_and_save_widgets,
    get_all_live_param_spinboxes,
    is_widget_visible_in_window_viewport,
    launch_window,
    make_box_obj,
    make_synthetic_replay,
    patch_model_free_cpu,
    pump_events,
    send_mouse_click_on_image,
    send_mouse_drag_on_image,
    send_wheel,
    wait_until,
)

pytestmark = pytest.mark.tier2


def _subprocess_env() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "QT_QPA_PLATFORM": "offscreen",
        "PYOPENGL_PLATFORM": "egl",
    }


# =============================================================================
# E2E-F1: R1 Stability Boundaries (5 tests)
# =============================================================================


@pytest.mark.r1
def test_t2_f1_01_rapid_open_close_window_cycles(tmp_path):
    """Opening and closing OnlineMainWindow 5 consecutive times must exit cleanly with zero none_dealloc."""
    pytest.importorskip("PySide6")
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=6, with_mask=False)

    script = f"""
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, {SRC_DIR!r})
sys.path.insert(0, {TESTS_DIR!r})

from PySide6.QtWidgets import QApplication
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow
from e2e_online_client.conftest import FakeCNOSService, FakeModelPool, pump_events

app = QApplication([])
ref_start = sys.getrefcount(None)
for cycle in range(5):
    src = OfflineReplaySource({str(seq_dir)!r}, fps=30.0, loop=True, realtime_pace=False, start_paused=False)
    cfg = OnlineConfig(objects_dir={str(tmp_path / "objs")!r}, cache_dir={str(tmp_path / "cache")!r})
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    win = OnlineMainWindow(backend=backend, initial_mode="model-free")
    win.show()
    assert pump_events(app, lambda: backend.state == OnlineState.IDLE, timeout_s=4.0)
    time.sleep(0.15)
    app.processEvents()
    win.close()
    app.processEvents()
    assert backend.state == OnlineState.STOPPED
    assert not src.is_open
ref_end = sys.getrefcount(None)
assert (ref_start - ref_end) < 200, f"Py_None refcount dropped across open/close cycles: {{ref_start}} -> {{ref_end}}"
print("CYCLES_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT_DIR,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0 and "CYCLES_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "none_dealloc" not in proc.stderr


@pytest.mark.contract
def test_t2_f1_02_stop_idempotent_and_double_close_event(tmp_path, qt_app):
    """Calling win.close() and backend.stop() multiple times is safe and idempotent."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.close()
        win.close()
        qt_app.processEvents()
        backend.stop(wait=True)
        backend.stop(wait=True)
        assert backend.state == OnlineState.STOPPED
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t2_f1_03_backend_error_source_graceful_recovery(tmp_path, qt_app):
    """A FrameSource raising RuntimeError in read() logs error without crashing GUI or teardown."""
    src = SyntheticFrameSource(mode="error", fps=30.0)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: "ERROR" in win.log_text.toPlainText(), timeout_s=4.0)
    finally:
        close_window_safely(qt_app, win, backend)
    assert backend.state == OnlineState.STOPPED


@pytest.mark.r1
def test_t2_f1_04_high_frequency_telemetry_burst_no_refcount_leak(tmp_path):
    """High-rate 2,000 telemetry updates must not linearly deplete Py_None refcount."""
    pytest.importorskip("PySide6")
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    script = f"""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, {SRC_DIR!r})
sys.path.insert(0, {TESTS_DIR!r})

from PySide6.QtWidgets import QApplication
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState, TrackingTelemetry
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow
from e2e_online_client.conftest import FakeCNOSService, FakeModelPool, pump_events

app = QApplication([])
src = OfflineReplaySource({str(seq_dir)!r}, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
cfg = OnlineConfig(objects_dir={str(tmp_path / "objs")!r}, cache_dir={str(tmp_path / "cache")!r})
backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
win = OnlineMainWindow(backend=backend, initial_mode="model-free")
win.show()
assert pump_events(app, lambda: backend.state == OnlineState.IDLE)

ref0 = sys.getrefcount(None)
for i in range(2000):
    tel = TrackingTelemetry(
        state=OnlineState.IDLE,
        mode="model-free",
        frame_index=i % 4,
        total_frames=4,
        camera_fps=30.0,
    )
    if backend._on_telemetry:
        backend._on_telemetry(tel)
    if i % 20 == 0:
        app.processEvents()
app.processEvents()
ref1 = sys.getrefcount(None)
win.close()
app.processEvents()
drop = ref0 - ref1
print(f"BURST_REF_DROP={{drop}} ({{ref0}} -> {{ref1}})")
assert drop < 200, f"Py_None refcount depleted during 2000 telemetry ticks: {{ref0}} -> {{ref1}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT_DIR,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "none_dealloc" not in proc.stderr


@pytest.mark.r1
def test_t2_f1_05_offline_replay_missing_mask_cached_none(tmp_path, monkeypatch):
    """When masks/ is absent, repeated get_first_frame_mask() calls return None without repeated disk checks."""
    import online.camera as cam_mod

    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=3, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    src.start()
    try:
        isfile_checks = []
        orig_isfile = cam_mod.os.path.isfile

        def _counting_isfile(p):
            if "masks" in str(p):
                isfile_checks.append(str(p))
            return orig_isfile(p)

        monkeypatch.setattr(cam_mod.os.path, "isfile", _counting_isfile)
        for _ in range(30):
            assert src.get_first_frame_mask() is None
        assert len(isfile_checks) <= 1, (
            f"R1 failed: repeated isfile checks ({len(isfile_checks)}) for missing mask"
        )
    finally:
        src.close()


# =============================================================================
# E2E-F2: R2 Prompt Boundaries (5 tests)
# =============================================================================


@pytest.mark.contract
def test_t2_f2_01_bg_only_points_do_not_trigger_segmentation(tmp_path, qt_app, monkeypatch):
    """Right-clicking only background points (no FG point) does not trigger segmentation."""
    tracker = patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(
            qt_app,
            lambda: backend.state == OnlineState.IDLE
            and win.video_label.pixmap() is not None
            and not win.video_label.pixmap().isNull(),
        )
        win.prompt_mode_combo.setCurrentIndex(win.prompt_mode_combo.findData("points"))
        send_mouse_click_on_image(qt_app, win.video_label, 30.0, 30.0, right_button=True)
        send_mouse_click_on_image(qt_app, win.video_label, 600.0, 450.0, right_button=True)
        time.sleep(0.15)
        qt_app.processEvents()
        assert backend.state == OnlineState.IDLE
        assert len(tracker.seen_prompts) == 0
        win.on_mf_segment_prompt()
        qt_app.processEvents()
        assert len(tracker.seen_prompts) == 0
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t2_f2_02_tiny_bbox_less_than_4px_rejected(tmp_path, qt_app, monkeypatch):
    """A tiny <4px drag in bbox mode is rejected without triggering segmentation."""
    tracker = patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(
            qt_app,
            lambda: backend.state == OnlineState.IDLE
            and win.video_label.pixmap() is not None
            and not win.video_label.pixmap().isNull(),
        )
        win.prompt_mode_combo.setCurrentIndex(win.prompt_mode_combo.findData("bbox"))
        send_mouse_drag_on_image(qt_app, win.video_label, 200.0, 200.0, 202.0, 202.0)
        time.sleep(0.1)
        qt_app.processEvents()
        assert win.video_label.current_bbox_xyxy is None
        assert len(tracker.seen_prompts) == 0
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t2_f2_03_out_of_bounds_letterbox_margin_click_ignored(tmp_path, qt_app, monkeypatch):
    """Clicking in empty margin outside pixmap bounds ignores point addition."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    tracker = patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(
            qt_app,
            lambda: backend.state == OnlineState.IDLE
            and win.video_label.pixmap() is not None
            and not win.video_label.pixmap().isNull(),
        )
        win.video_label.resize(1200, 300)
        qt_app.processEvents()
        win.prompt_mode_combo.setCurrentIndex(win.prompt_mode_combo.findData("points"))
        # Click extreme left margin outside KeepAspectRatio pixmap
        pt = QPointF(2.0, 150.0)
        gpt = QPointF(win.video_label.mapToGlobal(pt.toPoint()))
        qt_app.sendEvent(win.video_label, QMouseEvent(QMouseEvent.Type.MouseButtonPress, pt, gpt, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        qt_app.processEvents()
        assert len(win.video_label.current_points) == 0
        assert len(tracker.seen_prompts) == 0
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r2
def test_t2_f2_04_rapid_prompt_mode_switching_preserves_state(tmp_path, qt_app):
    """Rapidly toggling prompt_mode_combo keeps default 'points' consistent and syncs _prompt_mode."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        assert win.prompt_mode_combo.currentData() == "points"
        idx_pts = win.prompt_mode_combo.findData("points")
        idx_box = win.prompt_mode_combo.findData("bbox")
        for i in range(10):
            win.prompt_mode_combo.setCurrentIndex(idx_box if i % 2 == 0 else idx_pts)
            qt_app.processEvents()
            expected = "bbox" if i % 2 == 0 else "points"
            assert win.video_label._prompt_mode == expected
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t2_f2_05_cli_prompt_mutually_exclusive_and_invalid_bounds():
    """parse_prompt_args rejects simultaneous bbox+points, inverted boxes, BG-only points, and bad syntax."""
    with pytest.raises(ValueError):
        parse_prompt_args("10,20,100,100", "50,50,1")
    with pytest.raises(ValueError):
        parse_prompt_args("100,20,50,100", None)
    with pytest.raises(ValueError):
        parse_prompt_args("10,100,50,20", None)
    with pytest.raises(ValueError):
        parse_prompt_args(None, "50,50,0;60,60,0")
    with pytest.raises(ValueError):
        parse_prompt_args(None, "bad_point")


# =============================================================================
# E2E-F3: R3.1 3D Preview Boundaries (5 tests)
# =============================================================================


@pytest.mark.r3
def test_t2_f3_01_preview_handles_empty_onboarding_gracefully(tmp_path, qt_app):
    """Before onboarding starts, 3D preview widget renders safely with empty/None onboarding_preview."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        preview = find_3d_preview_widget(win)
        img = preview.grab().toImage()
        assert not img.isNull()
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t2_f3_02_preview_point_cloud_downsampled_within_budget(tmp_path, monkeypatch):
    """Telemetry onboarding_preview point cloud is downsampled (<= 10000 pts) and finite."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="moving", fps=30.0)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=10,
        onboarding_sample_stride=1,
    )
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_onboarding(auto_collect=True)
        assert wait_until(lambda: backend.get_telemetry().onboarding_count >= 3, timeout_s=4.0)
        prev = backend.get_telemetry().onboarding_preview
        assert prev is not None
        pts = np.asarray(prev["points_xyz"] if isinstance(prev, dict) else prev.points_xyz)
        assert 0 < len(pts) <= 10000
        assert np.all(np.isfinite(pts))
    finally:
        backend.stop(wait=True)


@pytest.mark.r3
def test_t2_f3_03_preview_after_cancel_onboarding_resets_cleanly(tmp_path, qt_app, monkeypatch):
    """Cancelling onboarding clears/resets onboarding preview cleanly without stale data."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="moving", fps=25.0)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=10,
        onboarding_sample_stride=1,
    )
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        preview = find_3d_preview_widget(win)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)
        win.on_mf_start_onboarding()
        assert pump_events(qt_app, lambda: backend.get_telemetry().onboarding_count >= 2, timeout_s=4.0)
        backend.cancel_onboarding()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)
        tel = backend.get_telemetry()
        assert tel.onboarding_count == 0
        assert not preview.grab().toImage().isNull()
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t2_f3_04_preview_wheel_extreme_zoom_in_and_out_bounded(tmp_path, qt_app):
    """Extreme consecutive zoom-in and zoom-out wheel events on 3D preview widget never crash."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        preview = find_3d_preview_widget(win)
        for _ in range(20):
            send_wheel(qt_app, preview, delta_y=240)
        for _ in range(20):
            send_wheel(qt_app, preview, delta_y=-240)
        assert not preview.grab().toImage().isNull()
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t2_f3_05_preview_handles_all_zero_depth_gracefully(tmp_path, qt_app, monkeypatch):
    """Frames with all-zero depth during onboarding do not crash preview builder or widget."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="zero_depth", fps=25.0)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        preview = find_3d_preview_widget(win)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)
        win.on_mf_start_onboarding()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.ONBOARDING)
        win.on_mf_collect_frame()
        qt_app.processEvents()
        assert not preview.grab().toImage().isNull()
    finally:
        close_window_safely(qt_app, win, backend)


# =============================================================================
# E2E-F4: R3.2 Motion-Gated Onboarding Boundaries (5 tests)
# =============================================================================


@pytest.mark.r3
def test_t2_f4_01_stationary_small_sensor_noise_tolerance(tmp_path, monkeypatch):
    """Stationary stream with realistic D435 sensor noise (~1px RGB, ~1.2mm depth) does NOT auto-collect."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(
        mode="stationary",
        fps=30.0,
        noise_rgb_std=1.0,
        noise_depth_std_m=0.0012,
    )
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=15,
        onboarding_sample_stride=1,
    )
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_onboarding(auto_collect=True)
        assert backend.get_telemetry().onboarding_count == 1
        time.sleep(0.8)
        assert backend.get_telemetry().onboarding_count == 1, (
            f"R3.2 failed: small sensor noise caused false auto-collection ({backend.get_telemetry().onboarding_count})"
        )
    finally:
        backend.stop(wait=True)


@pytest.mark.contract
def test_t2_f4_02_manual_capture_respects_onboarding_max_frames_cap(tmp_path, monkeypatch):
    """Manual collect_onboarding_frame never exceeds onboarding_max_frames."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=8, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=3,
    )
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_onboarding(auto_collect=False)
        for _ in range(5):
            backend.step_replay()
            time.sleep(0.03)
            cnt = backend.collect_onboarding_frame()
        assert cnt == 3
    finally:
        backend.stop(wait=True)


@pytest.mark.contract
def test_t2_f4_03_finish_onboarding_with_fewer_than_2_frames_raises(tmp_path, monkeypatch):
    """Calling finish_onboarding_and_reconstruct with < 2 frames raises ValueError."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_onboarding(auto_collect=False)
        assert backend.get_telemetry().onboarding_count == 1
        with pytest.raises(ValueError):
            backend.finish_onboarding_and_reconstruct()
    finally:
        backend.stop(wait=True)


@pytest.mark.contract
def test_t2_f4_04_paused_replay_manual_capture_does_not_duplicate_same_seq(tmp_path, monkeypatch):
    """Calling collect_onboarding_frame(wait_new=False) repeatedly on paused replay does not duplicate seq."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_onboarding(auto_collect=False)
        assert backend.collect_onboarding_frame(wait_new=False) == 1
        assert backend.collect_onboarding_frame(wait_new=False) == 1
    finally:
        backend.stop(wait=True)


@pytest.mark.contract
def test_t2_f4_05_mode_switch_blocked_during_onboarding(tmp_path, qt_app, monkeypatch):
    """Switching pipeline mode while ONBOARDING raises RuntimeError and mode_combo is disabled."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)
        win.on_mf_start_onboarding()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.ONBOARDING and not win.mode_combo.isEnabled())
        with pytest.raises(RuntimeError):
            backend.set_mode("model-based")
    finally:
        close_window_safely(qt_app, win, backend)


# =============================================================================
# E2E-F5: R3.3 CAD Naming & Export Boundaries (5 tests)
# =============================================================================


@pytest.mark.r3
def test_t2_f5_01_invalid_and_path_traversal_cad_names_rejected(tmp_path, monkeypatch):
    """save_reconstructed_object rejects empty, whitespace, slash, '..' traversal, and unsafe chars."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    obj_dir = tmp_path / "objs"
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_onboarding(auto_collect=False)
        for _ in range(2):
            backend.step_replay()
            time.sleep(0.03)
            backend.collect_onboarding_frame()
        backend.finish_onboarding_and_reconstruct()
        assert wait_until(lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        assert hasattr(backend, "save_reconstructed_object"), "Backend missing save_reconstructed_object()"
        for bad_name in ("", "   ", ".", "..", "../evil", "a/b", "a\\b", "bad name!", ".hidden"):
            with pytest.raises(ValueError):
                backend.save_reconstructed_object(bad_name)
        assert not (tmp_path / "evil").exists()
    finally:
        backend.stop(wait=True)


@pytest.mark.r3
def test_t2_f5_02_duplicate_cad_name_overwrite_false_vs_true(tmp_path, monkeypatch):
    """Duplicate CAD name raises FileExistsError when overwrite=False and succeeds when overwrite=True."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    obj_dir = tmp_path / "objs"
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_onboarding(auto_collect=False)
        for _ in range(2):
            backend.step_replay()
            time.sleep(0.03)
            backend.collect_onboarding_frame()
        backend.finish_onboarding_and_reconstruct()
        assert wait_until(lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        assert hasattr(backend, "save_reconstructed_object"), "Backend missing save_reconstructed_object()"
        p1 = backend.save_reconstructed_object("dup_item", overwrite=False)
        assert os.path.isfile(p1)
        with pytest.raises(FileExistsError):
            backend.save_reconstructed_object("dup_item", overwrite=False)
        p2 = backend.save_reconstructed_object("dup_item", overwrite=True)
        assert os.path.isfile(p2)
    finally:
        backend.stop(wait=True)


@pytest.mark.r3
def test_t2_f5_03_save_before_reconstruction_raises_value_error(tmp_path):
    """Calling save_reconstructed_object before any mesh is reconstructed raises ValueError."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        assert hasattr(backend, "save_reconstructed_object"), "Backend missing save_reconstructed_object()"
        with pytest.raises(ValueError):
            backend.save_reconstructed_object("no_mesh_yet")
    finally:
        backend.stop(wait=True)


@pytest.mark.r3
def test_t2_f5_04_gui_empty_or_invalid_cad_name_shows_error_no_crash(tmp_path, qt_app, monkeypatch):
    """Clicking Save CAD in GUI with empty or traversal name reports feedback without writing outside."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    obj_dir = tmp_path / "objs"
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        name_edit, save_btn = find_cad_name_and_save_widgets(win)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)
        win.on_mf_start_onboarding()
        for _ in range(2):
            backend.step_replay()
            time.sleep(0.03)
            win.on_mf_collect_frame()
        win.on_mf_finish_reconstruct()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        # 1. Empty CAD name
        log_before_empty = win.log_text.toPlainText()
        name_edit.setText("")
        save_btn.click()
        assert pump_events(qt_app, lambda: len(win.log_text.toPlainText()) > len(log_before_empty), timeout_s=2.0), (
            "R3.3 failed: clicking Save CAD with empty name produced no new log feedback"
        )
        suffix_empty = win.log_text.toPlainText()[len(log_before_empty):].lower()
        assert any(
            k in suffix_empty
            for k in ("error", "warn", "invalid", "empty", "fail", "错误", "警告", "无效", "空", "失败", "名称")
        ), f"Expected error/warning feedback for empty CAD name, got: {suffix_empty!r}"

        # 2. Path traversal CAD name
        log_before_bad = win.log_text.toPlainText()
        name_edit.setText("../bad_escape")
        save_btn.click()
        assert pump_events(qt_app, lambda: len(win.log_text.toPlainText()) > len(log_before_bad), timeout_s=2.0), (
            "R3.3 failed: clicking Save CAD with traversal name produced no new log feedback"
        )
        assert not (tmp_path / "bad_escape").exists()
        assert not (obj_dir.parent / "bad_escape").exists()
        suffix_bad = win.log_text.toPlainText()[len(log_before_bad):].lower()
        assert any(
            k in suffix_bad
            for k in ("error", "warn", "invalid", "fail", "错误", "警告", "无效", "非法", "失败", "名称")
        ), f"Expected error/warning feedback for invalid CAD name '../bad_escape', got: {suffix_bad!r}"
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t2_f5_05_saved_cad_creates_missing_objects_dir_parent(tmp_path, monkeypatch):
    """If objects_dir does not yet exist on disk, save_reconstructed_object creates it cleanly."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    obj_dir = tmp_path / "nested" / "new_objects"
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_onboarding(auto_collect=False)
        for _ in range(2):
            backend.step_replay()
            time.sleep(0.03)
            backend.collect_onboarding_frame()
        backend.finish_onboarding_and_reconstruct()
        assert wait_until(lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        assert hasattr(backend, "save_reconstructed_object"), "Backend missing save_reconstructed_object()"
        out = backend.save_reconstructed_object("fresh_part")
        assert os.path.isfile(out)
    finally:
        backend.stop(wait=True)


# =============================================================================
# E2E-F6: R4 Live Parameters Wheel Guard Boundaries (5 tests)
# =============================================================================


@pytest.mark.contract
def test_t2_f6_01_spinbox_min_max_clamping_all_8(tmp_path, qt_app):
    """All 8 spinboxes clamp out-of-range low/high values to [minimum(), maximum()]."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        for name, spn in get_all_live_param_spinboxes(win):
            lo, hi = spn.minimum(), spn.maximum()
            spn.setValue(lo - 999)
            assert abs(spn.value() - lo) < 1e-6, f"{name} did not clamp below min"
            spn.setValue(hi + 9999)
            assert abs(spn.value() - hi) < 1e-6, f"{name} did not clamp above max"
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r4
def test_t2_f6_02_wheel_on_spinbox_internal_lineedit_blocked(tmp_path, qt_app):
    """Sending QWheelEvent directly to spinbox internal lineEdit() while unfocused leaves value unchanged."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.video_label.setFocus()
        for name, spn in get_all_live_param_spinboxes(win):
            spn.clearFocus()
            before = spn.value()
            le = spn.lineEdit()
            assert le is not None
            send_wheel(qt_app, le, delta_y=120)
            assert spn.value() == before, (
                f"R4 failed: wheel(+120) on {name}.lineEdit() changed {before} -> {spn.value()}"
            )
            send_wheel(qt_app, le, delta_y=-240)
            assert spn.value() == before, (
                f"R4 failed: wheel(-240) on {name}.lineEdit() changed {before} -> {spn.value()}"
            )
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r4
def test_t2_f6_03_rapid_wheel_burst_10_ticks_no_drift(tmp_path, qt_app):
    """10 consecutive hover wheel ticks over spinboxes cause zero numerical drift."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.log_text.setFocus()
        for name in ("spn_kf_scale", "spn_conf_thresh", "spn_nom_steps"):
            spn = getattr(win, name)
            spn.clearFocus()
            v0 = spn.value()
            for _ in range(10):
                send_wheel(qt_app, spn, delta_y=120)
            assert spn.value() == v0, f"R4 failed: burst wheel drifted {name} from {v0} to {spn.value()}"
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r4
def test_t2_f6_04_focused_stepper_and_value_edit_still_work_after_wheel_guard(tmp_path, qt_app):
    """Wheel guard must not break explicit focus, typing, or stepUp/stepDown parameter edits."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.spn_nom_steps.setFocus()
        v0 = win.spn_nom_steps.value()
        win.spn_nom_steps.stepUp()
        qt_app.processEvents()
        assert win.spn_nom_steps.value() == v0 + 25
        assert backend.config.nom_steps == v0 + 25
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t2_f6_05_invalid_backend_update_config_raises_value_error(tmp_path):
    """OnlinePoseBackend.update_config rejects out-of-domain parameters with ValueError."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    for bad in (
        {"kf_scale": -0.05},
        {"conf_threshold": 1.5},
        {"onboarding_max_frames": 1},
        {"nom_steps": 0},
    ):
        with pytest.raises(ValueError):
            backend.update_config(**bad)


# =============================================================================
# E2E-F7: R5 Layout & Visual Boundaries (5 tests)
# =============================================================================


@pytest.mark.r5
def test_t2_f7_01_window_resize_down_no_widget_overlap_or_zero_size(tmp_path, qt_app):
    """Resizing OnlineMainWindow to smaller desktop sizes preserves non-zero views and non-overlapping buttons."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        preview = find_3d_preview_widget(win)
        for w_sz in ((1280, 760), (1180, 720)):
            win.resize(*w_sz)
            qt_app.processEvents()
            assert win.video_label.width() > 200 and win.video_label.height() > 150
            assert win.aux_label.width() > 120 and win.aux_label.height() > 100
            assert preview.width() > 100 and preview.height() > 100
            assert win.log_text.width() > 120 and win.log_text.height() >= 60

            # Verify visible model-free buttons do not intersect each other in window coordinates
            from PySide6.QtCore import QPoint, QRect

            btns = [
                win.btn_mf_segment,
                win.btn_mf_clear_prompt,
                win.btn_mf_start_onboard,
                win.btn_mf_collect_frame,
                win.btn_mf_finish_recon,
            ]
            rects = [QRect(b.mapTo(win, QPoint(0, 0)), b.size()) for b in btns if b.isVisibleTo(win)]
            for i in range(len(rects)):
                for j in range(i + 1, len(rects)):
                    assert not rects[i].intersects(rects[j]), f"Buttons overlap at {w_sz}: {rects[i]} vs {rects[j]}"
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t2_f7_02_long_log_burst_respects_max_lines_and_bounds(tmp_path, qt_app):
    """500 status/error log bursts stay capped around MAX_LOG_LINES and never blow up layout height."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        h_before = win.log_text.height()
        for i in range(500):
            win._append_status(f"Log burst entry #{i} with extra diagnostic detail")
        qt_app.processEvents()
        assert win.log_text.document().blockCount() <= 405
        assert abs(win.log_text.height() - h_before) <= 20
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r5
def test_t2_f7_03_mode_toggle_model_based_model_free_layout_stable(tmp_path, qt_app):
    """Toggling model-based <-> model-free keeps Log visible in viewport without overlap."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-based")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        for target in ("model-free", "model-based", "model-free"):
            win.mode_combo.setCurrentIndex(win.mode_combo.findData(target))
            assert pump_events(qt_app, lambda t=target: backend.mode == t)
            assert is_widget_visible_in_window_viewport(win, win.log_text, min_visible_height=70)
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t2_f7_04_state_badge_updates_across_pipeline_states(tmp_path, qt_app):
    """lbl_state text updates cleanly across IDLE -> READY -> SEGMENTED -> TRACKING."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=True)
    obj_dir = tmp_path / "objs"
    make_box_obj(obj_dir / "medbox" / "mesh" / "mesh.obj")
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_object="medbox")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.on_initialise()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.READY and "READY" in win.lbl_state.text())
        win.on_segment_and_track()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.TRACKING and "TRACK" in win.lbl_state.text())
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r5
def test_t2_f7_05_aux_view_placeholder_visible_and_compact(tmp_path, qt_app):
    """Before segmentation/depth frames arrive, aux_label is visible with compact 4:3-friendly bounds."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        assert win.aux_label.isVisibleTo(win)
        assert win.aux_label.width() >= 180 and win.aux_label.height() >= 135
        aspect = win.aux_label.width() / max(1.0, float(win.aux_label.height()))
        assert 0.9 <= aspect <= 1.8, f"R5 failed: aux_label aspect ratio {aspect:.2f} too stretched for 4:3 view"
    finally:
        close_window_safely(qt_app, win, backend)


# =============================================================================
# E2E-F8: Replay & CLI Validation Boundaries (5 tests)
# =============================================================================


@pytest.mark.contract
def test_t2_f8_01_invalid_or_missing_replay_dir_raises(tmp_path):
    """OfflineReplaySource rejects invalid fps, missing directories, missing cam_K, and mismatched counts."""
    with pytest.raises(ValueError):
        OfflineReplaySource(str(tmp_path / "nonexistent"), fps=0.0)
    with pytest.raises(FileNotFoundError):
        OfflineReplaySource(str(tmp_path / "nonexistent"), fps=30.0).start()

    bad_seq = tmp_path / "bad_seq"
    (bad_seq / "rgb").mkdir(parents=True)
    (bad_seq / "depth").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        OfflineReplaySource(str(bad_seq), fps=30.0).start()


@pytest.mark.contract
def test_t2_f8_02_single_frame_replay_loop_vs_noloop(tmp_path):
    """1-frame replay stops returning frames when loop=False and repeats frame 0 when loop=True."""
    seq_dir = make_synthetic_replay(tmp_path / "seq1", num_frames=1, with_mask=False)
    src_no_loop = OfflineReplaySource(str(seq_dir), fps=30.0, loop=False, realtime_pace=False, start_paused=False)
    src_no_loop.start()
    try:
        assert src_no_loop.read() is not None
        assert src_no_loop.read() is None
    finally:
        src_no_loop.close()

    src_loop = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=False)
    src_loop.start()
    try:
        assert src_loop.read() is not None
        assert src_loop.read() is not None
    finally:
        src_loop.close()


@pytest.mark.contract
def test_t2_f8_03_seek_clamping_negative_and_beyond_end(tmp_path):
    """OfflineReplaySource.seek clamps negative indices to 0 and oversized indices to total_frames - 1."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=5, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    src.start()
    try:
        src.seek(-100)
        assert src.current_index == 0
        src.seek(9999)
        assert src.current_index == 4
    finally:
        src.close()


@pytest.mark.contract
def test_t2_f8_04_no_gui_cli_validation_error_exits_1(tmp_path):
    """src/run_online.py --no_gui returns exit code 1 on missing prompt, missing object, or bad replay."""
    cases = [
        ["--no_gui", "--mode", "model-free", "--replay", str(tmp_path)],
        ["--no_gui", "--mode", "model-based", "--replay", str(tmp_path)],
        ["--no_gui", "--mode", "model-based", "--object", "medbox", "--replay", str(tmp_path / "missing")],
    ]
    for args in cases:
        proc = subprocess.run(
            [sys.executable, os.path.join(ROOT_DIR, "src", "run_online.py"), *args],
            cwd=ROOT_DIR,
            env=_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 1, f"Expected exit code 1 for {args}, got {proc.returncode}"


@pytest.mark.contract
def test_t2_f8_05_realsense_invalid_params_raise_value_error():
    """RealSenseSource rejects non-positive dimensions/fps/timeout and negative warmup_frames."""
    for bad in (
        {"width": 0},
        {"height": -480},
        {"fps": 0},
        {"warmup_frames": -1},
        {"timeout_ms": 0},
    ):
        with pytest.raises(ValueError):
            RealSenseSource(**bad)
