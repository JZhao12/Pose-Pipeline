"""Tier 1: Per-Feature E2E Tests (40 tests: 5 per feature E2E-F1..E2E-F8)."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import trimesh

from online.assets import discover_objects, load_mesh_as_trimesh
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource, RealSenseSource
from run_online import build_arg_parser, parse_prompt_args

from .conftest import (
    ASSETS_OBJECTS_DIR,
    OFFLINE_DIR,
    OFFLINE_PROMPTS,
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
    pixmap_active_area_ratio,
    pump_events,
    send_mouse_click_on_image,
    send_mouse_drag_on_image,
    send_wheel,
    wait_until,
)

pytestmark = pytest.mark.tier1


def _subprocess_env() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "QT_QPA_PLATFORM": "offscreen",
        "PYOPENGL_PLATFORM": "egl",
    }


# =============================================================================
# E2E-F1: R1 Stability & Lifecycle (5 tests)
# =============================================================================


@pytest.mark.r1
def test_t1_f1_01_py_none_refcount_idle_gui_replay_subprocess(tmp_path):
    """Idle OnlineMainWindow + OfflineReplaySource must not deplete Py_None refcount or abort."""
    pytest.importorskip("PySide6")
    seq_dir = os.path.join(OFFLINE_DIR, "medbox_D435")
    if not os.path.isdir(seq_dir):
        seq_dir = str(make_synthetic_replay(tmp_path / "seq", num_frames=12, with_mask=True))

    obj_dir = tmp_path / "objs"
    make_box_obj(obj_dir / "medbox" / "mesh" / "mesh.obj")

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
src = OfflineReplaySource({seq_dir!r}, fps=30.0, loop=True, realtime_pace=True, start_paused=False)
cfg = OnlineConfig(objects_dir={str(obj_dir)!r}, cache_dir={str(tmp_path / "cache")!r})
backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
win = OnlineMainWindow(backend=backend, initial_mode="model-free")
win.show()
assert pump_events(app, lambda: backend.state == OnlineState.IDLE, timeout_s=5.0)

# Warm-up 0.5s
t_warm = time.monotonic() + 0.5
while time.monotonic() < t_warm:
    app.processEvents()
    time.sleep(0.016)

ref_samples = [sys.getrefcount(None)]
t_end = time.monotonic() + 8.0
while time.monotonic() < t_end:
    t_tick = time.monotonic() + 0.5
    while time.monotonic() < t_tick:
        app.processEvents()
        time.sleep(0.016)
    ref_samples.append(sys.getrefcount(None))

win.close()
app.processEvents()
assert backend.state == OnlineState.STOPPED
assert not src.is_open
drop = ref_samples[0] - ref_samples[-1]
print(f"REF_SAMPLES={{ref_samples}} DROP={{drop}}")
assert drop < 200, f"Py_None refcount depleted monotonically: start={{ref_samples[0]}}, end={{ref_samples[-1]}}, samples={{ref_samples}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT_DIR,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "none_dealloc" not in proc.stderr


@pytest.mark.contract
def test_t1_f1_02_backend_headless_soak_stability(tmp_path):
    """OnlinePoseBackend runs headlessly on a 60Hz replay stream without errors and stops cleanly."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=10, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=False)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    errors: list[str] = []
    tels: list[object] = []
    backend = OnlinePoseBackend(
        source=src,
        config=cfg,
        cnos_service=FakeCNOSService(),
        model_pool=FakeModelPool(),
        on_telemetry=tels.append,
        on_error=errors.append,
    )
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE and len(tels) >= 5, timeout_s=5.0)
        time.sleep(1.0)
        assert backend.state == OnlineState.IDLE
        assert not errors, f"Unexpected backend errors: {errors}"
    finally:
        backend.stop(wait=True)
    assert backend.state == OnlineState.STOPPED
    assert not src.is_open


@pytest.mark.contract
def test_t1_f1_03_window_close_clean_thread_and_source_shutdown(tmp_path, qt_app):
    """Closing OnlineMainWindow cleanly stops backend worker/camera threads and closes FrameSource."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=6, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        assert backend.is_running()
        assert src.is_open
    finally:
        close_window_safely(qt_app, win, backend)

    assert backend.state == OnlineState.STOPPED
    assert not backend.is_running()
    assert not src.is_open


@pytest.mark.r1
def test_t1_f1_04_queue_safe_callback_drain_from_worker_threads(tmp_path):
    """Cross-thread telemetry/status/error bursts must be queue-drained safely on GUI thread."""
    pytest.importorskip("PySide6")
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=6, with_mask=False)
    script = f"""
import os, sys, threading, time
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

# Verify cross-thread callbacks do not crash or deplete Py_None even during burst + close
ref0 = sys.getrefcount(None)
stop_spam = threading.Event()
def spammer():
    for i in range(600):
        if stop_spam.is_set():
            break
        tel = TrackingTelemetry(state=OnlineState.IDLE, mode="model-free", frame_index=i, total_frames=6)
        if backend._on_telemetry:
            backend._on_telemetry(tel)
        if i % 30 == 0 and backend._on_status:
            backend._on_status(f"burst {{i}}")
        time.sleep(0.002)

th = threading.Thread(target=spammer, daemon=True)
th.start()
for _ in range(40):
    app.processEvents()
    time.sleep(0.02)
stop_spam.set()
th.join(timeout=3.0)
app.processEvents()

# Also verify callback after close does not segfault
win.close()
app.processEvents()
if backend._on_telemetry:
    backend._on_telemetry(
        TrackingTelemetry(state=OnlineState.STOPPED, mode="model-free", frame_index=999, total_frames=6)
    )
if backend._on_status:
    backend._on_status("after close")
app.processEvents()
ref1 = sys.getrefcount(None)
assert "burst" in win.log_text.toPlainText()
assert (ref0 - ref1) < 150, f"Py_None refcount dropped during burst: {{ref0}} -> {{ref1}}"
print("QUEUE_DRAIN_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT_DIR,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0 and "QUEUE_DRAIN_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@pytest.mark.r1
def test_t1_f1_05_offline_replay_first_frame_mask_cached(tmp_path, monkeypatch):
    """OfflineReplaySource.get_first_frame_mask() must cache after first disk read."""
    import online.camera as cam_mod

    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    src.start()
    try:
        orig_imread = cam_mod.cv2.imread
        mask_reads = []

        def _counting_imread(path, *args, **kwargs):
            if "masks" in str(path):
                mask_reads.append(str(path))
            return orig_imread(path, *args, **kwargs)

        monkeypatch.setattr(cam_mod.cv2, "imread", _counting_imread)
        first = src.get_first_frame_mask()
        assert first is not None and np.any(first > 0)
        for _ in range(49):
            again = src.get_first_frame_mask()
            assert again is not None and np.array_equal(again, first)
        assert len(mask_reads) <= 1, (
            f"R1 failed: get_first_frame_mask() performed {len(mask_reads)} disk reads across 50 polls (expected <= 1)"
        )
    finally:
        src.close()


# =============================================================================
# E2E-F2: R2 Prompt Default & Modes (5 tests)
# =============================================================================


@pytest.mark.r2
def test_t1_f2_01_model_free_startup_prompt_default_is_points(tmp_path, qt_app):
    """Model-Free startup must default Prompt selector to FG/BG Points ('points') while retaining BBox."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        assert win.prompt_mode_combo.currentData() == "points", (
            f"R2 failed: expected default prompt_mode_combo data 'points', got {win.prompt_mode_combo.currentData()!r}"
        )
        assert "Points" in win.prompt_mode_combo.currentText()
        assert win.video_label._prompt_mode == "points"
        assert win.prompt_mode_combo.findData("bbox") >= 0
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r2
def test_t1_f2_02_default_points_mode_left_right_click_triggers_segmentation(tmp_path, qt_app, monkeypatch):
    """Without changing prompt combo, L-click FG and R-click BG immediately segment via SAM2."""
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
        assert win.prompt_mode_combo.currentData() == "points"
        # Left click foreground
        send_mouse_click_on_image(qt_app, win.video_label, 224.0, 240.0, right_button=False)
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED and len(tracker.seen_prompts) == 1)
        # Right click background refines points
        send_mouse_click_on_image(qt_app, win.video_label, 40.0, 40.0, right_button=True)
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED and len(tracker.seen_prompts) == 2)
        p2 = tracker.seen_prompts[-1]
        assert p2.mode == "points" and p2.point_labels.tolist() == [1, 0]
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t1_f2_03_switch_prompt_mode_to_bbox_and_drag(tmp_path, qt_app, monkeypatch):
    """Selecting 'bbox' in prompt_mode_combo enables 2D BBox drag segmentation."""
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
        idx = win.prompt_mode_combo.findData("bbox")
        assert idx >= 0
        win.prompt_mode_combo.setCurrentIndex(idx)
        qt_app.processEvents()
        assert win.video_label._prompt_mode == "bbox"

        send_mouse_drag_on_image(qt_app, win.video_label, 160.0, 160.0, 320.0, 310.0)
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED and len(tracker.seen_prompts) >= 1)
        assert tracker.seen_prompts[-1].mode == "bbox"
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t1_f2_04_clear_prompt_button_resets_points_and_bbox(tmp_path, qt_app, monkeypatch):
    """Clear button resets both points and bbox prompts on _InteractiveVideoLabel."""
    patch_model_free_cpu(monkeypatch)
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
        send_mouse_click_on_image(qt_app, win.video_label, 224.0, 240.0, right_button=False)
        assert len(win.video_label.current_points) == 1
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED and win.btn_mf_clear_prompt.isEnabled())
        win.btn_mf_clear_prompt.click()
        qt_app.processEvents()
        assert len(win.video_label.current_points) == 0

        win.prompt_mode_combo.setCurrentIndex(win.prompt_mode_combo.findData("bbox"))
        send_mouse_drag_on_image(qt_app, win.video_label, 150.0, 150.0, 300.0, 300.0)
        assert win.video_label.current_bbox_xyxy is not None
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED and win.btn_mf_clear_prompt.isEnabled())
        win.btn_mf_clear_prompt.click()
        qt_app.processEvents()
        assert win.video_label.current_bbox_xyxy is None
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t1_f2_05_cli_prompt_points_and_bbox_parsing():
    """CLI --prompt-points and --prompt-bbox flags parse into valid PromptSpec objects."""
    parser = build_arg_parser()
    args_pts = parser.parse_args(["--mode", "model-free", "--prompt-points", "172,334,1;114,246,0"])
    spec_pts = parse_prompt_args(args_pts.prompt_bbox, args_pts.prompt_points)
    assert spec_pts is not None and spec_pts.mode == "points"
    assert spec_pts.points_xy.shape == (2, 2)
    assert spec_pts.point_labels.tolist() == [1, 0]

    args_box = parser.parse_args(["--mode", "model-free", "--prompt-bbox", "134,266,211,406"])
    spec_box = parse_prompt_args(args_box.prompt_bbox, args_box.prompt_points)
    assert spec_box is not None and spec_box.mode == "bbox"
    assert spec_box.bbox_xyxy == (134.0, 266.0, 211.0, 406.0)


# =============================================================================
# E2E-F3: R3.1 Embedded 3D Onboarding Preview (5 tests)
# =============================================================================


@pytest.mark.r3
def test_t1_f3_01_embedded_3d_preview_widget_exists_and_visible(tmp_path, qt_app):
    """OnlineMainWindow contains a visible embedded 3D onboarding preview widget."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        preview = find_3d_preview_widget(win)
        assert preview.isVisibleTo(win)
        assert preview.width() >= 120 and preview.height() >= 120
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t1_f3_02_telemetry_exposes_incremental_onboarding_preview(tmp_path, monkeypatch):
    """TrackingTelemetry exposes versioned incremental onboarding_preview during ONBOARDING."""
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

        def _has_nonempty_preview() -> bool:
            t = backend.get_telemetry()
            p = getattr(t, "onboarding_preview", None)
            if p is None or t.onboarding_count < 2:
                return False
            pts = p["points_xyz"] if isinstance(p, dict) else p.points_xyz
            return len(pts) > 0

        assert wait_until(_has_nonempty_preview, timeout_s=5.0), (
            "onboarding_preview remained empty after >=2 moving onboarding frames"
        )
        tel1 = backend.get_telemetry()
        prev1 = tel1.onboarding_preview
        assert prev1 is not None
        v1 = prev1["version"] if isinstance(prev1, dict) else prev1.version
        pts1 = prev1["points_xyz"] if isinstance(prev1, dict) else prev1.points_xyz
        cols1 = prev1["colors_rgb"] if isinstance(prev1, dict) else prev1.colors_rgb
        poses1 = prev1["cam_poses"] if isinstance(prev1, dict) else prev1.cam_poses

        assert np.asarray(pts1).ndim == 2 and np.asarray(pts1).shape[1] == 3 and len(pts1) > 0
        assert np.asarray(cols1).shape == np.asarray(pts1).shape
        assert np.asarray(poses1).ndim == 3 and np.asarray(poses1).shape[1:] == (4, 4)

        def _preview_advanced() -> bool:
            t = backend.get_telemetry()
            p = getattr(t, "onboarding_preview", None)
            if p is None or t.onboarding_count <= tel1.onboarding_count:
                return False
            v = p["version"] if isinstance(p, dict) else p.version
            return v > v1

        assert wait_until(_preview_advanced, timeout_s=5.0), (
            f"Expected monotonic onboarding_preview version increase beyond {v1}"
        )
    finally:
        backend.stop(wait=True)


@pytest.mark.r3
def test_t1_f3_03_gui_3d_preview_updates_incrementally_during_onboarding(tmp_path, qt_app, monkeypatch):
    """Embedded 3D preview widget rendering updates visually as onboarding frames accumulate."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="moving", fps=25.0)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=12,
        onboarding_sample_stride=1,
    )
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        preview = find_3d_preview_widget(win)
        img_before = preview.grab().toImage()

        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)

        win.on_mf_start_onboarding()
        assert pump_events(
            qt_app,
            lambda: backend.get_telemetry().onboarding_count >= 2 and preview.grab().toImage() != img_before,
            timeout_s=5.0,
        ), "3D preview image did not update after onboarding frames were collected"
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t1_f3_04_gui_3d_preview_renders_final_mesh_after_reconstruct(tmp_path, qt_app, monkeypatch):
    """After finish_onboarding_and_reconstruct, telemetry & 3D preview display the final mesh."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=6, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        auto_resume_replay_on_track=False,
    )
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        preview = find_3d_preview_widget(win)
        img_idle = preview.grab().toImage()

        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)

        win.on_mf_start_onboarding()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.ONBOARDING)
        for _ in range(3):
            backend.step_replay()
            time.sleep(0.03)
            win.on_mf_collect_frame()
        assert pump_events(
            qt_app,
            lambda: backend.get_telemetry().onboarding_count >= 3 and preview.grab().toImage() != img_idle,
            timeout_s=5.0,
        ), "3D preview did not render mid-onboarding points before reconstruction"
        img_mid = preview.grab().toImage()

        win.on_mf_finish_reconstruct()
        assert pump_events(
            qt_app,
            lambda: backend.state == OnlineState.RECONSTRUCTED and preview.grab().toImage() != img_mid,
            timeout_s=8.0,
        ), "3D preview did not update with final reconstructed mesh"

        tel = backend.get_telemetry()
        prev = getattr(tel, "onboarding_preview", None)
        assert prev is not None
        verts = prev["mesh_vertices"] if isinstance(prev, dict) else prev.mesh_vertices
        faces = prev["mesh_faces"] if isinstance(prev, dict) else prev.mesh_faces
        assert verts is not None and len(verts) > 0
        assert faces is not None and len(faces) > 0

        img_mesh = preview.grab().toImage()
        assert img_mesh != img_mid and img_mesh != img_idle
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t1_f3_05_gui_3d_preview_orbit_and_zoom_interactive(tmp_path, qt_app, monkeypatch):
    """Mouse drag orbit and wheel zoom on the embedded 3D preview work cleanly under offscreen Qt."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=5, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        preview = find_3d_preview_widget(win)

        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)
        win.on_mf_start_onboarding()
        for _ in range(2):
            backend.step_replay()
            time.sleep(0.03)
            win.on_mf_collect_frame()
        win.on_mf_finish_reconstruct()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        img0 = preview.grab().toImage()
        p1 = QPointF(preview.width() * 0.3, preview.height() * 0.5)
        p2 = QPointF(preview.width() * 0.7, preview.height() * 0.3)
        gp1 = QPointF(preview.mapToGlobal(p1.toPoint()))
        gp2 = QPointF(preview.mapToGlobal(p2.toPoint()))
        qt_app.sendEvent(preview, QMouseEvent(QMouseEvent.Type.MouseButtonPress, p1, gp1, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        qt_app.sendEvent(preview, QMouseEvent(QMouseEvent.Type.MouseMove, p2, gp2, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
        qt_app.sendEvent(preview, QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p2, gp2, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
        send_wheel(qt_app, preview, delta_y=240)
        qt_app.processEvents()
        img1 = preview.grab().toImage()
        assert img1 != img0, "3D preview did not respond visually to orbit drag and wheel zoom"
    finally:
        close_window_safely(qt_app, win, backend)


# =============================================================================
# E2E-F4: R3.2 Motion-Gated Onboarding & Manual Capture (5 tests)
# =============================================================================


@pytest.mark.r3
def test_t1_f4_01_stationary_live_stream_does_not_auto_increment(tmp_path, qt_app, monkeypatch):
    """Start Onboarding on a stationary live stream must NOT auto-increment onboarding_count."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="stationary", fps=30.0)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=15,
        onboarding_sample_stride=1,
    )
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)

        win.on_mf_start_onboarding()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.ONBOARDING)
        initial_cnt = backend.get_telemetry().onboarding_count
        assert initial_cnt == 1

        # Wait ~0.8s (~24 stationary frames delivered)
        t_end = time.monotonic() + 0.8
        while time.monotonic() < t_end:
            qt_app.processEvents()
            time.sleep(0.02)

        after_cnt = backend.get_telemetry().onboarding_count
        assert after_cnt == initial_cnt, (
            f"R3.2 failed: stationary live stream auto-incremented onboarding_count from {initial_cnt} to {after_cnt}"
        )
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t1_f4_02_moving_live_stream_auto_increments_onboarding_count(tmp_path, qt_app, monkeypatch):
    """Moving / changing viewpoint frames DO auto-increment onboarding_count during ONBOARDING."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="moving", fps=25.0)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=15,
        onboarding_sample_stride=1,
    )
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)

        win.on_mf_start_onboarding()
        assert pump_events(qt_app, lambda: backend.get_telemetry().onboarding_count >= 4, timeout_s=5.0)
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t1_f4_03_medbox_d435_stationary_vs_moving_segments(tmp_path, monkeypatch):
    """On offline/medbox_D435: stationary segment 0..11 stays flat; moving segment 15..75 increments."""
    from model_free.types import PromptSpec

    seq_dir = os.path.join(OFFLINE_DIR, "medbox_D435")
    if not os.path.isdir(seq_dir):
        pytest.skip("offline/medbox_D435 not available")

    patch_model_free_cpu(monkeypatch)
    src = OfflineReplaySource(seq_dir, fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=15,
        onboarding_sample_stride=2,
    )
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=OFFLINE_PROMPTS["medbox_D435"]["bbox_xyxy"]))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)

        backend.start_onboarding(auto_collect=True)
        # Step through stationary frames 1..11
        for _ in range(10):
            backend.step_replay()
            time.sleep(0.03)
        stationary_count = backend.get_telemetry().onboarding_count
        assert stationary_count <= 2, (
            f"R3.2 failed: stationary medbox_D435 frames 0..11 auto-collected {stationary_count} frames"
        )

        # Seek into moving segment 15..75 and step with stride
        src.seek(18)
        for idx in range(20, 75, 6):
            src.seek(idx)
            backend.step_replay()
            time.sleep(0.05)

        assert wait_until(lambda: backend.get_telemetry().onboarding_count >= stationary_count + 3, timeout_s=4.0), (
            f"R3.2 failed: moving medbox_D435 segment did not auto-collect (count={backend.get_telemetry().onboarding_count})"
        )
    finally:
        backend.stop(wait=True)


@pytest.mark.r3
def test_t1_f4_04_manual_capture_frame_always_increments_when_stationary(tmp_path, qt_app, monkeypatch):
    """Manual Capture Frame button always captures a frame even when the object/camera is stationary."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="stationary", fps=60.0)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=12,
        onboarding_sample_stride=1,
    )
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)

        win.on_mf_start_onboarding()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.ONBOARDING)
        time.sleep(0.25)
        qt_app.processEvents()
        assert backend.get_telemetry().onboarding_count == 1

        for expected in (2, 3, 4):
            time.sleep(0.05)
            win.btn_mf_collect_frame.click()
            qt_app.processEvents()
            assert backend.get_telemetry().onboarding_count == expected
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t1_f4_05_onboarding_target_stop_and_label_update(tmp_path, qt_app, monkeypatch):
    """Auto-collection stops at onboarding_max_frames and lbl_onboarding displays target count."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="moving", fps=30.0)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=4,
        onboarding_sample_stride=1,
    )
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)

        win.on_mf_start_onboarding()
        assert pump_events(qt_app, lambda: backend.get_telemetry().onboarding_count == 4, timeout_s=5.0)
        time.sleep(0.3)
        qt_app.processEvents()
        assert backend.get_telemetry().onboarding_count == 4
        assert "4 / 4" in win.lbl_onboarding.text()
    finally:
        close_window_safely(qt_app, win, backend)


# =============================================================================
# E2E-F5: R3.3 CAD Naming & Model-Based Export (5 tests)
# =============================================================================


@pytest.mark.r3
def test_t1_f5_01_backend_save_reconstructed_object_creates_metric_mesh(tmp_path, monkeypatch):
    """save_reconstructed_object(name) writes <objects_dir>/<name>/mesh/mesh.obj discoverable by assets.py."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch, mesh_extents=(0.12, 0.09, 0.05))
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=5, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    obj_dir = tmp_path / "objects"
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)

    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
    backend.set_mode("model-free")
    backend.start()
    try:
        assert wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_onboarding(auto_collect=False)
        for _ in range(3):
            backend.step_replay()
            time.sleep(0.03)
            backend.collect_onboarding_frame()
        backend.finish_onboarding_and_reconstruct()
        assert wait_until(lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        assert hasattr(backend, "save_reconstructed_object"), "Backend missing save_reconstructed_object()"
        out_path = backend.save_reconstructed_object("custom_widget")
        expected_obj = obj_dir / "custom_widget" / "mesh" / "mesh.obj"
        assert os.path.isfile(out_path) and os.path.abspath(out_path) == os.path.abspath(str(expected_obj))

        found = discover_objects(str(obj_dir))
        assert "custom_widget" in found
        loaded = load_mesh_as_trimesh(found["custom_widget"].mesh_path)
        assert isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices) > 0
        assert np.max(loaded.extents) < 1.0  # metric scale
    finally:
        backend.stop(wait=True)


@pytest.mark.r3
def test_t1_f5_02_gui_cad_name_and_save_button_exports_and_refreshes_combo(tmp_path, qt_app, monkeypatch):
    """GUI CAD name input + Save CAD button exports mesh and adds object to obj_combo."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=5, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    obj_dir = tmp_path / "objects"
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

        name_edit.setText("my_scanned_part")
        qt_app.processEvents()
        save_btn.click()
        assert pump_events(qt_app, lambda: (obj_dir / "my_scanned_part" / "mesh" / "mesh.obj").is_file(), timeout_s=4.0)

        combo_items = [win.obj_combo.itemText(i) for i in range(win.obj_combo.count())]
        assert "my_scanned_part" in combo_items
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t1_f5_03_saved_cad_switch_to_model_based_and_initialise(tmp_path, qt_app, monkeypatch):
    """Saved CAD can be selected after switching to model-based and initialized immediately."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=5, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    obj_dir = tmp_path / "objects"
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)

    win, backend, _, cnos = launch_window(qt_app, src, cfg, initial_mode="model-free")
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

        name_edit.setText("reconstructed_box")
        save_btn.click()
        assert pump_events(qt_app, lambda: (obj_dir / "reconstructed_box" / "mesh" / "mesh.obj").is_file(), timeout_s=4.0)

        backend.start_tracking_reconstructed()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.TRACKING, timeout_s=8.0)
        win.on_stop_pose()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.RECONSTRUCTED)

        win.mode_combo.setCurrentIndex(win.mode_combo.findData("model-based"))
        assert pump_events(qt_app, lambda: backend.mode == "model-based")
        win.btn_refresh.click()
        qt_app.processEvents()
        win.obj_combo.setCurrentText("reconstructed_box")
        win.on_initialise()
        assert pump_events(
            qt_app,
            lambda: backend.state == OnlineState.READY and backend.get_telemetry().object_name == "reconstructed_box",
            timeout_s=5.0,
        )
        assert any(call[0] == "reconstructed_box" for call in cnos.prepare_calls)
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t1_f5_04_cache_reconstructed_model_obj_preserved(tmp_path, monkeypatch):
    """finish_onboarding_and_reconstruct preserves <cache_dir>/_reconstructed/<name>/model.obj."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cache_dir = tmp_path / "cache"
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(cache_dir), auto_resume_replay_on_track=False)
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
        assert (cache_dir / "_reconstructed" / "model_free_obj" / "model.obj").is_file()
    finally:
        backend.stop(wait=True)


@pytest.mark.r3
def test_t1_f5_05_save_reconstructed_object_writes_valid_mesh_files(tmp_path, monkeypatch):
    """Exported CAD directory contains readable mesh.obj and valid face/vertex topology."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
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

        assert hasattr(backend, "save_reconstructed_object")
        exported = backend.save_reconstructed_object("part_01.v2")
        assert exported.endswith(os.path.join("part_01.v2", "mesh", "mesh.obj"))
        mesh = load_mesh_as_trimesh(exported)
        assert len(mesh.vertices) >= 8 and len(mesh.faces) >= 12
    finally:
        backend.stop(wait=True)


# =============================================================================
# E2E-F6: R4 Live Parameters Wheel Guard (5 tests)
# =============================================================================


@pytest.mark.r4
def test_t1_f6_01_hover_wheel_without_focus_does_not_change_all_8_spinboxes(tmp_path, qt_app):
    """Hover QWheelEvent without click/focus must leave all 8 Live Parameters spinboxes unchanged."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        spinboxes = get_all_live_param_spinboxes(win)
        assert len(spinboxes) == 8

        win.video_label.setFocus()
        qt_app.processEvents()
        for name, spn in spinboxes:
            spn.clearFocus()
            before = spn.value()
            send_wheel(qt_app, spn, delta_y=120)
            send_wheel(qt_app, spn, delta_y=-240)
            after = spn.value()
            assert after == before, (
                f"R4 failed: unfocused hover wheel changed {name} from {before} to {after}"
            )
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t1_f6_02_click_and_keyboard_typing_updates_spinbox_and_config(tmp_path, qt_app):
    """Focusing/typing or setting value on spinboxes updates OnlinePoseBackend.config."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.spn_est_iter.setFocus()
        win.spn_est_iter.selectAll()
        qt_app.sendEvent(win.spn_est_iter, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key_7, Qt.NoModifier, "7"))
        qt_app.sendEvent(win.spn_est_iter, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key_Return, Qt.NoModifier, "\r"))
        qt_app.processEvents()
        assert win.spn_est_iter.value() == 7
        assert backend.config.est_refine_iter == 7

        win.spn_kf_scale.setValue(0.25)
        qt_app.processEvents()
        assert abs(backend.config.kf_scale - 0.25) < 1e-6
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t1_f6_03_step_up_and_step_down_buttons_work(tmp_path, qt_app):
    """Explicit stepUp() / stepDown() works on all 8 Live Parameters spinboxes."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        for name, spn in get_all_live_param_spinboxes(win):
            v0 = spn.value()
            spn.stepUp()
            qt_app.processEvents()
            v1 = spn.value()
            assert v1 > v0, f"{name}.stepUp() did not increase value ({v0} -> {v1})"
            spn.stepDown()
            qt_app.processEvents()
            v2 = spn.value()
            assert abs(v2 - v0) < 1e-6, f"{name}.stepDown() did not restore value ({v1} -> {v2} vs {v0})"
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r4
def test_t1_f6_04_comboboxes_ignore_unfocused_hover_wheel(tmp_path, qt_app):
    """Unfocused QComboBox controls (mode, object, aux, prompt) must not change on hover wheel."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    obj_dir = tmp_path / "objs"
    make_box_obj(obj_dir / "obj_a" / "mesh" / "mesh.obj")
    make_box_obj(obj_dir / "obj_b" / "mesh" / "mesh.obj")
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_object="obj_a")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.log_text.setFocus()
        for cname in ("aux_mode_combo", "mode_combo", "obj_combo", "prompt_mode_combo"):
            combo = getattr(win, cname)
            combo.clearFocus()
            idx0 = combo.currentIndex()
            send_wheel(qt_app, combo, delta_y=120)
            assert combo.currentIndex() == idx0, (
                f"R4 failed: hover wheel(+120) changed {cname} index {idx0} -> {combo.currentIndex()}"
            )
            send_wheel(qt_app, combo, delta_y=-240)
            assert combo.currentIndex() == idx0, (
                f"R4 failed: hover wheel(-240) changed {cname} index {idx0} -> {combo.currentIndex()}"
            )
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r4
def test_t1_f6_05_spinbox_focus_policy_strong_focus(tmp_path, qt_app):
    """All 8 Live Parameters spinboxes use StrongFocus rather than WheelFocus."""
    from PySide6.QtCore import Qt

    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        for name, spn in get_all_live_param_spinboxes(win):
            assert spn.focusPolicy() == Qt.StrongFocus, (
                f"R4 failed: {name}.focusPolicy() is {spn.focusPolicy()}, expected Qt.StrongFocus"
            )
    finally:
        close_window_safely(qt_app, win, backend)


# =============================================================================
# E2E-F7: R5 UI Layout, 4:3 Fit, Log Visibility & QSS (5 tests)
# =============================================================================


@pytest.mark.r5
def test_t1_f7_01_video_label_compact_4_3_aspect_no_large_letterbox(tmp_path, qt_app):
    """RGB main view displays 4:3 (640x480) frame compactly without large black letterbox margins."""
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
        ratio = pixmap_active_area_ratio(win.video_label)
        assert ratio >= 0.80, (
            f"R5 failed: video_label active image area ratio={ratio:.3f} (< 0.80); "
            f"label=({win.video_label.width()}x{win.video_label.height()}), "
            f"pixmap=({win.video_label.pixmap().width()}x{win.video_label.pixmap().height()})"
        )
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r5
def test_t1_f7_02_aux_label_compact_4_3_aspect_no_large_letterbox(tmp_path, qt_app):
    """Auxiliary view displays 4:3 depth colormap compactly without huge horizontal letterbox bars."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.aux_mode_combo.setCurrentIndex(win.aux_mode_combo.findData("depth"))
        assert pump_events(
            qt_app,
            lambda: win.aux_label.pixmap() is not None and not win.aux_label.pixmap().isNull(),
            timeout_s=5.0,
        )
        ratio = pixmap_active_area_ratio(win.aux_label)
        assert ratio >= 0.75, (
            f"R5 failed: aux_label active image area ratio={ratio:.3f} (< 0.75); "
            f"label=({win.aux_label.width()}x{win.aux_label.height()}), "
            f"pixmap=({win.aux_label.pixmap().width()}x{win.aux_label.pixmap().height()})"
        )
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r5
def test_t1_f7_03_log_text_directly_visible_at_default_window_size(tmp_path, qt_app):
    """At default OnlineMainWindow geometry, Log panel is directly visible without scrolling."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-based")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        assert is_widget_visible_in_window_viewport(win, win.log_text, min_visible_height=80), (
            "R5 failed: log_text is not directly visible in default window viewport (model-based) without scrolling"
        )
        win.mode_combo.setCurrentIndex(win.mode_combo.findData("model-free"))
        assert pump_events(qt_app, lambda: backend.mode == "model-free")
        assert is_widget_visible_in_window_viewport(win, win.log_text, min_visible_height=80), (
            "R5 failed: log_text is not directly visible in default window viewport (model-free) without scrolling"
        )
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r5
def test_t1_f7_04_unified_qss_styling_applied(tmp_path, qt_app):
    """Unified dark engineering QSS theme is applied across OnlineMainWindow."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        combined_qss = (win.styleSheet() or "") + "\n" + (qt_app.styleSheet() or "")
        assert len(combined_qss.strip()) > 100, "R5 failed: expected unified QSS stylesheet on OnlineMainWindow/QApplication"
        assert "QPushButton" in combined_qss or "QGroupBox" in combined_qss
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t1_f7_05_preserved_public_attributes_and_signals_contract(tmp_path, qt_app):
    """All preserved public attributes, slots, and _signals exist on OnlineMainWindow."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        required_attrs = [
            "video_label", "aux_label", "aux_mode_combo", "mode_combo", "obj_combo",
            "prompt_mode_combo", "replay_widget", "log_text",
            "btn_init", "btn_segment", "btn_seg_and_track", "btn_start_pose",
            "btn_stop_pose", "btn_mf_segment", "btn_mf_clear_prompt",
            "btn_mf_start_onboard", "btn_mf_collect_frame", "btn_mf_finish_recon",
            "spn_est_iter", "spn_track_iter", "spn_kf_scale", "spn_conf_thresh",
            "spn_stab_thresh", "spn_tpl_radius", "spn_onboard_frames", "spn_nom_steps",
            "lbl_trans", "lbl_state", "lbl_source", "lbl_onboarding",
            "_signals", "on_initialise", "on_segment_and_track", "on_mf_start_onboarding",
            "on_mf_collect_frame", "on_mf_finish_reconstruct", "on_stop_pose",
            "_on_video_points_changed",
        ]
        for attr in required_attrs:
            assert hasattr(win, attr), f"Missing preserved OnlineMainWindow attribute: {attr}"
    finally:
        close_window_safely(qt_app, win, backend)


# =============================================================================
# E2E-F8: Replay & RealSense Contracts (5 tests)
# =============================================================================


@pytest.mark.contract
def test_t1_f8_01_offline_replay_medbox_d435_contract():
    """OfflineReplaySource loads offline/medbox_D435 with valid K, metric depth, and mask."""
    seq_dir = os.path.join(OFFLINE_DIR, "medbox_D435")
    if not os.path.isdir(seq_dir):
        pytest.skip("offline/medbox_D435 not available")
    src = OfflineReplaySource(seq_dir, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    src.start()
    try:
        assert src.total_frames == OFFLINE_PROMPTS["medbox_D435"]["frames"]
        assert src.image_size == (480, 640)
        assert src.intrinsics is not None and np.all(np.isfinite(src.intrinsics))
        frame = src.read()
        assert frame is not None and frame.color_rgb.shape == (480, 640, 3)
        assert frame.depth_m.dtype == np.float32 and np.any(frame.depth_m > 0.1)
        assert src.get_first_frame_mask() is not None
    finally:
        src.close()


@pytest.mark.contract
def test_t1_f8_02_offline_replay_teabox_d435_contract():
    """OfflineReplaySource loads offline/teabox_D435 with 455 frames and frame-0 mask."""
    seq_dir = os.path.join(OFFLINE_DIR, "teabox_D435")
    if not os.path.isdir(seq_dir):
        pytest.skip("offline/teabox_D435 not available")
    src = OfflineReplaySource(seq_dir, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    src.start()
    try:
        assert src.total_frames == OFFLINE_PROMPTS["teabox_D435"]["frames"]
        assert src.image_size == (480, 640)
        assert src.get_first_frame_mask() is not None
    finally:
        src.close()


@pytest.mark.contract
def test_t1_f8_03_offline_replay_ball_d435_contract():
    """OfflineReplaySource loads offline/ball_D435 with 469 frames and frame-0 mask."""
    seq_dir = os.path.join(OFFLINE_DIR, "ball_D435")
    if not os.path.isdir(seq_dir):
        pytest.skip("offline/ball_D435 not available")
    src = OfflineReplaySource(seq_dir, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    src.start()
    try:
        assert src.total_frames == OFFLINE_PROMPTS["ball_D435"]["frames"]
        assert src.image_size == (480, 640)
        assert src.get_first_frame_mask() is not None
    finally:
        src.close()


@pytest.mark.contract
def test_t1_f8_04_replay_widget_pause_step_restart_and_depth_aux(tmp_path, qt_app):
    """GUI replay_widget controls pause/resume, step, restart, and depth colormap aux view."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=6, with_mask=True, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        assert win.replay_widget.isVisible()
        assert src.is_paused
        win.btn_replay_step.click()
        assert pump_events(qt_app, lambda: backend.get_telemetry().frame_index >= 1)
        win.btn_replay_restart.click()
        assert pump_events(qt_app, lambda: backend.get_telemetry().frame_index == 0)

        win.btn_replay_pause.click()
        qt_app.processEvents()
        assert not src.is_paused
        win.btn_replay_pause.click()
        qt_app.processEvents()
        assert src.is_paused

        win.aux_mode_combo.setCurrentIndex(win.aux_mode_combo.findData("depth"))
        assert pump_events(qt_app, lambda: win.aux_label.pixmap() is not None and not win.aux_label.pixmap().isNull())
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t1_f8_05_realsense_source_validation_and_assets_discovery_contract(tmp_path):
    """RealSenseSource parameter contract and assets.discover_objects (fresh-clone safe)."""
    import trimesh

    rs_src = RealSenseSource(width=640, height=480, fps=30)
    assert not rs_src.is_open
    rs_src.close()  # idempotent before start

    # Fresh-clone safe synthetic discovery check under tmp_path
    synth_root = tmp_path / "assets_objects"
    for name in ("ball", "medbox", "teabox"):
        mesh_dir = synth_root / name / "mesh"
        mesh_dir.mkdir(parents=True, exist_ok=True)
        trimesh.creation.box(extents=[0.08, 0.08, 0.08]).export(str(mesh_dir / "mesh.obj"))
    found_synth = discover_objects(str(synth_root))
    for name in ("ball", "medbox", "teabox"):
        assert name in found_synth
        mesh = load_mesh_as_trimesh(found_synth[name].mesh_path)
        assert len(mesh.vertices) > 0 and np.max(mesh.extents) < 1.0

    # When local gitignored assets/objects exist on the workstation, validate them too
    found_local = discover_objects(ASSETS_OBJECTS_DIR)
    for name, asset in found_local.items():
        if name in ("ball", "medbox", "teabox"):
            mesh = load_mesh_as_trimesh(asset.mesh_path)
            assert len(mesh.vertices) > 0 and np.max(mesh.extents) < 1.0
