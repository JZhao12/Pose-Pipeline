"""Tier 4: Real-World End-to-End Workflows, Hardware D435 Soak & Automated UI Screenshots (6 scenarios)."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from online.assets import discover_objects, load_mesh_as_trimesh
from online.backend import OnlineConfig, OnlineState
from online.camera import OfflineReplaySource

from .conftest import (
    ASSETS_OBJECTS_DIR,
    OFFLINE_DIR,
    OFFLINE_PROMPTS,
    ROOT_DIR,
    SRC_DIR,
    TESTS_DIR,
    FakeModelPool,
    close_window_safely,
    find_3d_preview_widget,
    find_cad_name_and_save_widgets,
    get_all_live_param_spinboxes,
    has_realsense,
    is_widget_visible_in_window_viewport,
    launch_window,
    make_synthetic_replay,
    patch_model_free_cpu,
    pixmap_active_area_ratio,
    pump_events,
    send_mouse_click_on_image,
    send_mouse_drag_on_image,
    send_wheel,
)

pytestmark = pytest.mark.tier4


def _subprocess_env() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "QT_QPA_PLATFORM": "offscreen",
        "PYOPENGL_PLATFORM": "egl",
    }


@pytest.mark.r2
@pytest.mark.r3
@pytest.mark.r5
def test_t4_01_medbox_d435_e2e_model_free_onboard_preview_cad_export_and_reload(tmp_path, qt_app, monkeypatch):
    """Scenario 1: offline/medbox_D435 Model-Free points -> motion-gated onboard -> 3D preview -> CAD export -> model-based init."""
    seq_dir = os.path.join(OFFLINE_DIR, "medbox_D435")
    if not os.path.isdir(seq_dir):
        pytest.skip("offline/medbox_D435 not available")

    tracker = patch_model_free_cpu(monkeypatch, mesh_extents=(0.106, 0.030, 0.053))
    src = OfflineReplaySource(seq_dir, fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    obj_dir = tmp_path / "objects"
    cfg = OnlineConfig(
        objects_dir=str(obj_dir),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=12,
        onboarding_sample_stride=2,
        auto_resume_replay_on_track=False,
    )
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(
            qt_app,
            lambda: backend.state == OnlineState.IDLE
            and win.video_label.pixmap() is not None
            and not win.video_label.pixmap().isNull(),
        )
        preview = find_3d_preview_widget(win)
        name_edit, save_btn = find_cad_name_and_save_widgets(win)
        assert win.prompt_mode_combo.currentData() == "points"

        # 1. Segment via default FG/BG points
        fg = OFFLINE_PROMPTS["medbox_D435"]["fg_point"]
        bg = OFFLINE_PROMPTS["medbox_D435"]["bg_points"][0]
        send_mouse_click_on_image(qt_app, win.video_label, fg[0], fg[1], right_button=False)
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED and len(tracker.seen_prompts) == 1)
        send_mouse_click_on_image(qt_app, win.video_label, bg[0], bg[1], right_button=True)
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED and len(tracker.seen_prompts) == 2)

        # 2. Motion-gated onboarding: stationary frames 0..11 must NOT auto-increment
        img_pre = preview.grab().toImage()
        backend.start_onboarding(auto_collect=True)
        assert pump_events(qt_app, lambda: backend.state == OnlineState.ONBOARDING)
        for _ in range(10):
            backend.step_replay()
            time.sleep(0.03)
            qt_app.processEvents()
        stat_cnt = backend.get_telemetry().onboarding_count
        assert stat_cnt <= 2, f"Stationary medbox frames auto-collected {stat_cnt} frames"

        # 3. Moving frames 18..75 MUST auto-increment & update 3D preview
        for idx in range(18, 76, 6):
            src.seek(idx)
            backend.step_replay()
            time.sleep(0.05)
            qt_app.processEvents()
        assert pump_events(
            qt_app,
            lambda: backend.get_telemetry().onboarding_count >= stat_cnt + 3
            and preview.grab().toImage() != img_pre,
            timeout_s=5.0,
        ), "3D preview did not update after moving medbox onboarding frames"

        # 4. Reconstruct & verify final mesh preview
        win.on_mf_finish_reconstruct()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=10.0)
        tel = backend.get_telemetry()
        assert tel.has_reconstructed_mesh
        prev = getattr(tel, "onboarding_preview", None)
        assert prev is not None

        # 5. Export CAD & reload in model-based mode
        name_edit.setText("medbox_e2e")
        save_btn.click()
        assert pump_events(qt_app, lambda: (obj_dir / "medbox_e2e" / "mesh" / "mesh.obj").is_file(), timeout_s=4.0)
        assert "medbox_e2e" in discover_objects(str(obj_dir))
        assert len(load_mesh_as_trimesh(str(obj_dir / "medbox_e2e" / "mesh" / "mesh.obj")).vertices) > 0

        backend.start_tracking_reconstructed()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.TRACKING, timeout_s=8.0)
        win.on_stop_pose()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.RECONSTRUCTED)
        win.mode_combo.setCurrentIndex(win.mode_combo.findData("model-based"))
        assert pump_events(qt_app, lambda: backend.mode == "model-based")
        win.btn_refresh.click()
        qt_app.processEvents()
        win.obj_combo.setCurrentText("medbox_e2e")
        win.on_initialise()
        assert pump_events(
            qt_app,
            lambda: backend.state == OnlineState.READY and backend.get_telemetry().object_name == "medbox_e2e",
            timeout_s=5.0,
        )
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r2
@pytest.mark.r4
@pytest.mark.r5
def test_t4_02_teabox_d435_e2e_bbox_switch_live_params_wheel_guard_and_log_visibility(tmp_path, qt_app, monkeypatch):
    """Scenario 2: offline/teabox_D435 bbox switch + Live Parameters wheel guard + replay controls + Log visible."""
    seq_dir = os.path.join(OFFLINE_DIR, "teabox_D435")
    if not os.path.isdir(seq_dir):
        pytest.skip("offline/teabox_D435 not available")

    tracker = patch_model_free_cpu(monkeypatch)
    src = OfflineReplaySource(seq_dir, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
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
        assert is_widget_visible_in_window_viewport(win, win.log_text, min_visible_height=80)

        # Switch to bbox & drag teabox ROI
        win.prompt_mode_combo.setCurrentIndex(win.prompt_mode_combo.findData("bbox"))
        bx1, by1, bx2, by2 = OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]
        send_mouse_drag_on_image(qt_app, win.video_label, bx1, by1, bx2, by2)
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED and len(tracker.seen_prompts) == 1)
        assert tracker.seen_prompts[0].mode == "bbox"

        # Hover wheel guard on all 8 spinboxes
        win.video_label.setFocus()
        for name, spn in get_all_live_param_spinboxes(win):
            spn.clearFocus()
            v0 = spn.value()
            send_wheel(qt_app, spn, delta_y=120)
            assert spn.value() == v0, f"Wheel guard failed for {name}"

        # Explicit stepper updates propagate to backend
        v_track_before = win.spn_track_iter.value()
        v_nom_before = win.spn_nom_steps.value()
        win.spn_track_iter.setFocus()
        win.spn_track_iter.stepUp()
        win.spn_nom_steps.setFocus()
        win.spn_nom_steps.stepUp()
        qt_app.processEvents()
        assert backend.config.track_refine_iter == v_track_before + 1
        assert backend.config.nom_steps == v_nom_before + win.spn_nom_steps.singleStep()

        # Replay controls & direct log visibility
        win.btn_replay_step.click()
        assert pump_events(qt_app, lambda: backend.get_telemetry().frame_index >= 1)
        win.btn_replay_restart.click()
        assert pump_events(qt_app, lambda: backend.get_telemetry().frame_index == 0)
        assert is_widget_visible_in_window_viewport(win, win.log_text, min_visible_height=80)
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r5
def test_t4_03_ball_d435_e2e_model_based_init_depth_aux_and_4_3_layout(tmp_path, qt_app):
    """Scenario 3: offline/ball_D435 + assets/objects/ball Model-Based init, Depth aux, and compact 4:3 layout."""
    seq_dir = os.path.join(OFFLINE_DIR, "ball_D435")
    ball_mesh = os.path.join(ASSETS_OBJECTS_DIR, "ball", "mesh", "mesh.obj")
    if not (os.path.isdir(seq_dir) and os.path.isfile(ball_mesh)):
        pytest.skip("offline/ball_D435 or assets/objects/ball not available")

    obj_dir = tmp_path / "objects"
    shutil.copytree(os.path.join(ASSETS_OBJECTS_DIR, "ball"), obj_dir / "ball")

    src = OfflineReplaySource(seq_dir, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    pool = FakeModelPool()
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_object="ball", model_pool=pool)
    try:
        assert pump_events(
            qt_app,
            lambda: backend.state == OnlineState.IDLE
            and win.video_label.pixmap() is not None
            and not win.video_label.pixmap().isNull(),
        )
        win.aux_mode_combo.setCurrentIndex(win.aux_mode_combo.findData("depth"))
        assert pump_events(
            qt_app,
            lambda: win.aux_label.pixmap() is not None and not win.aux_label.pixmap().isNull(),
            timeout_s=5.0,
        )

        assert pixmap_active_area_ratio(win.video_label) >= 0.80
        assert pixmap_active_area_ratio(win.aux_label) >= 0.75
        assert is_widget_visible_in_window_viewport(win, win.log_text, min_visible_height=80)

        win.on_initialise()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.READY)
        win.on_segment_and_track()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.TRACKING)

        backend.step_replay()
        assert pump_events(qt_app, lambda: pool.created_tracks[0].track_calls >= 1 and "X: +" in win.lbl_trans.text())
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r1
def test_t4_04_high_rate_idle_replay_py_none_refcount_soak_subprocess(tmp_path):
    """Scenario 4: 15-second high-rate idle replay GUI soak with Py_None refcount monitoring & clean exit."""
    pytest.importorskip("PySide6")
    seq_dir = os.path.join(OFFLINE_DIR, "medbox_D435")
    if not os.path.isdir(seq_dir):
        seq_dir = str(make_synthetic_replay(tmp_path / "seq", num_frames=20, with_mask=True))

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
src = OfflineReplaySource({seq_dir!r}, fps=60.0, loop=True, realtime_pace=True, start_paused=False)
cfg = OnlineConfig(objects_dir={str(tmp_path / "objs")!r}, cache_dir={str(tmp_path / "cache")!r})
backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
win = OnlineMainWindow(backend=backend, initial_mode="model-free")
win.show()
assert pump_events(app, lambda: backend.state == OnlineState.IDLE)

t_warm = time.monotonic() + 0.5
while time.monotonic() < t_warm:
    app.processEvents()
    time.sleep(0.016)

samples = [sys.getrefcount(None)]
t_end = time.monotonic() + 14.0
while time.monotonic() < t_end:
    t_next = time.monotonic() + 1.0
    while time.monotonic() < t_next:
        app.processEvents()
        time.sleep(0.016)
    samples.append(sys.getrefcount(None))

win.close()
app.processEvents()
assert backend.state == OnlineState.STOPPED
assert not src.is_open
drop = samples[0] - samples[-1]
print(f"SOAK_SAMPLES={{samples}} DROP={{drop}}")
assert drop < 300, f"Py_None refcount depleted over 14s soak: {{samples}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT_DIR,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "none_dealloc" not in proc.stderr


@pytest.mark.realsense
@pytest.mark.gpu
@pytest.mark.r1
@pytest.mark.skipif(not has_realsense(), reason="No connected Intel RealSense D435 device")
def test_t4_05_real_d435_idle_soak_smoke(tmp_path):
    """Scenario 5: Live Intel RealSense D435 idle soak using exact user CLI command under offscreen+EGL."""
    cmd = [
        sys.executable,
        os.path.join(ROOT_DIR, "src", "run_online.py"),
        "--mode", "model-free",
        "--width", "640",
        "--height", "480",
        "--fps", "30",
        "--onboarding_frames", "25",
        "--nom_steps", "250",
        "--mesh_resolution", "0.005",
        "--objects_dir", str(tmp_path / "objs"),
        "--cache_dir", str(tmp_path / "cache"),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT_DIR,
        env=_subprocess_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        soak_s = 35.0
        t_end = time.monotonic() + soak_s
        while time.monotonic() < t_end:
            rc = proc.poll()
            if rc is not None:
                stdout, stderr = proc.communicate(timeout=5)
                pytest.fail(
                    f"Real D435 process exited prematurely with rc={rc} before {soak_s}s soak completed!\n"
                    f"stdout:\n{stdout}\nstderr:\n{stderr}"
                )
            time.sleep(0.5)
        proc.send_signal(signal.SIGINT)
        try:
            stdout, stderr = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.terminate()
            stdout, stderr = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)

    assert "none_dealloc" not in stderr, f"Fatal Py_None dealloc detected:\n{stderr}"
    assert "Fatal Python error" not in stderr, f"Fatal Python error detected:\n{stderr}"


@pytest.mark.r3
@pytest.mark.r5
def test_t4_06_automated_ui_screenshots_model_based_model_free_onboarding(tmp_path, qt_app, monkeypatch):
    """Scenario 6: Automated UI screenshots (win.grab().save) for model-based, model-free, and onboarding states."""
    from model_free.types import PromptSpec

    out_dir = Path(os.environ.get("E2E_SCREENSHOT_DIR", str(tmp_path / "screenshots")))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model-Based state screenshot
    seq_ball = os.path.join(OFFLINE_DIR, "ball_D435")
    if not os.path.isdir(seq_ball):
        seq_ball = str(make_synthetic_replay(tmp_path / "seq_ball", num_frames=6, with_mask=True, size=(480, 640)))
    obj_dir = tmp_path / "objs"
    if os.path.isdir(os.path.join(ASSETS_OBJECTS_DIR, "ball")):
        shutil.copytree(os.path.join(ASSETS_OBJECTS_DIR, "ball"), obj_dir / "ball")
    else:
        from .conftest import make_box_obj
        make_box_obj(obj_dir / "ball" / "mesh" / "mesh.obj")

    src1 = OfflineReplaySource(seq_ball, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg1 = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache1"), auto_resume_replay_on_track=False)
    win1, backend1, _, _ = launch_window(qt_app, src1, cfg1, initial_object="ball")
    try:
        assert pump_events(
            qt_app,
            lambda: backend1.state == OnlineState.IDLE
            and win1.video_label.pixmap() is not None
            and not win1.video_label.pixmap().isNull(),
        )
        win1.aux_mode_combo.setCurrentIndex(win1.aux_mode_combo.findData("depth"))
        win1.on_initialise()
        assert pump_events(qt_app, lambda: backend1.state == OnlineState.READY)
        win1.on_segment_and_track()
        assert pump_events(qt_app, lambda: backend1.state == OnlineState.TRACKING)
        backend1.step_replay()
        pump_events(qt_app, lambda: win1.aux_label.pixmap() is not None and not win1.aux_label.pixmap().isNull())
        p_mb = out_dir / "model_based_ball_tracking.png"
        assert win1.grab().save(str(p_mb))
    finally:
        close_window_safely(qt_app, win1, backend1)

    # 2 & 3. Model-Free Segmented & Onboarding 3D Preview screenshots
    patch_model_free_cpu(monkeypatch)
    seq_med = os.path.join(OFFLINE_DIR, "medbox_D435")
    if not os.path.isdir(seq_med):
        seq_med = str(make_synthetic_replay(tmp_path / "seq_med", num_frames=10, with_mask=False, size=(480, 640)))
    src2 = OfflineReplaySource(seq_med, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg2 = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache2"), auto_resume_replay_on_track=False)
    win2, backend2, _, _ = launch_window(qt_app, src2, cfg2, initial_mode="model-free")
    try:
        assert pump_events(
            qt_app,
            lambda: backend2.state == OnlineState.IDLE
            and win2.video_label.pixmap() is not None
            and not win2.video_label.pixmap().isNull(),
        )
        preview2 = find_3d_preview_widget(win2)
        fg = OFFLINE_PROMPTS["medbox_D435"]["fg_point"]
        backend2.segment_prompt(PromptSpec(mode="points", points_xy=np.array([fg], dtype=np.float32), point_labels=np.array([1], dtype=np.int32)))
        assert pump_events(qt_app, lambda: backend2.state == OnlineState.SEGMENTED)
        p_mf_seg = out_dir / "model_free_medbox_segmented.png"
        assert win2.grab().save(str(p_mf_seg))

        img_pre_onb = preview2.grab().toImage()
        backend2.start_onboarding(auto_collect=True)
        assert pump_events(qt_app, lambda: backend2.state == OnlineState.ONBOARDING)
        for idx in (20, 32, 44, 56):
            if src2.total_frames > idx:
                src2.seek(idx)
            backend2.step_replay()
            time.sleep(0.05)
            qt_app.processEvents()
        assert pump_events(
            qt_app,
            lambda: backend2.get_telemetry().onboarding_count >= 2 and preview2.grab().toImage() != img_pre_onb,
            timeout_s=5.0,
        ), "3D preview did not update before capturing onboarding screenshot"
        p_mf_onb = out_dir / "model_free_medbox_onboarding_preview.png"
        assert win2.grab().save(str(p_mf_onb))
    finally:
        close_window_safely(qt_app, win2, backend2)

    for shot in (p_mb, p_mf_seg, p_mf_onb):
        assert shot.is_file() and shot.stat().st_size > 10000, f"Screenshot missing or too small: {shot}"
        img = cv2.imread(str(shot))
        assert img is not None and float(img.std()) > 1.0, f"Blank screenshot detected: {shot}"
