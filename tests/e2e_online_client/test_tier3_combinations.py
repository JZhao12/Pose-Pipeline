"""Tier 3: Pairwise Cross-Feature Combination E2E Tests (8 tests)."""
from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from online.assets import discover_objects, load_mesh_as_trimesh
from online.backend import OnlineConfig, OnlineState
from online.camera import OfflineReplaySource
from run_online import build_arg_parser, parse_prompt_args

from .conftest import (
    OFFLINE_DIR,
    ROOT_DIR,
    SRC_DIR,
    TESTS_DIR,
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
)

pytestmark = pytest.mark.tier3


def _subprocess_env() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "QT_QPA_PLATFORM": "offscreen",
        "PYOPENGL_PLATFORM": "egl",
    }


@pytest.mark.r2
@pytest.mark.r3
def test_t3_01_prompt_switch_plus_motion_gated_onboarding_and_3d_preview(tmp_path, qt_app, monkeypatch):
    """Prompt points -> bbox -> points + stationary->moving motion gate + live 3D preview."""
    tracker = patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="stationary", fps=25.0)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=10,
        onboarding_sample_stride=1,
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
        assert win.prompt_mode_combo.currentData() == "points"

        # 1. Default points click
        send_mouse_click_on_image(qt_app, win.video_label, 224.0, 240.0, right_button=False)
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED and len(tracker.seen_prompts) == 1)

        # 2. Switch to bbox & drag
        win.prompt_mode_combo.setCurrentIndex(win.prompt_mode_combo.findData("bbox"))
        send_mouse_drag_on_image(qt_app, win.video_label, 150.0, 150.0, 320.0, 320.0)
        assert pump_events(qt_app, lambda: len(tracker.seen_prompts) == 2 and tracker.seen_prompts[-1].mode == "bbox")

        # 3. Switch back to points & segment
        win.prompt_mode_combo.setCurrentIndex(win.prompt_mode_combo.findData("points"))
        send_mouse_click_on_image(qt_app, win.video_label, 230.0, 240.0, right_button=False)
        assert pump_events(qt_app, lambda: len(tracker.seen_prompts) == 3 and tracker.seen_prompts[-1].mode == "points")

        # 4. Start onboarding while stationary -> must remain at 1
        win.on_mf_start_onboarding()
        assert pump_events(
            qt_app,
            lambda: backend.state == OnlineState.ONBOARDING and backend.get_telemetry().onboarding_count >= 1,
        )
        pump_events(qt_app, lambda: False, timeout_s=0.12)
        img_stat = preview.grab().toImage()
        time.sleep(0.5)
        qt_app.processEvents()
        assert backend.get_telemetry().onboarding_count == 1

        # 5. Switch stream to moving -> auto-collects + updates 3D preview
        src.set_stream_mode("moving")
        assert pump_events(
            qt_app,
            lambda: backend.get_telemetry().onboarding_count >= 4 and preview.grab().toImage() != img_stat,
            timeout_s=5.0,
        ), "3D preview did not update after moving onboarding frames auto-collected"
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t3_02_cad_save_mode_switch_obj_refresh_and_model_based_track(tmp_path, qt_app, monkeypatch):
    """End-to-end CAD export -> switch to model-based -> refresh -> init -> segment & track."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=6, with_mask=False, size=(480, 640))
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

        name_edit.setText("combo_cad_obj")
        save_btn.click()
        assert pump_events(qt_app, lambda: (obj_dir / "combo_cad_obj" / "mesh" / "mesh.obj").is_file(), timeout_s=4.0)

        backend.start_tracking_reconstructed()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.TRACKING, timeout_s=8.0)
        win.on_stop_pose()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.RECONSTRUCTED)
        win.mode_combo.setCurrentIndex(win.mode_combo.findData("model-based"))
        assert pump_events(qt_app, lambda: backend.mode == "model-based")

        win.btn_refresh.click()
        qt_app.processEvents()
        win.obj_combo.setCurrentText("combo_cad_obj")
        win.on_initialise()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.READY, timeout_s=5.0)
        win.on_segment_and_track()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.TRACKING, timeout_s=5.0)
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r4
@pytest.mark.r5
def test_t3_03_live_params_wheel_guard_plus_edit_plus_replay_and_log_visible(tmp_path, qt_app):
    """Hover-wheel guard + explicit stepper edits + replay controls + direct Log visibility."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=6, with_mask=True, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        assert is_widget_visible_in_window_viewport(win, win.log_text, min_visible_height=80)

        win.log_text.setFocus()
        for name, spn in get_all_live_param_spinboxes(win):
            spn.clearFocus()
            v0 = spn.value()
            send_wheel(qt_app, spn, delta_y=120)
            assert spn.value() == v0, f"Hover wheel modified {name}"

        v_track_before = win.spn_track_iter.value()
        win.spn_track_iter.setFocus()
        win.spn_track_iter.stepUp()
        qt_app.processEvents()
        assert backend.config.track_refine_iter == v_track_before + 1

        win.btn_replay_step.click()
        assert pump_events(qt_app, lambda: backend.get_telemetry().frame_index >= 1)
        win.btn_replay_restart.click()
        assert pump_events(qt_app, lambda: backend.get_telemetry().frame_index == 0)
        assert is_widget_visible_in_window_viewport(win, win.log_text, min_visible_height=80)
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r1
@pytest.mark.r5
def test_t3_04_idle_replay_py_none_stability_plus_depth_aux_plus_layout_fit(tmp_path):
    """Combined 6s Depth Aux + Replay + 4:3 Layout + Log visibility + Py_None refcount stability."""
    pytest.importorskip("PySide6")
    seq_dir = os.path.join(OFFLINE_DIR, "medbox_D435")
    if not os.path.isdir(seq_dir):
        seq_dir = str(make_synthetic_replay(tmp_path / "seq", num_frames=10, with_mask=True, size=(480, 640)))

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
from e2e_online_client.conftest import (
    FakeCNOSService, FakeModelPool, is_widget_visible_in_window_viewport,
    pixmap_active_area_ratio, pump_events
)

app = QApplication([])
src = OfflineReplaySource({seq_dir!r}, fps=30.0, loop=True, realtime_pace=True, start_paused=False)
cfg = OnlineConfig(objects_dir={str(tmp_path / "objs")!r}, cache_dir={str(tmp_path / "cache")!r})
backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=FakeCNOSService(), model_pool=FakeModelPool())
win = OnlineMainWindow(backend=backend, initial_mode="model-free")
win.show()
assert pump_events(app, lambda: backend.state == OnlineState.IDLE)
win.aux_mode_combo.setCurrentIndex(win.aux_mode_combo.findData("depth"))
assert pump_events(
    app,
    lambda: win.video_label.pixmap() is not None and not win.video_label.pixmap().isNull()
    and win.aux_label.pixmap() is not None and not win.aux_label.pixmap().isNull(),
    timeout_s=5.0,
)

assert pixmap_active_area_ratio(win.video_label) >= 0.80
assert pixmap_active_area_ratio(win.aux_label) >= 0.75
assert is_widget_visible_in_window_viewport(win, win.log_text, min_visible_height=80)

ref0 = sys.getrefcount(None)
t_end = time.monotonic() + 5.0
while time.monotonic() < t_end:
    app.processEvents()
    time.sleep(0.016)
ref1 = sys.getrefcount(None)
win.close()
app.processEvents()
assert (ref0 - ref1) < 200, f"Py_None refcount depleted: {{ref0}} -> {{ref1}}"
print("COMBO_R1_R5_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT_DIR,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0 and "COMBO_R1_R5_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@pytest.mark.r2
def test_t3_05_cli_prompt_points_model_free_startup_with_gui_offscreen(tmp_path, qt_app, monkeypatch):
    """CLI --prompt-points flows into OnlineMainWindow startup auto-segmentation with points default."""
    tracker = patch_model_free_cpu(monkeypatch)
    args = build_arg_parser().parse_args(
        ["--mode", "model-free", "--prompt-points", "224,240,1;30,30,0"]
    )
    spec = parse_prompt_args(args.prompt_bbox, args.prompt_points)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=4, with_mask=False, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode=args.mode, initial_prompt=spec)
    try:
        assert win.prompt_mode_combo.currentData() == "points"
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED, timeout_s=5.0)
        assert len(tracker.seen_prompts) == 1 and tracker.seen_prompts[0].mode == "points"
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
def test_t3_06_manual_plus_motion_gate_mixed_onboarding_then_cancel_and_retry(tmp_path, qt_app, monkeypatch):
    """Stationary + manual capture + moving auto-collect -> cancel -> retry -> reconstruct."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    src = SyntheticFrameSource(mode="stationary", fps=25.0)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        onboarding_max_frames=10,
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

        # Manual capture works even while stationary
        win.btn_mf_collect_frame.click()
        qt_app.processEvents()
        assert backend.get_telemetry().onboarding_count == 2

        # Switch to moving -> auto-collects more
        src.set_stream_mode("moving")
        assert pump_events(qt_app, lambda: backend.get_telemetry().onboarding_count >= 4, timeout_s=4.0)

        # Cancel and retry cleanly
        backend.cancel_onboarding()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)
        win.on_mf_start_onboarding()
        assert pump_events(qt_app, lambda: backend.get_telemetry().onboarding_count >= 3, timeout_s=4.0)
        win.on_mf_finish_reconstruct()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.contract
def test_t3_07_model_based_cnos_track_loss_recovery_and_depth_aux(tmp_path, qt_app):
    """Model-based init -> segment & track -> loss -> recovery -> depth colormap aux."""
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=8, with_mask=True, size=(480, 640))
    obj_dir = tmp_path / "objs"
    make_box_obj(obj_dir / "medbox" / "mesh" / "mesh.obj")
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    pool = FakeModelPool(fail_on_calls={2})
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_object="medbox", model_pool=pool)
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.aux_mode_combo.setCurrentIndex(win.aux_mode_combo.findData("depth"))
        win.on_initialise()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.READY)
        win.on_segment_and_track()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.TRACKING)

        tr = pool.created_tracks[0]
        backend.step_replay()
        assert pump_events(qt_app, lambda: tr.track_calls == 1 and not backend.get_telemetry().is_tracking_lost)
        backend.step_replay()
        assert pump_events(qt_app, lambda: tr.track_calls == 2 and "LOST" in win.lbl_state.text())
        backend.step_replay()
        assert pump_events(qt_app, lambda: tr.track_calls == 3 and not backend.get_telemetry().is_tracking_lost)
        assert win.aux_label.pixmap() is not None and not win.aux_label.pixmap().isNull()
    finally:
        close_window_safely(qt_app, win, backend)


@pytest.mark.r3
@pytest.mark.r4
def test_t3_08_cad_overwrite_reexport_plus_live_params_sync(tmp_path, qt_app, monkeypatch):
    """Re-export CAD with overwrite=True while verifying Live Parameters wheel guard + stepper sync."""
    from model_free.types import PromptSpec

    patch_model_free_cpu(monkeypatch)
    seq_dir = make_synthetic_replay(tmp_path / "seq", num_frames=5, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    obj_dir = tmp_path / "objs"
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    win, backend, _, _ = launch_window(qt_app, src, cfg, initial_mode="model-free")
    try:
        assert pump_events(qt_app, lambda: backend.state == OnlineState.IDLE)
        win.spn_nom_steps.clearFocus()
        before_steps = win.spn_nom_steps.value()
        send_wheel(qt_app, win.spn_nom_steps, delta_y=120)
        assert win.spn_nom_steps.value() == before_steps
        win.spn_nom_steps.setFocus()
        win.spn_nom_steps.stepUp()
        qt_app.processEvents()
        assert backend.config.nom_steps == before_steps + 25

        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 320.0, 320.0)))
        assert pump_events(qt_app, lambda: backend.state == OnlineState.SEGMENTED)
        win.on_mf_start_onboarding()
        for _ in range(2):
            backend.step_replay()
            time.sleep(0.03)
            win.on_mf_collect_frame()
        win.on_mf_finish_reconstruct()
        assert pump_events(qt_app, lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=8.0)

        p1 = backend.save_reconstructed_object("my_part", overwrite=False)
        p2 = backend.save_reconstructed_object("my_part", overwrite=True)
        assert p1 == p2
        assert "my_part" in discover_objects(str(obj_dir))
        assert len(load_mesh_as_trimesh(p2).vertices) > 0
    finally:
        close_window_safely(qt_app, win, backend)
