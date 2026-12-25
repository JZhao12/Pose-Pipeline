"""Tier 4 Real-World End-to-End Application Scenarios (>= 7 scenarios).

Covers real D435/L515 sequences (planar boxes, curved low-texture ball), BOP YCB-V
occluded tabletop, live OnlinePoseBackend + offscreen Qt GUI onboarding & mode switch,
and full model-based regression across offline single, offline multi, and online flows.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from e2e_model_free.conftest import (
    ASSETS_DIR,
    GPU_SKIP,
    OFFLINE_DIR,
    OFFLINE_PROMPTS,
    ROOT,
    YCBV_DIR,
    choose_cli_flag,
    get_cli_help,
    load_sequence_frames,
    make_model_free_sandbox,
    make_ycbv_model_free_sandbox,
    observe_masks_with_sam2,
    run_cli,
    verify_model_free_geometry,
)


def _run_offline_mf_and_verify(
    tmp_path: Path,
    tc: str,
    num_frames: int,
    prompt_args: list[str],
    nom_steps: int = 100,
) -> None:
    help_txt = get_cli_help("src/run_offline.py")
    onb_flag = choose_cli_flag(help_txt, "--onboarding_frames", "--onboarding-frames")
    step_flag = choose_cli_flag(help_txt, "--nom_steps", "--nom-steps")

    sb = make_model_free_sandbox(tmp_path, [tc], num_frames=num_frames, include_masks=False)
    seq_dir = sb / "offline" / tc
    assert not (seq_dir / "mesh").exists()
    assert not (seq_dir / "masks").exists()

    proc = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", tc,
            "--mode", "model-free",
            *prompt_args,
            onb_flag, str(min(num_frames, 30)),
            step_flag, str(nom_steps),
            "--est_refine_iter", "5",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=900,
    )
    assert proc.returncode == 0, (
        f"run_offline model-free failed on {tc} (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    res_dir = sb / "results" / tc
    model_obj = res_dir / "reconstructed_model" / "model.obj"
    assert model_obj.is_file() and model_obj.stat().st_size > 0
    poses = np.load(res_dir / "pose.npy")
    assert poses.shape == (num_frames, 4, 4)
    bboxes = np.loadtxt(res_dir / "bbox_2d.txt", dtype=int)
    assert bboxes.shape == (num_frames, 4)
    assert len(list((res_dir / "ob_in_cam").glob("*.txt"))) >= int(0.8 * num_frames)

    rgbs, depths_m, K, _, _ = load_sequence_frames(seq_dir)
    eval_ids = sorted({0, num_frames // 4, num_frames // 2, (3 * num_frames) // 4, num_frames - 1})
    # Frame-0 reference mask read outside sandbox ONLY for opaque-box post-hoc verification
    f0_mask = cv2.imread(os.path.join(OFFLINE_DIR, tc, "masks", "000000.png"), cv2.IMREAD_GRAYSCALE)
    obs_masks = observe_masks_with_sam2(rgbs, bboxes, eval_ids, frame0_mask=f0_mask)

    verify_model_free_geometry(
        model_obj,
        poses,
        K,
        depths_m,
        obs_masks=obs_masks,
        bboxes_xywh=bboxes,
        eval_indices=eval_ids,
        use_gpu_render=True,
    )


@GPU_SKIP
def test_t4_s1_teabox_d435_offline_model_free_e2e(tmp_path):
    """Scenario 1: teabox_D435 offline model-free E2E (bbox -> SAM2 -> Cutie -> NOM -> tracking)."""
    help_txt = get_cli_help("src/run_offline.py")
    bbox_flag = choose_cli_flag(help_txt, "--prompt_bbox", "--prompt-bbox")
    x1, y1, x2, y2 = OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]
    _run_offline_mf_and_verify(
        tmp_path,
        tc="teabox_D435",
        num_frames=40,
        prompt_args=[bbox_flag, f"{x1},{y1},{x2},{y2}"],
        nom_steps=120,
    )


@GPU_SKIP
def test_t4_s2_medbox_d435_point_prompt_offline_model_free_e2e(tmp_path):
    """Scenario 2: medbox_D435 offline model-free E2E with fg+bg point prompt."""
    help_txt = get_cli_help("src/run_offline.py")
    pts_flag = choose_cli_flag(help_txt, "--prompt_points", "--prompt-points")
    meta = OFFLINE_PROMPTS["medbox_D435"]
    fx, fy = meta["fg_point"]
    bx, by = meta["bg_points"][0]
    _run_offline_mf_and_verify(
        tmp_path,
        tc="medbox_D435",
        num_frames=40,
        prompt_args=[pts_flag, f"{fx},{fy},1;{bx},{by},0"],
        nom_steps=120,
    )


@GPU_SKIP
def test_t4_s3_ball_d435_curved_low_texture_model_free_e2e(tmp_path):
    """Scenario 3: ball_D435 curved/low-texture sphere model-free E2E."""
    help_txt = get_cli_help("src/run_offline.py")
    bbox_flag = choose_cli_flag(help_txt, "--prompt_bbox", "--prompt-bbox")
    x1, y1, x2, y2 = OFFLINE_PROMPTS["ball_D435"]["bbox_xyxy"]
    _run_offline_mf_and_verify(
        tmp_path,
        tc="ball_D435",
        num_frames=40,
        prompt_args=[bbox_flag, f"{x1},{y1},{x2},{y2}"],
        nom_steps=120,
    )


@GPU_SKIP
def test_t4_s4_teabox_l515_different_intrinsics_depth_scale_e2e(tmp_path):
    """Scenario 4: teabox_L515 (L515 intrinsics & depth_scale=0.00025) model-free E2E."""
    help_txt = get_cli_help("src/run_offline.py")
    bbox_flag = choose_cli_flag(help_txt, "--prompt_bbox", "--prompt-bbox")
    x1, y1, x2, y2 = OFFLINE_PROMPTS["teabox_L515"]["bbox_xyxy"]
    _run_offline_mf_and_verify(
        tmp_path,
        tc="teabox_L515",
        num_frames=40,
        prompt_args=[bbox_flag, f"{x1},{y1},{x2},{y2}"],
        nom_steps=120,
    )


@GPU_SKIP
def test_t4_s5_online_replay_live_model_free_onboarding_and_mode_switch(tmp_path):
    """Scenario 5: Live OnlinePoseBackend + offscreen Qt GUI model-free onboarding -> track -> switch."""
    pytest.importorskip("PySide6")
    if not os.path.isdir(os.path.join(ASSETS_DIR, "objects", "teabox", "mesh")):
        pytest.skip("local gitignored assets/objects/teabox asset not present")
    sb = make_model_free_sandbox(
        tmp_path, ["teabox_D435"], num_frames=24, include_masks=False, include_assets=True
    )
    seq_dir = sb / "offline" / "teabox_D435"
    bbox_xyxy = OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]

    script = f"""
import os, sys, time
import numpy as np
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, {os.path.join(ROOT, "src")!r})

from PySide6.QtWidgets import QApplication
from model_free.types import PromptSpec
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow

app = QApplication([])
src = OfflineReplaySource({str(seq_dir)!r}, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
cfg = OnlineConfig(
    objects_dir={os.path.join(ASSETS_DIR, "objects")!r},
    cache_dir={str(tmp_path / "online_cache")!r},
    est_refine_iter=3,
    track_refine_iter=2,
    auto_resume_replay_on_track=False,
)
backend = OnlinePoseBackend(source=src, config=cfg)
win = OnlineMainWindow(backend=backend, initial_object="teabox", auto_init=False)
win.show()

def pump(cond, timeout=30.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.03)
    return bool(cond())

assert pump(lambda: backend.state == OnlineState.IDLE, timeout=15.0)

# 1. Model-free prompt + onboarding + reconstruction + tracking
backend.set_mode("model-free")
backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy={bbox_xyxy!r}))
assert pump(lambda: backend.state == OnlineState.SEGMENTED, timeout=45.0)

backend.start_onboarding()
for _ in range(16):
    backend.step_replay()
    time.sleep(0.04)
    backend.collect_onboarding_frame()
backend.finish_onboarding_and_reconstruct()
assert pump(lambda: backend.state == OnlineState.TRACKING, timeout=240.0)

backend.step_replay()
assert pump(lambda: backend.get_telemetry().pose is not None, timeout=20.0)
tel_mf = backend.get_telemetry()
assert np.all(np.isfinite(tel_mf.pose)) and 0.1 < tel_mf.pose[2, 3] < 2.5

# 2. Switch back to model-based CAD mode and track teabox
backend.stop_pose()
assert pump(lambda: backend.state in (OnlineState.IDLE, OnlineState.READY, OnlineState.SEGMENTED), timeout=15.0)
backend.set_mode("model-based")
backend.load_object("teabox")
assert pump(lambda: backend.state == OnlineState.READY, timeout=60.0)
backend.request_segment(auto_track=False)
assert pump(lambda: backend.state == OnlineState.SEGMENTED, timeout=45.0)
backend.start_pose()
assert pump(lambda: backend.state == OnlineState.TRACKING, timeout=30.0)
backend.step_replay()
assert pump(lambda: backend.get_telemetry().pose is not None, timeout=20.0)

win.close()
app.processEvents()
assert backend.state == OnlineState.STOPPED
print("T4_S5_ONLINE_E2E_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "QT_QPA_PLATFORM": "offscreen",
            "PYOPENGL_PLATFORM": "egl",
        },
        capture_output=True,
        text=True,
        timeout=420,
    )
    assert proc.returncode == 0 and "T4_S5_ONLINE_E2E_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@GPU_SKIP
def test_t4_s6_ycbv_000048_single_object_model_free_e2e(tmp_path):
    """Scenario 6: datasets/ycbv/test/000048 object 0 model-free E2E (depth_scale=1e-4, no CAD GT)."""
    if not os.path.isdir(os.path.join(YCBV_DIR, "test", "000048")):
        pytest.skip("datasets/ycbv/test/000048 not present")

    help_txt = get_cli_help("src/run_offline.py")
    bbox_flag = choose_cli_flag(help_txt, "--prompt_bbox", "--prompt-bbox")
    onb_flag = choose_cli_flag(help_txt, "--onboarding_frames", "--onboarding-frames")
    step_flag = choose_cli_flag(help_txt, "--nom_steps", "--nom-steps")

    sb, tc_name, obs_masks = make_ycbv_model_free_sandbox(
        tmp_path, scene="000048", max_frames=30, inst_idx=0, include_mask=False
    )
    seq_dir = sb / "offline" / tc_name
    assert not (seq_dir / "mesh").exists() and not (sb / "models").exists()

    x1, y1, x2, y2 = OFFLINE_PROMPTS["ycbv_000048_obj0"]["bbox_xyxy"]
    proc = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", tc_name,
            "--mode", "model-free",
            bbox_flag, f"{x1},{y1},{x2},{y2}",
            onb_flag, "25",
            step_flag, "120",
            "--est_refine_iter", "5",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=900,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    res_dir = sb / "results" / tc_name
    model_obj = res_dir / "reconstructed_model" / "model.obj"
    assert model_obj.is_file()
    poses = np.load(res_dir / "pose.npy")
    bboxes = np.loadtxt(res_dir / "bbox_2d.txt", dtype=int)
    _, depths_m, K, _, _ = load_sequence_frames(seq_dir)
    eval_ids = [i for i in (0, 7, 14, 21, 29) if i in obs_masks]

    verify_model_free_geometry(
        model_obj,
        poses,
        K,
        depths_m,
        obs_masks=obs_masks,
        bboxes_xywh=bboxes,
        eval_indices=eval_ids,
        use_gpu_render=True,
        thresholds={
            "med_min_mask_iou": 0.40,
            "f0_min_mask_iou": 0.50,
            "f0_min_bbox_iou": 0.60,
        },
    )


@GPU_SKIP
def test_t4_s7_model_based_end_to_end_regression(tmp_path):
    """Scenario 7: Full model-based E2E regression (offline single, offline multi, online)."""
    import time
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource
    from test_online_cpu import _wait_until

    # 1. run_offline.py --mode model-based on teabox_D435
    sb_single = make_model_free_sandbox(
        tmp_path / "single", ["teabox_D435"], num_frames=10, include_masks=True, include_mesh=True
    )
    p1 = run_cli(
        [
            str(sb_single / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-based",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=sb_single,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=300,
    )
    assert p1.returncode == 0, f"single model-based failed:\n{p1.stderr}"
    poses1 = np.load(sb_single / "results" / "teabox_D435" / "pose.npy")
    assert poses1.shape == (10, 4, 4) and not np.isnan(poses1).any()

    # 2. run_offline_multi.py --mode model-based on teabox_D435,medbox_D435
    sb_multi = make_model_free_sandbox(
        tmp_path / "multi",
        ["teabox_D435", "medbox_D435"],
        num_frames=10,
        include_masks=True,
        include_mesh=True,
    )
    p2 = run_cli(
        [
            str(sb_multi / "src" / "run_offline_multi.py"),
            "--testcases", "teabox_D435,medbox_D435",
            "--mode", "model-based",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=sb_multi,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=300,
    )
    assert p2.returncode == 0, f"multi model-based failed:\n{p2.stderr}"
    for tc in ("teabox_D435", "medbox_D435"):
        pm = np.load(sb_multi / "results" / tc / "pose.npy")
        assert pm.shape == (10, 4, 4) and not np.isnan(pm).any()

    # 3. OnlinePoseBackend model-based workflow on teabox_D435
    if not os.path.isdir(os.path.join(ASSETS_DIR, "objects", "teabox", "mesh")):
        pytest.skip("local gitignored assets/objects/teabox asset not present")
    src = OfflineReplaySource(
        str(sb_single / "offline" / "teabox_D435"),
        fps=30.0,
        loop=True,
        realtime_pace=False,
        start_paused=True,
    )
    cfg = OnlineConfig(
        objects_dir=os.path.join(ASSETS_DIR, "objects"),
        cache_dir=str(tmp_path / "online_mb_cache"),
        est_refine_iter=3,
        track_refine_iter=2,
        auto_resume_replay_on_track=False,
    )
    backend = OnlinePoseBackend(source=src, config=cfg)
    backend.start()
    try:
        assert _wait_until(lambda: backend.state == OnlineState.IDLE, timeout_s=15.0)
        backend.set_mode("model-based")
        backend.load_object("teabox")
        assert _wait_until(lambda: backend.state == OnlineState.READY, timeout_s=60.0)
        backend.request_segment(auto_track=False)
        assert _wait_until(lambda: backend.state == OnlineState.SEGMENTED, timeout_s=45.0)
        backend.start_pose()
        assert _wait_until(lambda: backend.state == OnlineState.TRACKING, timeout_s=30.0)
        backend.step_replay()
        assert _wait_until(lambda: backend.get_telemetry().pose is not None, timeout_s=20.0)
        tel = backend.get_telemetry()
        assert np.all(np.isfinite(tel.pose)) and 0.1 < tel.pose[2, 3] < 2.5
    finally:
        backend.stop(wait=True)
