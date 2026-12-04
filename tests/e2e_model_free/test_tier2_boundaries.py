"""Tier 2 Boundary, Corner-Case & Negative tests (F1–F6, >= 5 tests per feature, >= 30 total).

Tests empty/degenerate inputs, sparse depth (`medbox_L515`), invalid CLI/API args,
missing CAD/mask guards, headless EGL without DISPLAY, and verifier negative sensitivity.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh
import yaml

from e2e_model_free.conftest import (
    GPU_SKIP,
    OFFLINE_DIR,
    OFFLINE_PROMPTS,
    ROOT,
    SAM2_CFG,
    SAM2_CKPT,
    _subdivided_textured_box,
    choose_cli_flag,
    get_cli_help,
    load_sequence_frames,
    make_model_free_sandbox,
    make_synthetic_rgbd_orbit,
    mask_to_tight_xyxy,
    run_cli,
    run_python_code,
    verify_model_free_geometry,
)


# =============================================================================
# F1: FoundationPose NOM Boundaries (6 tests)
# =============================================================================


def test_t2_f1_offscreen_renderer_missing_display_no_crash():
    code = """
import os, sys
assert 'DISPLAY' not in os.environ
assert 'PYOPENGL_PLATFORM' not in os.environ
sys.path.insert(0, 'FoundationPose')
import offscreen_renderer
assert os.environ.get('PYOPENGL_PLATFORM') == 'egl'
print("NO_DISPLAY_EGL_OK")
"""
    proc = run_python_code(
        code,
        unset_env=("DISPLAY", "PYOPENGL_PLATFORM"),
        timeout=60,
    )
    assert proc.returncode == 0 and "NO_DISPLAY_EGL_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_t2_f1_bundlesdf_tool_empty_depth_or_empty_mask_guard(tmp_path):
    fp_dir = os.path.join(ROOT, "FoundationPose")
    bsdf_dir = os.path.join(fp_dir, "bundlesdf")
    for p in (fp_dir, bsdf_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from bundlesdf.tool import compute_scene_bounds

    K = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 24.0], [0.0, 0.0, 1.0]])
    rgbs = np.zeros((3, 48, 64, 3), dtype=np.uint8)
    poses = np.tile(np.eye(4), (3, 1, 1))

    # All-zero depth with valid mask
    depths_zero = np.zeros((3, 48, 64), dtype=np.float32)
    masks_valid = np.ones((3, 48, 64), dtype=bool)
    with pytest.raises((ValueError, RuntimeError)):
        compute_scene_bounds(
            None,
            poses,
            K,
            use_mask=True,
            base_dir=str(tmp_path / "b1"),
            rgbs=rgbs,
            depths=depths_zero,
            masks=masks_valid,
        )

    # Valid depth with all-zero mask
    depths_valid = np.full((3, 48, 64), 0.5, dtype=np.float32)
    masks_zero = np.zeros((3, 48, 64), dtype=bool)
    with pytest.raises((ValueError, RuntimeError)):
        compute_scene_bounds(
            None,
            poses,
            K,
            use_mask=True,
            base_dir=str(tmp_path / "b2"),
            rgbs=rgbs,
            depths=depths_valid,
            masks=masks_zero,
        )


def test_t2_f1_nerf_helpers_preprocess_rejects_mismatched_shapes():
    fp_dir = os.path.join(ROOT, "FoundationPose")
    bsdf_dir = os.path.join(fp_dir, "bundlesdf")
    for p in (fp_dir, bsdf_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from bundlesdf.nerf_helpers import preprocess_data

    rgbs = np.zeros((3, 48, 64, 3), dtype=np.uint8)
    depths_bad = np.full((2, 48, 64), 0.5, dtype=np.float32)
    masks = np.ones((3, 48, 64), dtype=np.uint8)
    poses = np.tile(np.eye(4), (3, 1, 1))
    with pytest.raises(Exception):
        preprocess_data(
            rgbs, depths_bad, masks, normal_maps=None, poses=poses, sc_factor=1.0, translation=np.zeros(3)
        )


def test_t2_f1_run_neural_object_field_rejects_empty_inputs(tmp_path):
    fp_dir = os.path.join(ROOT, "FoundationPose")
    bsdf_dir = os.path.join(fp_dir, "bundlesdf")
    for p in (fp_dir, bsdf_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from bundlesdf.run_nerf import run_neural_object_field

    with open(os.path.join(bsdf_dir, "config_ycbv.yml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    K = np.eye(3)
    with pytest.raises(Exception):
        run_neural_object_field(
            cfg,
            K,
            np.empty((0, 48, 64, 3), dtype=np.uint8),
            np.empty((0, 48, 64), dtype=np.float32),
            np.empty((0, 48, 64), dtype=np.uint8),
            np.empty((0, 4, 4), dtype=np.float64),
            save_dir=str(tmp_path / "empty_nom"),
        )


def test_t2_f1_offscreen_renderer_close_idempotent():
    code = """
import os, sys, numpy as np
os.environ['PYOPENGL_PLATFORM'] = 'egl'
sys.path.insert(0, 'FoundationPose')
from offscreen_renderer import ModelRendererOffscreen
K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
r = ModelRendererOffscreen(K, 48, 64)
r.close()
r.close()
print("CLOSE_IDEMPOTENT_OK")
"""
    proc = run_python_code(code, extra_env={"PYOPENGL_PLATFORM": "egl"}, timeout=60)
    assert proc.returncode == 0 and "CLOSE_IDEMPOTENT_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@GPU_SKIP
def test_t2_f1_gpu_run_neural_object_field_extreme_downscale_ratio(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=12, H=120, W=160)
    fp_dir = os.path.join(ROOT, "FoundationPose")
    bsdf_dir = os.path.join(fp_dir, "bundlesdf")
    for p in (fp_dir, bsdf_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from bundlesdf.run_nerf import run_neural_object_field

    with open(os.path.join(bsdf_dir, "config_ycbv.yml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["n_step"] = 20
    cfg["down_scale_ratio"] = 4
    cfg["mesh_resolution"] = 0.01

    mesh = run_neural_object_field(
        cfg=cfg,
        K=synth["K"],
        rgbs=synth["rgbs"],
        depths=synth["depths_m"],
        masks=(synth["masks"] > 0),
        cam_in_obs=synth["gt_cam_in_obs"],
        save_dir=str(tmp_path / "nom_down4"),
    )
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) > 0 and len(mesh.faces) > 0
    assert np.all(np.isfinite(mesh.vertices))


# =============================================================================
# F2: Unposed Onboarding Pose Frontend Boundaries (6 tests)
# =============================================================================


def test_t2_f2_estimate_onboarding_poses_insufficient_frames_raises(tmp_path):
    from model_free.reconstructor import estimate_onboarding_poses
    from model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=2, H=120, W=160)
    cfg = OnboardingConfig(num_keyframes=4, sample_stride=1, min_mask_pixels=50)

    # 0 frames
    with pytest.raises((ValueError, RuntimeError)):
        estimate_onboarding_poses(
            synth["rgbs"][:0], synth["depths_m"][:0], synth["masks"][:0], synth["K"], cfg
        )
    # 1 frame (< 2 minimum)
    with pytest.raises((ValueError, RuntimeError)):
        estimate_onboarding_poses(
            synth["rgbs"][:1], synth["depths_m"][:1], synth["masks"][:1], synth["K"], cfg
        )


def test_t2_f2_estimate_onboarding_poses_all_zero_depth_raises(tmp_path):
    from model_free.reconstructor import estimate_onboarding_poses
    from model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=8, H=120, W=160)
    zero_depths = np.zeros_like(synth["depths_m"])
    cfg = OnboardingConfig(num_keyframes=6, sample_stride=1, min_mask_pixels=50)

    with pytest.raises((ValueError, RuntimeError)):
        estimate_onboarding_poses(synth["rgbs"], zero_depths, synth["masks"], synth["K"], cfg)


def test_t2_f2_estimate_onboarding_poses_below_min_mask_pixels_filtered(tmp_path):
    from model_free.reconstructor import estimate_onboarding_poses
    from model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)
    tiny_masks = np.zeros_like(synth["masks"])
    tiny_masks[:, 60:62, 80:82] = 255  # 4 pixels < min_mask_pixels=400
    cfg = OnboardingConfig(num_keyframes=4, sample_stride=1, min_mask_pixels=400)

    with pytest.raises((ValueError, RuntimeError)):
        estimate_onboarding_poses(synth["rgbs"], synth["depths_m"], tiny_masks, synth["K"], cfg)


def test_t2_f2_reconstruct_object_mesh_empty_mask_raises(tmp_path):
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)
    empty_masks = np.zeros_like(synth["masks"])
    cfg = OnboardingConfig(num_keyframes=4, sample_stride=1, n_step=10)

    with pytest.raises((ValueError, RuntimeError)):
        reconstruct_object_mesh(synth["rgbs"], synth["depths_m"], empty_masks, synth["K"], cfg=cfg)


def test_t2_f2_medbox_l515_sparse_depth_boundary(tmp_path):
    """medbox_L515 has only 13.59% valid depth inside frame-0 mask; verify graceful handling."""
    from model_free.reconstructor import estimate_onboarding_poses
    from model_free.types import OnboardingConfig

    sb = make_model_free_sandbox(tmp_path, ["medbox_L515"], num_frames=12, include_masks=True)
    rgbs, depths_m, K, _, mask0 = load_sequence_frames(sb / "offline" / "medbox_L515")
    assert mask0 is not None
    # Replicate sparse mask across frames for pure frontend boundary test
    masks = [mask0.copy() for _ in rgbs]
    cfg = OnboardingConfig(num_keyframes=6, sample_stride=2, min_mask_pixels=400)

    try:
        kf_indices, cam_in_obs, _ = estimate_onboarding_poses(rgbs, depths_m, masks, K, cfg)
        assert len(kf_indices) >= 2
        assert cam_in_obs.shape == (len(kf_indices), 4, 4)
        assert np.all(np.isfinite(cam_in_obs))
    except (ValueError, RuntimeError) as exc:
        # Clear domain error when valid depth points are insufficient is acceptable;
        # unhandled ZeroDivisionError / NaN crash is NOT.
        assert len(str(exc)) > 0


def test_t2_f2_onboarding_config_invalid_parameters(tmp_path):
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)
    for bad_cfg in (
        OnboardingConfig(n_step=0),
        OnboardingConfig(mesh_resolution=-0.01),
        OnboardingConfig(num_keyframes=1),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            reconstruct_object_mesh(
                synth["rgbs"], synth["depths_m"], synth["masks"], synth["K"], cfg=bad_cfg
            )


# =============================================================================
# F3: Model-Free Segmentation & Sequence Validation Boundaries (6 tests)
# =============================================================================


def test_t2_f3_prompt_spec_invalid_mode_or_missing_fields():
    from model_free.segmentor import Sam2PromptSegmentor
    from model_free.types import PromptSpec

    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    bad_specs = [
        PromptSpec(mode="unknown_mode"),  # type: ignore[arg-type]
        PromptSpec(mode="bbox", bbox_xyxy=None),
        PromptSpec(
            mode="points",
            points_xy=np.array([[10.0, 10.0], [20.0, 20.0]], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),  # length mismatch
        ),
        PromptSpec(mode="mask", mask=None),
    ]
    # Validate either at PromptSpec construction or inside segment()/validator without needing GPU
    seg = Sam2PromptSegmentor.__new__(Sam2PromptSegmentor)
    seg._predictor = object()
    for spec in bad_specs:
        with pytest.raises((ValueError, TypeError, AssertionError)):
            # If PromptSpec itself doesn't raise in __post_init__, calling segment/validate must
            seg.segment(rgb, spec)


def test_t2_f3_check_sequence_dir_missing_mesh_fails_model_based_passes_model_free(tmp_path):
    from utils.pose_utils import check_sequence_dir

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=4, include_masks=True, include_mesh=False)
    seq_dir = sb / "offline" / "teabox_D435"
    assert not (seq_dir / "mesh").exists()

    with pytest.raises(FileNotFoundError):
        check_sequence_dir(str(seq_dir), require_mesh=True)
    assert check_sequence_dir(str(seq_dir), require_mesh=False) == 4


def test_t2_f3_check_sequence_dir_missing_mask_fails_when_required_passes_when_optional(tmp_path):
    from utils.pose_utils import check_sequence_dir

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=4, include_masks=False, include_mesh=False)
    seq_dir = sb / "offline" / "teabox_D435"
    assert not (seq_dir / "masks").exists()

    with pytest.raises(FileNotFoundError):
        check_sequence_dir(str(seq_dir), require_mesh=False, require_mask=True)
    assert check_sequence_dir(str(seq_dir), require_mesh=False, require_mask=False) == 4


@GPU_SKIP
def test_t2_f3_gpu_sam2_out_of_bounds_and_inverted_bbox(tmp_path):
    from model_free.segmentor import Sam2PromptSegmentor
    from model_free.types import PromptSpec

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=1, include_masks=False)
    rgbs, _, _, _, _ = load_sequence_frames(sb / "offline" / "teabox_D435")

    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        # Inverted bbox (x1 > x2, y1 > y2) must raise ValueError cleanly
        with pytest.raises((ValueError, RuntimeError)):
            seg.segment(rgbs[0], PromptSpec(mode="bbox", bbox_xyxy=(300.0, 400.0, 100.0, 200.0)))

        # Completely off-screen negative bbox
        with pytest.raises((ValueError, RuntimeError)):
            seg.segment(rgbs[0], PromptSpec(mode="bbox", bbox_xyxy=(-100.0, -100.0, -10.0, -10.0)))
    finally:
        seg.cleanup()


@GPU_SKIP
def test_t2_f3_gpu_propagate_masks_cutie_empty_initial_mask(tmp_path):
    from model_free.segmentor import propagate_masks_cutie

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=4, include_masks=False)
    rgbs, _, _, _, _ = load_sequence_frames(sb / "offline" / "teabox_D435")
    empty_mask = np.zeros(rgbs[0].shape[:2], dtype=np.uint8)

    with pytest.raises((ValueError, RuntimeError)):
        propagate_masks_cutie(rgbs, empty_mask)


def test_t2_f3_sam2_prompt_segmentor_mismatched_rgb_shape_or_dtype():
    from model_free.segmentor import Sam2PromptSegmentor
    from model_free.types import PromptSpec

    seg = Sam2PromptSegmentor.__new__(Sam2PromptSegmentor)
    seg._predictor = object()
    prompt = PromptSpec(mode="bbox", bbox_xyxy=(5.0, 5.0, 20.0, 20.0))

    # 2D grayscale image instead of (H, W, 3) RGB
    with pytest.raises((ValueError, TypeError, AssertionError)):
        seg.segment(np.zeros((64, 64), dtype=np.uint8), prompt)

    # Empty image
    with pytest.raises((ValueError, TypeError, AssertionError)):
        seg.segment(np.zeros((0, 0, 3), dtype=np.uint8), prompt)


# =============================================================================
# F4: Offline Pipeline Model-Free Boundaries (6 tests)
# =============================================================================


def test_t2_f4_run_offline_invalid_mode_cli_fails(tmp_path):
    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=2, include_masks=True)
    proc = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "bogus_mode",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=30,
    )
    assert proc.returncode != 0


def test_t2_f4_run_offline_model_free_missing_prompt_and_missing_mask_fails(tmp_path):
    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=4, include_masks=False)
    assert not (sb / "offline" / "teabox_D435" / "masks").exists()
    assert not (sb / "offline" / "teabox_D435" / "mesh").exists()

    proc = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-free",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=60,
    )
    assert proc.returncode != 0


def test_t2_f4_run_offline_model_based_missing_mesh_fails(tmp_path):
    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=4, include_masks=True, include_mesh=False)
    assert not (sb / "offline" / "teabox_D435" / "mesh").exists()

    proc = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-based",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=60,
    )
    assert proc.returncode != 0


def test_t2_f4_run_offline_malformed_prompt_bbox_and_points_cli(tmp_path):
    help_txt = get_cli_help("src/run_offline.py")
    bbox_flag = choose_cli_flag(help_txt, "--prompt_bbox", "--prompt-bbox")
    pts_flag = choose_cli_flag(help_txt, "--prompt_points", "--prompt-points")

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=4, include_masks=False)

    proc_bbox = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-free",
            bbox_flag, "10,20,30",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=60,
    )
    assert proc_bbox.returncode != 0

    proc_pts = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-free",
            pts_flag, "not_a_point",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=60,
    )
    assert proc_pts.returncode != 0


def test_t2_f4_run_offline_nonexistent_mask_path_fails(tmp_path):
    help_txt = get_cli_help("src/run_offline.py")
    mask_flag = choose_cli_flag(help_txt, "--mask_path", "--mask-path")

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=4, include_masks=False)
    proc = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-free",
            mask_flag, str(tmp_path / "does_not_exist.png"),
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=60,
    )
    assert proc.returncode != 0


def test_t2_f4_run_offline_multi_invalid_mode_and_missing_mesh_in_model_based(tmp_path):
    sb = make_model_free_sandbox(
        tmp_path, ["teabox_D435", "medbox_D435"], num_frames=4, include_masks=True, include_mesh=False
    )
    proc_bad = run_cli(
        [
            str(sb / "src" / "run_offline_multi.py"),
            "--testcases", "teabox_D435,medbox_D435",
            "--mode", "invalid_mode",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=60,
    )
    assert proc_bad.returncode != 0

    proc_mb = run_cli(
        [
            str(sb / "src" / "run_offline_multi.py"),
            "--testcases", "teabox_D435,medbox_D435",
            "--mode", "model-based",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=60,
    )
    assert proc_mb.returncode != 0


# =============================================================================
# F5: Realtime / Online & Hardware Boundaries (6 tests)
# =============================================================================


def test_t2_f5_run_online_invalid_mode_cli_fails():
    proc = run_cli(
        [os.path.join(ROOT, "src", "run_online.py"), "--mode", "invalid_mode"],
        cwd=ROOT,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=30,
    )
    assert proc.returncode != 0


def test_t2_f5_online_backend_invalid_mode_raises(tmp_path):
    from online.backend import OnlineConfig, OnlinePoseBackend
    from online.camera import OfflineReplaySource
    from test_online_cpu import _FakeCNOSService, _FakeModelPool, _make_synthetic_replay

    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(
        source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool()
    )
    with pytest.raises((ValueError, RuntimeError)):
        backend.set_mode("unknown-mode")


def test_t2_f5_online_backend_finish_onboarding_without_frames_fails(tmp_path):
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource
    from test_online_cpu import _FakeCNOSService, _FakeModelPool, _make_synthetic_replay, _wait_until

    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(
        source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool()
    )
    backend.start()
    try:
        assert _wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.set_mode("model-free")
        backend.start_onboarding()
        # Finish immediately with 0 collected frames -> must reject cleanly
        raised = False
        try:
            backend.finish_onboarding_and_reconstruct()
        except (ValueError, RuntimeError):
            raised = True
        if not raised:
            assert _wait_until(lambda: backend.state == OnlineState.ERROR, timeout_s=3.0)
    finally:
        backend.stop(wait=True)


def test_t2_f5_online_backend_segment_prompt_before_start_or_wrong_mode(tmp_path):
    from model_free.types import PromptSpec
    from online.backend import OnlineConfig, OnlinePoseBackend
    from online.camera import OfflineReplaySource
    from test_online_cpu import _FakeCNOSService, _FakeModelPool, _make_synthetic_replay

    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(
        source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool()
    )
    prompt = PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 50.0))
    # Default mode is model-based and backend is STOPPED -> segment_prompt must guard cleanly
    with pytest.raises((ValueError, RuntimeError)):
        backend.segment_prompt(prompt)


def test_t2_f5_realsense_source_and_run_realsense_invalid_params(tmp_path):
    pytest.importorskip("pyrealsense2")
    from online.camera import RealSenseSource
    from run_realsense import capture_realsense

    with pytest.raises(ValueError):
        RealSenseSource(width=0, height=480, fps=30)
    with pytest.raises(ValueError):
        RealSenseSource(width=640, height=480, fps=0)

    out_dir = tmp_path / "bad_cap"
    with pytest.raises(ValueError):
        capture_realsense(str(out_dir), width=-640, height=480, fps=30, show_vis=False)
    assert not out_dir.exists()

    proc = run_cli([os.path.join(ROOT, "src", "run_realsense.py")], cwd=ROOT, timeout=30)
    assert proc.returncode != 0


def test_t2_f5_offline_replay_source_missing_dir_or_empty_rgb(tmp_path):
    from online.camera import OfflineReplaySource

    with pytest.raises((FileNotFoundError, ValueError)):
        src = OfflineReplaySource(str(tmp_path / "missing_seq"))
        src.start()

    empty_seq = tmp_path / "empty_seq"
    (empty_seq / "rgb").mkdir(parents=True)
    (empty_seq / "depth").mkdir()
    np.savetxt(str(empty_seq / "cam_K.txt"), np.eye(3))
    np.savetxt(str(empty_seq / "depth_scale.txt"), [0.001])
    with pytest.raises((FileNotFoundError, ValueError)):
        src = OfflineReplaySource(str(empty_seq))
        src.start()


# =============================================================================
# F6: Verifier Negative Sensitivity & Regression Guards (6 tests)
# =============================================================================


def test_t2_f6_verifier_rejects_perturbed_translation_15cm(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)
    bad_poses = synth["gt_ob_in_cam"].copy()
    bad_poses[:, 0, 3] += 0.15  # 15 cm X shift

    res = verify_model_free_geometry(
        synth["ref_mesh"],
        bad_poses,
        synth["K"],
        synth["depths_m"],
        obs_masks={i: (synth["masks"][i] > 0) for i in range(6)},
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res.passed and len(res.failures) > 0


def test_t2_f6_verifier_rejects_perturbed_rotation_45deg(tmp_path):
    from scipy.spatial.transform import Rotation

    synth = make_synthetic_rgbd_orbit(
        tmp_path, n_frames=6, H=120, W=160, box_extents=(0.16, 0.06, 0.05)
    )
    bad_poses = synth["gt_ob_in_cam"].copy()
    R_err = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    for i in range(len(bad_poses)):
        bad_poses[i, :3, :3] = bad_poses[i, :3, :3] @ R_err

    res = verify_model_free_geometry(
        synth["ref_mesh"],
        bad_poses,
        synth["K"],
        synth["depths_m"],
        obs_masks={i: (synth["masks"][i] > 0) for i in range(6)},
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res.passed and len(res.failures) > 0


def test_t2_f6_verifier_rejects_wrong_scale_mesh_0_5x_and_1000x(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)
    obs_masks = {i: (synth["masks"][i] > 0) for i in range(6)}

    half_mesh = synth["ref_mesh"].copy()
    half_mesh.apply_scale(0.5)
    res_half = verify_model_free_geometry(
        half_mesh,
        synth["gt_ob_in_cam"],
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_half.passed

    mm_mesh = synth["ref_mesh"].copy()
    mm_mesh.apply_scale(1000.0)
    res_mm = verify_model_free_geometry(
        mm_mesh,
        synth["gt_ob_in_cam"],
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_mm.passed


def test_t2_f6_verifier_rejects_opengl_axis_flip_and_inverted_pose(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)
    obs_masks = {i: (synth["masks"][i] > 0) for i in range(6)}

    gl_flip = np.diag([1.0, -1.0, -1.0, 1.0])
    flipped_poses = np.array([gl_flip @ p for p in synth["gt_ob_in_cam"]])
    res_flip = verify_model_free_geometry(
        synth["ref_mesh"],
        flipped_poses,
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_flip.passed

    inv_poses = synth["gt_cam_in_obs"].copy()  # cam_in_ob passed instead of ob_in_cam
    res_inv = verify_model_free_geometry(
        synth["ref_mesh"],
        inv_poses,
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_inv.passed


def test_t2_f6_verifier_rejects_empty_or_nan_mesh_and_low_valid_pose_ratio(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)
    obs_masks = {i: (synth["masks"][i] > 0) for i in range(6)}

    empty_mesh = trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=int))
    with pytest.raises(AssertionError):
        verify_model_free_geometry(
            empty_mesh, synth["gt_ob_in_cam"], synth["K"], synth["depths_m"], use_gpu_render=False
        )

    nan_mesh = synth["ref_mesh"].copy()
    nan_mesh.vertices[0, 0] = np.nan
    with pytest.raises(AssertionError):
        verify_model_free_geometry(
            nan_mesh, synth["gt_ob_in_cam"], synth["K"], synth["depths_m"], use_gpu_render=False
        )

    mostly_nan_poses = synth["gt_ob_in_cam"].copy()
    mostly_nan_poses[1:] = np.nan  # 1/6 = 16.7% valid < 80%
    res_low = verify_model_free_geometry(
        synth["ref_mesh"],
        mostly_nan_poses,
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_low.passed


def test_t2_f6_fake_object_track_obj_mask_compat_guard(tmp_path):
    """Verify OnlinePoseBackend preserves compatibility with legacy 6-arg ObjectTrack.track fakes."""
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource
    from test_online_cpu import (
        _FakeCNOSService,
        _FakeModelPool,
        _make_box_obj,
        _make_synthetic_replay,
        _wait_until,
    )

    obj_dir = tmp_path / "objects"
    _make_box_obj(str(obj_dir / "medbox" / "mesh" / "mesh.obj"))
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=True)

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(obj_dir),
        cache_dir=str(tmp_path / "cache"),
        auto_resume_replay_on_track=False,
    )
    pool = _FakeModelPool()
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=pool)
    backend.start()
    try:
        assert _wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.load_object("medbox")
        assert _wait_until(lambda: backend.state == OnlineState.READY)
        backend.request_segment(auto_track=False)
        assert _wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_pose()
        assert _wait_until(lambda: backend.state == OnlineState.TRACKING)
        backend.step_replay()
        assert _wait_until(lambda: backend.get_telemetry().pose is not None)
        assert backend.state == OnlineState.TRACKING
    finally:
        backend.stop(wait=True)


def test_t2_f6_verifier_rejects_flat_planar_and_zero_thickness_mesh(tmp_path):
    from scipy.spatial.transform import Rotation

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)
    obs_masks = {i: (synth["masks"][i] > 0) for i in range(6)}

    # 0.2 mm thin slab placed at front surface (meets min_verts/faces >= 100)
    thin_mesh, _ = _subdivided_textured_box(extents=(0.10, 0.08, 0.0002), subdiv=5)
    thin_mesh.vertices[:, 2] += 0.03
    res_thin = verify_model_free_geometry(
        thin_mesh,
        synth["gt_ob_in_cam"],
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_thin.passed and any("planar" in f or "extent" in f for f in res_thin.failures)

    # Zero-thickness 2D plane
    zero_mesh, _ = _subdivided_textured_box(extents=(0.10, 0.08, 0.0), subdiv=5)
    zero_mesh.vertices[:, 2] += 0.03
    res_zero = verify_model_free_geometry(
        zero_mesh,
        synth["gt_ob_in_cam"],
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_zero.passed and any("planar" in f or "extent" in f for f in res_zero.failures)

    # Tilted 45 deg thin slab so AABB min extent looks thick, caught by PCA minor extent
    T_tilt = np.eye(4, dtype=np.float64)
    T_tilt[:3, :3] = Rotation.from_euler("x", 45.0, degrees=True).as_matrix()
    rot_slab = thin_mesh.copy()
    rot_slab.apply_transform(T_tilt)
    rot_poses = np.array([p @ np.linalg.inv(T_tilt) for p in synth["gt_ob_in_cam"]])
    res_rot = verify_model_free_geometry(
        rot_slab,
        rot_poses,
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_rot.passed and any("planar" in f or "extent" in f for f in res_rot.failures)


def test_t2_f6_verifier_rejects_nan_frame0_pose_even_with_high_valid_ratio(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=10, H=120, W=160)
    obs_masks = {i: (synth["masks"][i] > 0) for i in range(10)}
    poses = synth["gt_ob_in_cam"].copy()
    poses[0] = np.nan  # 90% valid >= 80% threshold

    res_default = verify_model_free_geometry(
        synth["ref_mesh"],
        poses,
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        eval_indices=None,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_default.passed and any("frame0" in f for f in res_default.failures)

    res_skip0 = verify_model_free_geometry(
        synth["ref_mesh"],
        poses,
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        eval_indices=[1, 2, 3],
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_skip0.passed and any("frame0" in f for f in res_skip0.failures)


def test_t2_f6_verifier_rejects_invalid_or_corrupted_bboxes_with_obs_masks(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)
    obs_masks = {i: (synth["masks"][i] > 0) for i in range(6)}

    # LOST_BBOX = [-1, -1, 0, 0] must fail even when obs_masks are provided
    lost_bboxes = np.tile(np.array([-1, -1, 0, 0], dtype=np.int64), (6, 1))
    res_lost = verify_model_free_geometry(
        synth["ref_mesh"],
        synth["gt_ob_in_cam"],
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        bboxes_xywh=lost_bboxes,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_lost.passed and any("bbox_2d" in f for f in res_lost.failures)

    # Wrong xyxy format passed where xywh is expected
    xyxy_bboxes = np.asarray([mask_to_tight_xyxy(m) for m in synth["masks"]], dtype=np.float64)
    res_xyxy = verify_model_free_geometry(
        synth["ref_mesh"],
        synth["gt_ob_in_cam"],
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        bboxes_xywh=xyxy_bboxes,
        use_gpu_render=False,
        raise_on_fail=False,
    )
    assert not res_xyxy.passed and any("bbox_2d" in f for f in res_xyxy.failures)
