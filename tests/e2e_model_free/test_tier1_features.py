"""Tier 1 Feature Coverage tests (F1–F6, >= 5 tests per feature, >= 30 total).

All M1–M4 symbols (``model_free.*``, new CLI flags, etc.) are imported or invoked lazily
inside test bodies so ``pytest --collect-only`` succeeds cleanly during parallel work.
"""
from __future__ import annotations

import ast
import glob
import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh
import yaml

from e2e_helpers import MockCutie, MockFoundationPose, MockScorer
from e2e_model_free.conftest import (
    ASSETS_DIR,
    GPU_SKIP,
    OFFLINE_DIR,
    OFFLINE_PROMPTS,
    REALSENSE_SKIP,
    ROOT,
    SAM2_CFG,
    SAM2_CKPT,
    SRC_DIR,
    choose_cli_flag,
    compute_mask_iou,
    get_cli_help,
    load_sequence_frames,
    make_model_free_sandbox,
    make_synthetic_rgbd_orbit,
    run_cli,
    run_python_code,
    verify_model_free_geometry,
)


# =============================================================================
# F1: FoundationPose NOM Completeness & Bug Fixes (6 tests)
# =============================================================================


def test_t1_f1_offscreen_renderer_sets_egl_without_display():
    code = """
import os, sys
sys.path.insert(0, 'FoundationPose')
import offscreen_renderer
assert os.environ.get('PYOPENGL_PLATFORM') == 'egl', (
    f"Expected PYOPENGL_PLATFORM='egl', got {os.environ.get('PYOPENGL_PLATFORM')!r}"
)
import numpy as np, trimesh
K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
r = offscreen_renderer.ModelRendererOffscreen(K, 48, 64)
pose = np.eye(4); pose[2, 3] = 0.4
color, depth = r.render(trimesh.creation.box([0.1, 0.1, 0.1]), pose)
r.close()
assert color.shape == (48, 64, 3) and depth.shape == (48, 64)
assert float(depth.max()) > 0.1
print("OFFSCREEN_EGL_OK")
"""
    proc = run_python_code(
        code,
        unset_env=("DISPLAY", "PYOPENGL_PLATFORM"),
        timeout=60,
    )
    assert proc.returncode == 0 and "OFFSCREEN_EGL_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_t1_f1_bundlesdf_standalone_import_without_sys_path_hack():
    code = """
import sys
# Import via FoundationPose package path only (without adding bundlesdf/ directly)
sys.path.insert(0, 'FoundationPose')
from bundlesdf.run_nerf import run_neural_object_field
assert callable(run_neural_object_field)
print("BUNDLESDF_IMPORT_OK")
"""
    proc = run_python_code(
        code,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=60,
    )
    assert proc.returncode == 0 and "BUNDLESDF_IMPORT_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_t1_f1_run_neural_object_field_default_save_dir_not_hardcoded_bowen():
    fp_dir = os.path.join(ROOT, "FoundationPose")
    bsdf_dir = os.path.join(fp_dir, "bundlesdf")
    for p in (fp_dir, bsdf_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    from bundlesdf.run_nerf import run_neural_object_field

    sig = inspect.signature(run_neural_object_field)
    save_default = sig.parameters["save_dir"].default
    assert save_default is None or (
        isinstance(save_default, str) and "/home/bowen" not in save_default
    ), f"Hardcoded personal path remains in save_dir default: {save_default!r}"


def test_t1_f1_extract_mesh_none_guard(tmp_path):
    code = f"""
import sys, numpy as np, yaml
sys.path.insert(0, 'FoundationPose')
sys.path.insert(0, 'FoundationPose/bundlesdf')
import bundlesdf.run_nerf as rn

# Stub NerfRunner so extract_mesh returns None without requiring GPU NeRF training
class _DummyNerf:
    def __init__(self, *args, **kwargs):
        self.cfg = args[0] if args else kwargs.get('cfg', {{}})
        self.models = {{'pose_array': None}}
    def train(self):
        pass
    def extract_mesh(self, *args, **kwargs):
        return None
    def mesh_texture_from_train_images(self, mesh, *args, **kwargs):
        # Should NOT be called with mesh=None
        return mesh.merge_vertices()

rn.NerfRunner = _DummyNerf
rn.compute_scene_bounds = lambda *a, **kw: (1.0, np.zeros(3), None, None)
rn.preprocess_data = lambda rgbs, depths, masks, **kw: (rgbs, depths, masks, None, np.zeros((len(rgbs), 4, 4)))
class _DummyO3D:
    class io:
        @staticmethod
        def write_point_cloud(*a, **kw):
            pass
rn.o3d = _DummyO3D

with open('FoundationPose/bundlesdf/config_ycbv.yml', 'r') as f:
    cfg = yaml.safe_load(f)
K = np.eye(3); K[0,0] = K[1,1] = 200.0; K[0,2] = 32.0; K[1,2] = 24.0
rgbs = np.zeros((3, 48, 64, 3), dtype=np.uint8)
depths = np.full((3, 48, 64), 0.5, dtype=np.float32)
masks = np.ones((3, 48, 64), dtype=np.uint8)
cam_in_obs = np.tile(np.eye(4), (3, 1, 1))
try:
    res = rn.run_neural_object_field(cfg, K, rgbs, depths, masks, cam_in_obs, save_dir={str(tmp_path / "nom_none")!r})
    # Either returns None cleanly or raises RuntimeError/ValueError, NEVER AttributeError on None
    assert res is None
    print("NONE_GUARD_RETURNED_NONE")
except (RuntimeError, ValueError) as e:
    print("NONE_GUARD_RAISED_DOMAIN:", type(e).__name__)
"""
    proc = run_python_code(
        code,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=60,
    )
    assert proc.returncode == 0 and (
        "NONE_GUARD_RETURNED_NONE" in proc.stdout or "NONE_GUARD_RAISED_DOMAIN:" in proc.stdout
    ), f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


@GPU_SKIP
def test_t1_f1_gpu_downscale_ratio_texture_extraction(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=12, H=120, W=160)
    fp_dir = os.path.join(ROOT, "FoundationPose")
    bsdf_dir = os.path.join(fp_dir, "bundlesdf")
    for p in (fp_dir, bsdf_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from bundlesdf.run_nerf import run_neural_object_field

    with open(os.path.join(bsdf_dir, "config_ycbv.yml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["n_step"] = 25
    cfg["down_scale_ratio"] = 2
    cfg["mesh_resolution"] = 0.008

    mesh = run_neural_object_field(
        cfg=cfg,
        K=synth["K"],
        rgbs=synth["rgbs"],
        depths=synth["depths_m"],
        masks=(synth["masks"] > 0),
        cam_in_obs=synth["gt_cam_in_obs"],
        save_dir=str(tmp_path / "nom_downscale2"),
    )
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) >= 100 and len(mesh.faces) >= 100
    assert np.all(np.isfinite(mesh.vertices))


@GPU_SKIP
def test_t1_f1_gpu_run_neural_object_field_metric_reconstruction(tmp_path):
    synth = make_synthetic_rgbd_orbit(
        tmp_path, n_frames=16, H=120, W=160, box_extents=(0.12, 0.09, 0.07)
    )
    fp_dir = os.path.join(ROOT, "FoundationPose")
    bsdf_dir = os.path.join(fp_dir, "bundlesdf")
    for p in (fp_dir, bsdf_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from bundlesdf.run_nerf import run_neural_object_field

    with open(os.path.join(bsdf_dir, "config_ycbv.yml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["n_step"] = 60
    cfg["down_scale_ratio"] = 1
    cfg["mesh_resolution"] = 0.006

    mesh = run_neural_object_field(
        cfg=cfg,
        K=synth["K"],
        rgbs=synth["rgbs"],
        depths=synth["depths_m"],
        masks=(synth["masks"] > 0),
        cam_in_obs=synth["gt_cam_in_obs"],
        save_dir=str(tmp_path / "nom_metric"),
    )
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) >= 100 and len(mesh.faces) >= 100
    assert np.all(np.isfinite(mesh.vertices))
    max_ext = float(max(mesh.extents))
    assert 0.06 <= max_ext <= 0.25, f"Unexpected metric extent {mesh.extents}"


# =============================================================================
# F2: Unposed RGB-D Onboarding Pose Frontend (6 tests)
# =============================================================================


def test_t1_f2_types_contract_dataclasses():
    from model_free.types import OnboardingConfig, PromptSpec, ReconstructionResult

    p_bbox = PromptSpec(mode="bbox", bbox_xyxy=(10.0, 20.0, 100.0, 150.0))
    assert p_bbox.mode == "bbox" and p_bbox.bbox_xyxy == (10.0, 20.0, 100.0, 150.0)

    pts = np.array([[50.0, 60.0], [10.0, 10.0]], dtype=np.float32)
    lbls = np.array([1, 0], dtype=np.int32)
    p_pts = PromptSpec(mode="points", points_xy=pts, point_labels=lbls)
    assert p_pts.points_xy.shape == (2, 2) and p_pts.point_labels.shape == (2,)

    m = np.zeros((32, 32), dtype=np.uint8)
    m[8:24, 8:24] = 255
    p_mask = PromptSpec(mode="mask", mask=m)
    assert p_mask.mask.shape == (32, 32)

    cfg = OnboardingConfig()
    assert cfg.max_onboarding_frames == 60
    assert cfg.sample_stride == 1
    assert cfg.num_keyframes == 36
    assert cfg.min_rot_deg == pytest.approx(5.0)
    assert cfg.min_trans_m == pytest.approx(0.02)
    assert cfg.min_mask_pixels == 400
    assert cfg.n_step == 800
    assert cfg.mesh_resolution == pytest.approx(0.003)
    assert cfg.save_dir is None

    box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    res = ReconstructionResult(
        mesh=box,
        mesh_path=None,
        cam_in_obs=np.eye(4)[None],
        keyframe_indices=[0],
        metrics={"n_verts": len(box.vertices)},
    )
    assert res.cam_in_obs.shape == (1, 4, 4) and res.keyframe_indices == [0]


def test_t1_f2_package_exports_and_lazy_imports():
    code = """
import sys
sys.path.insert(0, 'src')
import model_free
from model_free import PromptSpec, OnboardingConfig, ReconstructionResult
for mod in ('cnosv2', 'sam2', 'dinov3'):
    assert mod not in sys.modules, f"{mod} eagerly imported by model_free"
print("MODEL_FREE_PKG_OK")
"""
    proc = run_python_code(code, timeout=30)
    assert proc.returncode == 0 and "MODEL_FREE_PKG_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_t1_f2_estimate_onboarding_poses_synthetic_orbit(tmp_path):
    from model_free.reconstructor import estimate_onboarding_poses
    from model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=12, H=120, W=160)
    cfg = OnboardingConfig(
        num_keyframes=8,
        sample_stride=1,
        min_mask_pixels=100,
        min_rot_deg=3.0,
        min_trans_m=0.005,
    )
    kf_indices, cam_in_obs, metrics = estimate_onboarding_poses(
        synth["rgbs"], synth["depths_m"], synth["masks"], synth["K"], cfg
    )
    assert isinstance(kf_indices, list) and len(kf_indices) >= 2
    assert cam_in_obs.shape == (len(kf_indices), 4, 4)
    assert np.all(np.isfinite(cam_in_obs))
    for i in range(len(kf_indices)):
        R = cam_in_obs[i, :3, :3]
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-2
        assert np.linalg.norm(R.T @ R - np.eye(3)) < 1e-2
    assert isinstance(metrics, dict)


def test_t1_f2_keyframe_selection_respects_diversity_and_budget(tmp_path):
    from model_free.reconstructor import estimate_onboarding_poses
    from model_free.types import OnboardingConfig

    # Frames 1,2,3 are identical to frame 0 (static camera); remaining frames orbit
    synth = make_synthetic_rgbd_orbit(
        tmp_path, n_frames=14, H=120, W=160, static_indices=(1, 2, 3)
    )
    cfg = OnboardingConfig(
        num_keyframes=6,
        sample_stride=1,
        min_mask_pixels=100,
        min_rot_deg=8.0,
        min_trans_m=0.02,
    )
    kf_indices, cam_in_obs, _ = estimate_onboarding_poses(
        synth["rgbs"], synth["depths_m"], synth["masks"], synth["K"], cfg
    )
    assert 2 <= len(kf_indices) <= 6
    assert len(set(kf_indices)) == len(kf_indices)
    assert cam_in_obs.shape[0] == len(kf_indices)
    # Static duplicates should not dominate the selected budget
    static_chosen = sum(1 for idx in kf_indices if idx in (1, 2, 3))
    assert static_chosen <= 1, f"Duplicate static frames selected: {kf_indices}"


@GPU_SKIP
def test_t1_f2_gpu_reconstruct_object_mesh_outputs_textured_obj(tmp_path):
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.types import OnboardingConfig, ReconstructionResult

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=16, H=120, W=160)
    save_dir = tmp_path / "recon_out"
    cfg = OnboardingConfig(
        num_keyframes=12,
        sample_stride=1,
        min_mask_pixels=100,
        n_step=50,
        mesh_resolution=0.006,
        save_dir=str(save_dir),
    )
    result = reconstruct_object_mesh(
        synth["rgbs"],
        synth["depths_m"],
        synth["masks"],
        synth["K"],
        cam_in_obs=synth["gt_cam_in_obs"],
        cfg=cfg,
    )
    assert isinstance(result, ReconstructionResult)
    assert isinstance(result.mesh, trimesh.Trimesh)
    assert len(result.mesh.vertices) >= 100 and len(result.mesh.faces) >= 100
    assert result.mesh_path is not None and Path(result.mesh_path).is_file()
    assert Path(result.mesh_path).name == "model.obj"
    assert (save_dir / "model.obj").is_file()
    assert 0.02 <= max(result.mesh.extents) <= 1.5
    assert isinstance(result.metrics, dict) and len(result.metrics) > 0


@GPU_SKIP
def test_t1_f2_gpu_reconstruct_object_mesh_teabox_subset(tmp_path):
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.segmentor import Sam2PromptSegmentor, propagate_masks_cutie
    from model_free.types import OnboardingConfig, PromptSpec

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=20, include_masks=False)
    seq_dir = sb / "offline" / "teabox_D435"
    assert not (seq_dir / "mesh").exists()

    rgbs, depths_m, K, _, _ = load_sequence_frames(seq_dir)
    prompt = PromptSpec(mode="bbox", bbox_xyxy=OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"])
    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        mask0 = seg.segment(rgbs[0], prompt)
    finally:
        seg.cleanup()
    masks = propagate_masks_cutie(rgbs, mask0)

    out_dir = tmp_path / "teabox_recon"
    cfg = OnboardingConfig(
        max_onboarding_frames=20,
        sample_stride=2,
        num_keyframes=10,
        n_step=80,
        mesh_resolution=0.005,
        save_dir=str(out_dir),
    )
    res = reconstruct_object_mesh(rgbs, depths_m, masks, K, cfg=cfg)
    assert (out_dir / "model.obj").is_file()
    ob_in_cams = np.linalg.inv(res.cam_in_obs)
    # Check frame 0 reprojection consistency using reconstructed model & onboarding pose
    f0_idx = res.keyframe_indices[0]
    verify_model_free_geometry(
        res.mesh,
        ob_in_cams[0:1],
        K,
        {0: depths_m[f0_idx]},
        obs_masks={0: masks[f0_idx] > 0},
        eval_indices=[0],
        use_gpu_render=True,
    )


# =============================================================================
# F3: Model-Free Segmentation (sam2_repo + Cutie + check_sequence_dir) (6 tests)
# =============================================================================


def test_t1_f3_check_sequence_dir_require_mesh_and_mask_flags(tmp_path):
    from utils.pose_utils import check_sequence_dir

    seq = tmp_path / "seq_no_cad_no_mask"
    (seq / "rgb").mkdir(parents=True)
    (seq / "depth").mkdir()
    for i in range(3):
        cv2.imwrite(str(seq / "rgb" / f"{i:06d}.png"), np.zeros((24, 32, 3), dtype=np.uint8))
        cv2.imwrite(str(seq / "depth" / f"{i:06d}.png"), np.full((24, 32), 500, dtype=np.uint16))
    np.savetxt(str(seq / "cam_K.txt"), np.eye(3))
    np.savetxt(str(seq / "depth_scale.txt"), [0.001])

    count = check_sequence_dir(str(seq), require_mesh=False, require_mask=False)
    assert isinstance(count, int) and count == 3

    # With masks/ added, require_mask=True & require_mesh=False must succeed
    (seq / "masks").mkdir()
    cv2.imwrite(str(seq / "masks" / "000000.png"), np.ones((24, 32), dtype=np.uint8) * 255)
    assert check_sequence_dir(str(seq), require_mesh=False, require_mask=True) == 3


def test_t1_f3_src_lazy_cnosv2_ast_hygiene():
    mf_dir = Path(SRC_DIR) / "model_free"
    assert mf_dir.is_dir(), "src/model_free/ directory must exist"
    py_files = sorted(mf_dir.glob("*.py"))
    assert py_files, "src/model_free/ must contain Python modules"
    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("cnosv2"), f"{p} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("cnosv2"), f"{p} imports {node.module}"


@GPU_SKIP
def test_t1_f3_gpu_sam2_prompt_segmentor_bbox(tmp_path):
    from model_free.segmentor import Sam2PromptSegmentor
    from model_free.types import PromptSpec

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=1, include_masks=False)
    rgbs, _, _, _, _ = load_sequence_frames(sb / "offline" / "teabox_D435")
    obs_mask0 = cv2.imread(
        os.path.join(OFFLINE_DIR, "teabox_D435", "masks", "000000.png"), cv2.IMREAD_GRAYSCALE
    )

    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        mask = seg.segment(
            rgbs[0],
            PromptSpec(mode="bbox", bbox_xyxy=OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]),
        )
    finally:
        seg.cleanup()

    assert mask.shape == rgbs[0].shape[:2]
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert compute_mask_iou(mask, obs_mask0) >= 0.65


@GPU_SKIP
def test_t1_f3_gpu_sam2_prompt_segmentor_points_fg_bg(tmp_path):
    from model_free.segmentor import Sam2PromptSegmentor
    from model_free.types import PromptSpec

    sb = make_model_free_sandbox(tmp_path, ["medbox_D435"], num_frames=1, include_masks=False)
    rgbs, _, _, _, _ = load_sequence_frames(sb / "offline" / "medbox_D435")
    obs_mask0 = cv2.imread(
        os.path.join(OFFLINE_DIR, "medbox_D435", "masks", "000000.png"), cv2.IMREAD_GRAYSCALE
    )

    meta = OFFLINE_PROMPTS["medbox_D435"]
    pts = np.array([meta["fg_point"], meta["bg_points"][0]], dtype=np.float32)
    lbls = np.array([1, 0], dtype=np.int32)

    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        mask = seg.segment(rgbs[0], PromptSpec(mode="points", points_xy=pts, point_labels=lbls))
    finally:
        seg.cleanup()

    assert mask.shape == rgbs[0].shape[:2] and mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert compute_mask_iou(mask, obs_mask0) >= 0.55


@GPU_SKIP
def test_t1_f3_gpu_sam2_prompt_segmentor_mask_prompt(tmp_path):
    from model_free.segmentor import Sam2PromptSegmentor
    from model_free.types import PromptSpec

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=1, include_masks=False)
    rgbs, _, _, _, _ = load_sequence_frames(sb / "offline" / "teabox_D435")
    obs_mask0 = cv2.imread(
        os.path.join(OFFLINE_DIR, "teabox_D435", "masks", "000000.png"), cv2.IMREAD_GRAYSCALE
    )
    # Build a coarse box-filled mask prompt (no CAD)
    x1, y1, x2, y2 = OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]
    coarse = np.zeros(rgbs[0].shape[:2], dtype=np.uint8)
    coarse[y1 + 10 : y2 - 10, x1 + 10 : x2 - 10] = 255

    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        mask = seg.segment(rgbs[0], PromptSpec(mode="mask", mask=coarse))
    finally:
        seg.cleanup()

    assert mask.shape == rgbs[0].shape[:2] and mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert compute_mask_iou(mask, obs_mask0) >= 0.60


@GPU_SKIP
def test_t1_f3_gpu_propagate_masks_cutie_onboarding(tmp_path):
    from model_free.segmentor import Sam2PromptSegmentor, propagate_masks_cutie
    from model_free.types import PromptSpec

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=10, include_masks=False)
    rgbs, _, _, _, _ = load_sequence_frames(sb / "offline" / "teabox_D435")

    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        mask0 = seg.segment(
            rgbs[0],
            PromptSpec(mode="bbox", bbox_xyxy=OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]),
        )
    finally:
        seg.cleanup()

    masks = propagate_masks_cutie(rgbs, mask0)
    assert isinstance(masks, list) and len(masks) == 10
    for idx, m in enumerate(masks):
        assert m.shape == rgbs[0].shape[:2] and m.dtype == np.uint8
        assert set(np.unique(m)).issubset({0, 255})
        assert int((m > 0).sum()) >= 500, f"Frame {idx} propagated mask collapsed"
    assert compute_mask_iou(masks[0], mask0) >= 0.90


# =============================================================================
# F4: Offline Pipeline Model-Free Integration (6 tests)
# =============================================================================


def test_t1_f4_run_offline_help_exposes_model_free_cli_switches():
    help_txt = get_cli_help("src/run_offline.py")
    assert "--mode" in help_txt
    assert "model-based" in help_txt and "model-free" in help_txt
    choose_cli_flag(help_txt, "--prompt_bbox", "--prompt-bbox")
    choose_cli_flag(help_txt, "--prompt_points", "--prompt-points")
    choose_cli_flag(help_txt, "--mask_path", "--mask-path")
    choose_cli_flag(help_txt, "--onboarding_frames", "--onboarding-frames")
    choose_cli_flag(help_txt, "--nom_steps", "--nom-steps")
    choose_cli_flag(help_txt, "--mesh_resolution", "--mesh-resolution")
    choose_cli_flag(help_txt, "--save_reconstructed_mesh", "--save-reconstructed-mesh")


def test_t1_f4_run_offline_multi_help_exposes_mode_switch():
    help_txt = get_cli_help("src/run_offline_multi.py")
    assert "--mode" in help_txt
    assert "model-based" in help_txt and "model-free" in help_txt
    assert "--testcases" in help_txt


def test_t1_f4_run_offline_cpu_mocked_model_free_pipeline(tmp_path, monkeypatch):
    import run_offline
    from model_free import reconstructor as mf_rec
    from model_free import segmentor as mf_seg
    from model_free.types import PromptSpec, ReconstructionResult

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=6, include_masks=False)
    seq_dir = sb / "offline" / "teabox_D435"
    res_dir = sb / "results" / "teabox_D435_mf"
    assert not (seq_dir / "mesh").exists() and not (seq_dir / "masks").exists()

    class _FakeSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            x1, y1, x2, y2 = [int(v) for v in prompt.bbox_xyxy]
            m[y1:y2, x1:x2] = 255
            return m

        def cleanup(self):
            pass

    def _fake_prop(rgbs, init_mask, **kw):
        return [init_mask.copy() for _ in rgbs]

    def _fake_recon(rgbs, depths, masks, K, cam_in_obs=None, cfg=None):
        mesh = trimesh.creation.box(extents=[0.09, 0.14, 0.065])
        save_dir = Path(cfg.save_dir) if cfg and cfg.save_dir else (res_dir / "reconstructed_model")
        save_dir.mkdir(parents=True, exist_ok=True)
        obj_p = save_dir / "model.obj"
        mesh.export(str(obj_p))
        n = len(rgbs)
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=obj_p,
            cam_in_obs=np.tile(np.eye(4), (n, 1, 1)),
            keyframe_indices=list(range(n)),
            metrics={"n_verts": len(mesh.vertices)},
        )

    class _FakeReader:
        def __init__(self, video_dir, shorter_side=None, zfar=np.inf):
            self.video_dir = video_dir
            self.K = np.loadtxt(os.path.join(video_dir, "cam_K.txt")).reshape(3, 3)
            self.color_files = sorted(glob.glob(os.path.join(video_dir, "rgb", "*.png")))
            self.id_strs = [Path(p).stem for p in self.color_files]

        def __len__(self):
            return len(self.color_files)

        def get_color(self, i):
            return cv2.cvtColor(cv2.imread(self.color_files[i]), cv2.COLOR_BGR2RGB)

    import FoundationPose.datareader as fp_dr
    import FoundationPose.estimater as fp_est
    import multi_tracker

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)
    monkeypatch.setattr(run_offline, "Cutie", MockCutie)
    monkeypatch.setattr(fp_dr, "YcbineoatReader", _FakeReader)
    monkeypatch.setattr(fp_est, "ScorePredictor", lambda *a, **kw: MockScorer())
    monkeypatch.setattr(fp_est, "PoseRefinePredictor", lambda *a, **kw: object())
    monkeypatch.setattr(fp_est, "FoundationPose", MockFoundationPose)
    monkeypatch.setattr(multi_tracker, "FoundationPose", MockFoundationPose)
    monkeypatch.setattr(fp_est, "dr", SimpleNamespace(RasterizeCudaContext=lambda: object()))

    sig = inspect.signature(run_offline.pose_track)
    assert "mode" in sig.parameters, "run_offline.pose_track must accept 'mode' parameter"
    bbox = OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]
    prompt = PromptSpec(mode="bbox", bbox_xyxy=bbox)
    extra_kwargs = {"mode": "model-free"}
    if "prompt" in sig.parameters:
        extra_kwargs["prompt"] = prompt
    elif "prompt_spec" in sig.parameters:
        extra_kwargs["prompt_spec"] = prompt
    elif "prompt_bbox" in sig.parameters:
        ann = sig.parameters["prompt_bbox"].annotation
        if ann is str or (isinstance(ann, str) and "str" in ann and "tuple" not in ann):
            extra_kwargs["prompt_bbox"] = ",".join(str(int(v)) for v in bbox)
        else:
            extra_kwargs["prompt_bbox"] = bbox
    else:
        raise AssertionError(
            f"run_offline.pose_track missing prompt parameter in signature: {list(sig.parameters)}"
        )
    run_offline.pose_track(
        video_dir=str(seq_dir),
        results_dir=str(res_dir),
        est_refine_iter=1,
        track_refine_iter=1,
        kf_measurement_noise_scale=0.05,
        show_vis=False,
        **extra_kwargs,
    )

    assert (res_dir / "reconstructed_model" / "model.obj").is_file()
    poses = np.load(res_dir / "pose.npy")
    assert poses.shape == (6, 4, 4) and not np.isnan(poses).any()
    bboxes = np.loadtxt(res_dir / "bbox_2d.txt", dtype=int)
    assert bboxes.shape == (6, 4)
    assert len(list((res_dir / "ob_in_cam").glob("*.txt"))) == 6


@GPU_SKIP
def test_t1_f4_gpu_run_offline_model_free_bbox_prompt(tmp_path):
    help_txt = get_cli_help("src/run_offline.py")
    bbox_flag = choose_cli_flag(help_txt, "--prompt_bbox", "--prompt-bbox")
    onb_flag = choose_cli_flag(help_txt, "--onboarding_frames", "--onboarding-frames")
    step_flag = choose_cli_flag(help_txt, "--nom_steps", "--nom-steps")

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=16, include_masks=False)
    assert not (sb / "offline" / "teabox_D435" / "mesh").exists()
    assert not (sb / "offline" / "teabox_D435" / "masks").exists()

    x1, y1, x2, y2 = OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]
    proc = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-free",
            bbox_flag, f"{x1},{y1},{x2},{y2}",
            onb_flag, "16",
            step_flag, "80",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=600,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    res_dir = sb / "results" / "teabox_D435"
    assert (res_dir / "reconstructed_model" / "model.obj").is_file()
    poses = np.load(res_dir / "pose.npy")
    assert poses.shape == (16, 4, 4)
    assert (res_dir / "bbox_2d.txt").is_file()
    assert len(list((res_dir / "ob_in_cam").glob("*.txt"))) >= 12


@GPU_SKIP
def test_t1_f4_gpu_run_offline_model_free_mask_path(tmp_path):
    help_txt = get_cli_help("src/run_offline.py")
    mask_flag = choose_cli_flag(help_txt, "--mask_path", "--mask-path")
    onb_flag = choose_cli_flag(help_txt, "--onboarding_frames", "--onboarding-frames")
    step_flag = choose_cli_flag(help_txt, "--nom_steps", "--nom-steps")

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=16, include_masks=False)
    ext_mask = tmp_path / "external_prompt_mask.png"
    m0 = cv2.imread(os.path.join(OFFLINE_DIR, "teabox_D435", "masks", "000000.png"), cv2.IMREAD_UNCHANGED)
    cv2.imwrite(str(ext_mask), m0)

    proc = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-free",
            mask_flag, str(ext_mask),
            onb_flag, "16",
            step_flag, "80",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=600,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    res_dir = sb / "results" / "teabox_D435"
    assert (res_dir / "reconstructed_model" / "model.obj").is_file()
    poses = np.load(res_dir / "pose.npy")
    assert poses.shape == (16, 4, 4)
    valid_pose_count = int(
        sum(
            np.all(np.isfinite(poses[i]))
            and 0.99 <= float(np.linalg.det(poses[i, :3, :3])) <= 1.01
            and 0.05 < float(poses[i, 2, 3]) < 10.0
            for i in range(16)
        )
    )
    assert valid_pose_count >= 12, f"Expected >= 12 valid finite SE(3) poses, got {valid_pose_count}"
    assert (res_dir / "bbox_2d.txt").is_file()
    assert len(list((res_dir / "ob_in_cam").glob("*.txt"))) >= 12


@GPU_SKIP
def test_t1_f4_gpu_run_offline_model_based_preserved(tmp_path):
    sb = make_model_free_sandbox(
        tmp_path, ["teabox_D435"], num_frames=12, include_masks=True, include_mesh=True
    )
    proc = run_cli(
        [
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-based",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=sb,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=300,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    res_dir = sb / "results" / "teabox_D435"
    poses = np.load(res_dir / "pose.npy")
    assert poses.shape == (12, 4, 4) and not np.isnan(poses).any()
    assert (res_dir / "bbox_2d.txt").is_file()
    assert len(list((res_dir / "ob_in_cam").glob("*.txt"))) == 12


# =============================================================================
# F5: Realtime / Online & Hardware Pipeline Integration (6 tests)
# =============================================================================


def test_t1_f5_run_online_help_exposes_mode_and_prompt_flags():
    help_txt = get_cli_help("src/run_online.py")
    assert "--mode" in help_txt
    assert "model-based" in help_txt and "model-free" in help_txt
    choose_cli_flag(help_txt, "--prompt_bbox", "--prompt-bbox")
    choose_cli_flag(help_txt, "--prompt_points", "--prompt-points")


def test_t1_f5_offline_replay_source_model_free_without_mesh_or_masks(tmp_path):
    from online.camera import OfflineReplaySource

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=5, include_masks=False)
    seq_dir = sb / "offline" / "teabox_D435"
    assert not (seq_dir / "mesh").exists() and not (seq_dir / "masks").exists()

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=False, realtime_pace=False, start_paused=False)
    src.start()
    try:
        assert src.total_frames == 5
        frames = [src.read() for _ in range(5)]
        assert all(f is not None for f in frames)
        assert frames[0].color_rgb.shape == (480, 640, 3)
        assert frames[0].depth_m.shape == (480, 640)
        assert frames[0].K.shape == (3, 3)
    finally:
        src.close()


def test_t1_f5_online_backend_set_mode_and_model_free_state_machine_cpu(tmp_path, monkeypatch):
    import time
    from model_free import reconstructor as mf_rec
    from model_free import segmentor as mf_seg
    from model_free.types import PromptSpec, ReconstructionResult
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource
    from test_online_cpu import _FakeCNOSService, _FakeModelPool, _wait_until

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160, write_masks=False)
    seq_dir = synth["seq_dir"]
    assert not (seq_dir / "mesh").exists()

    class _FakeSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[20:100, 30:130] = 255
            return m

        def cleanup(self):
            pass

    def _fake_recon(rgbs, depths, masks, K, cam_in_obs=None, cfg=None):
        mesh = trimesh.creation.box(extents=[0.1, 0.08, 0.06])
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={"n_verts": len(mesh.vertices)},
        )

    def _fake_prop(rgbs, init_mask, *a, **kw):
        return [np.asarray(init_mask).copy() for _ in rgbs]

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "empty_objs"),
        cache_dir=str(tmp_path / "cache"),
        auto_resume_replay_on_track=False,
    )
    backend = OnlinePoseBackend(
        source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool()
    )
    backend.start()
    try:
        assert _wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.set_mode("model-free")
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(30.0, 20.0, 130.0, 100.0)))
        assert _wait_until(lambda: backend.state in (OnlineState.SEGMENTED, OnlineState.READY))

        backend.start_onboarding()
        for _ in range(4):
            backend.step_replay()
            time.sleep(0.05)
            backend.collect_onboarding_frame()
        backend.finish_onboarding_and_reconstruct(auto_track=True)
        assert _wait_until(lambda: backend.state == OnlineState.TRACKING, timeout_s=10.0)
        backend.step_replay()
        assert _wait_until(lambda: backend.get_telemetry().pose is not None)
    finally:
        backend.stop(wait=True)


def test_t1_f5_realsense_source_constructor_and_capture_layout_cpu():
    pytest.importorskip("pyrealsense2")
    from online.camera import RealSenseSource

    rs_src = RealSenseSource(width=640, height=480, fps=30, hardware_reset=False)
    assert rs_src.width == 640 and rs_src.height == 480 and rs_src.fps == 30
    assert not rs_src.is_open
    help_txt = get_cli_help("src/run_realsense.py")
    assert "--output_dir" in help_txt and "--no_vis" in help_txt


@pytest.mark.realsense
@REALSENSE_SKIP
def test_t1_f5_realsense_live_model_free_onboarding_and_segment(tmp_path):
    from run_realsense import capture_realsense
    from utils.pose_utils import check_sequence_dir

    cap_dir = tmp_path / "live_mf_capture"
    n_saved = capture_realsense(
        str(cap_dir), width=640, height=480, fps=30, show_vis=False, max_frames=5, warmup_frames=10
    )
    assert n_saved == 5
    assert check_sequence_dir(str(cap_dir), require_mesh=False, require_mask=False) == 5


@GPU_SKIP
def test_t1_f5_gpu_online_backend_model_free_replay_full_stack(tmp_path):
    import time
    from model_free.types import PromptSpec
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource
    from test_online_cpu import _wait_until

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=20, include_masks=False)
    seq_dir = sb / "offline" / "teabox_D435"
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "no_objs"),
        cache_dir=str(tmp_path / "cache"),
        est_refine_iter=3,
        track_refine_iter=2,
        auto_resume_replay_on_track=False,
    )
    backend = OnlinePoseBackend(source=src, config=cfg)
    backend.start()
    try:
        assert _wait_until(lambda: backend.state == OnlineState.IDLE, timeout_s=15.0)
        backend.set_mode("model-free")
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]))
        assert _wait_until(lambda: backend.state == OnlineState.SEGMENTED, timeout_s=30.0)
        backend.start_onboarding()
        for _ in range(16):
            backend.step_replay()
            time.sleep(0.05)
            backend.collect_onboarding_frame()
        backend.finish_onboarding_and_reconstruct()
        assert _wait_until(lambda: backend.state == OnlineState.TRACKING, timeout_s=240.0)
        backend.step_replay()
        assert _wait_until(lambda: backend.get_telemetry().pose is not None, timeout_s=15.0)
        tel = backend.get_telemetry()
        assert np.all(np.isfinite(tel.pose)) and 0.05 < tel.pose[2, 3] < 5.0
    finally:
        backend.stop(wait=True)


# =============================================================================
# F6: Opaque-Box Verifier & Model-Based Regression (6 tests)
# =============================================================================


def test_t1_f6_verifier_cpu_synthetic_positive_consistency(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=10, H=120, W=160)
    obs_masks = {i: (synth["masks"][i] > 0) for i in range(10)}
    from utils.pose_utils import mask_to_bbox

    bboxes = np.asarray([mask_to_bbox(m) for m in synth["masks"]], dtype=np.int64)
    res = verify_model_free_geometry(
        synth["ref_mesh"],
        synth["gt_ob_in_cam"],
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        bboxes_xywh=bboxes,
        use_gpu_render=False,
    )
    assert res.passed
    assert res.frame0_metrics["mask_iou"] >= 0.80
    assert res.frame0_metrics["bbox_iou"] >= 0.85
    assert res.frame0_metrics["depth_med_err_m"] <= 0.015
    assert 0.95 <= res.frame0_metrics["depth_scale_ratio"] <= 1.05


def test_t1_f6_verifier_does_not_read_cad_gt(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160, include_mesh=False)
    assert not (synth["seq_dir"] / "mesh").exists()
    recon_obj = tmp_path / "reconstructed_model" / "model.obj"
    recon_obj.parent.mkdir(parents=True)
    synth["ref_mesh"].export(str(recon_obj))

    res = verify_model_free_geometry(
        recon_obj,
        synth["gt_ob_in_cam"],
        synth["K"],
        synth["depths_m"],
        obs_masks={i: (synth["masks"][i] > 0) for i in range(6)},
        use_gpu_render=False,
    )
    assert res.passed and res.valid_pose_ratio == 1.0


@GPU_SKIP
def test_t1_f6_gpu_verifier_nvdiffrast_positive_consistency(tmp_path):
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=8, H=120, W=160)
    obs_masks = {i: (synth["masks"][i] > 0) for i in range(8)}
    res = verify_model_free_geometry(
        synth["ref_mesh"],
        synth["gt_ob_in_cam"],
        synth["K"],
        synth["depths_m"],
        obs_masks=obs_masks,
        use_gpu_render=True,
    )
    assert res.passed
    assert res.frame0_metrics["mask_iou"] >= 0.85
    assert res.frame0_metrics["depth_med_err_m"] <= 0.01


def test_t1_f6_check_sequence_dir_default_model_based_preserved(tmp_path):
    from utils.pose_utils import check_sequence_dir

    seq = tmp_path / "mb_seq"
    for sub in ("rgb", "depth", "masks", "mesh"):
        (seq / sub).mkdir(parents=True)
    cv2.imwrite(str(seq / "rgb" / "000000.png"), np.zeros((16, 16, 3), dtype=np.uint8))
    cv2.imwrite(str(seq / "depth" / "000000.png"), np.full((16, 16), 500, dtype=np.uint16))
    cv2.imwrite(str(seq / "masks" / "000000.png"), np.full((16, 16), 255, dtype=np.uint8))
    np.savetxt(str(seq / "cam_K.txt"), np.eye(3))
    np.savetxt(str(seq / "depth_scale.txt"), [0.001])
    (seq / "mesh" / "mesh.obj").write_text("v 0 0 0\n")

    assert check_sequence_dir(str(seq)) == 1
    (seq / "mesh" / "mesh.obj").unlink()
    with pytest.raises(FileNotFoundError):
        check_sequence_dir(str(seq))


def test_t1_f6_runner_signatures_backward_compatible():
    import run_offline
    import run_offline_multi

    sig1 = inspect.signature(run_offline.pose_track)
    p1 = list(sig1.parameters.keys())
    expected_prefix1 = [
        "video_dir",
        "results_dir",
        "est_refine_iter",
        "track_refine_iter",
        "kf_measurement_noise_scale",
        "show_vis",
        "seed",
    ]
    assert p1[: len(expected_prefix1)] == expected_prefix1
    for name in p1[len(expected_prefix1) :]:
        assert sig1.parameters[name].default is not inspect.Parameter.empty

    sig2 = inspect.signature(run_offline_multi.pose_track)
    p2 = list(sig2.parameters.keys())
    expected_prefix2 = [
        "testcases",
        "est_refine_iter",
        "track_refine_iter",
        "kf_scale",
        "show_vis",
        "seed",
    ]
    assert p2[: len(expected_prefix2)] == expected_prefix2
    for name in p2[len(expected_prefix2) :]:
        assert sig2.parameters[name].default is not inspect.Parameter.empty


def test_t1_f6_online_backend_model_based_workflow_preserved(tmp_path):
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
    _make_box_obj(str(obj_dir / "teabox" / "mesh" / "mesh.obj"))
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=4, with_mask=True)

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(obj_dir),
        cache_dir=str(tmp_path / "cache"),
        auto_resume_replay_on_track=False,
    )
    backend = OnlinePoseBackend(
        source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool()
    )
    backend.start()
    try:
        assert _wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.load_object("teabox")
        assert _wait_until(lambda: backend.state == OnlineState.READY)
        backend.request_segment(auto_track=False)
        assert _wait_until(lambda: backend.state == OnlineState.SEGMENTED)
        backend.start_pose()
        assert _wait_until(lambda: backend.state == OnlineState.TRACKING)
        backend.step_replay()
        assert _wait_until(lambda: backend.get_telemetry().pose is not None)
    finally:
        backend.stop(wait=True)
