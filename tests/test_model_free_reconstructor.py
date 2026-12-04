"""Unit and GPU integration tests for FoundationPose NOM fixes and src/model_free/reconstructor.py."""
from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
FP_DIR = ROOT / "FoundationPose"
TESTS_DIR = ROOT / "tests"

for _p in (str(ROOT), str(SRC_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _run_py(code: str, cwd: Path | str = ROOT, extra_env: dict | None = None, unset_env: tuple[str, ...] = ()):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for k in unset_env:
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


# =============================================================================
# 1. Lazy Import & Type Contract Consistency (CPU)
# =============================================================================


def test_lazy_import_no_heavy_deps():
    # 1. AST check on reconstructor.py: no top-level imports of heavy deps (including cv2)
    import ast

    rec_src = (SRC_DIR / "model_free" / "reconstructor.py").read_text(encoding="utf-8")
    tree = ast.parse(rec_src)
    forbidden = {
        "torch", "open3d", "cv2", "FoundationPose", "bundlesdf",
        "cnosv2", "sam2", "VOT", "yaml", "gsplat", "kornia",
        "nvdiffrast", "xatlas", "skimage", "scipy",
    }
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden, f"Top-level import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden, f"Top-level import from {node.module}"

    # 2. Importing src.model_free + reconstructor leaves heavy deps unloaded and matches types.py
    code_pkg = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import src.model_free as mf\n"
        "from src.model_free import reconstructor, types\n"
        "assert reconstructor.OnboardingConfig is types.OnboardingConfig\n"
        "assert reconstructor.ReconstructionResult is types.ReconstructionResult\n"
        "assert hasattr(mf, 'estimate_onboarding_poses')\n"
        "assert hasattr(mf, 'reconstruct_object_mesh')\n"
        "for mod in ('torch', 'open3d', 'FoundationPose', 'bundlesdf', 'cnosv2', 'sam2', 'VOT', 'gsplat', 'kornia', 'nvdiffrast', 'xatlas', 'skimage'):\n"
        "    assert mod not in sys.modules, f'{mod} eagerly imported!'\n"
        "print('PKG_LAZY_OK')\n"
    )
    proc_pkg = _run_py(code_pkg)
    assert proc_pkg.returncode == 0 and "PKG_LAZY_OK" in proc_pkg.stdout, (
        f"stdout={proc_pkg.stdout}\nstderr={proc_pkg.stderr}"
    )


# =============================================================================
# 2. FoundationPose/offscreen_renderer.py Headless EGL & Context Manager (CPU)
# =============================================================================


def test_offscreen_renderer_egl_platform_rules():
    # Case 1: neither DISPLAY nor PYOPENGL_PLATFORM set -> defaults to egl
    code_unset = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(FP_DIR)!r})\n"
        "import offscreen_renderer\n"
        "assert os.environ.get('PYOPENGL_PLATFORM') == 'egl'\n"
        "print('EGL_DEFAULT_OK')\n"
    )
    proc1 = _run_py(code_unset, unset_env=("DISPLAY", "PYOPENGL_PLATFORM"))
    assert proc1.returncode == 0 and "EGL_DEFAULT_OK" in proc1.stdout, proc1.stderr

    # Case 2: DISPLAY set, PYOPENGL_PLATFORM unset -> does NOT overwrite
    code_disp = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(FP_DIR)!r})\n"
        "import offscreen_renderer\n"
        "assert 'PYOPENGL_PLATFORM' not in os.environ\n"
        "print('DISPLAY_PRESERVED_OK')\n"
    )
    proc2 = _run_py(code_disp, extra_env={"DISPLAY": ":0"}, unset_env=("PYOPENGL_PLATFORM",))
    assert proc2.returncode == 0 and "DISPLAY_PRESERVED_OK" in proc2.stdout, proc2.stderr

    # Case 3: PYOPENGL_PLATFORM='osmesa' -> does NOT overwrite
    code_osmesa = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(FP_DIR)!r})\n"
        "import offscreen_renderer\n"
        "assert os.environ.get('PYOPENGL_PLATFORM') == 'osmesa'\n"
        "print('OSMESA_PRESERVED_OK')\n"
    )
    proc3 = _run_py(code_osmesa, extra_env={"PYOPENGL_PLATFORM": "osmesa"}, unset_env=("DISPLAY",))
    assert proc3.returncode == 0 and "OSMESA_PRESERVED_OK" in proc3.stdout, proc3.stderr


def test_offscreen_renderer_context_manager_and_close_idempotent():
    code = (
        "import os, sys, numpy as np\n"
        "os.environ['PYOPENGL_PLATFORM'] = 'egl'\n"
        f"sys.path.insert(0, {str(FP_DIR)!r})\n"
        "from offscreen_renderer import ModelRendererOffscreen\n"
        "K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])\n"
        "with ModelRendererOffscreen(K, 32, 48) as r:\n"
        "    assert r.r is not None\n"
        "assert r.r is None\n"
        "r.close()\n"
        "print('CTX_OK')\n"
    )
    proc = _run_py(code, extra_env={"PYOPENGL_PLATFORM": "egl"})
    assert proc.returncode == 0 and "CTX_OK" in proc.stdout, proc.stderr


# =============================================================================
# 3. FoundationPose/bundlesdf/* Standalone Imports, Paths & Edge Cases (CPU)
# =============================================================================


@pytest.mark.parametrize(
    "rel_script",
    [
        "FoundationPose/offscreen_renderer.py",
        "FoundationPose/bundlesdf/tool.py",
        "FoundationPose/bundlesdf/nerf_helpers.py",
        "FoundationPose/bundlesdf/nerf_runner.py",
        "FoundationPose/bundlesdf/run_nerf.py",
        "FoundationPose/bundlesdf/mycuda/torch_ngp_grid_encoder/grid.py",
    ],
)
def test_bundlesdf_runpy_standalone(rel_script: str):
    code = f"import runpy; runpy.run_path({str(ROOT / rel_script)!r}, run_name='__test__')"
    proc = _run_py(code, extra_env={"PYOPENGL_PLATFORM": "egl"})
    assert proc.returncode == 0, f"{rel_script} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_bundlesdf_import_both_namespaces_and_no_hardcoded_paths():
    code = (
        "import inspect, sys, yaml\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from FoundationPose.bundlesdf.run_nerf import run_neural_object_field as fn1\n"
        "from bundlesdf.run_nerf import run_neural_object_field as fn2\n"
        "assert callable(fn1) and callable(fn2)\n"
        "sig = inspect.signature(fn1)\n"
        "assert sig.parameters['save_dir'].default is None\n"
        "for yname in ('config_ycbv.yml', 'config_linemod.yml'):\n"
        f"    with open({str(FP_DIR / 'bundlesdf')!r} + '/' + yname) as f:\n"
        "        cfg = yaml.safe_load(f)\n"
        "    assert '/mnt/' not in str(cfg.get('datadir', '')), yname\n"
        "print('NS_OK')\n"
    )
    proc = _run_py(code, extra_env={"PYOPENGL_PLATFORM": "egl"})
    assert proc.returncode == 0 and "NS_OK" in proc.stdout, proc.stderr


def test_bundlesdf_run_one_ob_without_select_frames_and_rgb_in_path(tmp_path: Path):
    seq = tmp_path / "rgb_object_seq"
    for sub in ("rgb", "depth", "masks", "cam_in_ob"):
        (seq / sub).mkdir(parents=True)
    K = np.array([[200.0, 0.0, 16.0], [0.0, 200.0, 12.0], [0.0, 0.0, 1.0]])
    np.savetxt(str(seq / "cam_K.txt"), K)
    np.savetxt(str(seq / "depth_scale.txt"), [0.001])
    for i in range(2):
        cv2.imwrite(str(seq / "rgb" / f"{i:06d}.png"), np.full((24, 32, 3), 100 + i * 20, dtype=np.uint8))
        cv2.imwrite(str(seq / "depth" / f"{i:06d}.png"), np.full((24, 32), 500, dtype=np.uint16))
        cv2.imwrite(str(seq / "masks" / f"{i:06d}.png"), np.full((24, 32), 255, dtype=np.uint8))
        np.savetxt(str(seq / "cam_in_ob" / f"{i:06d}.txt"), np.eye(4))

    fp_str = str(FP_DIR)
    if fp_str not in sys.path:
        sys.path.insert(0, fp_str)
    import bundlesdf.run_nerf as rn

    captured = {}

    def _fake_nom(cfg, K_in, rgbs, depths, masks, cam_in_obs, debug=0, save_dir=None):
        captured["K"] = np.asarray(K_in)
        captured["rgbs"] = np.asarray(rgbs)
        captured["depths"] = np.asarray(depths)
        captured["masks"] = np.asarray(masks)
        captured["poses"] = np.asarray(cam_in_obs)
        return trimesh.creation.box([0.1, 0.1, 0.1])

    orig_fn = rn.run_neural_object_field
    rn.run_neural_object_field = _fake_nom
    try:
        with open(FP_DIR / "bundlesdf" / "config_ycbv.yml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        mesh = rn.run_one_ob(str(seq), cfg)
    finally:
        rn.run_neural_object_field = orig_fn

    assert isinstance(mesh, trimesh.Trimesh)
    assert captured["rgbs"].shape == (2, 24, 32, 3)
    assert np.allclose(captured["depths"], 0.5, atol=1e-4)
    assert captured["masks"].shape == (2, 24, 32)
    assert captured["poses"].shape == (2, 4, 4)


def test_bundlesdf_tool_and_helpers_edge_cases_and_immutability(tmp_path: Path):
    fp_str = str(FP_DIR)
    if fp_str not in sys.path:
        sys.path.insert(0, fp_str)
    from bundlesdf.nerf_helpers import mesh_to_real_world, preprocess_data
    from bundlesdf.tool import (
        compute_scene_bounds,
        compute_translation_scales,
        find_biggest_cluster,
    )

    # 1. find_biggest_cluster handles empty and all-noise (-1) clouds
    with pytest.raises(RuntimeError):
        find_biggest_cluster(np.zeros((0, 3), dtype=np.float32))
    scattered = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    pts_kept, keep_mask = find_biggest_cluster(scattered, eps=0.05, min_samples=3)
    assert len(pts_kept) == 3 and bool(keep_mask.all())

    # 2. Zero extent raises RuntimeError instead of ZeroDivisionError
    with pytest.raises(RuntimeError):
        compute_translation_scales(np.ones((5, 3), dtype=np.float32), cluster=False)

    # 3. compute_scene_bounds with base_dir=None skips all disk writes
    K = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgbs = np.full((2, 48, 64, 3), 120, dtype=np.uint8)
    depths = np.full((2, 48, 64), 0.5, dtype=np.float32)
    masks = np.ones((2, 48, 64), dtype=np.uint8)
    poses = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    sc, tr, pcd_real, pcd_norm = compute_scene_bounds(
        None, poses, K, use_mask=True, base_dir=None, rgbs=rgbs, depths=depths, masks=masks
    )
    assert np.isfinite(sc) and sc > 0 and len(pcd_norm.points) > 0

    # 4. mesh_to_real_world(None, ...) safe
    assert mesh_to_real_world(None, np.eye(4), np.zeros(3), 1.0) is None

    # 5. preprocess_data does not mutate caller inputs and squeezes (N, H, W, 1) masks
    rgbs_orig = rgbs.copy()
    depths_orig = depths.copy()
    depths_orig[:, 0, 0] = 0.0
    masks_4d = masks[..., None].copy()
    masks_4d[:, :5, :5, 0] = 0
    poses_orig = poses.copy()

    rgbs_cp = rgbs_orig.copy()
    depths_cp = depths_orig.copy()
    masks_cp = masks_4d.copy()
    poses_cp = poses_orig.copy()
    r_out, d_out, m_out, _, p_out = preprocess_data(
        rgbs_cp, depths_cp, masks_cp, None, poses_cp, 2.0, np.array([0.1, 0.2, 0.3], dtype=np.float32)
    )
    assert np.array_equal(rgbs_cp, rgbs_orig)
    assert np.array_equal(depths_cp, depths_orig)
    assert np.array_equal(masks_cp, masks_4d)
    assert np.array_equal(poses_cp, poses_orig)
    assert m_out.shape == (2, 48, 64, 1)
    assert d_out.shape == (2, 48, 64, 1)
    assert r_out.dtype == np.float32 and float(r_out.max()) <= 1.0


def test_bundlesdf_run_nerf_none_mesh_and_nstep_zero_guards(tmp_path: Path, monkeypatch):
    fp_str = str(FP_DIR)
    if fp_str not in sys.path:
        sys.path.insert(0, fp_str)
    import bundlesdf.run_nerf as rn
    from bundlesdf.nerf_runner import NerfRunner

    # 1. Verify get_truncation / train log interval don't divide by zero when n_step=0
    dummy = NerfRunner.__new__(NerfRunner)
    dummy.cfg = {"n_step": 0, "trunc_decay_type": "linear", "trunc_start": 0.02, "trunc": 0.01, "sc_factor": 1.0}
    dummy.global_step = 0
    assert np.isfinite(dummy.get_truncation())
    dummy.cfg["trunc_decay_type"] = "exp"
    assert np.isfinite(dummy.get_truncation())

    # 2. Verify run_neural_object_field handles extract_mesh=None, debug=0, save_dir=None, and preserves caller cfg/arrays
    class _StubNerf:
        def __init__(self, cfg_in, *args, **kwargs):
            self.cfg = cfg_in
            self.models = {"pose_array": None}

        def train(self):
            pass

        def extract_mesh(self, *args, **kwargs):
            return None

    monkeypatch.setattr(rn, "NerfRunner", _StubNerf)
    monkeypatch.setattr(rn, "compute_scene_bounds", lambda *a, **kw: (1.0, np.zeros(3, dtype=np.float32), None, None))
    monkeypatch.setattr(rn, "preprocess_data", lambda rgbs, depths, masks, **kw: (rgbs, depths, masks, None, np.zeros((len(rgbs), 4, 4), dtype=np.float32)))

    with open(FP_DIR / "bundlesdf" / "config_ycbv.yml", "r", encoding="utf-8") as f:
        cfg_orig = yaml.safe_load(f)
    cfg_before = copy.deepcopy(cfg_orig)
    K = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgbs = np.full((3, 48, 64, 3), 120, dtype=np.uint8)
    depths = np.full((3, 48, 64), 0.5, dtype=np.float32)
    masks = np.ones((3, 48, 64), dtype=np.uint8)
    poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))

    res = rn.run_neural_object_field(cfg_orig, K, rgbs, depths, masks, poses, debug=0, save_dir=None)
    assert res is None
    assert cfg_orig == cfg_before


# =============================================================================
# 4. Reconstructor Validation, Synthetic Orbit & Sparse Depth (CPU)
# =============================================================================


def test_reconstructor_config_and_input_validation(tmp_path: Path):
    from e2e_model_free.conftest import make_synthetic_rgbd_orbit
    from src.model_free.reconstructor import estimate_onboarding_poses, reconstruct_object_mesh
    from src.model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=120, W=160)

    for bad_cfg in (
        OnboardingConfig(n_step=0),
        OnboardingConfig(mesh_resolution=0.0),
        OnboardingConfig(mesh_resolution=-0.01),
        OnboardingConfig(num_keyframes=1),
        OnboardingConfig(max_onboarding_frames=1),
        OnboardingConfig(sample_stride=0),
        OnboardingConfig(min_mask_pixels=0),
        OnboardingConfig(min_rot_deg=-1.0),
        OnboardingConfig(min_trans_m=-0.01),
    ):
        with pytest.raises(ValueError):
            estimate_onboarding_poses(synth["rgbs"], synth["depths_m"], synth["masks"], synth["K"], bad_cfg)

    ok_cfg = OnboardingConfig(num_keyframes=4, sample_stride=1, min_mask_pixels=50)

    # < 2 frames
    with pytest.raises(ValueError):
        estimate_onboarding_poses(synth["rgbs"][:1], synth["depths_m"][:1], synth["masks"][:1], synth["K"], ok_cfg)

    # Mismatched lengths
    with pytest.raises(ValueError):
        estimate_onboarding_poses(synth["rgbs"], synth["depths_m"][:4], synth["masks"], synth["K"], ok_cfg)

    # Invalid K
    bad_K = synth["K"].copy()
    bad_K[0, 0] = 0.0
    with pytest.raises(ValueError):
        estimate_onboarding_poses(synth["rgbs"], synth["depths_m"], synth["masks"], bad_K, ok_cfg)

    # All-zero depth
    with pytest.raises(ValueError):
        estimate_onboarding_poses(synth["rgbs"], np.zeros_like(synth["depths_m"]), synth["masks"], synth["K"], ok_cfg)

    # Empty mask
    with pytest.raises(ValueError):
        estimate_onboarding_poses(synth["rgbs"], synth["depths_m"], np.zeros_like(synth["masks"]), synth["K"], ok_cfg)

    # Mismatched cam_in_obs length in reconstruct_object_mesh
    with pytest.raises(ValueError):
        reconstruct_object_mesh(
            synth["rgbs"],
            synth["depths_m"],
            synth["masks"],
            synth["K"],
            cam_in_obs=np.tile(np.eye(4), (3, 1, 1)),
            cfg=ok_cfg,
        )


def test_estimate_onboarding_poses_synthetic_rigid_orbit_and_static_skip(tmp_path: Path):
    from e2e_model_free.conftest import make_synthetic_rgbd_orbit
    from src.model_free.reconstructor import estimate_onboarding_poses
    from src.model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=14, H=120, W=160, static_indices=(1, 2, 3))
    rgbs_in = synth["rgbs"].copy()
    depths_in = synth["depths_m"].copy()
    masks_in = synth["masks"].copy()
    K_in = synth["K"].copy()

    cfg = OnboardingConfig(
        num_keyframes=6,
        sample_stride=1,
        min_mask_pixels=100,
        min_rot_deg=8.0,
        min_trans_m=0.02,
    )
    kf_indices, cam_in_obs, metrics = estimate_onboarding_poses(
        rgbs_in, depths_in, masks_in, K_in, cfg
    )

    # Caller inputs untouched
    assert np.array_equal(rgbs_in, synth["rgbs"])
    assert np.array_equal(depths_in, synth["depths_m"])
    assert np.array_equal(masks_in, synth["masks"])
    assert np.array_equal(K_in, synth["K"])

    assert 2 <= len(kf_indices) <= 6
    assert len(set(kf_indices)) == len(kf_indices)
    assert cam_in_obs.shape == (len(kf_indices), 4, 4)
    assert np.all(np.isfinite(cam_in_obs))
    for i in range(len(kf_indices)):
        R = cam_in_obs[i, :3, :3]
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-4
        assert np.linalg.norm(R.T @ R - np.eye(3)) < 1e-4

    static_chosen = sum(1 for idx in kf_indices if idx in (1, 2, 3))
    assert static_chosen <= 1, f"Duplicate static frames chosen: {kf_indices}"
    assert metrics["n_keyframes"] == len(kf_indices)


def test_medbox_l515_sparse_depth_graceful():
    from e2e_model_free.conftest import load_sequence_frames
    from src.model_free.reconstructor import estimate_onboarding_poses
    from src.model_free.types import OnboardingConfig

    seq_dir = ROOT / "offline" / "medbox_L515"
    if not seq_dir.is_dir():
        pytest.skip("offline/medbox_L515 not present")

    rgbs, depths_m, K, _, mask0 = load_sequence_frames(seq_dir, max_frames=12)
    assert mask0 is not None
    masks = [mask0.copy() for _ in rgbs]
    cfg = OnboardingConfig(num_keyframes=6, sample_stride=2, min_mask_pixels=400)

    try:
        kf_indices, cam_in_obs, metrics = estimate_onboarding_poses(rgbs, depths_m, masks, K, cfg)
        assert len(kf_indices) >= 2
        assert cam_in_obs.shape == (len(kf_indices), 4, 4)
        assert np.all(np.isfinite(cam_in_obs))
        assert metrics["n_keyframes"] == len(kf_indices)
    except (ValueError, RuntimeError) as exc:
        assert len(str(exc)) > 0


# =============================================================================
# 5. Real-Data & NOM GPU Integration Tests (PP_GPU_TESTS=1)
# =============================================================================


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
def test_gpu_bundlesdf_downscale_and_nstep_edge_cases(tmp_path: Path):
    from e2e_model_free.conftest import make_synthetic_rgbd_orbit

    if str(FP_DIR) not in sys.path:
        sys.path.insert(0, str(FP_DIR))
    from bundlesdf.run_nerf import run_neural_object_field

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=12, H=120, W=160)
    with open(FP_DIR / "bundlesdf" / "config_ycbv.yml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    # 1. n_step=8 (< 9 edge case) + down_scale_ratio=2 + save_dir=None must not ZeroDivisionError or AttributeError
    cfg_short = copy.deepcopy(base_cfg)
    cfg_short["n_step"] = 8
    cfg_short["down_scale_ratio"] = 2
    cfg_short["mesh_resolution"] = 0.008
    res_short = run_neural_object_field(
        cfg=cfg_short,
        K=synth["K"],
        rgbs=synth["rgbs"],
        depths=synth["depths_m"],
        masks=(synth["masks"] > 0),
        cam_in_obs=synth["gt_cam_in_obs"],
        debug=0,
        save_dir=None,
    )
    assert res_short is None or isinstance(res_short, trimesh.Trimesh)

    # 2. n_step=25 + down_scale_ratio=2 + save_dir=None produces non-empty textured mesh
    cfg_ds = copy.deepcopy(base_cfg)
    cfg_ds["n_step"] = 25
    cfg_ds["down_scale_ratio"] = 2
    cfg_ds["mesh_resolution"] = 0.008
    mesh = run_neural_object_field(
        cfg=cfg_ds,
        K=synth["K"],
        rgbs=synth["rgbs"],
        depths=synth["depths_m"],
        masks=(synth["masks"] > 0),
        cam_in_obs=synth["gt_cam_in_obs"],
        debug=0,
        save_dir=None,
    )
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) >= 50 and len(mesh.faces) >= 50
    assert np.all(np.isfinite(mesh.vertices))


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
def test_gpu_reconstruct_ycbv_000048_given_and_unposed(tmp_path: Path):
    import json
    from src.model_free.reconstructor import reconstruct_object_mesh
    from src.model_free.types import OnboardingConfig

    scene_dir = ROOT / "datasets" / "ycbv" / "test" / "000048"
    if not scene_dir.is_dir():
        pytest.skip("datasets/ycbv/test/000048 not present")

    with open(scene_dir / "scene_camera.json", "r", encoding="utf-8") as f:
        cam_json = json.load(f)
    with open(scene_dir / "scene_gt.json", "r", encoding="utf-8") as f:
        gt_json = json.load(f)

    frame_keys = sorted(int(k) for k in cam_json.keys())[:16]
    K = np.asarray(cam_json[str(frame_keys[0])]["cam_K"], dtype=np.float64).reshape(3, 3)

    rgbs, depths_m, masks, gt_cam_in_obs = [], [], [], []
    for fid in frame_keys:
        fn = f"{fid:06d}.png"
        bgr = cv2.imread(str(scene_dir / "rgb" / fn), cv2.IMREAD_COLOR)
        d_raw = cv2.imread(str(scene_dir / "depth" / fn), cv2.IMREAD_UNCHANGED)
        ds_m = float(cam_json[str(fid)]["depth_scale"]) * 1e-3
        # obj_id=1 is instance index 0 in scene 000048
        gt_list = gt_json[str(fid)]
        inst_idx = next(idx for idx, g in enumerate(gt_list) if int(g["obj_id"]) == 1)
        m = cv2.imread(str(scene_dir / "mask_visib" / f"{fid:06d}_{inst_idx:06d}.png"), cv2.IMREAD_GRAYSCALE)
        assert bgr is not None and d_raw is not None and m is not None

        R = np.asarray(gt_list[inst_idx]["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        t_m = np.asarray(gt_list[inst_idx]["cam_t_m2c"], dtype=np.float64).reshape(3) * 1e-3
        ob_in_cam = np.eye(4, dtype=np.float64)
        ob_in_cam[:3, :3] = R
        ob_in_cam[:3, 3] = t_m

        rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        depths_m.append(d_raw.astype(np.float32) * ds_m)
        masks.append((m > 0).astype(np.uint8) * 255)
        gt_cam_in_obs.append(np.linalg.inv(ob_in_cam))

    # 1) With given cam_in_obs
    out_given = tmp_path / "ycbv_given"
    res_given = reconstruct_object_mesh(
        rgbs,
        depths_m,
        masks,
        K,
        cam_in_obs=np.stack(gt_cam_in_obs, axis=0),
        cfg=OnboardingConfig(
            num_keyframes=10,
            sample_stride=1,
            n_step=80,
            mesh_resolution=0.005,
            save_dir=str(out_given),
        ),
    )
    assert (out_given / "model.obj").is_file()
    assert len(res_given.mesh.vertices) >= 100 and len(res_given.mesh.faces) >= 100
    assert 0.08 <= res_given.metrics["diameter"] <= 0.45

    # 2) Unposed (cam_in_obs=None)
    out_unposed = tmp_path / "ycbv_unposed"
    res_unposed = reconstruct_object_mesh(
        rgbs,
        depths_m,
        masks,
        K,
        cam_in_obs=None,
        cfg=OnboardingConfig(
            num_keyframes=10,
            sample_stride=1,
            min_rot_deg=3.0,
            min_trans_m=0.01,
            n_step=80,
            mesh_resolution=0.005,
            save_dir=str(out_unposed),
        ),
    )
    assert (out_unposed / "model.obj").is_file()
    assert len(res_unposed.mesh.vertices) >= 100 and len(res_unposed.mesh.faces) >= 100
    assert 0.08 <= res_unposed.metrics["diameter"] <= 0.45


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
def test_gpu_reconstruct_offline_teabox_unposed_and_foundationpose_track(tmp_path: Path):
    from e2e_model_free.conftest import (
        OFFLINE_PROMPTS,
        SAM2_CFG,
        SAM2_CKPT,
        load_sequence_frames,
        make_model_free_sandbox,
        verify_model_free_geometry,
    )
    from src.model_free.reconstructor import reconstruct_object_mesh
    from src.model_free.segmentor import Sam2PromptSegmentor, propagate_masks_cutie
    from src.model_free.types import OnboardingConfig, PromptSpec

    # Stage isolated sandbox WITHOUT mesh/ and WITHOUT masks/
    sb = make_model_free_sandbox(
        tmp_path / "sb", ["teabox_D435"], num_frames=120, include_masks=False, include_mesh=False
    )
    seq_dir = sb / "offline" / "teabox_D435"
    assert not (seq_dir / "mesh").exists()
    assert not (seq_dir / "masks").exists()

    rgbs, depths_m, K, _, _ = load_sequence_frames(seq_dir)
    prompt = PromptSpec(mode="bbox", bbox_xyxy=OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"])
    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        mask0 = seg.segment(rgbs[0], prompt)
    finally:
        seg.cleanup()

    masks = propagate_masks_cutie(rgbs, mask0)
    out_dir = tmp_path / "teabox_model"
    cfg = OnboardingConfig(
        max_onboarding_frames=60,
        sample_stride=2,
        num_keyframes=16,
        min_rot_deg=5.0,
        min_trans_m=0.02,
        n_step=250,
        mesh_resolution=0.005,
        save_dir=str(out_dir),
    )
    recon = reconstruct_object_mesh(rgbs, depths_m, masks, K, cam_in_obs=None, cfg=cfg)
    obj_path = out_dir / "model.obj"
    assert obj_path.is_file()
    assert any(out_dir.glob("*.mtl"))
    assert any(out_dir.glob("*.png"))
    assert len(recon.mesh.vertices) >= 100 and len(recon.mesh.faces) >= 100
    assert 0.05 <= max(recon.mesh.extents) <= 0.30

    # Run FoundationPose.register() & track_one() with reconstructed textured mesh
    if str(FP_DIR) not in sys.path:
        sys.path.insert(0, str(FP_DIR))
    from FoundationPose.estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
    from FoundationPose.Utils import dr

    mesh_loaded = trimesh.load(str(obj_path), force="mesh")
    est = FoundationPose(
        model_pts=mesh_loaded.vertices,
        model_normals=mesh_loaded.vertex_normals,
        mesh=mesh_loaded,
        scorer=ScorePredictor(),
        refiner=PoseRefinePredictor(),
        debug_dir=str(tmp_path / "fp_debug"),
        debug=0,
        glctx=dr.RasterizeCudaContext(),
    )
    pose0 = est.register(
        K=K,
        rgb=rgbs[0],
        depth=depths_m[0],
        ob_mask=(masks[0] > 0),
        iteration=3,
    )
    poses_est = [pose0]
    for i in range(1, 6):
        poses_est.append(
            est.track_one(rgb=rgbs[i], depth=depths_m[i], K=K, iteration=2)
        )
    poses_est_arr = np.stack(poses_est, axis=0)

    geom_res = verify_model_free_geometry(
        mesh_loaded,
        poses_est_arr,
        K,
        depths_m[:6],
        obs_masks={i: (masks[i] > 0) for i in range(6)},
        eval_indices=[0, 1, 2, 3, 4, 5],
        use_gpu_render=True,
    )
    assert geom_res.passed, f"Geometric consistency failed: {geom_res.failures}"


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
def test_gpu_reconstruct_after_prior_cuda_init_without_cublas_env(tmp_path: Path):
    """Regression: prior CUDA/cuBLAS init without CUBLAS_WORKSPACE_CONFIG must not crash NOM."""
    code = (
        "import os, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"sys.path.insert(0, {str(TESTS_DIR)!r})\n"
        "import torch\n"
        "a = torch.randn(16, 16, device='cuda')\n"
        "_ = a @ a\n"
        "torch.cuda.synchronize()\n"
        "assert torch.cuda.is_initialized()\n"
        "from e2e_model_free.conftest import make_synthetic_rgbd_orbit\n"
        "from src.model_free.reconstructor import reconstruct_object_mesh\n"
        "from src.model_free.types import OnboardingConfig\n"
        f"tmp_d = Path({str(tmp_path)!r})\n"
        "synth = make_synthetic_rgbd_orbit(tmp_d / 'synth', n_frames=12, H=120, W=160)\n"
        "out_dir = tmp_d / 'out'\n"
        "cfg = OnboardingConfig(num_keyframes=10, sample_stride=1, min_mask_pixels=100, n_step=40, mesh_resolution=0.008, save_dir=str(out_dir))\n"
        "res = reconstruct_object_mesh(synth['rgbs'], synth['depths_m'], synth['masks'], synth['K'], cam_in_obs=synth['gt_cam_in_obs'], cfg=cfg)\n"
        "assert len(res.mesh.vertices) >= 50 and len(res.mesh.faces) >= 50\n"
        "assert (out_dir / 'model.obj').is_file()\n"
        "assert not (out_dir / '_nerf_work').exists()\n"
        "print('PRIOR_CUDA_INIT_OK')\n"
    )
    proc = _run_py(
        code,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        unset_env=("CUBLAS_WORKSPACE_CONFIG",),
    )
    assert proc.returncode == 0 and "PRIOR_CUDA_INIT_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


# =============================================================================
# 6. High-Quality Defaults, Loop Closure, Solid Mesh, Cancel, D435 & Preview3D
# =============================================================================


def test_onboarding_config_high_quality_defaults_and_cancel_error_exports():
    import src.model_free as mf_pkg
    from src.model_free.reconstructor import ReconstructionCancelledError as RCE_rec
    from src.model_free.types import OnboardingConfig, ReconstructionCancelledError as RCE_types

    cfg = OnboardingConfig()
    assert cfg.max_onboarding_frames == 60
    assert cfg.sample_stride == 1
    assert cfg.num_keyframes == 36
    assert cfg.n_step == 800
    assert cfg.mesh_resolution == pytest.approx(0.003)
    assert cfg.enable_hand_occlusion_filter is True

    assert issubclass(RCE_types, RuntimeError)
    assert RCE_rec is RCE_types
    assert mf_pkg.ReconstructionCancelledError is RCE_types


def test_viewpoint_diverse_keyframe_selection_beats_time_linspace():
    from src.model_free.reconstructor import _select_diverse_keyframes

    def _rot_y_pose(deg: float) -> np.ndarray:
        rad = np.deg2rad(deg)
        c, s = np.cos(rad), np.sin(rad)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        T[:3, 3] = np.array([0.0, 0.0, 0.6])
        return T

    # 45 frames lingering near 0..10 deg, then 15 frames sweeping 30..330 deg
    angles = list(np.linspace(0.0, 10.0, 45)) + list(np.linspace(30.0, 330.0, 15))
    poses = [_rot_y_pose(a) for a in angles]
    good = list(range(len(poses)))

    chosen = _select_diverse_keyframes(
        good,
        poses,
        num_keyframes=12,
        min_rot_deg=1.0,
        min_trans_m=0.01,
        anchor_idx=0,
    )
    assert len(chosen) == 12
    assert chosen == sorted(set(chosen))
    # Blind time linspace would only pick ~3 frames from [45..59]; FPS must pick >= 9 wide-angle views
    wide_picked = sum(1 for idx in chosen if idx >= 45)
    assert wide_picked >= 9, f"Expected >= 9 wide-angle views, got {wide_picked}: {chosen}"
    chosen_angles = [angles[i] for i in chosen]
    assert max(chosen_angles) - min(chosen_angles) >= 270.0


def test_pose_graph_loop_closure_validation_accepts_drift_correction():
    import open3d as o3d
    from src.model_free.reconstructor import _validate_pose_graph_solution

    # Synthetic 10cm cube surface sampled across 8 views spanning 360 deg around Y
    H, W = 120, 160
    K = np.array([[180.0, 0.0, W / 2.0], [0.0, 180.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rng = np.random.default_rng(7)
    box_mesh = trimesh.creation.box(extents=[0.10, 0.14, 0.10])
    pts_gt, _ = trimesh.sample.sample_surface(box_mesh, 1500, seed=7)

    gt_poses = []
    drifted_poses = []
    valid_frames = []
    for i in range(8):
        ang_gt = np.deg2rad(i * 45.0)
        # Camera at radius 0.45m looking at origin
        R_gt = np.array(
            [[np.cos(ang_gt), 0.0, np.sin(ang_gt)], [0.0, 1.0, 0.0], [-np.sin(ang_gt), 0.0, np.cos(ang_gt)]],
            dtype=np.float64,
        )
        T_ob_in_cam = np.eye(4, dtype=np.float64)
        T_ob_in_cam[:3, :3] = R_gt.T
        T_ob_in_cam[:3, 3] = np.array([0.0, 0.0, 0.45])
        T_cam_in_ob_gt = np.linalg.inv(T_ob_in_cam)
        gt_poses.append(T_cam_in_ob_gt)

        # Accumulate synthetic yaw drift up to +28 deg in Stage 1
        drift_ang = np.deg2rad(i * 4.0)
        R_drift = np.array(
            [[np.cos(drift_ang), 0.0, np.sin(drift_ang)], [0.0, 1.0, 0.0], [-np.sin(drift_ang), 0.0, np.cos(drift_ang)]],
            dtype=np.float64,
        )
        T_drift = np.eye(4, dtype=np.float64)
        T_drift[:3, :3] = R_drift
        drifted_poses.append(T_drift @ T_cam_in_ob_gt)

        # Build foreground observation in camera frame i
        pts_cam = (T_ob_in_cam[:3, :3] @ pts_gt.T).T + T_ob_in_cam[:3, 3]
        vis = pts_cam[:, 2] < 0.46  # front-facing hemisphere
        pts_vis = pts_cam[vis]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_vis)

        u = np.round(K[0, 0] * pts_cam[:, 0] / pts_cam[:, 2] + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * pts_cam[:, 1] / pts_cam[:, 2] + K[1, 2]).astype(int)
        in_b = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        mask = np.zeros((H, W), dtype=np.uint8)
        depth = np.zeros((H, W), dtype=np.float32)
        for ui, vi, zi in zip(u[in_b], v[in_b], pts_cam[in_b, 2]):
            mask[vi, ui] = 1
            if depth[vi, ui] == 0.0 or zi < depth[vi, ui]:
                depth[vi, ui] = float(zi)
        mask_dil = cv2.dilate(mask, np.ones((7, 7), dtype=np.uint8)) > 0
        ys, xs = np.where(mask > 0)
        feat = {
            "pcd": pcd,
            "centroid": pts_vis.mean(axis=0),
            "ext": float(np.ptp(pts_vis, axis=0).max()),
            "mask_dil": mask_dil,
            "mask_bbox": (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
            "depth": depth,
        }
        valid_frames.append((i, feat))

    opt_arr = np.stack(gt_poses, axis=0)
    s1_arr = np.stack(drifted_poses, axis=0)
    sel = list(range(8))

    # Must ACCEPT clean loop-closed opt_poses even though Stage-1 poses drifted 28 deg
    assert _validate_pose_graph_solution(
        opt_arr,
        s1_arr,
        sel,
        valid_frames,
        K,
        ref_ext=0.14,
        stage1_ext=0.18,
        n_loop_edges=2,
    ) is True

    # Must REJECT exploded/divergent poses
    bad_arr = opt_arr.copy()
    bad_arr[3, :3, 3] += np.array([5.0, 0.0, 0.0])
    assert _validate_pose_graph_solution(
        bad_arr,
        s1_arr,
        sel,
        valid_frames,
        K,
        ref_ext=0.14,
        stage1_ext=0.18,
        n_loop_edges=2,
    ) is False


def test_cooperative_cancel_event_raises_reconstruction_cancelled(tmp_path: Path, monkeypatch):
    import threading
    from e2e_model_free.conftest import make_synthetic_rgbd_orbit
    from src.model_free.reconstructor import (
        ReconstructionCancelledError,
        estimate_onboarding_poses,
        reconstruct_object_mesh,
    )
    from src.model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=6, H=96, W=128)
    cfg = OnboardingConfig(num_keyframes=4, sample_stride=1, min_mask_pixels=50, n_step=10, save_dir=str(tmp_path / "out"))

    # 1. Pre-set cancel_event stops estimate_onboarding_poses immediately
    ev = threading.Event()
    ev.set()
    with pytest.raises(ReconstructionCancelledError):
        estimate_onboarding_poses(synth["rgbs"], synth["depths_m"], synth["masks"], synth["K"], cfg, cancel_event=ev)

    # 2. Pre-set cancel_event stops reconstruct_object_mesh immediately without writing model.obj
    with pytest.raises(ReconstructionCancelledError):
        reconstruct_object_mesh(
            synth["rgbs"],
            synth["depths_m"],
            synth["masks"],
            synth["K"],
            cam_in_obs=synth["gt_cam_in_obs"],
            cfg=cfg,
            cancel_event=ev,
        )
    assert not (tmp_path / "out" / "model.obj").exists()

    # 3. Mid-training cancel_event inside NerfRunner.train raises ReconstructionCancelledError cleanly
    if str(FP_DIR) not in sys.path:
        sys.path.insert(0, str(FP_DIR))
    import bundlesdf.run_nerf as rn

    ev_mid = threading.Event()
    steps_ran = {"n": 0}

    class _CancelMidNerf:
        def __init__(self, cfg_in, *args, **kwargs):
            self.cfg = cfg_in
            self.models = {"pose_array": None}

        def train(self, cancel_event=None, cancel_exc_cls=None):
            for step in range(10):
                if cancel_event is not None and cancel_event.is_set():
                    raise (cancel_exc_cls or ReconstructionCancelledError)("cancelled mid-train")
                steps_ran["n"] += 1
                if step == 2:
                    ev_mid.set()

        def extract_mesh(self, *args, **kwargs):
            raise AssertionError("extract_mesh must not run after mid-train cancellation")

    monkeypatch.setattr(rn, "NerfRunner", _CancelMidNerf)
    monkeypatch.setattr(rn, "compute_scene_bounds", lambda *a, **kw: (1.0, np.zeros(3, dtype=np.float32), None, None))
    monkeypatch.setattr(
        rn,
        "preprocess_data",
        lambda rgbs, depths, masks, **kw: (rgbs, depths, masks, None, np.zeros((len(rgbs), 4, 4), dtype=np.float32)),
    )

    cfg_bundlesdf = OnboardingConfig(
        num_keyframes=4,
        sample_stride=1,
        min_mask_pixels=50,
        n_step=10,
        recon_method="bundlesdf",
        save_dir=str(tmp_path / "out"),
    )
    with pytest.raises(ReconstructionCancelledError):
        reconstruct_object_mesh(
            synth["rgbs"],
            synth["depths_m"],
            synth["masks"],
            synth["K"],
            cam_in_obs=synth["gt_cam_in_obs"],
            cfg=cfg_bundlesdf,
            cancel_event=ev_mid,
        )
    assert steps_ran["n"] == 3
    assert not (tmp_path / "out" / "model.obj").exists()


def test_hand_occlusion_filter_prunes_bg_and_marks_finger_occluders():
    from src.model_free.reconstructor import _filter_masks_and_build_occluders

    H, W = 160, 160
    rgb = np.full((1, H, W, 3), 40, dtype=np.uint8)
    depth = np.full((1, H, W), 1.60, dtype=np.float32)  # far room background
    mask = np.zeros((1, H, W), dtype=bool)

    # Object square [50:110, 50:110] at depth 0.60m, blue color (non-skin)
    rgb[0, 50:110, 50:110] = (30, 90, 210)
    depth[0, 50:110, 50:110] = 0.60
    mask[0, 50:110, 50:110] = True

    # Background bleed mistakenly inside Cutie mask [50:58, 102:110] at depth 1.50m
    depth[0, 50:58, 102:110] = 1.50

    # Finger occluder crossing in front of object inside mask [95:108, 65:75] at depth 0.44m
    depth[0, 95:108, 65:75] = 0.44
    rgb[0, 95:108, 65:75] = (210, 165, 135)

    # Hand holding object side in 60px ring outside mask [65:95, 112:135] at depth 0.58m (skin tone)
    depth[0, 65:95, 112:135] = 0.58
    rgb[0, 65:95, 112:135] = (215, 165, 135)

    clean_255, occ_01 = _filter_masks_and_build_occluders(rgb, depth, mask, cv2)

    # Background bleed removed from clean mask (and NOT marked as foreground occluder)
    assert int(clean_255[0, 52:56, 104:108].sum()) == 0
    assert int(occ_01[0, 52:56, 104:108].sum()) == 0

    # Closer finger inside mask removed from clean mask AND marked in occ_masks
    assert int(clean_255[0, 98:105, 68:72].sum()) == 0
    assert int(occ_01[0, 98:105, 68:72].sum()) > 0

    # Skin-colored hand next to object marked in occ_masks (protects fs_loss carving)
    assert int(occ_01[0, 72:88, 116:130].sum()) > 0

    # Clean object core preserved intact
    assert (clean_255[0, 60:88, 60:95] > 0).all()
    assert not np.any((clean_255[0] > 0) & (occ_01[0] > 0))


def test_solidify_interior_sdf_eliminates_hollow_shell_and_preserves_through_hole():
    import torch
    from skimage import measure

    if str(FP_DIR) not in sys.path:
        sys.path.insert(0, str(FP_DIR))
    from bundlesdf.nerf_runner import NerfRunner
    from Utils import glcam_in_cvcam

    # Build 6 orthographic-like perspective views (+/-X, +/-Y, +/-Z) at radius 2.5 in normalized space
    H, W = 96, 96
    K = np.array([[100.0, 0.0, W / 2.0], [0.0, 100.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _look_at_cvcam_in_ob(eye: np.ndarray, up: np.ndarray) -> np.ndarray:
        z_cam = -eye / np.linalg.norm(eye)  # camera +Z points toward origin
        x_cam = np.cross(z_cam, up)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)  # OpenCV +Y down-ish
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = x_cam
        T[:3, 1] = y_cam
        T[:3, 2] = z_cam
        T[:3, 3] = eye
        return T

    cam_specs = [
        (np.array([0.0, 0.0, 2.5]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, 0.0, -2.5]), np.array([0.0, 1.0, 0.0])),
        (np.array([2.5, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([-2.5, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, 2.5, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, -2.5, 0.0]), np.array([0.0, 0.0, 1.0])),
    ]
    cv_poses = [_look_at_cvcam_in_ob(e, u) for e, u in cam_specs]
    gl_poses = np.stack([T @ glcam_in_cvcam for T in cv_poses], axis=0).astype(np.float32)

    # Case A: Solid cube [-0.6, 0.6]^3 where octree valid_3d is ONLY a thin outer shell (0.40 <= linf <= 0.80)
    N = 33
    coords = np.linspace(-1.0, 1.0, N, dtype=np.float64)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    linf = np.maximum(np.maximum(np.abs(gx), np.abs(gy)), np.abs(gz))
    true_sdf = (linf - 0.60).astype(np.float32)

    # Thin shell octree leaves center core (linf < 0.40) outside valid_3d -> initialized to +1.0!
    valid_3d = (linf >= 0.40) & (linf <= 0.82)
    sigma_before = np.ones((N, N, N), dtype=np.float32)
    sigma_before[valid_3d] = true_sdf[valid_3d]

    # Without fix, marching cubes produces 2 nested surfaces (hollow shell!)
    v_raw, f_raw, _, _ = measure.marching_cubes(sigma_before, 0.0)
    m_raw = trimesh.Trimesh(v_raw, f_raw, process=True)
    assert len(m_raw.split(only_watertight=False)) == 2, "Expected hollow double-shell before fix"

    # Render exact masks & depths for the solid cube across the 6 views
    masks = np.zeros((6, H, W, 1), dtype=np.uint8)
    depths = np.full((6, H, W, 1), 99.0, dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    dirs_cam = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx)], axis=-1).astype(np.float64)
    for i, T_cv in enumerate(cv_poses):
        # Ray-AABB intersection with [-0.6, 0.6]^3 in object frame
        ro = T_cv[:3, 3]
        rd = dirs_cam @ T_cv[:3, :3].T  # (H, W, 3), note z_cam = t * 1.0
        inv_rd = np.where(np.abs(rd) > 1e-9, 1.0 / np.where(np.abs(rd) > 1e-9, rd, 1.0), 1e9)
        t0 = (-0.6 - ro) * inv_rd
        t1 = (0.6 - ro) * inv_rd
        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)
        hit = (tmax >= tmin) & (tmin > 0.1)
        masks[i, hit, 0] = 1
        depths[i, hit, 0] = tmin[hit].astype(np.float32)

    surf_pts = np.stack([gx[np.abs(linf - 0.6) < 0.08], gy[np.abs(linf - 0.6) < 0.08], gz[np.abs(linf - 0.6) < 0.08]], axis=1).astype(np.float32)

    dummy = NerfRunner.__new__(NerfRunner)
    dummy.cfg = {"near": 0.05, "far": 10.0, "sc_factor": 1.0, "n_step": 100, "trunc": 0.08, "trunc_start": 0.08, "trunc_decay_type": ""}
    dummy.global_step = 100
    dummy.images = np.zeros((6, H, W, 3), dtype=np.float32)
    dummy.masks = masks
    dummy.depths = depths
    dummy.occ_masks = None
    dummy.K = K
    dummy.H = H
    dummy.W = W
    dummy.build_octree_pts = surf_pts
    dummy.c2w_array = torch.from_numpy(gl_poses)
    dummy.models = {"pose_array": None}

    sigma_solid = dummy._solidify_interior_sdf(sigma_before.copy(), valid_3d, coords, coords, coords)
    assert float(sigma_solid[N // 2, N // 2, N // 2]) < 0.0, "Deep interior center must be negative (solid)"
    v_fix, f_fix, _, _ = measure.marching_cubes(sigma_solid, 0.0)
    m_fix = trimesh.Trimesh(v_fix, f_fix, process=True)
    comps = m_fix.split(only_watertight=False)
    assert len(comps) == 1, f"Expected single solid shell after fix, got {len(comps)} components"
    assert m_fix.is_watertight

    # Case B: Through-hole along Z (center pixel sees empty space in +/-Z views) must NOT be filled!
    masks_hole = masks.copy()
    depths_hole = depths.copy()
    # Punch a circular hole in the center of +/-Z views (indices 0 and 1)
    r2 = (xx - W / 2.0) ** 2 + (yy - H / 2.0) ** 2
    hole_2d = r2 <= 10.0 ** 2
    for z_idx in (0, 1):
        masks_hole[z_idx, hole_2d, 0] = 0
        depths_hole[z_idx, hole_2d, 0] = 99.0
    dummy.masks = masks_hole
    dummy.depths = depths_hole
    sigma_hole = dummy._solidify_interior_sdf(sigma_before.copy(), valid_3d, coords, coords, coords)
    assert float(sigma_hole[N // 2, N // 2, N // 2]) > 0.0, "Observed through-hole center must remain empty (+1)"


def test_realsense_depth_filters_chain_and_graceful_fallback():
    from types import SimpleNamespace
    from src.online.camera import RealSenseSource

    calls = []

    class _FakeFilter:
        def __init__(self, name, fail=False):
            self.name = name
            self.fail = fail
            self.options = {}

        def set_option(self, opt, val):
            self.options[opt] = val

        def process(self, frame):
            calls.append(self.name)
            if self.fail:
                raise RuntimeError(f"{self.name} boom")
            arr = np.asanyarray(frame.get_data()) + 1
            return SimpleNamespace(
                get_data=lambda a=arr: a,
                as_depth_frame=lambda a=arr: SimpleNamespace(get_data=lambda b=a: b),
            )

    fake_rs = SimpleNamespace(
        option=SimpleNamespace(filter_magnitude=1, filter_smooth_alpha=2, filter_smooth_delta=3),
        disparity_transform=lambda to_disp=True: _FakeFilter("disp_to" if to_disp else "disp_from"),
        spatial_filter=lambda: _FakeFilter("spatial"),
        temporal_filter=lambda: _FakeFilter("temporal"),
        hole_filling_filter=lambda mode=0: _FakeFilter(f"hole_{mode}"),
    )
    # 默认仅开启视差域空间保边滤波（关闭 temporal 拖影与 hole_filling 背景污染）
    filters = RealSenseSource._build_depth_filters(fake_rs)
    assert [f.name for f in filters] == ["disp_to", "spatial", "disp_from"]

    # 显式开启全部滤波时按官方顺序组装，且 hole_filling 使用 mode=0（严禁 mode=1）
    filters_all = RealSenseSource._build_depth_filters(
        fake_rs, enable_spatial=True, enable_temporal=True, enable_hole_filling=True
    )
    assert [f.name for f in filters_all] == ["disp_to", "spatial", "temporal", "disp_from", "hole_0"]

    rs_src = RealSenseSource(width=640, height=480, fps=30, enable_depth_filters=True)
    rs_src._open = True
    rs_src._K = np.eye(3, dtype=np.float64)
    rs_src._depth_scale = 0.001
    rs_src._depth_filters = filters
    rs_src._pipeline = SimpleNamespace(wait_for_frames=lambda ms: SimpleNamespace())
    rs_src._align = SimpleNamespace(
        process=lambda fs: SimpleNamespace(
            get_color_frame=lambda: SimpleNamespace(get_data=lambda: np.zeros((8, 8, 3), dtype=np.uint8)),
            get_depth_frame=lambda: SimpleNamespace(get_data=lambda: np.full((8, 8), 500, dtype=np.uint16)),
        )
    )

    frame = rs_src.read(timeout_s=0.1)
    assert frame is not None
    assert calls == ["disp_to", "spatial", "disp_from"]
    # Each of the 3 fake filters added +1 raw unit -> 503 * 0.001 = 0.503m
    assert np.allclose(frame.depth_m, 0.503, atol=1e-5)

    # Graceful fallback when a filter raises -> returns raw depth (0.500m) without crashing
    rs_src._depth_filters = [_FakeFilter("spatial"), _FakeFilter("temporal", fail=True)]
    frame_fb = rs_src.read(timeout_s=0.1)
    assert frame_fb is not None
    assert np.allclose(frame_fb.depth_m, 0.500, atol=1e-5)

    # Disabled depth filters skips processing entirely
    calls.clear()
    rs_off = RealSenseSource(width=640, height=480, fps=30, enable_depth_filters=False)
    rs_off._open = True
    rs_off._K = np.eye(3, dtype=np.float64)
    rs_off._depth_scale = 0.001
    rs_off._depth_filters = filters
    rs_off._pipeline = rs_src._pipeline
    rs_off._align = rs_src._align
    frame_off = rs_off.read(timeout_s=0.1)
    assert frame_off is not None and calls == []
    assert np.allclose(frame_off.depth_m, 0.500, atol=1e-5)


def test_preview3d_full_mesh_no_half_truncation_and_set_mesh():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.online.preview3d import OnboardingPreview3DWidget

    app = QApplication.instance() or QApplication([])

    # Build a >9,000-face box mesh whose faces are sorted strictly along X (like Marching Cubes!)
    box = trimesh.creation.box(extents=[0.16, 0.12, 0.10])
    while len(box.faces) < 9500:
        box = box.subdivide()
    f_centers_x = box.vertices[box.faces].mean(axis=1)[:, 0]
    order = np.argsort(f_centers_x)
    sorted_faces = box.faces[order]
    sorted_mesh = trimesh.Trimesh(vertices=box.vertices.copy(), faces=sorted_faces, process=False)
    sorted_mesh.visual.vertex_colors = np.full((len(sorted_mesh.vertices), 4), [90, 210, 140, 255], dtype=np.uint8)
    assert len(sorted_mesh.faces) > 9000

    w = OnboardingPreview3DWidget()
    w.resize(320, 240)
    w._yaw_deg = 0.0
    w._pitch_deg = 0.0
    w._zoom = 1.0

    # 1. Empty state must not paint bright RGB origin axes in center where placeholder sits
    img_empty = w._render_to_image(320, 240)
    bpl = img_empty.bytesPerLine()
    arr_empty = np.frombuffer(img_empty.bits(), dtype=np.uint8).reshape(240, bpl)[:, : 320 * 3].reshape(240, 320, 3).copy()
    center_patch = arr_empty[90:150, 130:190]
    assert int(center_patch.max()) < 80, "Empty state should not draw bright origin axes over placeholder"

    # 2. set_mesh with cam_poses renders BOTH left (X < 0) and right (X > 0) halves completely!
    cam_poses = np.tile(np.eye(4, dtype=np.float32), (8, 1, 1))
    for k in range(8):
        th = 2.0 * np.pi * k / 8.0
        cam_poses[k, :3, 3] = [0.22 * np.cos(th), 0.0, 0.22 * np.sin(th)]

    w.set_mesh(sorted_mesh, cam_poses=cam_poses)
    img_mesh = w._render_to_image(320, 240)
    bpl_m = img_mesh.bytesPerLine()
    arr_mesh = np.frombuffer(img_mesh.bits(), dtype=np.uint8).reshape(240, bpl_m)[:, : 320 * 3].reshape(240, 320, 3).copy()
    bg = np.array([15, 20, 27], dtype=np.int16)
    green_fg = (arr_mesh[:, :, 1].astype(np.int16) - arr_mesh[:, :, 0].astype(np.int16) > 35) & (
        np.abs(arr_mesh.astype(np.int16) - bg).max(axis=2) > 40
    )
    left_px = int(green_fg[:, :160].sum())
    right_px = int(green_fg[:, 160:].sum())
    assert left_px > 400 and right_px > 400, (
        f"Half-mesh truncation detected! left_px={left_px}, right_px={right_px}"
    )
    assert min(left_px, right_px) / max(left_px, right_px) > 0.70

    # 3. Decimation for huge (>30k faces) meshes must preserve full X bounds without chopping!
    huge = sorted_mesh.subdivide()  # > 38k faces
    assert len(huge.faces) > OnboardingPreview3DWidget._MAX_DIRECT_FACES
    mv_d, mf_d, _ = OnboardingPreview3DWidget._decimate_mesh_for_preview(
        np.asarray(huge.vertices, dtype=np.float32),
        np.asarray(huge.faces, dtype=np.int32),
        None,
        max_faces=OnboardingPreview3DWidget._MAX_DIRECT_FACES,
    )
    used_x = mv_d[np.unique(mf_d.reshape(-1)), 0]
    assert float(used_x.min()) < -0.07 and float(used_x.max()) > 0.07
    assert len(mf_d) <= OnboardingPreview3DWidget._MAX_DIRECT_FACES
    _ = app


# =============================================================================
# 7. M4 Hybrid Architecture Contracts (Config, Dispatch, Cancel, Span) (CPU)
# =============================================================================


def test_onboarding_config_recon_and_pose_validation(tmp_path: Path):
    from e2e_model_free.conftest import make_synthetic_rgbd_orbit
    from src.model_free.reconstructor import _validate_config, estimate_onboarding_poses
    from src.model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=4, H=96, W=128)

    for bad_cfg in (
        OnboardingConfig(recon_method="invalid"),
        OnboardingConfig(recon_method=None),
        OnboardingConfig(recon_method=123),
        OnboardingConfig(pose_method="invalid"),
        OnboardingConfig(pose_method=None),
        OnboardingConfig(tex_res=63),
        OnboardingConfig(tex_res=4097),
        OnboardingConfig(tex_res=0),
        OnboardingConfig(tex_res=-1),
        OnboardingConfig(tex_res=True),
        OnboardingConfig(tex_res=False),
        OnboardingConfig(tex_res=256.5),
        OnboardingConfig(tex_res="512"),
        OnboardingConfig(max_faces=99),
        OnboardingConfig(max_faces=0),
        OnboardingConfig(max_faces=-5),
        OnboardingConfig(max_faces=True),
        OnboardingConfig(max_faces=False),
        OnboardingConfig(max_faces=1000.5),
        OnboardingConfig(max_faces="1000"),
        OnboardingConfig(refine_poses_render="true"),
        OnboardingConfig(refine_poses_render=1),
        OnboardingConfig(refine_poses_render=0),
        OnboardingConfig(refine_poses_render=None),
    ):
        with pytest.raises(ValueError):
            _validate_config(bad_cfg)
        with pytest.raises(ValueError):
            estimate_onboarding_poses(
                synth["rgbs"], synth["depths_m"], synth["masks"], synth["K"], bad_cfg
            )

    for rm in ("auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "bundlesdf"):
        for pm in ("auto", "vggt", "loftr_icp", "icp_sift"):
            _validate_config(OnboardingConfig(recon_method=rm, pose_method=pm))

    _validate_config(
        OnboardingConfig(tex_res=64, max_faces=100, refine_poses_render=np.bool_(False))
    )
    _validate_config(
        OnboardingConfig(tex_res=4096, max_faces=50000, refine_poses_render=np.bool_(True))
    )


def test_cooperative_cancel_event_2dgs_and_tsdf_nvdiffrast(tmp_path: Path, monkeypatch):
    import threading
    from e2e_model_free.conftest import make_synthetic_rgbd_orbit
    from src.model_free import gs_reconstructor, tsdf_reconstructor
    from src.model_free.reconstructor import ReconstructionCancelledError, reconstruct_object_mesh
    from src.model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=5, H=96, W=128)

    # 1. tsdf_nvdiffrast: mid-integration cancellation raises ReconstructionCancelledError without writing model.obj
    ev_tsdf = threading.Event()
    real_clean = tsdf_reconstructor.clean_foreground_depth
    calls_tsdf = {"n": 0}

    def _cancel_on_second_clean(*args, **kwargs):
        calls_tsdf["n"] += 1
        out = real_clean(*args, **kwargs)
        if calls_tsdf["n"] >= 2:
            ev_tsdf.set()
        return out

    monkeypatch.setattr(tsdf_reconstructor, "clean_foreground_depth", _cancel_on_second_clean)
    out_tsdf = tmp_path / "out_tsdf_cancel"
    cfg_tsdf = OnboardingConfig(
        num_keyframes=4,
        sample_stride=1,
        min_mask_pixels=50,
        recon_method="tsdf_nvdiffrast",
        tex_res=128,
        save_dir=str(out_tsdf),
    )
    with pytest.raises(ReconstructionCancelledError):
        reconstruct_object_mesh(
            synth["rgbs"],
            synth["depths_m"],
            synth["masks"],
            synth["K"],
            cam_in_obs=synth["gt_cam_in_obs"],
            cfg=cfg_tsdf,
            cancel_event=ev_tsdf,
        )
    assert calls_tsdf["n"] == 2
    assert not (out_tsdf / "model.obj").exists()

    # 2. 2dgs: pre-set cancel_event stops reconstruct_mesh_2dgs immediately before GPU check
    ev_pre = threading.Event()
    ev_pre.set()
    with pytest.raises(ReconstructionCancelledError):
        gs_reconstructor.reconstruct_mesh_2dgs(
            synth["rgbs"],
            synth["depths_m"],
            synth["masks"],
            synth["K"],
            synth["gt_cam_in_obs"],
            OnboardingConfig(recon_method="2dgs"),
            cancel_event=ev_pre,
        )

    # 3. 2dgs: mid-training cooperative cancellation via reconstruct_object_mesh
    ev_2dgs = threading.Event()
    steps_2dgs = {"n": 0}

    def _fake_2dgs_cancel(
        rgbs, depths, masks, K, cam_in_obs, cfg, *, occ_masks=None, cancel_event=None
    ):
        for step in range(8):
            gs_reconstructor._check_cancel(cancel_event)
            steps_2dgs["n"] += 1
            if step == 2 and cancel_event is not None:
                cancel_event.set()
        raise AssertionError("2DGS loop should have raised ReconstructionCancelledError")

    monkeypatch.setattr(gs_reconstructor, "is_2dgs_available", lambda: True)
    monkeypatch.setattr(gs_reconstructor, "reconstruct_mesh_2dgs", _fake_2dgs_cancel)

    out_2dgs = tmp_path / "out_2dgs_cancel"
    cfg_2dgs = OnboardingConfig(
        num_keyframes=4,
        sample_stride=1,
        min_mask_pixels=50,
        recon_method="2dgs",
        save_dir=str(out_2dgs),
    )
    with pytest.raises(ReconstructionCancelledError):
        reconstruct_object_mesh(
            synth["rgbs"],
            synth["depths_m"],
            synth["masks"],
            synth["K"],
            cam_in_obs=synth["gt_cam_in_obs"],
            cfg=cfg_2dgs,
            cancel_event=ev_2dgs,
        )
    assert steps_2dgs["n"] == 3
    assert not (out_2dgs / "model.obj").exists()


def test_single_view_and_backend_dispatch_contracts(tmp_path: Path, monkeypatch):
    from e2e_model_free.conftest import make_synthetic_rgbd_orbit
    from src.model_free import gs_reconstructor, sam3d_reconstructor
    from src.model_free.reconstructor import reconstruct_object_mesh
    from src.model_free.types import OnboardingConfig

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=4, H=96, W=128)
    rgb1 = synth["rgbs"][:1]
    dep1 = synth["depths_m"][:1]
    msk1 = synth["masks"][:1]

    # Force sam3d unavailable for deterministic fallback / error testing
    monkeypatch.setattr(sam3d_reconstructor, "_resolve_sam3d_paths", lambda: (None, None, None))
    monkeypatch.setattr(gs_reconstructor, "is_2dgs_available", lambda: False)

    # 1. N == 1 with recon_method="auto" and valid depth -> depth-extrusion visual hull fallback
    save_1v = tmp_path / "single_view_hull"
    cfg_1v = OnboardingConfig(
        recon_method="auto",
        tex_res=128,
        max_faces=4000,
        save_dir=str(save_1v),
    )
    res_1v = reconstruct_object_mesh(rgb1, dep1, msk1, synth["K"], cfg=cfg_1v)
    assert res_1v.cam_in_obs.shape == (1, 4, 4)
    assert res_1v.keyframe_indices == [0]
    assert len(res_1v.mesh.vertices) > 0 and len(res_1v.mesh.faces) > 0
    assert res_1v.metrics["recon_method"] == "single_view_depth_hull"
    assert res_1v.metrics["sam3d_used"] is False
    assert (save_1v / "model.obj").is_file()
    assert (save_1v / "material.mtl").is_file()
    assert (save_1v / "material_0.png").is_file()
    assert hasattr(res_1v.mesh.visual, "uv") and res_1v.mesh.visual.uv is not None

    # 2. N == 1 with < 25 valid depth pixels and sam3d absent -> ValueError
    dep_sparse = np.zeros_like(dep1)
    ys, xs = np.nonzero(msk1[0])
    for py, px in zip(ys[:10], xs[:10]):
        dep_sparse[0, py, px] = dep1[0, py, px]
    with pytest.raises(ValueError, match=">= 25 valid foreground depth pixels"):
        reconstruct_object_mesh(rgb1, dep_sparse, msk1, synth["K"], cfg=OnboardingConfig(recon_method="auto"))

    # 3. Explicit recon_method="sam3d" without checkpoint -> actionable RuntimeError (no silent fallback)
    with pytest.raises(RuntimeError, match="SAM 3D Objects"):
        reconstruct_object_mesh(rgb1, dep1, msk1, synth["K"], cfg=OnboardingConfig(recon_method="sam3d"))

    # 4. Explicit multi-view methods with N == 1 -> ValueError
    for mv_method in ("2dgs", "tsdf_nvdiffrast", "bundlesdf"):
        with pytest.raises(ValueError, match="At least 2 frames"):
            reconstruct_object_mesh(
                rgb1, dep1, msk1, synth["K"], cfg=OnboardingConfig(recon_method=mv_method)
            )

    # 5. N >= 2 with explicit recon_method="2dgs" when gsplat/CUDA unavailable -> RuntimeError
    with pytest.raises(RuntimeError, match="recon_method='2dgs'"):
        reconstruct_object_mesh(
            synth["rgbs"],
            synth["depths_m"],
            synth["masks"],
            synth["K"],
            cam_in_obs=synth["gt_cam_in_obs"],
            cfg=OnboardingConfig(num_keyframes=4, sample_stride=1, min_mask_pixels=50, recon_method="2dgs"),
        )

    # 6. N >= 2 with recon_method="auto" when gsplat/CUDA unavailable -> graceful fallback to tsdf_nvdiffrast
    save_mv = tmp_path / "auto_tsdf_fallback"
    res_mv = reconstruct_object_mesh(
        synth["rgbs"],
        synth["depths_m"],
        synth["masks"],
        synth["K"],
        cam_in_obs=synth["gt_cam_in_obs"],
        cfg=OnboardingConfig(
            num_keyframes=4,
            sample_stride=1,
            min_mask_pixels=50,
            recon_method="auto",
            tex_res=128,
            max_faces=4000,
            save_dir=str(save_mv),
        ),
    )
    assert res_mv.metrics["recon_method"] == "tsdf_nvdiffrast"
    assert len(res_mv.mesh.vertices) > 0 and len(res_mv.mesh.faces) > 0
    assert (save_mv / "model.obj").is_file()
    assert (save_mv / "material_0.png").is_file()


def test_full_span_candidate_sampling_beats_60_frame_truncation(tmp_path: Path):
    from e2e_model_free.conftest import make_synthetic_rgbd_orbit
    from src.model_free.pose_estimator import _sample_candidate_indices
    from src.model_free.reconstructor import estimate_onboarding_poses
    from src.model_free.types import OnboardingConfig

    cfg_200 = OnboardingConfig(max_onboarding_frames=60, sample_stride=1, num_keyframes=36)
    cands = _sample_candidate_indices(200, cfg_200)
    assert len(cands) == 60
    assert cands == sorted(set(cands))
    assert cands[0] == 0 and cands[-1] == 199
    assert sum(1 for idx in cands if idx >= 60) >= 40

    # End-to-end estimate_onboarding_poses over 80 frames with max_onboarding_frames=20
    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=80, H=64, W=80)
    cfg_80 = OnboardingConfig(
        max_onboarding_frames=20,
        sample_stride=1,
        num_keyframes=12,
        min_mask_pixels=40,
        min_rot_deg=1.0,
        min_trans_m=0.005,
        pose_method="icp_sift",
        refine_poses_render=False,
    )
    kf_indices, poses, metrics = estimate_onboarding_poses(
        synth["rgbs"], synth["depths_m"], synth["masks"], synth["K"], cfg_80
    )
    assert metrics["n_candidates"] == 20
    assert max(kf_indices) > 60
    assert poses.shape == (len(kf_indices), 4, 4)


# =============================================================================
# 8. Code Review Regressions (SE(3) Grad, Thread-Local glctx, LoFTR, BundleSDF)
# =============================================================================


def test_axis_angle_to_se3_nonzero_grad_and_convergence_from_zero():
    import torch
    from scipy.spatial.transform import Rotation
    from src.model_free.gs_reconstructor import _axis_angle_to_se3

    # 1. Exact Jacobian at d_rot == 0: dR/d(w_i)|_0 == skew(e_i) (non-zero, finite, no NaN)
    d_rot = torch.zeros((1, 3), dtype=torch.float64, requires_grad=True)
    d_trans = torch.zeros((1, 3), dtype=torch.float64, requires_grad=True)
    T0 = _axis_angle_to_se3(d_rot, d_trans)
    R0 = T0[0, :3, :3]
    torch.testing.assert_close(R0, torch.eye(3, dtype=torch.float64))

    # d(R[2, 1])/dw_x = +1, d(R[0, 2])/dw_y = +1, d(R[1, 0])/dw_z = +1
    loss_jac = R0[2, 1] + 2.0 * R0[0, 2] + 3.0 * R0[1, 0]
    loss_jac.backward()
    assert d_rot.grad is not None and torch.all(torch.isfinite(d_rot.grad))
    torch.testing.assert_close(
        d_rot.grad[0], torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), atol=1e-12, rtol=1e-12
    )

    # 2. Proper SO(3) accuracy across tiny, boundary (1e-4), medium, and large angles
    test_vecs = np.array(
        [
            [0.0, 0.0, 0.0],
            [1e-7, -2e-7, 1e-7],
            [1e-4, 0.0, 0.0],
            [0.25, -0.4, 0.15],
            [0.0, 0.0, np.pi * 0.5],
            [1.1, -0.8, 0.9],
        ],
        dtype=np.float64,
    )
    T_batch = _axis_angle_to_se3(
        torch.tensor(test_vecs, dtype=torch.float64),
        torch.zeros((len(test_vecs), 3), dtype=torch.float64),
    )
    for i, w in enumerate(test_vecs):
        R_ref = Rotation.from_rotvec(w).as_matrix()
        R_got = T_batch[i, :3, :3].detach().numpy()
        np.testing.assert_allclose(R_got, R_ref, atol=1e-10)
        np.testing.assert_allclose(R_got.T @ R_got, np.eye(3), atol=1e-10)
        assert abs(float(np.linalg.det(R_got)) - 1.0) < 1e-10

    # 3. Adam optimization initialized strictly at d_rot == 0 converges to a 90-deg target rotation
    target_R = torch.tensor(
        Rotation.from_euler("xyz", [35.0, -50.0, 90.0], degrees=True).as_matrix(),
        dtype=torch.float32,
    )
    w_param = torch.nn.Parameter(torch.zeros((1, 3), dtype=torch.float32))
    t_zero = torch.zeros((1, 3), dtype=torch.float32)
    opt = torch.optim.Adam([w_param], lr=0.05)
    for _ in range(200):
        opt.zero_grad()
        R_cur = _axis_angle_to_se3(w_param, t_zero)[0, :3, :3]
        loss = torch.sum((R_cur - target_R) ** 2)
        loss.backward()
        opt.step()
    final_err = float(torch.linalg.norm(_axis_angle_to_se3(w_param, t_zero)[0, :3, :3] - target_R).item())
    assert float(torch.linalg.norm(w_param).item()) > 0.5
    assert final_err < 1e-3, f"Rotation failed to converge from d_rot=0 (err={final_err})"


def test_loftr_cache_transient_error_not_cached_and_clear(monkeypatch):
    import types as pytypes
    from src.model_free import pose_estimator

    pose_estimator.clear_loftr_cache()
    attempts = {"n": 0}

    class _FakeLoFTR:
        def __init__(self, pretrained="outdoor"):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("CUDA out of memory")

        def eval(self):
            return self

        def to(self, _dev):
            return self

    fake_kornia = pytypes.ModuleType("kornia")
    fake_feat = pytypes.ModuleType("kornia.feature")
    fake_feat.LoFTR = _FakeLoFTR
    fake_kornia.feature = fake_feat
    monkeypatch.setitem(sys.modules, "kornia", fake_kornia)
    monkeypatch.setitem(sys.modules, "kornia.feature", fake_feat)

    try:
        # First call fails transiently -> returns None but must NOT poison _LOFTR_CACHE
        assert pose_estimator._get_loftr_matcher("cpu") is None
        assert "cpu" not in pose_estimator._LOFTR_CACHE

        # Second call retries and succeeds
        m = pose_estimator._get_loftr_matcher("cpu")
        assert isinstance(m, _FakeLoFTR)
        assert attempts["n"] == 2
        # Third call hits cache
        assert pose_estimator._get_loftr_matcher("cpu") is m
        assert attempts["n"] == 2

        pose_estimator.clear_loftr_cache()
        assert len(pose_estimator._LOFTR_CACHE) == 0
    finally:
        pose_estimator.clear_loftr_cache()


def test_texture_baker_glctx_thread_local_isolation(monkeypatch):
    import threading
    import types as pytypes
    from src.model_free import texture_baker

    created = []

    class _StubCtx:
        def __init__(self, device=None):
            self.device = device
            self.tid = threading.get_ident()
            created.append(self)

    fake_dr = pytypes.ModuleType("nvdiffrast")
    fake_dr_torch = pytypes.ModuleType("nvdiffrast.torch")
    fake_dr_torch.RasterizeCudaContext = _StubCtx
    fake_dr.torch = fake_dr_torch
    monkeypatch.setitem(sys.modules, "nvdiffrast", fake_dr)
    monkeypatch.setitem(sys.modules, "nvdiffrast.torch", fake_dr_torch)
    monkeypatch.setattr(texture_baker, "_GLCTX_TLS", threading.local())

    import torch

    dev0 = torch.device("cuda:0")
    c_main_1 = texture_baker._get_glctx(dev0)
    c_main_2 = texture_baker._get_glctx(dev0)
    assert c_main_1 is c_main_2

    other_ctxs: list = []

    def _worker():
        other_ctxs.append(texture_baker._get_glctx(dev0))
        other_ctxs.append(texture_baker._get_glctx(dev0))

    t = threading.Thread(target=_worker)
    t.start()
    t.join(timeout=5.0)
    assert len(other_ctxs) == 2
    assert other_ctxs[0] is other_ctxs[1]
    assert other_ctxs[0] is not c_main_1


def test_bundlesdf_run_nerf_restores_global_determinism_flags(tmp_path: Path, monkeypatch):
    import torch
    from e2e_model_free.conftest import make_synthetic_rgbd_orbit

    if str(FP_DIR) not in sys.path:
        sys.path.insert(0, str(FP_DIR))
    from bundlesdf import run_nerf

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=3, H=48, W=64)

    class _MutatingNerfRunner:
        def __init__(self, *args, **kwargs):
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = False
            if hasattr(torch.backends.cuda, "matmul") and hasattr(torch.backends.cuda.matmul, "allow_tf32"):
                torch.backends.cuda.matmul.allow_tf32 = False
            raise RuntimeError("stop after mutating global flags")

    monkeypatch.setattr(run_nerf, "NerfRunner", _MutatingNerfRunner)

    # Snapshot outer test state so we leave global flags clean after test
    orig_det = torch.are_deterministic_algorithms_enabled()
    orig_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    orig_cdet = torch.backends.cudnn.deterministic
    orig_cbench = torch.backends.cudnn.benchmark
    orig_ctf32 = getattr(torch.backends.cudnn, "allow_tf32", None)
    orig_mtf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", None)

    try:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        if orig_ctf32 is not None:
            torch.backends.cudnn.allow_tf32 = True
        if orig_mtf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = True

        with pytest.raises(RuntimeError, match="stop after mutating global flags"):
            run_nerf.run_neural_object_field(
                {"dbscan_eps": 0.05, "dbscan_eps_min_samples": 5, "mesh_resolution": 0.01},
                synth["K"].astype(np.float32),
                synth["rgbs"],
                synth["depths_m"],
                synth["masks"],
                synth["gt_cam_in_obs"],
                debug=0,
                save_dir=None,
            )

        assert torch.are_deterministic_algorithms_enabled() is False
        assert torch.backends.cudnn.deterministic is False
        assert torch.backends.cudnn.benchmark is True
        if orig_ctf32 is not None:
            assert torch.backends.cudnn.allow_tf32 is True
        if orig_mtf32 is not None:
            assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.use_deterministic_algorithms(orig_det, warn_only=orig_warn)
        torch.backends.cudnn.deterministic = orig_cdet
        torch.backends.cudnn.benchmark = orig_cbench
        if orig_ctf32 is not None:
            torch.backends.cudnn.allow_tf32 = orig_ctf32
        if orig_mtf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = orig_mtf32


