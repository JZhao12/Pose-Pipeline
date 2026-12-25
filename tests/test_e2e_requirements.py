"""Opaque-box, requirement-driven 4-tier E2E test suite for Pose-Pipeline (R1–R5).

Rules:
- Zero top-level imports of M1–M4 newly added symbols so `pytest --collect-only`
  always succeeds while milestones are built in parallel.
- Zero false passes: missing M1–M4 symbols/flags fail cleanly without skipping.
- GPU tests are gated by `PP_GPU_TESTS=1` via `e2e_helpers.GPU_SKIP`.
"""
from __future__ import annotations

import ast
import glob
import importlib.metadata as importlib_metadata
import inspect
import json
import logging
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from e2e_helpers import (
    DEFAULT_K,
    GPU_SKIP,
    OFFLINE_DIR,
    ROOT,
    SRC_DIR,
    YCBV_DIR,
    MockCutie,
    MockFoundationPose,
    MockReDetector,
    MockScorer,
    geodesic_step_angles_deg,
    make_bop_subset_sandbox,
    make_offline_sandbox,
    make_offline_seq,
    make_pose,
    pose_diff,
    read_readme_sections,
    rms,
    run_cli,
    run_python_code,
    spin_axis_step_angles_deg,
)


# =============================================================================
# Shared Monkeypatch Helper for CPU Runner Tests
# =============================================================================
def _patch_runner_mocks(
    monkeypatch,
    runner_mod,
    mock_cutie: MockCutie | None = None,
    mock_redetector: MockReDetector | None = None,
    fp_factory=None,
    fake_reader_cls=None,
):
    """Patch GPU/CUDA constructors inside a runner module without touching M1–M4 logic."""
    import multi_tracker

    if fp_factory is None:
        fp_factory = MockFoundationPose

    monkeypatch.setattr(multi_tracker, "FoundationPose", fp_factory)

    # Patch FoundationPose.estimater predictors if imported by runner
    import FoundationPose.estimater as fp_est

    class _DummyPredictor:
        def __init__(self, *a, **kw):
            pass

    class _DummyDr:
        @staticmethod
        def RasterizeCudaContext(*a, **kw):
            return object()

    monkeypatch.setattr(fp_est, "ScorePredictor", _DummyPredictor)
    monkeypatch.setattr(fp_est, "PoseRefinePredictor", _DummyPredictor)
    monkeypatch.setattr(fp_est, "dr", _DummyDr)

    for attr, val in (
        ("ScorePredictor", _DummyPredictor),
        ("PoseRefinePredictor", _DummyPredictor),
        ("dr", _DummyDr),
    ):
        if hasattr(runner_mod, attr):
            monkeypatch.setattr(runner_mod, attr, val)

    if mock_cutie is not None:
        import VOT

        monkeypatch.setattr(VOT, "Cutie", lambda *a, **kw: mock_cutie)
        if hasattr(runner_mod, "Cutie"):
            monkeypatch.setattr(runner_mod, "Cutie", lambda *a, **kw: mock_cutie)

    if mock_redetector is not None:
        import redetector

        monkeypatch.setattr(redetector, "CnosReDetector", lambda *a, **kw: mock_redetector)
        if hasattr(runner_mod, "CnosReDetector"):
            monkeypatch.setattr(runner_mod, "CnosReDetector", lambda *a, **kw: mock_redetector)

    if fake_reader_cls is not None:
        import FoundationPose.datareader as fp_dr

        monkeypatch.setattr(fp_dr, "YcbineoatReader", fake_reader_cls)


def _make_fake_reader_cls(video_dir_override=None):
    class _FakeYcbineoatReader:
        def __init__(self, video_dir, shorter_side=None, zfar=np.inf):
            vd = video_dir_override or video_dir
            self.K = np.loadtxt(os.path.join(vd, "cam_K.txt")).reshape(3, 3)
            self.color_files = sorted(glob.glob(os.path.join(vd, "rgb", "*.png")))
            self.id_strs = [os.path.splitext(os.path.basename(p))[0] for p in self.color_files]

        def __len__(self):
            return len(self.color_files)

        def get_color(self, i):
            return cv2.imread(self.color_files[i])[..., ::-1].copy()

    return _FakeYcbineoatReader


# =============================================================================
# TIER 1: Feature Coverage (R1–R5 / F1–F7) — 27 Tests
# =============================================================================

# --- T1-R3: Determinism (F1 — 5 tests) ---


def test_t1_r3_configure_determinism_sets_env_and_flags():
    from utils.pose_utils import configure_determinism
    import random

    ret = configure_determinism(42)
    assert ret == 42
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    assert torch.are_deterministic_algorithms_enabled() is True
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False

    py_a, np_a, th_a = random.random(), float(np.random.rand()), float(torch.rand(1).item())
    configure_determinism(42)
    py_b, np_b, th_b = random.random(), float(np.random.rand()), float(torch.rand(1).item())
    assert py_a == py_b
    assert np_a == np_b
    assert th_a == th_b


def test_t1_r3_compute_mesh_diameter_invariant_to_global_rng():
    import sys

    fp_dir = os.path.join(ROOT, "FoundationPose")
    if fp_dir not in sys.path:
        sys.path.insert(0, fp_dir)
    from Utils import compute_mesh_diameter

    rng = np.random.default_rng(7)
    pts = rng.normal(size=(15000, 3)).astype(np.float64)

    np.random.seed(1)
    d1 = float(compute_mesh_diameter(model_pts=pts, n_sample=10000))

    np.random.seed(99999)
    _ = np.random.rand(50)
    d2 = float(compute_mesh_diameter(model_pts=pts, n_sample=10000))

    assert d1 == d2

    ball_mesh_path = os.path.join(OFFLINE_DIR, "ball_D435", "mesh", "mesh.obj")
    if os.path.isfile(ball_mesh_path):
        ball_pts = np.asarray(trimesh.load(ball_mesh_path, force="mesh").vertices, dtype=np.float64)
        np.random.seed(11)
        b1 = float(compute_mesh_diameter(model_pts=ball_pts, n_sample=10000))
        np.random.seed(88888)
        _ = np.random.rand(25)
        b2 = float(compute_mesh_diameter(model_pts=ball_pts, n_sample=10000))
        assert b1 == b2


def test_t1_r3_set_seed_enables_deterministic_algorithms():
    code = """
import sys, torch
sys.path.insert(0, 'FoundationPose')
from Utils import set_seed
set_seed(0)
assert torch.are_deterministic_algorithms_enabled() is True
assert torch.backends.cudnn.deterministic is True
assert torch.backends.cudnn.benchmark is False
print("SET_SEED_OK")
"""
    proc = run_python_code(code)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "SET_SEED_OK" in proc.stdout


def test_t1_r3_runner_early_determinism_init_cpu_mock(tmp_path):
    seq_dir = make_offline_seq(tmp_path / "offline" / "det_box", n_frames=3)
    res_a = tmp_path / "res_a"
    res_b = tmp_path / "res_b"

    script = """
import json, os, sys, numpy as np, torch, cv2
sys.path.insert(0, 'src')
sys.path.insert(0, 'FoundationPose')
sys.path.insert(0, 'tests')
import run_offline
import FoundationPose.estimater as fp_est
import FoundationPose.datareader as fp_dr
import VOT
import multi_tracker
from e2e_helpers import MockFoundationPose, MockCutie, make_pose

det_flags = {}

class _SpyPred:
    def __init__(self, *a, **kw):
        det_flags["predictor_det"] = torch.are_deterministic_algorithms_enabled()
        det_flags["cublas"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

class _SpyDr:
    @staticmethod
    def RasterizeCudaContext(*a, **kw):
        return object()

class _SpyFP(MockFoundationPose):
    def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=5):
        det_flags["register_det"] = torch.are_deterministic_algorithms_enabled()
        noise = float(np.random.rand()) * 1e-4 + float(torch.rand(1).item()) * 1e-4
        self.next_reg_pose = make_pose((noise, 0.0, 0.6), deg=10.0)
        return super().register(K, rgb, depth, ob_mask, ob_id=ob_id, glctx=glctx, iteration=iteration)

class _Reader:
    def __init__(self, video_dir, shorter_side=None, zfar=np.inf):
        self.K = np.loadtxt(os.path.join(video_dir, "cam_K.txt")).reshape(3, 3)
        self.files = sorted(os.listdir(os.path.join(video_dir, "rgb")))
        self.id_strs = [os.path.splitext(f)[0] for f in self.files]
        self._dir = video_dir
    def __len__(self): return len(self.files)
    def get_color(self, i): return cv2.imread(os.path.join(self._dir, "rgb", self.files[i]))[..., ::-1].copy()

fp_est.ScorePredictor = _SpyPred
fp_est.PoseRefinePredictor = _SpyPred
fp_est.dr = _SpyDr
fp_dr.YcbineoatReader = _Reader
VOT.Cutie = lambda *a, **kw: MockCutie()
if hasattr(run_offline, "Cutie"):
    run_offline.Cutie = VOT.Cutie
multi_tracker.FoundationPose = _SpyFP

# Pollute RNG right before pose_track; runner must reset determinism early!
import random
pollute_seed = int(os.environ["PP_TEST_POLLUTE_SEED"])
random.seed(pollute_seed)
np.random.seed(pollute_seed)
torch.manual_seed(pollute_seed)

run_offline.pose_track(os.environ["PP_TEST_SEQ_DIR"], os.environ["PP_TEST_RES_DIR"], 1, 1, 0.05, show_vis=False)
assert det_flags.get("predictor_det") is True, det_flags
assert det_flags.get("register_det") is True, det_flags
assert det_flags.get("cublas") == ":4096:8", det_flags
print("EARLY_DET_OK")
"""
    p_a = run_python_code(
        script,
        extra_env={"PP_TEST_POLLUTE_SEED": "11", "PP_TEST_SEQ_DIR": str(seq_dir), "PP_TEST_RES_DIR": str(res_a)},
        unset_env=("CUBLAS_WORKSPACE_CONFIG",),
    )
    p_b = run_python_code(
        script,
        extra_env={"PP_TEST_POLLUTE_SEED": "999", "PP_TEST_SEQ_DIR": str(seq_dir), "PP_TEST_RES_DIR": str(res_b)},
        unset_env=("CUBLAS_WORKSPACE_CONFIG",),
    )
    assert p_a.returncode == 0, f"stderr:\n{p_a.stderr}\nstdout:\n{p_a.stdout}"
    assert p_b.returncode == 0, f"stderr:\n{p_b.stderr}\nstdout:\n{p_b.stdout}"
    poses_a = np.load(res_a / "pose.npy")
    poses_b = np.load(res_b / "pose.npy")
    assert np.array_equal(poses_a, poses_b, equal_nan=True)


@GPU_SKIP
def test_t1_r3_gpu_first_frame_register_and_sym_stats_bitwise_exact(tmp_path):
    sb_a = make_offline_sandbox(tmp_path / "run_a", ["ball_D435"], num_frames=10)
    sb_b = make_offline_sandbox(tmp_path / "run_b", ["ball_D435"], num_frames=10)
    cmd = [
        "src/run_offline.py",
        "--testcase",
        "ball_D435",
        "--no_vis",
        "--est_refine_iter",
        "5",
        "--track_refine_iter",
        "2",
    ]
    proc_a = run_cli(cmd, cwd=sb_a)
    proc_b = run_cli(cmd, cwd=sb_b)
    assert proc_a.returncode == 0, proc_a.stderr[-3000:]
    assert proc_b.returncode == 0, proc_b.stderr[-3000:]

    poses_a = np.load(sb_a / "results" / "ball_D435" / "pose.npy")
    poses_b = np.load(sb_b / "results" / "ball_D435" / "pose.npy")
    assert poses_a.shape == (10, 4, 4)
    assert not np.isnan(poses_a[0]).any()
    assert np.array_equal(poses_a[0], poses_b[0])
    assert np.array_equal(poses_a, poses_b, equal_nan=True)

    ang_a = spin_axis_step_angles_deg(poses_a, [0.0, 1.0, 0.0])
    ang_b = spin_axis_step_angles_deg(poses_b, [0.0, 1.0, 0.0])
    assert np.max(np.abs(ang_a - ang_b)) == 0.0


# --- T1-R2: Offline Symmetry & Jitter Suppression (F2, F3 — 6 tests) ---


def test_t1_r2_offline_no_symmetry_backward_compatible(tmp_path):
    from utils.kalman_filter_6d import KalmanFilter6D
    from utils.pose_utils import load_offline_symmetry

    seq_dir = make_offline_seq(tmp_path / "no_sym", n_frames=2, symmetry=None)
    sym_tfs, cont_axes = load_offline_symmetry(str(seq_dir))
    assert sym_tfs is None
    assert cont_axes.shape == (0, 3)

    kf_default = KalmanFilter6D(0.05)
    kf_empty = KalmanFilter6D(0.05, continuous_axes=np.zeros((0, 3), dtype=np.float64))

    rng = np.random.default_rng(123)
    s_def = kf_default.initiate(np.array([0.0, 0.0, 0.6, 0.1, -0.2, 0.3]))
    s_emp = kf_empty.initiate(np.array([0.0, 0.0, 0.6, 0.1, -0.2, 0.3]))
    for _ in range(50):
        s_def = kf_default.predict(*s_def)
        s_emp = kf_empty.predict(*s_emp)
        meas = np.array([0.0, 0.0, 0.6, 0.1, -0.2, 0.3]) + rng.normal(0.0, 0.01, size=6)
        s_def = kf_default.update(*s_def, meas)
        s_emp = kf_empty.update(*s_emp, meas)
    assert np.allclose(s_def[0], s_emp[0], atol=1e-12)
    assert np.allclose(s_def[1], s_emp[1], atol=1e-12)


def test_t1_r2_symmetry_json_continuous_and_discrete_parsing(tmp_path):
    from utils.pose_utils import load_offline_symmetry

    flip = np.diag([-1.0, 1.0, -1.0, 1.0]).tolist()
    seq_dir = make_offline_seq(
        tmp_path / "with_sym",
        n_frames=2,
        symmetry={
            "unit": "m",
            "symmetries_discrete": [flip],
            "symmetries_continuous": [{"axis": [0.0, 1.0, 0.0], "offset": [0.0, 0.0, 0.0]}],
        },
    )
    sym_tfs, cont_axes = load_offline_symmetry(str(seq_dir))
    assert sym_tfs is not None
    assert sym_tfs.shape == (74, 4, 4)  # 1 identity + 1 discrete + 72 (5 deg steps)
    assert np.allclose(sym_tfs[0], np.eye(4), atol=1e-9)
    assert cont_axes.shape == (1, 3)
    assert np.allclose(cont_axes[0], [0.0, 1.0, 0.0], atol=1e-9)


def test_t1_r2_cli_symmetry_file_and_symmetry_files_forwarding(tmp_path, monkeypatch):
    import run_offline
    import run_offline_multi
    from utils.pose_utils import load_offline_symmetry

    help_single = run_cli(["src/run_offline.py", "--help"])
    help_multi = run_cli(["src/run_offline_multi.py", "--help"])
    assert help_single.returncode == 0 and "--symmetry_file" in help_single.stdout
    assert help_multi.returncode == 0 and "--symmetry_files" in help_multi.stdout

    seq_a = make_offline_seq(tmp_path / "offline" / "obj_a", n_frames=2)
    seq_b = make_offline_seq(tmp_path / "offline" / "obj_b", n_frames=2, mask_box=(36, 16, 20, 20))
    sym_a_path = tmp_path / "sym_a.json"
    sym_b_path = tmp_path / "sym_b.json"
    sym_a_path.write_text(json.dumps({"symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]}))
    sym_b_path.write_text(json.dumps({"symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]}))

    recorded: list[tuple[str, np.ndarray | None, np.ndarray | None]] = []

    class _SpyTrack:
        def __init__(self, name, mesh, scorer, refiner, glctx, kf_scale, debug_dir, symmetry_tfs=None, continuous_axes=None, **kw):
            self.name = name
            recorded.append((name, symmetry_tfs, continuous_axes))

        def register(self, *a, **kw):
            return make_pose((0.0, 0.0, 0.6))

        def track(self, *a, **kw):
            return make_pose((0.0, 0.0, 0.6))

        def draw(self, K, img, pose, **kw):
            return img

    _patch_runner_mocks(monkeypatch, run_offline, mock_cutie=MockCutie(), fake_reader_cls=_make_fake_reader_cls())
    monkeypatch.setattr(run_offline, "ObjectTrack", _SpyTrack)
    run_offline.pose_track(
        str(seq_a),
        str(tmp_path / "res_single"),
        1,
        1,
        0.05,
        show_vis=False,
        symmetry_file=str(sym_a_path),
    )

    expected_tfs_a, expected_axes_a = load_offline_symmetry(str(seq_a), symmetry_file=str(sym_a_path))
    assert len(recorded) == 1
    assert np.allclose(recorded[0][1], expected_tfs_a)
    assert np.allclose(recorded[0][2], expected_axes_a)

    recorded.clear()
    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))
    _patch_runner_mocks(monkeypatch, run_offline_multi, mock_cutie=MockCutie(), fake_reader_cls=_make_fake_reader_cls())
    monkeypatch.setattr(run_offline_multi, "ObjectTrack", _SpyTrack)
    run_offline_multi.pose_track(
        ["obj_a", "obj_b"],
        1,
        1,
        0.05,
        show_vis=False,
        symmetry_files=[str(sym_a_path), str(sym_b_path)],
    )
    expected_tfs_b, expected_axes_b = load_offline_symmetry(str(seq_b), symmetry_file=str(sym_b_path))
    assert len(recorded) == 2
    assert np.allclose(recorded[0][1], expected_tfs_a) and np.allclose(recorded[0][2], expected_axes_a)
    assert np.allclose(recorded[1][1], expected_tfs_b) and np.allclose(recorded[1][2], expected_axes_b)


def test_t1_r2_continuous_axes_from_info_bop_compat():
    from utils.bop_utils import continuous_axes_from_info

    ax_bowl = continuous_axes_from_info({"symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]})
    assert ax_bowl.shape == (1, 3) and ax_bowl.dtype == np.float64
    assert np.allclose(ax_bowl[0], [0.0, 0.0, 1.0])

    ax_marker = continuous_axes_from_info({"symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]})
    assert ax_marker.shape == (1, 3) and np.allclose(ax_marker[0], [0.0, 1.0, 0.0])

    ax_disc = continuous_axes_from_info({"symmetries_discrete": [np.eye(4).tolist()]})
    assert ax_disc.shape == (0, 3)

    ax_empty = continuous_axes_from_info({})
    assert ax_empty.shape == (0, 3)


def test_t1_r2_kalman_continuous_axis_suppresses_spin_jitter_preserves_tilt():
    from utils.kalman_filter_6d import KalmanFilter6D
    from utils.pose_utils import mat_to_pose6, pose6_to_mat

    rng = np.random.default_rng(42)
    sym_axis = np.array([0.0, 1.0, 0.0])
    tilt_axis = np.array([1.0, 0.0, 0.0])

    n_frames = 60
    true_R = []
    meas_poses = []
    for t in range(n_frames):
        R_tilt = Rotation.from_rotvec(tilt_axis * np.deg2rad(2.0 * t)).as_matrix()
        spin_jitter_deg = float(rng.normal(0.0, 4.0))
        R_spin = Rotation.from_rotvec(sym_axis * np.deg2rad(spin_jitter_deg)).as_matrix()
        R_m = R_tilt @ R_spin
        true_R.append(R_tilt)
        T_m = np.eye(4)
        T_m[:3, :3] = R_m
        T_m[:3, 3] = [0.0, 0.0, 0.6]
        meas_poses.append(T_m)

    def _run_kf(continuous_axes):
        kf = KalmanFilter6D(0.05, continuous_axes=continuous_axes)
        state = kf.initiate(mat_to_pose6(meas_poses[0]))
        out = [meas_poses[0].copy()]
        for T_m in meas_poses[1:]:
            m, c = kf.predict(*state)
            state = kf.update(m, c, mat_to_pose6(T_m))
            out.append(pose6_to_mat(state[0][:6]))
        return np.asarray(out)

    poses_base = _run_kf(None)
    poses_sym = _run_kf(np.array([sym_axis]))

    spin_rms_base = rms(spin_axis_step_angles_deg(poses_base, sym_axis))
    spin_rms_sym = rms(spin_axis_step_angles_deg(poses_sym, sym_axis))
    assert spin_rms_sym <= 0.5 * spin_rms_base, f"base={spin_rms_base:.3f} deg, sym={spin_rms_sym:.3f} deg"

    # Orthogonal tilt (projected onto X-axis) must still track accurately
    tilt_errs = []
    for t in range(10, n_frames):
        dR = true_R[t].T @ poses_sym[t, :3, :3]
        rv = Rotation.from_matrix(dR).as_rotvec()
        tilt_errs.append(float(np.rad2deg(abs(np.dot(rv, tilt_axis)))))
    assert float(np.mean(tilt_errs)) < 1.5, f"orthogonal tilt lag too large: {np.mean(tilt_errs):.3f} deg"


@GPU_SKIP
def test_t1_r2_gpu_ball_d435_symmetry_reduces_rotation_jitter(tmp_path):
    sb_nosym = make_offline_sandbox(tmp_path / "nosym", ["ball_D435"], num_frames=25)
    sb_sym = make_offline_sandbox(
        tmp_path / "sym",
        ["ball_D435"],
        num_frames=25,
        symmetry_by_tc={
            "ball_D435": {
                "unit": "m",
                "symmetries_continuous": [{"axis": [0.0, 1.0, 0.0], "offset": [0.0, 0.0, 0.0]}],
            }
        },
    )
    cmd = ["src/run_offline.py", "--testcase", "ball_D435", "--no_vis", "--est_refine_iter", "5", "--track_refine_iter", "2"]
    p_no = run_cli(cmd, cwd=sb_nosym)
    p_sy = run_cli(cmd, cwd=sb_sym)
    assert p_no.returncode == 0, p_no.stderr[-3000:]
    assert p_sy.returncode == 0, p_sy.stderr[-3000:]

    poses_no = np.load(sb_nosym / "results" / "ball_D435" / "pose.npy")
    poses_sy = np.load(sb_sym / "results" / "ball_D435" / "pose.npy")
    assert not np.isnan(poses_no).any()
    assert not np.isnan(poses_sy).any()

    rms_no = rms(spin_axis_step_angles_deg(poses_no, [0.0, 1.0, 0.0]))
    rms_sy = rms(spin_axis_step_angles_deg(poses_sy, [0.0, 1.0, 0.0]))
    assert rms_sy <= 0.6 * rms_no, f"Expected >=40% spin RMS reduction: no_sym={rms_no:.3f} vs sym={rms_sy:.3f}"


# --- T1-R1: Redetection & Large-Jump Recovery (F4, F5, F6 — 6 tests) ---


def test_t1_r1_object_track_skips_track_one_on_nan_and_recovers(monkeypatch, tmp_path):
    import multi_tracker
    from utils.pose_utils import LOST_BBOX

    monkeypatch.setattr(multi_tracker, "FoundationPose", MockFoundationPose)
    mesh = trimesh.creation.box(extents=[0.1, 0.08, 0.06])
    tr = multi_tracker.ObjectTrack("box", mesh, MockScorer(), None, None, 0.05, str(tmp_path))

    img = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 0.6, dtype=np.float32)
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[14:34, 22:42] = 1

    p0 = tr.register(img, depth, DEFAULT_K, mask, iteration=1)
    assert np.all(np.isfinite(p0))
    assert tr.est.register_calls == 1

    for f_idx in range(1, 4):
        out = tr.track(img, depth, DEFAULT_K, list(LOST_BBOX), 1, f"{f_idx:06d}", obj_mask=np.zeros_like(mask))
        assert out is None
        assert tr.est.track_one_calls == 0
        assert tr.fail_count == f_idx
        assert np.allclose(tr.kf_state[0][6:12], 0.0)

    # Frame 4: valid mask returns -> reregister / register recovers pose
    p4 = tr.track(img, depth, DEFAULT_K, [22, 14, 20, 20], 1, "000004", obj_mask=mask)
    assert p4 is not None and np.all(np.isfinite(p4))
    assert tr.est.register_calls == 2
    assert tr.fail_count == 0


def test_t1_r1_out_of_view_reentry_full_runner_mock_redetector(tmp_path, monkeypatch):
    import run_offline
    from utils.pose_utils import LOST_BBOX

    seq_dir = make_offline_seq(tmp_path / "offline" / "reentry_box", n_frames=10)
    res_dir = tmp_path / "results" / "reentry_box"

    m_valid = np.zeros((48, 64), dtype=np.uint8)
    m_valid[16:36, 12:32] = 1

    # Cutie loses target at frame 3..9 until reinitialize_object restores active_masks[1]
    def _cutie_labels(frame_idx, active_masks):
        if frame_idx >= 3 and 1 not in active_masks:
            return np.zeros((48, 64), dtype=np.uint8)
        if frame_idx in (3, 4, 5):
            active_masks.pop(1, None)
            return np.zeros((48, 64), dtype=np.uint8)
        m = active_masks.get(1)
        return m.astype(np.uint8) if m is not None else np.zeros((48, 64), dtype=np.uint8)

    mock_cutie = MockCutie(label_fn=_cutie_labels)

    def _detect(rgb, target_ids, meshes, cam_K):
        # Absent on frames 3..5 (first few detect calls), present once re-entered at frame 6+
        # Determine frame by pixel intensity encoded in make_offline_seq (20 + i%10)
        bg_val = int(rgb[0, 0, 0])
        frame_idx = bg_val - 20
        if frame_idx >= 6:
            return {tid: m_valid.copy() for tid in target_ids}
        return {}

    mock_redet = MockReDetector(_detect)
    _patch_runner_mocks(
        monkeypatch,
        run_offline,
        mock_cutie=mock_cutie,
        mock_redetector=mock_redet,
        fake_reader_cls=_make_fake_reader_cls(),
    )

    run_offline.pose_track(str(seq_dir), str(res_dir), 1, 1, 0.05, show_vis=False)

    poses = np.load(res_dir / "pose.npy")
    bboxes = np.loadtxt(res_dir / "bbox_2d.txt", dtype=np.int64).reshape(-1, 4)
    assert poses.shape == (10, 4, 4)
    # Frames 0..2 valid
    assert not np.isnan(poses[:3]).any()
    # Frames 3..5 lost -> NaN & LOST_BBOX
    assert np.isnan(poses[3:6]).all()
    for i in range(3, 6):
        assert bboxes[i].tolist() == LOST_BBOX
    # Re-detector was NOT invoked before frame 3; re-entry frames 7..9 recovered cleanly
    assert len(mock_cutie.reinitialize_calls) >= 1
    assert not np.isnan(poses[7:]).any()
    assert len(mock_redet.detect_calls) >= 1


def test_t1_r1_large_jump_2d_3d_mismatch_triggers_reregister(monkeypatch, tmp_path):
    import multi_tracker

    H, W = 240, 320
    K = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    stale_pose = make_pose((0.0, 0.0, 0.6))
    jumped_pose = make_pose((0.35, 0.25, 1.1), axis=(0.0, 0.0, 1.0), deg=45.0)

    class _JumpFP(MockFoundationPose):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._reg_idx = 0

        def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=5):
            self._reg_idx += 1
            self.next_reg_pose = stale_pose if self._reg_idx == 1 else jumped_pose
            return super().register(K, rgb, depth, ob_mask, ob_id=ob_id, glctx=glctx, iteration=iteration)

        def track_one(self, rgb, depth, K, iteration, extra=None):
            # Track_one stalls at stale pose despite jumped 2D mask & depth
            self.next_track_pose = stale_pose
            return super().track_one(rgb, depth, K, iteration, extra=extra)

    def _score_fn(ob_in_cams=None, **kw):
        # Give stale pose low score (0.1) and jumped pose high score (0.95)
        scores = []
        for p in ob_in_cams:
            tz = float(p[2, 3]) if torch.is_tensor(p) else float(np.asarray(p)[2, 3])
            scores.append(0.95 if abs(tz - 1.1) < 0.2 else 0.10)
        return torch.tensor(scores, dtype=torch.float32), None

    monkeypatch.setattr(multi_tracker, "FoundationPose", _JumpFP)
    mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    tr = multi_tracker.ObjectTrack("jump_box", mesh, MockScorer(_score_fn), None, None, 0.05, str(tmp_path))

    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    depth_0 = np.full((H, W), 0.6, dtype=np.float32)
    mask_0 = np.zeros((H, W), dtype=np.uint8)
    mask_0[95:145, 135:185] = 1
    p0 = tr.register(rgb, depth_0, K, mask_0, iteration=1)
    assert pose_diff(p0, stale_pose)[0] < 1e-6

    # Frame 1: object jumped to bottom-right [250:310, 180:235] at depth 1.1 m
    depth_1 = np.full((H, W), 1.1, dtype=np.float32)
    mask_1 = np.zeros((H, W), dtype=np.uint8)
    mask_1[180:235, 250:310] = 1
    p1 = tr.track(rgb, depth_1, K, [250, 180, 60, 55], 1, "000001", obj_mask=mask_1)

    assert p1 is not None and np.all(np.isfinite(p1))
    assert tr.est.register_calls >= 2
    assert pose_diff(p1, jumped_pose)[0] < 0.02


def test_t1_r1_multi_object_isolated_loss_and_recovery_no_sibling_perturbation(tmp_path, monkeypatch):
    import run_offline_multi

    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))
    make_offline_seq(
        tmp_path / "offline" / "obj_a",
        n_frames=10,
        mask_box=(4, 4, 16, 16),
        mesh_extents=(0.019, 0.019, 0.019),
    )
    make_offline_seq(
        tmp_path / "offline" / "obj_b",
        n_frames=10,
        mask_box=(36, 20, 16, 16),
        mesh_extents=(0.019, 0.019, 0.019),
    )

    m1 = np.zeros((48, 64), dtype=np.uint8); m1[4:20, 4:20] = 1
    m2 = np.zeros((48, 64), dtype=np.uint8); m2[20:36, 36:52] = 1

    def _cutie_labels(frame_idx, active_masks):
        if frame_idx in (3, 4, 5):
            active_masks.pop(2, None)
        label = np.zeros((48, 64), dtype=np.uint8)
        if 1 in active_masks:
            label[active_masks[1] > 0] = 1
        if 2 in active_masks and frame_idx not in (3, 4, 5):
            label[active_masks[2] > 0] = 2
        return label

    mock_cutie = MockCutie(label_fn=_cutie_labels)
    mock_redet = MockReDetector(
        lambda rgb, ids, meshes, K: ({2: m2.copy()} if (int(rgb[0, 0, 0]) - 20) >= 6 and 2 in ids else {})
    )

    created_fps: dict[str, MockFoundationPose] = {}
    pose_by_name = {
        "obj_a": make_pose((-0.024, -0.0144, 0.6)),
        "obj_b": make_pose((0.0144, 0.0048, 0.6)),
    }

    class _NamedFP(MockFoundationPose):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            name = os.path.basename(os.path.normpath(kw.get("debug_dir", "")))
            if name in pose_by_name:
                self.next_reg_pose = pose_by_name[name].copy()
                self.next_track_pose = pose_by_name[name].copy()
            created_fps[name] = self

    _patch_runner_mocks(
        monkeypatch,
        run_offline_multi,
        mock_cutie=mock_cutie,
        mock_redetector=mock_redet,
        fp_factory=_NamedFP,
        fake_reader_cls=_make_fake_reader_cls(),
    )

    run_offline_multi.pose_track(["obj_a", "obj_b"], 1, 1, 0.05, show_vis=False)

    poses_a = np.load(tmp_path / "results" / "obj_a" / "pose.npy")
    poses_b = np.load(tmp_path / "results" / "obj_b" / "pose.npy")

    assert not np.isnan(poses_a).any(), "Sibling obj_a must have 0 NaNs"
    assert created_fps["obj_a"].register_calls == 1
    assert np.isnan(poses_b[3:6]).all()
    assert not np.isnan(poses_b[7:]).any()
    assert created_fps["obj_b"].register_calls >= 2
    reinit_ids = {oid for _, oid in mock_cutie.reinitialize_calls}
    assert reinit_ids == {2}, f"Only obj_id=2 should be reinitialized, got {reinit_ids}"


def test_t1_r1_redetector_lazy_loading_and_protocol():
    from redetector import BaseReDetector

    assert hasattr(BaseReDetector, "detect")
    code = """
import sys
sys.path.insert(0, 'src')
from redetector import CnosReDetector
det = CnosReDetector()
for heavy_mod in ("cnosv2", "sam2", "dinov3"):
    assert heavy_mod not in sys.modules, f"{heavy_mod} eagerly imported at CnosReDetector.__init__"
if hasattr(det, "is_loaded"):
    assert det.is_loaded is False
print("LAZY_OK")
"""
    proc = run_python_code(code)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "LAZY_OK" in proc.stdout

    class _CustomDetector(BaseReDetector):
        def detect(self, rgb, target_ids, meshes, cam_K=None):
            h, w = rgb.shape[:2]
            return {int(tid): np.ones((h, w), dtype=bool) for tid in target_ids}

    custom = _CustomDetector()
    out = custom.detect(np.zeros((16, 20, 3), dtype=np.uint8), [1, 3], {})
    assert set(out.keys()) == {1, 3}
    assert out[1].shape == (16, 20) and out[1].dtype == bool


@GPU_SKIP
def test_t1_r1_gpu_cutie_reinitialize_object_isolation(tmp_path):
    code = """
import sys, numpy as np
sys.path.insert(0, 'src')
from VOT import Cutie

tracker = Cutie()
frame = np.zeros((128, 128, 3), dtype=np.uint8)
frame[16:56, 16:56] = [255, 0, 0]
frame[72:112, 72:112] = [0, 255, 0]
m1 = np.zeros((128, 128), dtype=np.uint8); m1[16:56, 16:56] = 1
m2 = np.zeros((128, 128), dtype=np.uint8); m2[72:112, 72:112] = 2

tracker.initialize(frame, {"mask": m1 + m2})
_ = tracker.track_mask(frame)

# Black out obj 2 only so obj 2 is lost while obj 1 remains visible
frame_no_2 = frame.copy()
frame_no_2[72:112, 72:112] = 0
for _ in range(3):
    _ = tracker.track_mask(frame_no_2)

# Reinitialize ONLY obj 2 on the restored frame
tracker.reinitialize_object(frame, obj_id=2, mask=(m2 > 0))
out = tracker.track_mask(frame)

def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0

iou1 = iou(out == 1, m1 > 0)
iou2 = iou(out == 2, m2 > 0)
assert iou1 > 0.7, f"obj 1 perturbed after reinitializing obj 2: IoU={iou1:.3f}"
assert iou2 > 0.7, f"obj 2 failed recovery after reinitialize_object: IoU={iou2:.3f}"
print("CUTIE_REINIT_OK")
"""
    proc = run_python_code(code, timeout=300)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "CUTIE_REINIT_OK" in proc.stdout


# --- T1-R4: README.md Sync (F7 — 5 tests) ---


def _get_readme_section(sections: dict[str, str], *candidates: str) -> str:
    for key in candidates:
        val = sections.get(key)
        if val is not None and val.strip():
            return val
    return ""


def test_t1_r4_readme_known_limitations_updated_no_stale_claims():
    text = Path(ROOT, "README.md").read_text(encoding="utf-8")
    sections = read_readme_sections(text)
    kl_raw = _get_readme_section(sections, "current known issues & limitations", "known limitations")
    assert kl_raw, f"Known Limitations section missing or empty; keys={sorted(sections.keys())}"
    kl = kl_raw.lower()

    stale_phrases = [
        "no re-detection after loss",
        "are not automatically re-registered",
        "whereas `offline/` sequences have no symmetry metadata",
        "is not bit-wise deterministic across runs",
        "tracks only instances present in frame 0",
    ]
    for phrase in stale_phrases:
        assert phrase not in kl, f"Stale Known Limitations claim still present: {phrase!r}"

    assert any(k in kl for k in ("re-detect", "redetect", "re-register", "reregister", "recovery"))
    assert "symmetry" in kl
    assert ("deterministic" in kl or "determinism" in kl)


def test_t1_r4_readme_documents_offline_symmetry_schema_and_units():
    text = Path(ROOT, "README.md").read_text(encoding="utf-8")
    sections = read_readme_sections(text)
    layout_sec = _get_readme_section(sections, "data layout & outputs", "data layout")
    usage_sec = _get_readme_section(sections, "operating modes & quick start", "quick start", "usage")
    assert layout_sec, "Data Layout section missing or empty"
    assert usage_sec, "Operating Modes / Quick Start section missing or empty"
    combined = (layout_sec + "\n" + usage_sec).lower()

    assert "symmetry.json" in combined
    assert "symmetries_continuous" in combined
    assert "symmetries_discrete" in combined
    assert "mm" in combined
    assert "--symmetry_file" in combined
    assert "--symmetry_files" in combined


def test_t1_r4_readme_cli_flags_match_runner_help():
    text = Path(ROOT, "README.md").read_text(encoding="utf-8")
    runners = ("src/run_offline.py", "src/run_offline_multi.py", "src/run_bop_multi.py")
    helps = {}
    for script in runners:
        proc = run_cli([script, "--help"], extra_env={"CUDA_VISIBLE_DEVICES": ""})
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
        helps[script] = proc.stdout

    assert "--symmetry_file" in helps["src/run_offline.py"]
    assert "--symmetry_files" in helps["src/run_offline_multi.py"]

    for block in re.findall(r"```bash(.*?)```", text, flags=re.DOTALL):
        joined = re.sub(r"\\\n", " ", block)
        for line in joined.splitlines():
            for script in runners:
                if script in line:
                    for flag in re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", line):
                        assert flag in helps[script], f"README documents {flag} for {script}, missing in --help"


def test_t1_r4_readme_offline_and_bop_output_schemas_accurate():
    text = Path(ROOT, "README.md").read_text(encoding="utf-8")
    sections = read_readme_sections(text)
    out_sec = _get_readme_section(sections, "data layout & outputs", "outputs")
    assert out_sec, f"Outputs section missing or empty; keys={sorted(sections.keys())}"
    for artifact in ("ob_in_cam/", "pose.npy", "bbox_2d.txt", "frame_ids.txt", "bop_results.csv", "eval.json"):
        assert artifact in out_sec, f"Outputs section missing {artifact}"


def test_t1_r4_readme_relative_links_resolve():
    text = Path(ROOT, "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)]+)\)", text) + re.findall(r'src="([^"]+)"', text)
    for tgt in targets:
        tgt = tgt.strip()
        if not tgt or tgt.startswith(("http://", "https://", "#", "mailto:")):
            continue
        path_only = tgt.split("#", 1)[0]
        assert os.path.exists(os.path.join(ROOT, path_only)), f"Broken README link: {tgt}"


# --- T1-R5: External Methods & License Compliance (F7 — 5 tests) ---


def test_t1_r5_license_files_present_and_mit_root():
    root_lic = Path(ROOT, "LICENSE")
    assert root_lic.is_file()
    assert "MIT License" in root_lic.read_text(encoding="utf-8")

    fp_lic = Path(ROOT, "FoundationPose", "LICENSE")
    assert fp_lic.is_file()
    assert "NVIDIA" in fp_lic.read_text(encoding="utf-8")

    for sub in ("Cutie/LICENSE", "cnosv2/LICENSE"):
        p = Path(ROOT, sub)
        assert p.is_file() and len(p.read_text(encoding="utf-8").strip()) > 0

    for opt in ("cnosv2/sam2_repo/LICENSE", "cnosv2/dinov3_repo/LICENSE.md"):
        p = Path(ROOT, opt)
        if p.exists():
            assert len(p.read_text(encoding="utf-8").strip()) > 0


def test_t1_r5_src_and_tests_no_copyleft_imports():
    forbidden_modules = {"PyQt5", "PyQt6", "PyQt4", "ultralytics", "pygpl", "gpl"}
    strong_copyleft_re = re.compile(r"\b(?:A?GPL(?:v[23])?|GNU\s+(?:Affero\s+)?General\s+Public\s+License)\b", re.IGNORECASE)

    imported_mods: set[str] = set()
    py_files = glob.glob(os.path.join(SRC_DIR, "**", "*.py"), recursive=True) + glob.glob(
        os.path.join(ROOT, "tests", "*.py")
    )
    for path in py_files:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_mods.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_mods.add(node.module.split(".")[0])

    bad_mods = imported_mods & forbidden_modules
    assert not bad_mods, f"Forbidden copyleft imports detected: {sorted(bad_mods)}"

    pkg_map = importlib_metadata.packages_distributions()
    for mod in sorted(imported_mods):
        for dist_name in pkg_map.get(mod, []):
            meta = importlib_metadata.metadata(dist_name)
            lic = meta.get("License", "") or ""
            if strong_copyleft_re.search(lic) and "LGPL" not in lic.upper():
                raise AssertionError(f"Strong copyleft license in {dist_name}: {lic}")


def test_t1_r5_readme_license_and_acknowledgements_complete():
    text = Path(ROOT, "README.md").read_text(encoding="utf-8")
    sections = read_readme_sections(text)
    assert "license" in sections and "acknowledgements" in sections
    lic_ack = (sections["license"] + "\n" + sections["acknowledgements"]).lower()
    for comp in ("foundationpose", "cutie", "cnos", "sam 2", "dinov3"):
        assert comp in lic_ack, f"Missing component attribution in License/Acknowledgements: {comp}"
    assert "non-commercial" in sections["license"].lower()


def test_t1_r5_src_lazy_cnosv2_boundary():
    non_redetector_src = [
        p for p in glob.glob(os.path.join(SRC_DIR, "**", "*.py"), recursive=True)
        if os.path.basename(p) != "redetector.py"
    ]
    for path in non_redetector_src:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("cnosv2"), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("cnosv2"), f"{path} imports {node.module}"

    redet_path = Path(SRC_DIR, "redetector.py")
    assert redet_path.is_file(), "src/redetector.py must exist for M3/R1"
    tree = ast.parse(redet_path.read_text(encoding="utf-8"), filename=str(redet_path))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "cnosv2" not in alias.name and "sam2" not in alias.name and "dinov3" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "cnosv2" not in node.module and "sam2" not in node.module and "dinov3" not in node.module


def test_t1_r5_new_files_clean_no_spurious_license_conflict():
    forbidden_headers = (
        "GNU GENERAL " + "PUBLIC LICENSE",
        "GNU AFFERO " + "GENERAL PUBLIC LICENSE",
        "ALL RIGHTS " + "RESERVED",
    )
    py_files = glob.glob(os.path.join(SRC_DIR, "**", "*.py"), recursive=True) + glob.glob(
        os.path.join(ROOT, "tests", "*.py")
    )
    for path in py_files:
        head = "\n".join(Path(path).read_text(encoding="utf-8").splitlines()[:40]).upper()
        for hdr in forbidden_headers:
            assert hdr not in head, f"Forbidden license header {hdr!r} found in {path}"


# =============================================================================
# TIER 2: Boundary & Corner Cases (BVA + Faults) — 26 Tests
# =============================================================================

# --- T2-R3: Determinism Boundaries (5 tests) ---


def test_t2_r3_compute_mesh_diameter_n_sample_boundaries():
    import sys

    fp_dir = os.path.join(ROOT, "FoundationPose")
    if fp_dir not in sys.path:
        sys.path.insert(0, fp_dir)
    from Utils import compute_mesh_diameter

    box = trimesh.creation.box(extents=[0.3, 0.4, 0.0])
    pts = np.asarray(box.vertices, dtype=np.float64)
    # Append interior points so N=50 > 10 while corners define true diagonal 0.5
    rng = np.random.default_rng(0)
    interior = rng.uniform([-0.1, -0.15, 0.0], [0.1, 0.15, 0.0], size=(42, 3))
    pts_50 = np.vstack([pts, interior])

    assert abs(float(compute_mesh_diameter(model_pts=pts_50, n_sample=None)) - 0.5) < 1e-6
    assert abs(float(compute_mesh_diameter(model_pts=pts_50, n_sample=len(pts_50))) - 0.5) < 1e-6
    assert abs(float(compute_mesh_diameter(model_pts=pts_50, n_sample=100000)) - 0.5) < 1e-6

    np.random.seed(1)
    d_sub_1 = float(compute_mesh_diameter(model_pts=pts_50, n_sample=10))
    np.random.seed(777)
    d_sub_2 = float(compute_mesh_diameter(model_pts=pts_50, n_sample=10))
    assert d_sub_1 == d_sub_2


def test_t2_r3_configure_determinism_respects_existing_cublas_env_or_sets():
    code_unset = """
import os, sys
sys.path.insert(0, 'src')
from utils.pose_utils import configure_determinism
configure_determinism(0)
assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
print("UNSET_OK")
"""
    p1 = run_python_code(code_unset, unset_env=("CUBLAS_WORKSPACE_CONFIG",))
    assert p1.returncode == 0, p1.stderr

    code_preset = """
import os, sys
sys.path.insert(0, 'src')
from utils.pose_utils import configure_determinism
configure_determinism(0)
assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
print("PRESET_OK")
"""
    p2 = run_python_code(code_preset, extra_env={"CUBLAS_WORKSPACE_CONFIG": ":16:8"})
    assert p2.returncode == 0, p2.stderr


def test_t2_r3_configure_determinism_different_seeds_differ_same_seed_matches():
    from utils.pose_utils import configure_determinism

    configure_determinism(0)
    a = np.random.rand(8)
    configure_determinism(0)
    b = np.random.rand(8)
    configure_determinism(7)
    c = np.random.rand(8)

    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)

    with pytest.raises((ValueError, TypeError)):
        configure_determinism(-1)
    with pytest.raises((ValueError, TypeError)):
        configure_determinism("bad_seed")  # type: ignore[arg-type]


def test_t2_r3_score_tie_deterministic_selection():
    code = """
import json, sys, numpy as np, torch, trimesh
sys.path.insert(0, 'src')
sys.path.insert(0, 'FoundationPose')
from utils.pose_utils import configure_determinism
configure_determinism(0)
from estimater import FoundationPose

class DummyRefiner:
    def predict(self, ob_in_cams=None, **kwargs):
        return torch.as_tensor(ob_in_cams, dtype=torch.float32), None

class TiedScorer:
    def predict(self, ob_in_cams=None, **kwargs):
        return torch.full((len(ob_in_cams),), 27.5625, dtype=torch.float16), None

mesh = trimesh.creation.box(extents=[0.1, 0.08, 0.06])
fp = FoundationPose(
    model_pts=mesh.vertices,
    model_normals=mesh.vertex_normals,
    mesh=mesh,
    scorer=TiedScorer(),
    refiner=DummyRefiner(),
    glctx=object(),
)
K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
rgb = np.full((48, 64, 3), 120, dtype=np.uint8)
depth = np.full((48, 64), 0.6, dtype=np.float32)
mask = np.zeros((48, 64), dtype=np.uint8)
mask[14:34, 22:42] = 1
best_pose = fp.register(K, rgb, depth, mask, iteration=1)
assert best_pose.shape == (4, 4) and np.isfinite(best_pose).all()
print("TIE_RESULT=" + json.dumps({"best_id": int(fp.best_id.item()), "best_pose": best_pose.tolist()}), flush=True)
"""
    p1 = run_python_code(code, extra_env={"CUDA_VISIBLE_DEVICES": ""})
    p2 = run_python_code(code, extra_env={"CUDA_VISIBLE_DEVICES": ""})
    assert p1.returncode == 0, p1.stderr
    assert p2.returncode == 0, p2.stderr
    line1 = next(ln for ln in p1.stdout.splitlines() if ln.startswith("TIE_RESULT="))
    line2 = next(ln for ln in p2.stdout.splitlines() if ln.startswith("TIE_RESULT="))
    d1 = json.loads(line1.split("=", 1)[1])
    d2 = json.loads(line2.split("=", 1)[1])
    assert d1["best_id"] == d2["best_id"]
    assert np.array_equal(np.asarray(d1["best_pose"]), np.asarray(d2["best_pose"]))


def test_t2_r3_small_vs_large_mesh_vertex_count_determinism():
    import sys

    fp_dir = os.path.join(ROOT, "FoundationPose")
    if fp_dir not in sys.path:
        sys.path.insert(0, fp_dir)
    from Utils import compute_mesh_diameter

    rng = np.random.default_rng(9)
    for n_verts in (9999, 10000, 10001):
        pts = rng.normal(size=(n_verts, 3))
        np.random.seed(1)
        d1 = float(compute_mesh_diameter(model_pts=pts, n_sample=10000))
        np.random.seed(54321)
        _ = np.random.rand(17)
        d2 = float(compute_mesh_diameter(model_pts=pts, n_sample=10000))
        assert d1 == d2, f"Non-deterministic at n_verts={n_verts}"


# --- T2-R2: Symmetry & Jitter Boundaries (7 tests) ---


def test_t2_r2_unit_mm_vs_m_offset_scaling(tmp_path):
    from utils.pose_utils import load_offline_symmetry

    seq_mm = make_offline_seq(
        tmp_path / "seq_mm",
        n_frames=2,
        symmetry={"unit": "mm", "symmetries_continuous": [{"axis": [0, 1, 0], "offset": [100.0, 0.0, 0.0]}]},
    )
    seq_m = make_offline_seq(
        tmp_path / "seq_m",
        n_frames=2,
        symmetry={"unit": "m", "symmetries_continuous": [{"axis": [0, 1, 0], "offset": [100.0, 0.0, 0.0]}]},
    )
    seq_default = make_offline_seq(
        tmp_path / "seq_def",
        n_frames=2,
        symmetry={"symmetries_continuous": [{"axis": [0, 1, 0], "offset": [100.0, 0.0, 0.0]}]},
    )

    tfs_mm, _ = load_offline_symmetry(str(seq_mm), rot_step_deg=180.0)
    tfs_m, _ = load_offline_symmetry(str(seq_m), rot_step_deg=180.0)
    tfs_def, _ = load_offline_symmetry(str(seq_default), rot_step_deg=180.0)

    # 180 deg rotation around Y at offset [x,0,0] has translation (I - R)*offset = [2*x, 0, 0]
    assert np.allclose(tfs_mm[-1][:3, 3], [0.2, 0.0, 0.0], atol=1e-7)
    assert np.allclose(tfs_m[-1][:3, 3], [200.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(tfs_def[-1][:3, 3], [200.0, 0.0, 0.0], atol=1e-6)


def test_t2_r2_malformed_symmetry_json_and_zero_axis_rejected(tmp_path):
    from utils.pose_utils import load_offline_symmetry

    bad_syntax = tmp_path / "bad_syntax"
    make_offline_seq(bad_syntax, n_frames=2)
    (bad_syntax / "symmetry.json").write_text("{bad json")
    with pytest.raises((ValueError, json.JSONDecodeError)):
        load_offline_symmetry(str(bad_syntax))

    zero_axis = make_offline_seq(
        tmp_path / "zero_axis",
        n_frames=2,
        symmetry={"symmetries_continuous": [{"axis": [0, 0, 0], "offset": [0, 0, 0]}]},
    )
    with pytest.raises(ValueError):
        load_offline_symmetry(str(zero_axis))

    bad_mat = make_offline_seq(
        tmp_path / "bad_mat",
        n_frames=2,
        symmetry={"symmetries_discrete": [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]},
    )
    with pytest.raises(ValueError):
        load_offline_symmetry(str(bad_mat))

    bad_unit = make_offline_seq(
        tmp_path / "bad_unit",
        n_frames=2,
        symmetry={"unit": "cm", "symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]},
    )
    with pytest.raises(ValueError):
        load_offline_symmetry(str(bad_unit))


def test_t2_r2_identity_only_and_multi_axis_symmetry(tmp_path):
    from utils.kalman_filter_6d import KalmanFilter6D
    from utils.pose_utils import load_offline_symmetry

    seq_id = make_offline_seq(
        tmp_path / "id_only",
        n_frames=2,
        symmetry={"symmetries_discrete": [np.eye(4).tolist()]},
    )
    tfs_id, axes_id = load_offline_symmetry(str(seq_id))
    assert tfs_id is not None and tfs_id.shape[1:] == (4, 4)
    assert axes_id.shape == (0, 3)

    seq_multi = make_offline_seq(
        tmp_path / "multi_ax",
        n_frames=2,
        symmetry={
            "symmetries_continuous": [
                {"axis": [0.0, 5.0, 0.0], "offset": [0, 0, 0]},
                {"axis": [0.0, 0.0, -3.0], "offset": [0, 0, 0]},
            ]
        },
    )
    _, axes_multi = load_offline_symmetry(str(seq_multi))
    assert axes_multi.shape == (2, 3)
    assert np.allclose(np.linalg.norm(axes_multi, axis=1), 1.0, atol=1e-9)

    kf = KalmanFilter6D(0.05, continuous_axes=axes_multi)
    s = kf.initiate(np.array([0.0, 0.0, 0.6, 0.2, -0.1, 0.3]))
    m, c = kf.predict(*s)
    m, c = kf.update(m, c, np.array([0.0, 0.0, 0.6, 0.21, -0.1, 0.31]))
    assert np.all(np.isfinite(m))
    assert np.all(np.linalg.eigvalsh(c) > 0.0)


def test_t2_r2_cli_symmetry_files_mismatch_or_missing_rejected_early(tmp_path, monkeypatch):
    import run_offline
    import run_offline_multi

    make_offline_seq(tmp_path / "offline" / "a", n_frames=2)
    make_offline_seq(tmp_path / "offline" / "b", n_frames=2)
    sym_one = tmp_path / "one.json"
    sym_one.write_text(json.dumps({"symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]}))

    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))
    with pytest.raises(ValueError):
        run_offline_multi.pose_track(["a", "b"], 1, 1, 0.05, show_vis=False, symmetry_files=[str(sym_one)])

    with pytest.raises(FileNotFoundError):
        run_offline.pose_track(
            str(tmp_path / "offline" / "a"),
            str(tmp_path / "res_missing"),
            1,
            1,
            0.05,
            show_vis=False,
            symmetry_file=str(tmp_path / "does_not_exist.json"),
        )


def test_t2_r2_kf_continuous_axis_arbitrary_body_orientation_and_pi_crossing():
    from utils.kalman_filter_6d import KalmanFilter6D
    from utils.pose_utils import mat_to_pose6, pose6_to_mat

    sym_axis = np.array([0.0, 1.0, 0.0])
    # Arbitrary tilted base orientation near pi rotation where body Y != camera Y
    R_base = Rotation.from_euler("xyz", [65.0, 178.0, -40.0], degrees=True).as_matrix()

    rng = np.random.default_rng(33)
    kf_base = KalmanFilter6D(0.05)
    kf_sym = KalmanFilter6D(0.05, continuous_axes=np.array([sym_axis]))

    T0 = np.eye(4); T0[:3, :3] = R_base; T0[:3, 3] = [0.0, 0.0, 0.6]
    s_base = kf_base.initiate(mat_to_pose6(T0))
    s_sym = kf_sym.initiate(mat_to_pose6(T0))

    poses_base, poses_sym = [T0], [T0]
    for _ in range(40):
        # Cross +-pi and inject body-frame spin noise around [0, 1, 0]
        R_m = R_base @ Rotation.from_rotvec(sym_axis * np.deg2rad(float(rng.normal(0.0, 5.0)))).as_matrix()
        T_m = np.eye(4); T_m[:3, :3] = R_m; T_m[:3, 3] = [0.0, 0.0, 0.6]
        p6 = mat_to_pose6(T_m)
        s_base = kf_base.update(*kf_base.predict(*s_base), p6)
        s_sym = kf_sym.update(*kf_sym.predict(*s_sym), p6)
        assert np.all(np.linalg.eigvalsh(s_sym[1]) > 0.0)
        poses_base.append(pose6_to_mat(s_base[0][:6]))
        poses_sym.append(pose6_to_mat(s_sym[0][:6]))

    rms_base = rms(spin_axis_step_angles_deg(np.asarray(poses_base), sym_axis))
    rms_sym = rms(spin_axis_step_angles_deg(np.asarray(poses_sym), sym_axis))
    assert rms_sym <= 0.5 * rms_base


def test_t2_r2_rot_step_deg_boundary(tmp_path):
    from utils.pose_utils import load_offline_symmetry

    seq_dir = make_offline_seq(
        tmp_path / "step_seq",
        n_frames=2,
        symmetry={"symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]},
    )
    tfs_90, _ = load_offline_symmetry(str(seq_dir), rot_step_deg=90.0)
    assert tfs_90.shape == (5, 4, 4)  # identity + 0/90/180/270

    for bad_step in (0.0, -5.0):
        with pytest.raises(ValueError):
            load_offline_symmetry(str(seq_dir), rot_step_deg=bad_step)


def test_t2_r2_kf_invalid_sym_std_and_kf_scale_rejected():
    from utils.kalman_filter_6d import KalmanFilter6D

    for bad_scale in (0.0, -0.05, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            KalmanFilter6D(bad_scale)

    ax = np.array([[0.0, 1.0, 0.0]])
    for bad_std in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            KalmanFilter6D(0.05, continuous_axes=ax, sym_axis_meas_std_rad=bad_std)
        with pytest.raises(ValueError):
            KalmanFilter6D(0.05, continuous_axes=ax, sym_axis_proc_std_rad=bad_std)


# --- T2-R1: Loss / Recovery Boundaries (7 tests) ---


def test_t2_r1_consecutive_nans_and_lost_warn_frames_boundary(monkeypatch, tmp_path, caplog):
    import multi_tracker
    from utils.pose_utils import LOST_BBOX

    monkeypatch.setattr(multi_tracker, "FoundationPose", MockFoundationPose)
    mesh = trimesh.creation.box(extents=[0.1, 0.08, 0.06])
    tr = multi_tracker.ObjectTrack("lost_box", mesh, MockScorer(), None, None, 0.05, str(tmp_path))

    img = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 0.6, dtype=np.float32)
    mask = np.ones((48, 64), dtype=np.uint8)
    tr.register(img, depth, DEFAULT_K, mask, iteration=1)

    with caplog.at_level(logging.WARNING):
        for i in range(1, 36):
            out = tr.track(img, depth, DEFAULT_K, list(LOST_BBOX), 1, f"{i:06d}")
            assert out is None
            cov = tr.kf_state[1]
            assert np.all(np.isfinite(cov))
            assert np.all(np.linalg.eigvalsh(cov) > 0.0)

    assert tr.fail_count == 35
    assert sum(1 for r in caplog.records if "30" in r.getMessage()) == 1


def test_t2_r1_empty_all_zero_mask_and_invalid_bbox_variants(monkeypatch, tmp_path):
    import multi_tracker

    monkeypatch.setattr(multi_tracker, "FoundationPose", MockFoundationPose)
    mesh = trimesh.creation.box(extents=[0.1, 0.08, 0.06])
    tr = multi_tracker.ObjectTrack("guard_box", mesh, MockScorer(), None, None, 0.05, str(tmp_path))

    img = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 0.6, dtype=np.float32)
    mask = np.ones((48, 64), dtype=np.uint8)
    tr.register(img, depth, DEFAULT_K, mask, iteration=1)

    # All-zero mask with valid-looking bbox must still skip track_one
    assert tr.track(img, depth, DEFAULT_K, [10, 10, 20, 20], 1, "000001", obj_mask=np.zeros((48, 64), bool)) is None
    assert tr.est.track_one_calls == 0

    for bad_bbox in ([-1, -1, 0, 0], [0, 0, 0, 10], [10, 10, -5, 20], None):
        assert tr.track(img, depth, DEFAULT_K, bad_bbox, 1, "000002") is None
        assert tr.est.track_one_calls == 0


def test_t2_r1_sparse_depth_lt_4_pts_in_reregister_safe_nan_fallback(monkeypatch, tmp_path):
    import multi_tracker

    class _SparseRegFP(MockFoundationPose):
        def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=5):
            if self.register_calls >= 1:
                # Simulates FoundationPose < 4 valid depth points returning implausible tz=0
                self.register_calls += 1
                return np.eye(4, dtype=np.float64)
            return super().register(K, rgb, depth, ob_mask, ob_id=ob_id, glctx=glctx, iteration=iteration)

    monkeypatch.setattr(multi_tracker, "FoundationPose", _SparseRegFP)
    mesh = trimesh.creation.box(extents=[0.1, 0.08, 0.06])
    tr = multi_tracker.ObjectTrack("sparse_box", mesh, MockScorer(), None, None, 0.05, str(tmp_path))

    img = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 0.6, dtype=np.float32)
    mask = np.ones((48, 64), dtype=np.uint8)
    tr.register(img, depth, DEFAULT_K, mask, iteration=1)
    saved_valid = tr.pose_last_valid.clone()

    out = tr.reregister(img, np.zeros((48, 64), dtype=np.float32), DEFAULT_K, mask, iteration=1)
    assert out is None
    assert tr.fail_count >= 1
    assert torch.allclose(tr.pose_last_valid, saved_valid)


def test_t2_r1_large_rotation_gt_60deg_and_translation_gt_6cm_jump(monkeypatch, tmp_path):
    import multi_tracker

    H, W = 240, 320
    K = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    old_pose = make_pose((0.0, 0.0, 0.6), deg=0.0)
    jumped_pose = make_pose((0.15, 0.0, 0.75), axis=(0.0, 1.0, 0.0), deg=90.0)  # +15 cm, 90 deg

    class _JumpedFP(MockFoundationPose):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._r = 0

        def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=5):
            self._r += 1
            self.next_reg_pose = old_pose if self._r == 1 else jumped_pose
            return super().register(K, rgb, depth, ob_mask, ob_id=ob_id, glctx=glctx, iteration=iteration)

        def track_one(self, rgb, depth, K, iteration, extra=None):
            self.next_track_pose = old_pose
            return super().track_one(rgb, depth, K, iteration, extra=extra)

    def _score_fn(ob_in_cams=None, **kw):
        scores = []
        for p in ob_in_cams:
            tx = float(p[0, 3]) if torch.is_tensor(p) else float(np.asarray(p)[0, 3])
            scores.append(0.95 if tx > 0.08 else 0.15)
        return torch.tensor(scores, dtype=torch.float32), None

    monkeypatch.setattr(multi_tracker, "FoundationPose", _JumpedFP)
    mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    tr = multi_tracker.ObjectTrack("rot_jump", mesh, MockScorer(_score_fn), None, None, 0.05, str(tmp_path))

    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    d0 = np.full((H, W), 0.6, dtype=np.float32)
    m0 = np.zeros((H, W), dtype=np.uint8); m0[95:145, 135:185] = 1
    tr.register(rgb, d0, K, m0, iteration=1)

    d1 = np.full((H, W), 0.75, dtype=np.float32)
    m1 = np.zeros((H, W), dtype=np.uint8); m1[95:145, 235:285] = 1
    p1 = tr.track(rgb, d1, K, [235, 95, 50, 50], 1, "000001", obj_mask=m1)
    assert p1 is not None and np.all(np.isfinite(p1))
    assert tr.est.register_calls >= 2
    assert pose_diff(p1, jumped_pose)[0] < 0.02
    assert pose_diff(p1, jumped_pose)[1] < 5.0


def _build_synthetic_bop_scene(root: Path, late_obj3: bool = True):
    H, W = 48, 64
    K_list = [500.0, 0.0, 32.0, 0.0, 500.0, 24.0, 0.0, 0.0, 1.0]
    scene_dir = root / "test" / "000009"
    for sub in ("rgb", "depth", "mask_visib"):
        (scene_dir / sub).mkdir(parents=True, exist_ok=True)
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    trimesh.creation.box(extents=[100.0, 80.0, 60.0]).export(str(models_dir / "obj_000002.ply"))
    trimesh.creation.box(extents=[80.0, 80.0, 80.0]).export(str(models_dir / "obj_000003.ply"))
    (models_dir / "models_info.json").write_text(json.dumps({
        "2": {"diameter": 141.4},
        "3": {"diameter": 138.6, "symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]},
    }))

    cam = {str(fid): {"cam_K": K_list, "depth_scale": 0.1} for fid in (1, 5)}
    (scene_dir / "scene_camera.json").write_text(json.dumps(cam))

    gt1 = [{"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [0.0, 0.0, 600.0], "obj_id": 2}]
    if not late_obj3:
        gt1.append({"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [120.0, 0.0, 600.0], "obj_id": 3})
    gt5 = [
        {"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [0.0, 0.0, 600.0], "obj_id": 2},
        {"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [120.0, 0.0, 600.0], "obj_id": 3},
    ]
    (scene_dir / "scene_gt.json").write_text(json.dumps({"1": gt1, "5": gt5}))

    for fid in (1, 5):
        cv2.imwrite(str(scene_dir / "rgb" / f"{fid:06d}.png"), np.zeros((H, W, 3), dtype=np.uint8))
        cv2.imwrite(str(scene_dir / "depth" / f"{fid:06d}.png"), np.full((H, W), 6000, dtype=np.uint16))

    m2 = np.zeros((H, W), dtype=np.uint8); m2[10:26, 8:24] = 255
    m3 = np.zeros((H, W), dtype=np.uint8); m3[16:32, 40:56] = 255
    cv2.imwrite(str(scene_dir / "mask_visib" / "000001_000000.png"), m2)
    if not late_obj3:
        cv2.imwrite(str(scene_dir / "mask_visib" / "000001_000001.png"), m3)
    cv2.imwrite(str(scene_dir / "mask_visib" / "000005_000000.png"), m2)
    cv2.imwrite(str(scene_dir / "mask_visib" / "000005_000001.png"), m3)
    return root


def test_t2_r1_bop_frame0_absent_late_appearance(tmp_path, monkeypatch):
    import run_bop_multi

    bop_root = _build_synthetic_bop_scene(tmp_path / "bop", late_obj3=True)
    res_dir = tmp_path / "res_late"

    _patch_runner_mocks(monkeypatch, run_bop_multi)
    run_bop_multi.pose_track(
        dataset_root=str(bop_root),
        scene_name="000009",
        results_dir=str(res_dir),
        obj_ids=[2, 3],
        mask_source="gt",
        est_refine_iter=1,
        track_refine_iter=1,
        show_vis=False,
    )

    ev = json.loads((res_dir / "eval.json").read_text())
    assert "obj_000002" in ev["objects"]
    assert "obj_000003" in ev["objects"], "Frame-0-absent obj 3 must be tracked once visible at frame 5"
    poses_3 = np.load(res_dir / "obj_000003" / "pose.npy")
    assert poses_3.shape == (2, 4, 4)
    assert np.isnan(poses_3[0]).all()
    assert not np.isnan(poses_3[1]).any()
    assert ev["objects"]["obj_000003"]["n_valid"] == 1


def test_t2_r1_redetector_empty_or_no_match_returns_empty_gracefully(tmp_path, monkeypatch):
    import run_offline

    seq_dir = make_offline_seq(tmp_path / "offline" / "empty_det", n_frames=8)
    res_dir = tmp_path / "results" / "empty_det"
    m_valid = np.zeros((48, 64), dtype=np.uint8); m_valid[16:36, 12:32] = 1

    def _cutie_labels(frame_idx, active_masks):
        if frame_idx >= 2:
            active_masks.pop(1, None)
            return np.zeros((48, 64), dtype=np.uint8)
        return m_valid

    mock_cutie = MockCutie(label_fn=_cutie_labels)
    # Re-detector always returns empty {} (no match found) -> runner must not crash
    mock_redet = MockReDetector(lambda rgb, ids, meshes, K: {})
    _patch_runner_mocks(
        monkeypatch,
        run_offline,
        mock_cutie=mock_cutie,
        mock_redetector=mock_redet,
        fake_reader_cls=_make_fake_reader_cls(),
    )

    run_offline.pose_track(str(seq_dir), str(res_dir), 1, 1, 0.05, show_vis=False)
    poses = np.load(res_dir / "pose.npy")
    assert poses.shape == (8, 4, 4)
    assert not np.isnan(poses[:2]).any()
    assert np.isnan(poses[2:]).all()


def test_t2_r1_bop_single_frame_max_frames_1_boundary(tmp_path, monkeypatch):
    import run_bop_multi

    bop_root = _build_synthetic_bop_scene(tmp_path / "bop1", late_obj3=False)
    res_dir = tmp_path / "res_1"
    _patch_runner_mocks(monkeypatch, run_bop_multi)
    run_bop_multi.pose_track(
        dataset_root=str(bop_root),
        scene_name="000009",
        results_dir=str(res_dir),
        obj_ids=[2, 3],
        max_frames=1,
        mask_source="gt",
        est_refine_iter=1,
        track_refine_iter=1,
        show_vis=False,
    )
    ev = json.loads((res_dir / "eval.json").read_text())
    assert ev["frame_ids"] == [1]
    assert np.load(res_dir / "obj_000002" / "pose.npy").shape == (1, 4, 4)
    assert ev["objects"]["obj_000002"]["n_valid"] == 1
    assert ev["objects"]["obj_000003"]["n_valid"] == 1
    lines = (res_dir / "bop_results.csv").read_text().strip().splitlines()
    assert len(lines) == 3  # header + 2 objects


# --- T2-R4/R5: Docs & Compliance Boundaries (7 tests) ---


def test_t2_r4_r5_cli_help_succeeds_without_cuda():
    for script in ("src/run_offline.py", "src/run_offline_multi.py", "src/run_bop_multi.py"):
        proc = run_cli([script, "--help"], extra_env={"CUDA_VISIBLE_DEVICES": ""})
        assert proc.returncode == 0, f"{script} --help failed without CUDA:\n{proc.stderr}"


def test_t2_r4_readme_utf8_and_sections_present():
    text = Path(ROOT, "README.md").read_text(encoding="utf-8")
    sections = read_readme_sections(text)
    assert _get_readme_section(sections, "data layout & outputs", "data layout"), "Missing README Data Layout section"
    assert _get_readme_section(sections, "data layout & outputs", "outputs"), "Missing README Outputs section"
    assert _get_readme_section(sections, "current known issues & limitations", "known limitations"), "Missing README Known Limitations section"
    assert _get_readme_section(sections, "operating modes & quick start", "quick start", "usage"), "Missing README Usage / Quick Start section"
    for req in ("license", "acknowledgements"):
        assert _get_readme_section(sections, req), f"Missing or empty README section: {req}"


def test_t2_r4_readme_no_contradictory_limitation_bullets():
    text = Path(ROOT, "README.md").read_text(encoding="utf-8")
    sections = read_readme_sections(text)
    usage = _get_readme_section(sections, "operating modes & quick start", "quick start", "usage").lower()
    layout = _get_readme_section(sections, "data layout & outputs", "data layout").lower()
    kl = _get_readme_section(sections, "current known issues & limitations", "known limitations").lower()
    assert usage and layout and kl, "Required README sections must be non-empty"
    if "--symmetry_file" in usage or "symmetry.json" in layout:
        assert "no symmetry metadata" not in kl


def test_t2_r4_readme_no_empty_or_broken_local_links_or_anchors():
    text = Path(ROOT, "README.md").read_text(encoding="utf-8")
    assert not re.search(r"\[[^\]]*\]\(\s*\)", text), "Empty markdown link target in README.md"

    heading_slugs = set()
    for line in text.splitlines():
        hm = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if hm:
            raw = re.sub(r"[`*_]", "", hm.group(1)).strip().lower()
            slug = re.sub(r"[^\w\s-]", "", raw).replace(" ", "-")
            heading_slugs.add(slug)

    for anchor in re.findall(r'href="#([^"]+)"|\]\(#([^)]+)\)', text):
        a = (anchor[0] or anchor[1]).strip().lower()
        assert a in heading_slugs, f"Broken README internal anchor #{a}"


def test_t2_r5_no_large_weights_or_results_written_by_cpu_suite(tmp_path, monkeypatch):
    import run_offline

    def _snapshot_tree(root_dir: Path) -> dict[str, tuple[int, int]]:
        if not root_dir.is_dir():
            return {}
        snap: dict[str, tuple[int, int]] = {}
        for dirpath, _, filenames in os.walk(root_dir):
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                st = os.stat(p)
                snap[os.path.relpath(p, root_dir)] = (st.st_mtime_ns, st.st_size)
        return snap

    watched_dirs = [
        Path(ROOT, "results"),
        Path(ROOT, "FoundationPose", "weights"),
        Path(ROOT, "Cutie", "weights"),
        Path(ROOT, "cnosv2", "checkpoints"),
        Path(ROOT, "cnosv2", "sam2_repo", "checkpoints"),
        Path(ROOT, "cache"),
    ]
    before_snaps = {str(d): _snapshot_tree(d) for d in watched_dirs}
    before_root_entries = set(os.listdir(ROOT))

    seq_dir = make_offline_seq(
        tmp_path / "offline" / "hygiene",
        n_frames=3,
        mask_box=(22, 14, 20, 20),
        mesh_extents=(0.024, 0.024, 0.024),
    )
    res_dir = tmp_path / "res_hygiene"
    _patch_runner_mocks(
        monkeypatch,
        run_offline,
        mock_cutie=MockCutie(),
        fake_reader_cls=_make_fake_reader_cls(),
    )

    run_offline.pose_track(str(seq_dir), str(res_dir), 1, 1, 0.05, show_vis=False)

    pose_file = res_dir / "pose.npy"
    assert pose_file.is_file()
    poses = np.load(pose_file)
    assert poses.shape == (3, 4, 4) and not np.isnan(poses).any()
    assert (res_dir / "bbox_2d.txt").is_file()
    assert not Path(ROOT, "results", "hygiene").exists()

    for d in watched_dirs:
        assert _snapshot_tree(d) == before_snaps[str(d)], f"Repo directory modified by CPU runner: {d}"
    assert set(os.listdir(ROOT)) == before_root_entries
    weight_exts = (".pth", ".pt", ".ckpt", ".safetensors", ".bin")
    assert not [p for p in res_dir.rglob("*") if p.suffix.lower() in weight_exts]


def test_t2_r5_redetector_cnosv2_not_imported_on_normal_cpu_path():
    code = """
import sys
sys.path.insert(0, 'src')
import multi_tracker, VOT, run_offline, run_offline_multi, run_bop_multi
for bad in ('cnosv2', 'sam2', 'dinov3'):
    assert bad not in sys.modules, f"{bad} imported on normal import path"
print("CLEAN_IMPORTS_OK")
"""
    proc = run_python_code(code)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "CLEAN_IMPORTS_OK" in proc.stdout


def test_t2_r5_metadata_no_copyleft_runtime_packages():
    strong_copyleft_re = re.compile(
        r"\b(?:A?GPL(?:v[23])?|GNU\s+(?:Affero\s+)?General\s+Public\s+License)\b",
        re.IGNORECASE,
    )
    imported_mods: set[str] = set()
    for path in glob.glob(os.path.join(SRC_DIR, "**", "*.py"), recursive=True):
        tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_mods.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_mods.add(node.module.split(".")[0])

    pkg_map = importlib_metadata.packages_distributions()
    for mod in sorted(imported_mods):
        for dist_name in pkg_map.get(mod, []):
            meta = importlib_metadata.metadata(dist_name)
            classifiers = [v for k, v in meta.items() if k == "Classifier" and "License" in v]
            lic = meta.get("License", "") or ""
            for text_val in [lic] + classifiers:
                if strong_copyleft_re.search(text_val) and "LGPL" not in text_val.upper():
                    raise AssertionError(f"Runtime package {dist_name} ({mod}) has copyleft metadata: {text_val}")


# =============================================================================
# TIER 3: Cross-Feature Combinations (Pairwise) — 6 Tests
# =============================================================================


def test_t3_c1_determinism_plus_symmetry_offline_cpu(tmp_path):
    sym = {"unit": "m", "symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]}
    seq_dir = make_offline_seq(tmp_path / "offline" / "sym_det", n_frames=12, symmetry=sym)
    res_a = tmp_path / "res_a"
    res_b = tmp_path / "res_b"

    code = """
import os, sys, cv2, numpy as np
sys.path.insert(0, 'src')
sys.path.insert(0, 'FoundationPose')
sys.path.insert(0, 'tests')
import run_offline
import FoundationPose.estimater as fp_est
import FoundationPose.datareader as fp_dr
import VOT, multi_tracker
from e2e_helpers import MockFoundationPose, MockCutie, make_pose

class _P:
    def __init__(self, *a, **kw): pass
class _Dr:
    @staticmethod
    def RasterizeCudaContext(*a, **kw): return object()
class _SymFP(MockFoundationPose):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._step = 0
    def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=5):
        self.next_reg_pose = make_pose((0.0, 0.0, 0.6), axis=(0, 1, 0), deg=float(np.random.rand()) * 1e-3)
        return super().register(K, rgb, depth, ob_mask, ob_id=ob_id, glctx=glctx, iteration=iteration)
    def track_one(self, rgb, depth, K, iteration, extra=None):
        self._step += 1
        jitter = 4.0 if (self._step % 2 == 0) else -4.0
        self.next_track_pose = make_pose((0.0, 0.0, 0.6), axis=(0, 1, 0), deg=jitter)
        return super().track_one(rgb, depth, K, iteration, extra=extra)
class _Reader:
    def __init__(self, video_dir, shorter_side=None, zfar=np.inf):
        self.K = np.loadtxt(os.path.join(video_dir, "cam_K.txt")).reshape(3, 3)
        self.files = sorted(os.listdir(os.path.join(video_dir, "rgb")))
        self.id_strs = [os.path.splitext(f)[0] for f in self.files]
        self._dir = video_dir
    def __len__(self): return len(self.files)
    def get_color(self, i): return cv2.imread(os.path.join(self._dir, "rgb", self.files[i]))[..., ::-1].copy()

fp_est.ScorePredictor = _P
fp_est.PoseRefinePredictor = _P
fp_est.dr = _Dr
fp_dr.YcbineoatReader = _Reader
VOT.Cutie = lambda *a, **kw: MockCutie()
if hasattr(run_offline, "Cutie"): run_offline.Cutie = VOT.Cutie
multi_tracker.FoundationPose = _SymFP

np.random.seed(int(os.environ["PP_TEST_SEED"]))
run_offline.pose_track(os.environ["PP_TEST_SEQ_DIR"], os.environ["PP_TEST_RES_DIR"], 1, 1, 0.05, show_vis=False)
"""
    pa = run_python_code(code, extra_env={"PP_TEST_SEED": "5", "PP_TEST_SEQ_DIR": str(seq_dir), "PP_TEST_RES_DIR": str(res_a)})
    pb = run_python_code(code, extra_env={"PP_TEST_SEED": "99", "PP_TEST_SEQ_DIR": str(seq_dir), "PP_TEST_RES_DIR": str(res_b)})
    assert pa.returncode == 0, pa.stderr
    assert pb.returncode == 0, pb.stderr
    poses_a = np.load(res_a / "pose.npy")
    poses_b = np.load(res_b / "pose.npy")
    assert np.array_equal(poses_a, poses_b, equal_nan=True)


def test_t3_c2_symmetry_plus_nan_recovery_preserves_axis_suppression(monkeypatch, tmp_path):
    import multi_tracker
    from utils.pose_utils import LOST_BBOX

    monkeypatch.setattr(multi_tracker, "FoundationPose", MockFoundationPose)
    mesh = trimesh.creation.box(extents=[0.068, 0.052, 0.068])
    sym_axis = np.array([0.0, 1.0, 0.0])
    tr = multi_tracker.ObjectTrack(
        "sym_rec",
        mesh,
        MockScorer(),
        None,
        None,
        0.05,
        str(tmp_path),
        symmetry_tfs=np.eye(4)[None],
        continuous_axes=np.array([sym_axis]),
    )
    tr_nosym = multi_tracker.ObjectTrack(
        "nosym_rec",
        mesh,
        MockScorer(),
        None,
        None,
        0.05,
        str(tmp_path / "ns"),
    )

    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 0.6, dtype=np.float32)
    mask = np.ones((48, 64), dtype=np.uint8)
    for obj in (tr, tr_nosym):
        obj.register(rgb, depth, DEFAULT_K, mask, iteration=1)
        for f in range(1, 4):
            assert obj.track(rgb, depth, DEFAULT_K, list(LOST_BBOX), 1, f"{f:06d}") is None

    rng = np.random.default_rng(77)
    kf_poses_sym, kf_poses_nosym = [], []
    from utils.pose_utils import pose6_to_mat

    for f in range(4, 24):
        noisy = make_pose((0.0, 0.0, 0.6), axis=sym_axis, deg=float(rng.normal(0.0, 5.0)))
        tr.est.next_reg_pose = noisy
        tr.est.next_track_pose = noisy
        tr_nosym.est.next_reg_pose = noisy
        tr_nosym.est.next_track_pose = noisy

        p_s = tr.track(rgb, depth, DEFAULT_K, [0, 0, 64, 48], 1, f"{f:06d}", obj_mask=mask)
        p_n = tr_nosym.track(rgb, depth, DEFAULT_K, [0, 0, 64, 48], 1, f"{f:06d}", obj_mask=mask)
        assert p_s is not None and p_n is not None
        assert tr.fail_count == 0
        kf_poses_sym.append(pose6_to_mat(tr.kf_state[0][:6]))
        kf_poses_nosym.append(pose6_to_mat(tr_nosym.kf_state[0][:6]))

    rms_sym = rms(spin_axis_step_angles_deg(np.asarray(kf_poses_sym), sym_axis))
    rms_nosym = rms(spin_axis_step_angles_deg(np.asarray(kf_poses_nosym), sym_axis))
    assert rms_sym <= 0.5 * rms_nosym


def test_t3_c3_multi_object_mixed_symmetry_plus_isolated_recovery(tmp_path, monkeypatch):
    import run_offline_multi

    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))
    make_offline_seq(
        tmp_path / "offline" / "sym_a",
        n_frames=10,
        mask_box=(4, 4, 16, 16),
        mesh_extents=(0.019, 0.019, 0.019),
        symmetry={"symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]},
    )
    make_offline_seq(
        tmp_path / "offline" / "asym_b",
        n_frames=10,
        mask_box=(36, 20, 16, 16),
        mesh_extents=(0.019, 0.019, 0.019),
    )

    m2 = np.zeros((48, 64), dtype=np.uint8); m2[20:36, 36:52] = 1

    def _cutie_labels(frame_idx, active_masks):
        if frame_idx in (3, 4, 5):
            active_masks.pop(2, None)
        label = np.zeros((48, 64), dtype=np.uint8)
        if 1 in active_masks:
            label[active_masks[1] > 0] = 1
        if 2 in active_masks and frame_idx not in (3, 4, 5):
            label[active_masks[2] > 0] = 2
        return label

    mock_cutie = MockCutie(label_fn=_cutie_labels)
    mock_redet = MockReDetector(
        lambda rgb, ids, meshes, K: ({2: m2.copy()} if (int(rgb[0, 0, 0]) - 20) >= 6 and 2 in ids else {})
    )
    seen_axes = {}
    pose_by_name = {
        "sym_a": make_pose((-0.024, -0.0144, 0.6)),
        "asym_b": make_pose((0.0144, 0.0048, 0.6)),
    }

    class _MixedFP(MockFoundationPose):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            name = os.path.basename(os.path.normpath(kw.get("debug_dir", "")))
            if name in pose_by_name:
                self.next_reg_pose = pose_by_name[name].copy()
                self.next_track_pose = pose_by_name[name].copy()
            seen_axes[name] = kw.get("symmetry_tfs")

    _patch_runner_mocks(
        monkeypatch,
        run_offline_multi,
        mock_cutie=mock_cutie,
        mock_redetector=mock_redet,
        fp_factory=_MixedFP,
        fake_reader_cls=_make_fake_reader_cls(),
    )
    run_offline_multi.pose_track(["sym_a", "asym_b"], 1, 1, 0.05, show_vis=False)

    assert seen_axes["sym_a"] is not None and len(seen_axes["sym_a"]) > 1
    assert seen_axes["asym_b"] is None
    assert not np.isnan(np.load(tmp_path / "results" / "sym_a" / "pose.npy")).any()
    poses_b = np.load(tmp_path / "results" / "asym_b" / "pose.npy")
    assert np.isnan(poses_b[3:6]).all() and not np.isnan(poses_b[7:]).any()
    assert {oid for _, oid in mock_cutie.reinitialize_calls} == {2}


def test_t3_c4_bop_sparse_jump_plus_symmetry_plus_frame0_absent(tmp_path, monkeypatch):
    import run_bop_multi

    # 3-frame scene: obj 2 jumps at frame index 2; obj 3 (continuous z sym) absent at frame 0, appears at index 1
    H, W = 240, 320
    K_list = [500.0, 0.0, 160.0, 0.0, 500.0, 120.0, 0.0, 0.0, 1.0]
    root = tmp_path / "bop_c4"
    scene_dir = root / "test" / "000010"
    for sub in ("rgb", "depth", "mask_visib"):
        (scene_dir / sub).mkdir(parents=True, exist_ok=True)
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=[100.0, 80.0, 60.0]).export(str(models_dir / "obj_000002.ply"))
    trimesh.creation.box(extents=[80.0, 80.0, 80.0]).export(str(models_dir / "obj_000003.ply"))
    (models_dir / "models_info.json").write_text(json.dumps({
        "2": {"diameter": 141.4},
        "3": {"diameter": 138.6, "symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]},
    }))
    (scene_dir / "scene_camera.json").write_text(json.dumps(
        {str(fid): {"cam_K": K_list, "depth_scale": 0.1} for fid in (1, 10, 500)}
    ))
    pose2_near = [0.0, 0.0, 600.0]
    pose2_jump = [250.0, 150.0, 900.0]
    R_jump = Rotation.from_euler("y", 75.0, degrees=True).as_matrix().reshape(9).tolist()
    (scene_dir / "scene_gt.json").write_text(json.dumps({
        "1": [{"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": pose2_near, "obj_id": 2}],
        "10": [
            {"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": pose2_near, "obj_id": 2},
            {"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [-120.0, 0.0, 700.0], "obj_id": 3},
        ],
        "500": [
            {"cam_R_m2c": R_jump, "cam_t_m2c": pose2_jump, "obj_id": 2},
            {"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [-120.0, 0.0, 700.0], "obj_id": 3},
        ],
    }))
    for fid in (1, 10, 500):
        cv2.imwrite(str(scene_dir / "rgb" / f"{fid:06d}.png"), np.zeros((H, W, 3), dtype=np.uint8))
        d_val = 9000 if fid == 500 else 6000
        cv2.imwrite(str(scene_dir / "depth" / f"{fid:06d}.png"), np.full((H, W), d_val, dtype=np.uint16))

    m2_a = np.zeros((H, W), dtype=np.uint8); m2_a[95:145, 135:185] = 255
    m2_b = np.zeros((H, W), dtype=np.uint8); m2_b[175:225, 250:300] = 255
    m3 = np.zeros((H, W), dtype=np.uint8); m3[95:145, 45:95] = 255
    cv2.imwrite(str(scene_dir / "mask_visib" / "000001_000000.png"), m2_a)
    cv2.imwrite(str(scene_dir / "mask_visib" / "000010_000000.png"), m2_a)
    cv2.imwrite(str(scene_dir / "mask_visib" / "000010_000001.png"), m3)
    cv2.imwrite(str(scene_dir / "mask_visib" / "000500_000000.png"), m2_b)
    cv2.imwrite(str(scene_dir / "mask_visib" / "000500_000001.png"), m3)

    p2_a = make_pose((0.0, 0.0, 0.6))
    p2_b = make_pose((0.25, 0.15, 0.9), axis=(0, 1, 0), deg=75.0)
    p3 = make_pose((-0.12, 0.0, 0.7))

    class _C4FP(MockFoundationPose):
        def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=5):
            if np.asarray(ob_mask)[:, :110].any():
                self.next_reg_pose = p3
            elif np.asarray(ob_mask)[:, 230:].any():
                self.next_reg_pose = p2_b
            else:
                self.next_reg_pose = p2_a
            return super().register(K, rgb, depth, ob_mask, ob_id=ob_id, glctx=glctx, iteration=iteration)

        def track_one(self, rgb, depth, K, iteration, extra=None):
            self.next_track_pose = p3 if self.symmetry_tfs is not None else p2_a
            return super().track_one(rgb, depth, K, iteration, extra=extra)

    _patch_runner_mocks(monkeypatch, run_bop_multi, fp_factory=_C4FP)
    res_dir = tmp_path / "res_c4"
    run_bop_multi.pose_track(
        dataset_root=str(root),
        scene_name="000010",
        results_dir=str(res_dir),
        obj_ids=[2, 3],
        mask_source="gt",
        est_refine_iter=1,
        track_refine_iter=1,
        show_vis=False,
    )

    ev = json.loads((res_dir / "eval.json").read_text())
    assert ev["objects"]["obj_000002"]["n_valid"] == 3
    assert ev["objects"]["obj_000003"]["n_valid"] == 2
    assert ev["objects"]["obj_000003"]["symmetric"] is True
    poses2 = np.load(res_dir / "obj_000002" / "pose.npy")
    assert pose_diff(poses2[2], p2_b)[0] < 0.02
    csv_lines = (res_dir / "bop_results.csv").read_text().strip().splitlines()
    assert len(csv_lines) == 1 + 3 + 2


@GPU_SKIP
def test_t3_c5_gpu_determinism_plus_offline_symmetry_ball_d435(tmp_path):
    sym = {"ball_D435": {"unit": "m", "symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]}}
    sb_1 = make_offline_sandbox(tmp_path / "s1", ["ball_D435"], num_frames=15, symmetry_by_tc=sym)
    sb_2 = make_offline_sandbox(tmp_path / "s2", ["ball_D435"], num_frames=15, symmetry_by_tc=sym)
    sb_no = make_offline_sandbox(tmp_path / "no", ["ball_D435"], num_frames=15)

    cmd = ["src/run_offline.py", "--testcase", "ball_D435", "--no_vis", "--est_refine_iter", "5", "--track_refine_iter", "2"]
    for sb in (sb_1, sb_2, sb_no):
        p = run_cli(cmd, cwd=sb)
        assert p.returncode == 0, p.stderr[-3000:]

    p1 = np.load(sb_1 / "results" / "ball_D435" / "pose.npy")
    p2 = np.load(sb_2 / "results" / "ball_D435" / "pose.npy")
    pno = np.load(sb_no / "results" / "ball_D435" / "pose.npy")
    assert np.array_equal(p1, p2, equal_nan=True)
    assert rms(spin_axis_step_angles_deg(p1, [0, 1, 0])) <= 0.65 * rms(spin_axis_step_angles_deg(pno, [0, 1, 0]))


@GPU_SKIP
def test_t3_c6_gpu_bop_sparse_jump_plus_determinism_scene_000048(tmp_path):
    bop_root = make_bop_subset_sandbox(tmp_path, "000048", [83, 112, 1024, 1027, 1059])
    res_1 = tmp_path / "res_1"
    res_2 = tmp_path / "res_2"
    for res in (res_1, res_2):
        proc = run_cli([
            "src/run_bop_multi.py",
            "--dataset_root",
            str(bop_root),
            "--scene",
            "000048",
            "--results_dir",
            str(res),
            "--obj_ids",
            "1,6",
            "--mask_source",
            "cutie",
            "--est_refine_iter",
            "5",
            "--track_refine_iter",
            "2",
            "--no_vis",
        ])
        assert proc.returncode == 0, proc.stderr[-3000:]

    for name in ("obj_000001", "obj_000006"):
        a = np.load(res_1 / name / "pose.npy")
        b = np.load(res_2 / name / "pose.npy")
        assert np.array_equal(a[0], b[0])
        assert not np.isnan(a[2:]).any()
    ev = json.loads((res_1 / "eval.json").read_text())
    assert ev["objects"]["obj_000001"]["n_valid"] == 5
    assert ev["objects"]["obj_000006"]["n_valid"] == 5


# =============================================================================
# TIER 4: Real-World Application Scenarios (PP_GPU_TESTS=1) — 6 Scenarios
# =============================================================================


@GPU_SKIP
def test_t4_s1_gpu_real_ball_d435_symmetry_and_determinism(tmp_path):
    sym = {"ball_D435": {"unit": "m", "symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]}}
    sb_sym1 = make_offline_sandbox(tmp_path / "sym1", ["ball_D435"], num_frames=25, symmetry_by_tc=sym)
    sb_sym2 = make_offline_sandbox(tmp_path / "sym2", ["ball_D435"], num_frames=25, symmetry_by_tc=sym)
    sb_base = make_offline_sandbox(tmp_path / "base", ["ball_D435"], num_frames=25)

    cmd = ["src/run_offline.py", "--testcase", "ball_D435", "--no_vis", "--est_refine_iter", "5", "--track_refine_iter", "2"]
    for sb in (sb_sym1, sb_sym2, sb_base):
        p = run_cli(cmd, cwd=sb)
        assert p.returncode == 0, p.stderr[-3000:]

    p_s1 = np.load(sb_sym1 / "results" / "ball_D435" / "pose.npy")
    p_s2 = np.load(sb_sym2 / "results" / "ball_D435" / "pose.npy")
    p_bs = np.load(sb_base / "results" / "ball_D435" / "pose.npy")
    assert not np.isnan(p_s1).any()
    assert np.array_equal(p_s1, p_s2, equal_nan=True)
    rms_sym = rms(spin_axis_step_angles_deg(p_s1, [0, 1, 0]))
    rms_base = rms(spin_axis_step_angles_deg(p_bs, [0, 1, 0]))
    assert rms_sym <= 0.6 * rms_base, f"spin RMS sym={rms_sym:.3f} vs base={rms_base:.3f}"


@GPU_SKIP
def test_t4_s2_gpu_real_teabox_d435_occlusion_and_reentry_recovery(tmp_path):
    sb_ref = make_offline_sandbox(tmp_path / "ref", ["teabox_D435"], num_frames=20)
    sb_occ = make_offline_sandbox(
        tmp_path / "occ",
        ["teabox_D435"],
        num_frames=20,
        occlude_frames={"teabox_D435": [6, 7, 8, 9, 10]},
    )
    cmd = ["src/run_offline.py", "--testcase", "teabox_D435", "--no_vis", "--est_refine_iter", "5", "--track_refine_iter", "2"]
    p_ref = run_cli(cmd, cwd=sb_ref)
    p_occ = run_cli(cmd, cwd=sb_occ)
    assert p_ref.returncode == 0, p_ref.stderr[-3000:]
    assert p_occ.returncode == 0, p_occ.stderr[-3000:]

    poses_ref = np.load(sb_ref / "results" / "teabox_D435" / "pose.npy")
    poses_occ = np.load(sb_occ / "results" / "teabox_D435" / "pose.npy")
    assert not np.isnan(poses_occ[:6]).any()
    assert np.isnan(poses_occ[6:11]).all(), "Blanked frames 6..10 must emit NaN"
    assert not np.isnan(poses_occ[12:]).any(), "Target must recover within <=2 frames of re-entry at frame 11"

    for i in range(12, 20):
        t_err, r_err = pose_diff(poses_occ[i], poses_ref[i])
        assert t_err < 0.03 and r_err < 15.0, f"Frame {i}: t_err={t_err:.3f}m, r_err={r_err:.2f}deg"


@GPU_SKIP
def test_t4_s3_gpu_real_multi_object_teabox_medbox_isolated_recovery(tmp_path):
    sb_base = make_offline_sandbox(
        tmp_path / "base",
        ["teabox_D435", "medbox_D435"],
        num_frames=20,
        composite_by_tc={"medbox_D435": (-70, 0)},
    )
    # Blank 100% of shifted medbox ROI (x=[54,151], y=[256,416]) on frames 6..10
    # in the composited teabox_D435 RGB-D stream while leaving teabox (x=[180..300)) untouched.
    sb_occ = make_offline_sandbox(
        tmp_path / "occ",
        ["teabox_D435", "medbox_D435"],
        num_frames=20,
        occlude_frames={"teabox_D435": [6, 7, 8, 9, 10]},
        occlude_roi_by_tc={"teabox_D435": (54, 256, 151, 416)},
        composite_by_tc={"medbox_D435": (-70, 0)},
    )
    cmd = [
        "src/run_offline_multi.py",
        "--testcases",
        "teabox_D435,medbox_D435",
        "--no_vis",
        "--est_refine_iter",
        "5",
        "--track_refine_iter",
        "2",
    ]
    assert run_cli(cmd, cwd=sb_base).returncode == 0
    assert run_cli(cmd, cwd=sb_occ).returncode == 0

    tea_base = np.load(sb_base / "results" / "teabox_D435" / "pose.npy")
    med_base = np.load(sb_base / "results" / "medbox_D435" / "pose.npy")
    tea_occ = np.load(sb_occ / "results" / "teabox_D435" / "pose.npy")
    med_occ = np.load(sb_occ / "results" / "medbox_D435" / "pose.npy")

    assert not np.isnan(tea_base).any() and not np.isnan(med_base).any()
    assert not np.isnan(tea_occ).any(), "Sibling teabox_D435 must have 0 NaNs"
    for i in range(20):
        t_err, r_err = pose_diff(tea_occ[i], tea_base[i])
        assert t_err < 0.02 and r_err < 10.0

    assert not np.isnan(med_occ[:6]).any(), "medbox_D435 must track cleanly before occlusion"
    assert np.isnan(med_occ[6:11]).any(axis=(1, 2)).sum() >= 4, "Occluding 100% of medbox must trigger loss"
    assert not np.isnan(med_occ[12:]).any(), "medbox_D435 must recover cleanly after occlusion ends"
    for i in range(12, 20):
        t_err, r_err = pose_diff(med_occ[i], med_base[i])
        assert t_err < 0.03 and r_err < 15.0, f"medbox frame {i}: t_err={t_err:.3f}m, r_err={r_err:.2f}deg"


@GPU_SKIP
@pytest.mark.parametrize("mask_source", ["gt", "cutie"])
def test_t4_s4_gpu_real_ycbv_000048_sparse_912_frame_jump_recovery(tmp_path, mask_source):
    bop_root = make_bop_subset_sandbox(tmp_path, "000048", [83, 112, 1024, 1027, 1059])
    res_dir = tmp_path / f"res_{mask_source}"
    proc = run_cli([
        "src/run_bop_multi.py",
        "--dataset_root",
        str(bop_root),
        "--scene",
        "000048",
        "--results_dir",
        str(res_dir),
        "--obj_ids",
        "1,6",
        "--mask_source",
        mask_source,
        "--est_refine_iter",
        "5",
        "--track_refine_iter",
        "2",
        "--no_vis",
    ])
    assert proc.returncode == 0, proc.stderr[-3000:]

    ev = json.loads((res_dir / "eval.json").read_text())
    obj1 = ev["objects"]["obj_000001"]
    assert obj1["n_valid"] == 5
    for idx in (2, 3, 4):  # cylindrical can (discrete 180 deg Z-flip only): check translation + ADD-S
        assert obj1["t_err_mm"][idx] < 50.0
        assert obj1["adds_mm"][idx] < 20.0

    obj6 = ev["objects"]["obj_000006"]
    assert obj6["n_valid"] == 5
    for idx in (2, 3, 4):  # asymmetric tuna can: must recover full 6D pose immediately after jump
        assert obj6["t_err_mm"][idx] < 50.0
        assert obj6["rot_err_deg"][idx] < 25.0
        assert obj6["add_mm"][idx] < 30.0
    csv_lines = (res_dir / "bop_results.csv").read_text().strip().splitlines()
    assert len(csv_lines) == 1 + 2 * 5


@GPU_SKIP
def test_t4_s5_gpu_real_ycbv_000049_continuous_z_symmetry(tmp_path):
    scene_dir = os.path.join(YCBV_DIR, "test", "000049")
    if not os.path.isdir(scene_dir):
        pytest.skip(f"Missing external dataset: {scene_dir}")
    res_1 = tmp_path / "res_1"
    res_2 = tmp_path / "res_2"
    for res in (res_1, res_2):
        proc = run_cli([
            "src/run_bop_multi.py",
            "--dataset_root",
            YCBV_DIR,
            "--scene",
            "000049",
            "--results_dir",
            str(res),
            "--obj_ids",
            "6,13",
            "--max_frames",
            "10",
            "--mask_source",
            "cutie",
            "--est_refine_iter",
            "5",
            "--track_refine_iter",
            "2",
            "--no_vis",
        ])
        assert proc.returncode == 0, proc.stderr[-3000:]

    for name in ("obj_000006", "obj_000013"):
        p1 = np.load(res_1 / name / "pose.npy")
        p2 = np.load(res_2 / name / "pose.npy")
        assert np.array_equal(p1[0], p2[0])
    ev = json.loads((res_1 / "eval.json").read_text())
    for name in ("obj_000006", "obj_000013"):
        assert ev["objects"][name]["n_valid"] == 10
        assert ev["objects"][name]["summary"]["acc_add_s_0.1d"] > 0.5
        assert ev["objects"][name]["summary"]["t_err_mm_mean"] < 40.0


@GPU_SKIP
def test_t4_s6_gpu_real_ycbv_000057_continuous_y_symmetry(tmp_path):
    scene_dir = os.path.join(YCBV_DIR, "test", "000057")
    if not os.path.isdir(scene_dir):
        pytest.skip(f"Missing external dataset: {scene_dir}")
    res_1 = tmp_path / "res_1"
    res_2 = tmp_path / "res_2"
    for res in (res_1, res_2):
        proc = run_cli([
            "src/run_bop_multi.py",
            "--dataset_root",
            YCBV_DIR,
            "--scene",
            "000057",
            "--results_dir",
            str(res),
            "--obj_ids",
            "4,18",
            "--max_frames",
            "10",
            "--mask_source",
            "cutie",
            "--est_refine_iter",
            "5",
            "--track_refine_iter",
            "2",
            "--no_vis",
        ])
        assert proc.returncode == 0, proc.stderr[-3000:]

    for name in ("obj_000004", "obj_000018"):
        p1 = np.load(res_1 / name / "pose.npy")
        p2 = np.load(res_2 / name / "pose.npy")
        assert np.array_equal(p1[0], p2[0])
    ev = json.loads((res_1 / "eval.json").read_text())
    for name in ("obj_000004", "obj_000018"):
        assert ev["objects"][name]["n_valid"] == 10
        assert ev["objects"][name]["summary"]["acc_add_s_0.1d"] > 0.5
        assert ev["objects"][name]["summary"]["t_err_mm_mean"] < 40.0
